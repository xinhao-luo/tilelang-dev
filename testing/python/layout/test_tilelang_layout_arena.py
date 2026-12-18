"""Arena-relative layouts and Fragment.at_warp.

`make_*_swizzled_layout(buf)` lays out an independent tile that starts at
offset 0.  A manually multi-buffered kernel keeps every buffer as a window into
one slab, so its layout has to place the window at `slot * <slab stride>` -- a
property of the arena, not of the window's shape.  These tests pin the two
wrappers that supply exactly that, and the warp shift a warp-specialized branch
needs.
"""
import pytest
import tilelang  # noqa: F401  (puts tvm on the path)
from tvm import tirx, arith
from tilelang.layout import (make_arena_swizzled_layout, make_arena_linear_layout,
                             make_full_bank_swizzled_layout, make_gemm_fragment_8x8)

CHUNK, HEAD_DIM, ROW = 32, 128, 512
ana = arith.Analyzer()


def buf(shape, dtype="bfloat16"):
    return tirx.decl_buffer(shape, dtype, scope="shared.dyn")


def flat2(layout, idx):
    out = layout.map_forward_index(list(idx))
    return int(ana.simplify(out[0])) * ROW + int(ana.simplify(out[1]))


def ref_128b(slot, row, col, slot_rows=41):
    """The 128 B bf16 swizzle, written out, placed at `slot`."""
    return (slot * slot_rows + col // 64 * 4 + row // 8) * ROW + (
        row % 8 * 64
        + (col % 64 // 32 + row % 8 // 4) % 2 * 32
        + (col % 32 // 16 + row % 4 // 2) % 2 * 16
        + (col % 16 // 8 + row % 2) % 2 * 8
        + col % 8)


@pytest.mark.parametrize("shape,slot_rows,idx_to_rc", [
    ((5, CHUNK, HEAD_DIM), 41, lambda s, t, d: (s, t, d)),
    ((5, CHUNK, HEAD_DIM + 64), 41, lambda s, t, d: (s, t, d)),
    # trailing dims fold row-major into the column index
    ((5, CHUNK, 2, 64), 41, lambda s, t, p, dd: (s, t, p * 64 + dd)),
    ((CHUNK, HEAD_DIM), 0, lambda t, d: (0, t, d)),
    ((CHUNK, 2, 64), 0, lambda t, p, dd: (0, t, p * 64 + dd)),
])
def test_arena_swizzled_matches_written_out_swizzle(shape, slot_rows, idx_to_rc):
    kw = {"slot_rows": slot_rows} if slot_rows else {}
    layout = make_arena_swizzled_layout(buf(shape), **kw)
    import itertools
    for idx in itertools.product(*[range(int(d)) for d in shape]):
        s, t, d = idx_to_rc(*idx)
        assert flat2(layout, idx) == ref_128b(s, t, d, slot_rows or 41)


def test_arena_swizzled_with_no_slot_equals_the_plain_primitive():
    """slot_rows=0 must not perturb the underlying swizzle."""
    b = buf((CHUNK, HEAD_DIM))
    arena, plain = make_arena_swizzled_layout(b), make_full_bank_swizzled_layout(b)
    for t in range(CHUNK):
        for d in range(HEAD_DIM):
            got = arena.map_forward_index([t, d])
            want = plain.map_forward_index([t, d])
            # plain is (col_tile, row_tile, col); arena folds the first two
            assert int(ana.simplify(got[0])) == (
                int(ana.simplify(want[0])) * 4 + int(ana.simplify(want[1])))
            assert int(ana.simplify(got[1])) == int(ana.simplify(want[2]))


@pytest.mark.parametrize("shape,stride,ref", [
    ((5, CHUNK, HEAD_DIM), 10496, lambda s, t, d: s * 10496 + t * HEAD_DIM + d),
    ((5, CHUNK, 4), 10496, lambda s, t, p: s * 10496 + t * 4 + p),
    ((5, CHUNK), 10496, lambda s, t: s * 10496 + t),
    ((5,), 10496, lambda s: s * 10496),
])
def test_arena_linear(shape, stride, ref):
    layout = make_arena_linear_layout(buf(shape, "float32"), stride)
    import itertools
    for idx in itertools.product(*[range(int(d)) for d in shape]):
        assert int(ana.simplify(layout.map_forward_index(list(idx))[0])) == ref(*idx)


@pytest.mark.parametrize("warp", [0, 1, 2, 3])
def test_fragment_at_warp_shifts_threads_only(warp):
    base = make_gemm_fragment_8x8()
    shifted = base.at_warp(warp)
    for i in range(8):
        for j in range(8):
            bt = int(ana.simplify(base.map_forward_thread([i, j])[0]))
            st = int(ana.simplify(shifted.map_forward_thread([i, j])[0]))
            assert st == bt + warp * 32
            assert (int(ana.simplify(shifted.map_forward_index([i, j])[0]))
                    == int(ana.simplify(base.map_forward_index([i, j])[0])))


def test_at_warp_composes_with_repeat():
    """The warp shift must survive on a repeated (multi-tile) fragment."""
    base = make_gemm_fragment_8x8().repeat([2, 2], repeat_on_thread=False,
                                           lower_dim_first=True)
    shifted = base.at_warp(2)
    for i in range(16):
        for j in range(16):
            assert (int(ana.simplify(shifted.map_forward_thread([i, j])[0]))
                    == int(ana.simplify(base.map_forward_thread([i, j])[0])) + 64)


if __name__ == "__main__":
    tilelang.testing.main()
