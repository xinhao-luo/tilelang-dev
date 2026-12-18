"""UMMA descriptor derivation: physical tiling vs logical operand extent.

A UMMA shared-memory descriptor has no shape field -- LBO/SBO/swizzle describe
the *tiling*, and the operand's M/N/K live in the MMA instruction descriptor.
So an operand may legally cover a region its tiling does not divide (FlashKDA
reads N=160 out of a buffer tiled in 64-wide panels, i.e. 2.5 panels).

``compute_umma_descriptor`` therefore reads the tiling from the physical layout
(``cute.restrict_for_descriptor``) while the extents stay logical. This test
pins the four cases that behaviour must keep separate:

  * a full, divisible region              -> unchanged path, exact restrict
  * a partial MN extent from offset 0     -> descriptor from the physical mode
  * a non-zero MN origin under that       -> rejected
  * a partial K extent                    -> rejected

The two rejections matter as much as the two acceptances: nothing may silently
widen the computed range.
"""

import pytest
import torch
import tilelang
import tilelang.language as T
import tilelang.testing

M, K = 128, 32
PANEL = 64


def _b_layout_128b(s, t, d):
    """FlashKDA's smem_ki tiling: byte = (d//64)*4096 + t*128 + (d%64)*2, 128B swizzle."""
    return (
        s * 41 + d // PANEL * 4 + t // 8,
        t % 8 * 64
        + (d % 64 // 32 + t % 8 // 4) % 2 * 32
        + (d % 32 // 16 + t % 4 // 2) % 2 * 16
        + (d % 16 // 8 + t % 2) % 2 * 8
        + d % 8,
    )


def _build(n_phys, n_logical, n_origin=0, k_extent=K, stage=0):
    @T.prim_func
    def kern(
        A: T.Tensor((M, K), T.bfloat16),
        B: T.Tensor((K, n_logical), T.bfloat16),
        C: T.Tensor((M, n_logical), T.float32),
    ):
        with T.Kernel(1, threads=128) as _:
            slab = T.alloc_shared((5, 20992), T.bfloat16)
            bs = T.Buffer((5, K, n_phys), T.bfloat16, data=slab.data, elem_offset=8192, scope="shared")
            a_sh = T.alloc_shared((M, K), T.bfloat16)
            a_frag = T.alloc_fragment((M, K), T.bfloat16)
            c_frag = T.alloc_fragment((M, n_logical), T.float32)
            done = T.alloc_barrier([1])
            tmem = T.alloc_tmem((M, 256), T.float32)
            tmem_bf = T.view(tmem, (M, 512), T.bfloat16)
            T.annotate_alias_disjoint([slab, bs, tmem, tmem_bf])
            T.annotate_layout({
                slab: T.Layout((5, 20992), lambda s, x: s * 20992 + x),
                bs: T.Layout((5, K, n_phys), _b_layout_128b),
            })
            slab[4, 20991] = T.bfloat16(0)
            T.copy(A, a_sh)
            for t, d in T.Parallel(K, n_phys):
                # Padding carries a sentinel, not zero: if the MMA walked past
                # the logical extent the result would be swamped by it.
                bs[stage, t, d] = B[t, d] if d < n_logical else T.bfloat16(1000.0)
            T.copy(a_sh, a_frag)
            T.copy(a_frag, tmem_bf[:, 448:480])
            T.tcgen05_gemm(
                tmem_bf[:, 448:448 + k_extent],
                bs[stage, 0:k_extent, n_origin:n_origin + n_logical],
                tmem[:, 64:64 + n_logical],
                False, False, mbar=done[0], clear_accum=True,
            )
            T.mbarrier_wait_parity(done[0], 0)
            # TMEM is read back through a fragment; a direct TMEM->global copy
            # compiles but does not produce the accumulator's contents.
            T.copy(tmem[:, 64:64 + n_logical], c_frag)
            T.copy(c_frag, C)

    return tilelang.compile(
        kern, out_idx=[2], target="cuda",
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True},
    )


def _desc_fields(kernel):
    """(leading_byte_offset, stride_byte_offset, swizzle_mode) from the emitted call."""
    import re
    pat = re.compile(
        r"initialize_tcgen05_descriptor\(desc_b[^;]*?,\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\);")
    for line in kernel.get_kernel_source().splitlines():
        m = pat.search(line)
        if m:
            lbo, sbo, _base, _lbo_mode, swz = (int(g) for g in m.groups())
            return lbo, sbo, swz
    raise AssertionError("no B descriptor emitted")


def _instr_n(kernel):
    import re
    for line in kernel.get_kernel_source().splitlines():
        if "tcgen05mma_ts" in line:
            m = re.search(r"static_cast<uint32_t>\((\d+)\)", line)
            if m:
                return ((int(m.group(1)) >> 17) & 0x3F) * 8
    raise AssertionError("no TS MMA emitted")


def _check_numerics(kernel, n_logical):
    torch.manual_seed(0)
    a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(K, n_logical, dtype=torch.bfloat16, device="cuda")
    got = kernel(a, b)
    torch.cuda.synchronize()
    ref = a.float() @ b.float()
    rel = (got - ref).abs().max().item() / ref.abs().max().item()
    assert rel < 2e-2, f"relative error {rel:.3e}"


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(10, 0)
@pytest.mark.parametrize("stage", [0, 3])
def test_full_region_divisible(stage):
    """Region == physical width: the exact restrict path, unchanged behaviour."""
    kernel = _build(n_phys=128, n_logical=128, stage=stage)
    lbo, sbo, swz = _desc_fields(kernel)
    assert (lbo, sbo, swz) == (256, 64, 2)  # LBO 4096 B, SBO 1024 B, 128B swizzle
    assert _instr_n(kernel) == 128
    _check_numerics(kernel, 128)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(10, 0)
@pytest.mark.parametrize("stage", [0, 3])
def test_partial_mn_from_origin(stage):
    """160 logical columns over a 192-wide, 64-panel physical tiling."""
    kernel = _build(n_phys=192, n_logical=160, stage=stage)
    lbo, sbo, swz = _desc_fields(kernel)
    # The tiling is the physical one; it does not depend on the logical extent.
    assert (lbo, sbo, swz) == (256, 64, 2)
    # ... and the instruction still computes exactly N=160.
    assert _instr_n(kernel) == 160
    _check_numerics(kernel, 160)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(10, 0)
def test_reject_non_zero_mn_origin():
    """A partial MN extent at a non-zero origin is not covered: it must fail."""
    with pytest.raises(Exception) as excinfo:
        _build(n_phys=256, n_logical=160, n_origin=32)
    assert "align" in str(excinfo.value) or "divisib" in str(excinfo.value), excinfo.value


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(10, 0)
def test_reject_partial_k():
    """A K extent with no matching MMA atom is rejected before any layout work.

    Note which guard fires: the atom-shape constraint, not the descriptor path.
    Widening never applies to K here (see ``test_restrict_widens_mn_only``), so
    the MN-only assertion in ``compute_umma_descriptor`` is a backstop rather
    than the primary guard.
    """
    with pytest.raises(Exception) as excinfo:
        _build(n_phys=192, n_logical=160, k_extent=24)
    msg = str(excinfo.value)
    assert "TCGEN5MMA lowering" in msg and "K=24" in msg, msg


# -- restrict_for_descriptor, exercised directly -----------------------------

_UNIT_LAYOUT = "((8,4),(64,3)):((64,512),(1,2048))"
"""(K=32, N=192) with N split into three 64-wide panels 4096 B apart."""


def _rng(minimum, extent):
    from tvm import ir
    return ir.Range.from_min_extent(minimum, extent)


def test_restrict_exact_region_is_unchanged():
    """A region matching the physical extents takes the exact reshape path."""
    from tilelang.layout import cute
    layout = cute.Layout.parse(_UNIT_LAYOUT)
    offset, _tile, widened = cute.restrict_for_descriptor(layout, [_rng(0, 32), _rng(0, 192)])
    assert offset == 0
    assert widened == ()


def test_restrict_widens_mn_only():
    """A partial MN extent from offset 0 keeps the physical mode, and says so."""
    from tilelang.layout import cute
    layout = cute.Layout.parse(_UNIT_LAYOUT)
    offset, _tile, widened = cute.restrict_for_descriptor(layout, [_rng(0, 32), _rng(0, 160)])
    assert offset == 0
    assert widened == (1,)  # sub-mode 1 is N; K (sub-mode 0) is untouched

    # The K mode of this tiling coalesces to a single mode, so every K extent is
    # exactly representable and never widens. Pinned so a future layout change
    # that breaks the property is visible here rather than in a kernel.
    _off, _t, widened_k = cute.restrict_for_descriptor(layout, [_rng(0, 12), _rng(0, 192)])
    assert widened_k == ()


def test_restrict_rejects_non_zero_origin():
    """A non-dividing extent at a non-zero origin still raises CuTe's own error."""
    from tilelang.layout import cute
    layout = cute.Layout.parse(_UNIT_LAYOUT)
    with pytest.raises(Exception) as excinfo:
        cute.restrict_for_descriptor(layout, [_rng(0, 32), _rng(32, 160)])
    assert "divisib" in str(excinfo.value), excinfo.value


def test_composition_assert_is_still_generic():
    """The public Composition keeps its hard precondition for every caller."""
    from tilelang.layout import cute
    layout = cute.Layout.parse(_UNIT_LAYOUT)
    with pytest.raises(Exception) as excinfo:
        layout[1].with_shape(160)
    assert "divisib" in str(excinfo.value), excinfo.value


if __name__ == "__main__":
    tilelang.testing.main()
