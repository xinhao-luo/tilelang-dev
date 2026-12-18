"""Wrapping Layouts."""

# pylint: disable=invalid-name, unsupported-binary-operation
from __future__ import annotations

import tvm
from tvm import tirx
from tilelang import _ffi_api
from tilelang._typing import BufferLikeType, BufferLikeTypeTuple
from .layout import Layout


def _get_buffer_info(buffer_or_load_or_region: BufferLikeType) -> tuple[tirx.Buffer, list[int], str]:
    """
    Extract buffer, shape, and dtype from BufferLikeType.

    Args:
        buffer_or_load_or_region: BufferLikeType

    Returns:
        tuple: (buffer, shape, dtype)
    """
    if isinstance(buffer_or_load_or_region, tirx.Buffer):
        return buffer_or_load_or_region, buffer_or_load_or_region.shape, buffer_or_load_or_region.dtype
    elif isinstance(buffer_or_load_or_region, BufferLikeTypeTuple):
        buf = buffer_or_load_or_region.buffer
        return buf, buf.shape, buf.dtype
    else:
        raise TypeError(f"Expected BufferLikeType, got {type(buffer_or_load_or_region)}")


def _get_stride_continuous(buffer_or_load_or_region: BufferLikeType) -> tuple[int, int]:
    """
    Get stride (product of all dims except the last) and continuous (last dimension)
    from BufferLikeType.

    Args:
        buffer_or_load_or_region: BufferLikeType

    Returns:
        tuple: (stride, continuous) as integers
    """
    _, shape, _ = _get_buffer_info(buffer_or_load_or_region)
    stride = 1
    for dim in shape[:-1]:
        stride *= int(dim)
    continuous = int(shape[-1])
    return stride, continuous


def _get_element_size(buffer_or_load_or_region: BufferLikeType) -> int:
    """
    Get element size in bits from BufferLikeType.

    Args:
        buffer_or_load_or_region: BufferLikeType

    Returns:
        int: Element size in bits
    """
    _, _, dtype = _get_buffer_info(buffer_or_load_or_region)
    return int(tvm.DataType(dtype).bits)


# Use a stable swizzled layout to ensure consistent memory access patterns.
# Swizzling should be enabled or disabled based on whether TMA (Tensor Memory Access) is applied.
def make_swizzled_layout(buffer: BufferLikeType, k_major: bool = True, allow_pad: bool = True):
    buf, _, _ = _get_buffer_info(buffer)
    return _ffi_api.make_swizzled_layout(buf, k_major, allow_pad)


# for Volta Intrinsics
def make_volta_swizzled_layout(buffer: BufferLikeType, is_a: bool = True, k_inner: bool = True):
    buf, _, _ = _get_buffer_info(buffer)
    return _ffi_api.make_volta_swizzled_layout(buf, is_a, k_inner)


# for WGMMA Intrinsics
def make_wgmma_swizzled_layout(buffer: BufferLikeType, continuity: int = None, k_major: bool = True):
    buf, _, _ = _get_buffer_info(buffer)
    if continuity is None:
        continuity = -1
    return _ffi_api.make_wgmma_swizzled_layout(buf, continuity, k_major)


# for TCGEN05MMA Intrinsics
def make_tcgen05mma_swizzled_layout(buffer: BufferLikeType, continuity: int = None, k_major: bool = True):
    buf, _, _ = _get_buffer_info(buffer)
    if continuity is None:
        continuity = -1
    return _ffi_api.make_tcgen05mma_swizzled_layout(buf, continuity, k_major)


# swizzle 128B
def make_full_bank_swizzled_layout(buffer: BufferLikeType):
    """
    Args:
        buffer: BufferLikeType
    Examples:
        make_full_bank_swizzled_layout(buffer)
    """
    buf, _, _ = _get_buffer_info(buffer)
    return _ffi_api.make_full_bank_swizzled_layout(buf)


# swizzle 64B
def make_half_bank_swizzled_layout(buffer: BufferLikeType):
    """
    Args:
        buffer: BufferLikeType
    Examples:
        make_half_bank_swizzled_layout(buffer)
    """
    buf, _, _ = _get_buffer_info(buffer)
    return _ffi_api.make_half_bank_swizzled_layout(buf)


# swizzle 32B
def make_quarter_bank_swizzled_layout(buffer: BufferLikeType):
    """
    Args:
        buffer: BufferLikeType
    Examples:
        make_quarter_bank_swizzled_layout(buffer)
    """
    buf, _, _ = _get_buffer_info(buffer)
    return _ffi_api.make_quarter_bank_swizzled_layout(buf)


def make_linear_layout(buffer_or_load_or_region: BufferLikeType):
    """
    Create a row-major linear layout for any dimension.

    Args:
        buffer_or_load_or_region: BufferLikeType

    Returns:
        Layout: A row-major linear layout
    """
    _, shape, _ = _get_buffer_info(buffer_or_load_or_region)
    return _ffi_api.make_linear_layout(list(shape))


def make_gemm_fragment_8x8():
    """
    Create a standard 8x8 GEMM fragment layout for ldmatrix/stmatrix.

    This layout matches the warp-level matrix multiplication pattern used in tensor cores.

    Returns:
        Fragment: An 8x8 fragment layout
    """
    return _ffi_api.make_gemm_fragment_8x8()


def make_gemm_fragment_8x8_transposed():
    """
    Create a transposed 8x8 GEMM fragment layout for ldmatrix/stmatrix.

    This layout is the transposed version of make_gemm_fragment_8x8, useful for
    different access patterns in matrix operations.

    Returns:
        Fragment: A transposed 8x8 fragment layout
    """
    return _ffi_api.make_gemm_fragment_8x8_transposed()


def make_fully_replicated_layout_fragment(buffer: BufferLikeType, threads: int):
    """
    Create a fully replicated layout for a fragment buffer.

    A fully replicated fragment means all threads hold identical copies of the
    entire buffer. This is useful for index buffers or masks that need to be
    accessed uniformly across all threads.

    Args:
        buffer: BufferLikeType to get shape information
        threads: Number of threads (replicate extent)

    Returns:
        Fragment: A fully replicated layout where each thread has a complete copy

    Example:
        >>> C_local = T.alloc_fragment((2,), T.float32)
        >>> layout = make_fully_replicated_layout_fragment(C_local, 256)
        >>> T.annotate_layout({C_local: layout})
    """
    _, shape, _ = _get_buffer_info(buffer)
    return _ffi_api.make_fully_replicated_layout_fragment(list(shape), threads)


# ---------------------------------------------------------------------------
# Arena-relative layouts.
#
# `make_*_swizzled_layout(buf)` answers one question: "how do I lay out an
# independent tile that starts at offset 0?".  Its only inputs are the buffer's
# own shape and dtype.  A manually multi-buffered kernel breaks that assumption:
# every buffer is a window into one big slab, so its layout has to place the
# window at `slot * <slab stride>`, and that stride is a property of the arena,
# not of the window's shape.  Without a way to say so, every such buffer ends up
# with a hand-written index lambda.
#
# These two wrappers add exactly that missing piece and nothing else: the
# swizzle itself still comes from the primitives above.
# ---------------------------------------------------------------------------

_SWIZZLE_BY_NAME = {
    "128B": make_full_bank_swizzled_layout,
    "64B": make_half_bank_swizzled_layout,
    "32B": make_quarter_bank_swizzled_layout,
}


def _split_arena_dims(shape, n_slot):
    """(rows, cols) after dropping `n_slot` leading slot dims.

    Trailing dims are folded row-major into the column index.
    """
    dims = [int(d) for d in shape][n_slot:]
    assert dims, "an arena tile needs at least a row dimension"
    rows, cols = dims[0], 1
    for d in dims[1:]:
        cols *= d
    return rows, cols


def make_arena_swizzled_layout(buffer: BufferLikeType, slot_rows=0, swizzle: str = "128B",
                               tile_cols: int | None = None):
    """Swizzled layout for a tile that lives at a slot inside a larger arena.

    Shape convention: when ``slot_rows`` is nonzero the leading dimension is the
    slot index (a pipeline stage, say) and the physical stride of one slot is
    ``slot_rows`` swizzled rows; the next dimension indexes rows, and any
    remaining dimensions are folded row-major into the column index.  With
    ``slot_rows == 0`` there is no slot dimension.

    The swizzle is computed by ``make_{full,half,quarter}_bank_swizzled_layout``
    -- this only places the result.

    ``tile_cols`` computes the swizzle as if the tile were that wide.  Use it
    for a view that covers only part of a wider parent: the two must agree byte
    for byte, and the swizzle pattern depends on the parent's width, not the
    view's.  It is also the way to swizzle a tile narrower than one swizzle unit
    (a 32-column bf16 tile cannot take a 128 B swizzle on its own, but it can as
    a slice of a 64-column parent).

    Args:
        buffer: the tile (a Buffer, BufferLoad or BufferRegion).
        slot_rows: physical rows per slot, or 0 when the tile has no slot dim.
            A tuple gives one stride per leading slot dimension, outermost first.
        swizzle: "128B" (default), "64B" or "32B".
        tile_cols: width of the parent tile whose swizzle to follow; defaults to
            this tile's own folded column count.

    Examples:
        # (5, 32, 128) staged tile, 41 rows per stage in the slab
        make_arena_swizzled_layout(q_gated, slot_rows=41)
        # (32, 2, 64) view of a standalone (32, 128) tile
        make_arena_swizzled_layout(out_p_a)
        # (5, 32, 32) window on columns 128:160 of a 192-wide parent
        make_arena_swizzled_layout(aqk_all, slot_rows=41, tile_cols=64)
        # (5, 8, 32, 32): two leading slot dims, 82 and 4 rows
        make_arena_swizzled_layout(gate_scratch, slot_rows=(82, 4), swizzle="64B")
    """
    from tvm import tirx

    assert swizzle in _SWIZZLE_BY_NAME, f"unknown swizzle {swizzle!r}; expected one of {sorted(_SWIZZLE_BY_NAME)}"
    buf, shape, dtype = _get_buffer_info(buffer)
    slot_strides = tuple(slot_rows) if isinstance(slot_rows, (tuple, list)) else (
        () if slot_rows == 0 else (int(slot_rows),))
    n_slot = len(slot_strides)
    rows, cols = _split_arena_dims(shape, n_slot)
    tile = tirx.decl_buffer((rows, tile_cols or cols), dtype, scope=buf.scope())
    inner = _SWIZZLE_BY_NAME[swizzle](tile)
    row_tiles = int(inner.get_output_shape()[1])

    def index_map(*idx):
        slot_off = 0
        for v, st in zip(idx[:n_slot], slot_strides):
            slot_off = slot_off + v * st
        rest = idx[n_slot:]
        row, tail = rest[0], list(rest[1:])
        col = 0
        strides = []
        acc = 1
        for d in reversed([int(d) for d in shape][n_slot + 1:]):
            strides.append(acc)
            acc *= d
        for v, st in zip(tail, reversed(strides)):
            col = col + v * st
        col_tile, row_tile, inner_col = inner.map_forward_index([row, col])
        return (slot_off + col_tile * row_tiles + row_tile, inner_col)

    return Layout(list(shape), index_map)


def make_arena_linear_layout(buffer: BufferLikeType, slot_stride: int, strides=None):
    """Row-major layout for a tile at a slot inside a larger arena.

    The counterpart of :func:`make_arena_swizzled_layout` for buffers that must
    stay linear -- typically because several aliases of different dtypes read
    the same bytes and have to agree on them.

    Args:
        buffer: the tile.
        slot_stride: elements between consecutive slots.
        strides: element stride per non-slot dimension, outermost first.
            Defaults to row-major.  Give it explicitly when a dimension is
            spaced to land on some other buffer rather than packed tightly --
            an aliased scratch region reused at a different time, say.
    """
    _, shape, _ = _get_buffer_info(buffer)
    dims = [int(d) for d in shape]
    if strides is None:
        strides = []
        for k in range(1, len(dims)):
            stride = 1
            for d in dims[k + 1:]:
                stride *= d
            strides.append(stride)
    strides = [int(x) for x in strides]
    assert len(strides) == len(dims) - 1, (
        f"expected {len(dims) - 1} strides for shape {tuple(dims)}, got {len(strides)}")

    def index_map(*idx):
        acc = 0
        for v, stride in zip(idx[1:], strides):
            acc = acc + v * stride
        return idx[0] * slot_stride + acc

    return Layout(list(shape), index_map)
