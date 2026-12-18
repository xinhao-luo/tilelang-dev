"""Annotation helpers exposed on the TileLang language surface."""

from collections.abc import Callable

from tilelang.layout import Fragment, Layout
from tilelang.utils.language import is_fragment
from tvm.tirx.script.parser import attr
from tvm.tirx.script.builder.ir import sblock_attr
from tvm.tirx import FloatImm, tvm_tuple

__all__ = [
    "use_swizzle",
    "annotate_layout",
    "annotate_alias_disjoint",
    "annotate_safe_value",
    "annotate_l2_hit_ratio",
    "annotate_restrict_buffers",
    "annotate_min_blocks_per_sm",
]


def use_swizzle(panel_size: int, order: str = "row", enable: bool = True):
    """Annotate a kernel to use a specific threadblock swizzle pattern."""
    if order == "row":
        device_func = "rasterization2DRow"
    elif order == "column":
        device_func = "rasterization2DColumn"
    elif order == "mlx":
        device_func = "rasterization2DMLX"
    else:
        raise ValueError(f"Unsupported swizzle order: {order}")
    if not enable:
        return None
    return attr(None, "threadblock_swizzle_pattern", tvm_tuple(device_func, panel_size))


def annotate_layout(layout_map: dict):
    """Annotate the layout of the buffer."""
    _layout_map = {}
    _exact_layout_map = {}
    for buffer, layout in layout_map.items():
        if is_fragment(buffer):
            assert isinstance(layout, Fragment), f"for Fragment {buffer}, layout must be a Fragment, but got {type(layout)}"
        if isinstance(layout, Layout):
            resolved = layout
        elif isinstance(layout, Callable):
            resolved = Layout(buffer.shape, layout)
        else:
            raise ValueError(f"Invalid layout: {layout}")
        # 一块存储可以有多个 alias（T.view），各自需要不同的 layout。按 data Var
        # 归组、值是列表；C++ 侧在有多条时按 shape 认领各自的 buffer。只有一条时
        # 语义不变（照旧 reshape 到所有共享该存储的 buffer 上）。
        _layout_map.setdefault(buffer.data, []).append(resolved)
        # Preserve the logical Buffer identity as well as its storage Var.
        # Shape alone cannot distinguish aliases such as QD/KD that have the
        # same dtype and extent but live at different offsets in one arena.
        _exact_layout_map[buffer] = resolved

    return sblock_attr({
        "layout_map": _layout_map,
        "layout_map_alias_exact": _exact_layout_map,
    })


def annotate_alias_disjoint(buffers):
    """Declare that the aliases of these buffers' storage are laid out independently.

    Buffers made with ``T.view`` share one storage, and TileLang normally makes
    every alias of a storage agree on a single layout.  That prevents
    reinterpreting the bytes for a consumer with different needs -- a TMA-filled
    tile needs its innermost box to equal the swizzle granularity, an MMA operand
    over the same bytes needs another granularity.  Passing the buffers here says
    the author has arranged their live ranges not to overlap, so each alias takes
    the layout inference would give it on its own.  Keeping the live ranges apart
    is then the author's responsibility, not the compiler's.
    """
    return sblock_attr({"alias_disjoint": [b.data for b in buffers]})


def annotate_safe_value(safe_value_map: dict):
    """Annotate the safe value of the buffer."""
    _safe_value_map = {}
    for buffer, safe_value in safe_value_map.items():
        _safe_value_map[buffer.data] = safe_value
    return sblock_attr({"safe_value_map": _safe_value_map})


def annotate_l2_hit_ratio(l2_hit_ratio_map: dict):
    """Annotate the L2 hit ratio of the buffer."""
    _l2_hit_ratio_map = {}
    for buffer, hit_ratio in l2_hit_ratio_map.items():
        assert buffer.scope() == "global", "persistent L2 can only be applied to global buffers"
        _l2_hit_ratio_map[buffer.data] = FloatImm("float32", float(hit_ratio))
    return sblock_attr({"l2_hit_ratio_map": _l2_hit_ratio_map})


def annotate_min_blocks_per_sm(n: int):
    """Annotate the minimum number of thread blocks per SM (multiprocessor).

    When set, this value is passed as the second argument of
    ``__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)`` in
    the generated CUDA kernel.  A larger value hints the compiler to limit
    register usage so that more blocks can reside on each SM simultaneously,
    which can improve occupancy at the cost of potentially more register
    spilling.

    ``n = 0`` means *no occupancy constraint*: only
    ``__launch_bounds__(maxThreadsPerBlock)`` is emitted, leaving register
    allocation entirely to the kernel.  This is what warp-specialized kernels
    that manage registers themselves via ``setmaxnreg`` want — pinning
    minBlocksPerMultiprocessor makes ptxas assign registers statically for
    that occupancy and overrides the runtime redistribution.

    Example
    -------
    >>> @T.prim_func
    ... def my_kernel(...):
    ...     with T.Kernel(...):
                T.annotate_min_blocks_per_sm(2)
    ...         ...
    """
    assert isinstance(n, int) and n >= 0, "n must be a non-negative integer"
    return attr(None, "tl.min_blocks_per_sm", n)


def annotate_restrict_buffers(*buffers):
    """Mark the given buffer parameters as non-restrict.

    This annotation tells codegen to omit the `__restrict__` qualifier for the
    specified kernel buffer parameters. Use this when two (or more) buffers may
    alias, for example overlapping slices from the same base tensor.

    Example
    -------
    >>> @T.prim_func
    ... def buggy_kernel(x: T.Tensor((N,), T.float32),
    ...                  y: T.Tensor((N,), T.float32)):
    ...     T.annotate_restrict_buffers(x, y)
    ...     with T.Kernel(N, threads=32) as pid:
    ...         y[pid] = x[pid] + 1
    """
    if not buffers:
        return None
    data_vars = []
    for buf in buffers:
        try:
            data_vars.append(buf.data)
        except Exception as e:
            raise TypeError(f"annotate_restrict_buffers expects Buffer arguments, got {type(buf)}") from e
    # Also return as block attribute (root block exists by default) for readability/tools.
    return sblock_attr({"tl.non_restrict_params": data_vars})
