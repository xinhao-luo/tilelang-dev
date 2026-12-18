"""Register-side slices must preserve element ownership and destination offsets."""

import pytest
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[1])
def _publish(transposed: bool, mode: str):
    @T.prim_func
    def main(A: T.Tensor((16, 16), T.bfloat16), O: T.Tensor((2, 16, 16), T.bfloat16)):
        with T.Kernel(1, threads=32):
            f = T.alloc_fragment((16, 16), T.bfloat16)
            s = T.alloc_shared((2, 16, 16), T.bfloat16)
            if transposed:
                T.annotate_layout({f: T.Fragment(
                    (16, 16),
                    forward_thread_fn=lambda i, j: j % 8 * 4 + i % 8 // 2,
                    forward_index_fn=lambda i, j: i // 8 * 4 + i % 2 + j // 8 * 2,
                )})
            else:
                T.annotate_layout({f: T.Fragment(
                    (16, 16),
                    forward_thread_fn=lambda i, j: i % 8 * 4 + j % 8 // 2,
                    forward_index_fn=lambda i, j: j // 8 * 4 + j % 2 + i // 8 * 2,
                )})
            for i, j in T.Parallel(16, 16):
                f[i, j] = A[i, j]
                s[0, i, j] = T.bfloat16(-7)
            if mode == "full":
                T.copy(f, s[1, :, :])
            elif mode == "slice":
                if transposed:
                    T.copy(f[8:16, :], s[1, 0:8, :])
                    T.copy(f[0:8, :], s[1, 8:16, :])
                else:
                    T.copy(f[:, 8:16], s[1, :, 0:8])
                    T.copy(f[:, 0:8], s[1, :, 8:16])
            else:
                # The orthogonal halves select non-contiguous registers in
                # each lane, so they must retain the normal-copy fallback.
                if transposed:
                    T.copy(f[:, 0:8], s[1, :, 0:8])
                    T.copy(f[:, 8:16], s[1, :, 8:16])
                else:
                    T.copy(f[0:8, :], s[1, 0:8, :])
                    T.copy(f[8:16, :], s[1, 8:16, :])
            T.copy(s, O)
    return main


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("mode", ["full", "slice", "fallback"])
def test_stmatrix_source_slice(transposed, mode):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("stmatrix requires SM100 or newer")
    kernel = _publish(transposed, mode)
    src = kernel.get_kernel_source()
    if mode == "slice":
        assert src.count("ptx_stmatrix_m8n8_x2") == 2
    elif mode == "full":
        assert src.count("ptx_stmatrix_m8n8_x4") == 1
    else:
        assert "ptx_stmatrix" not in src
    a = torch.randn((16, 16), device="cuda", dtype=torch.bfloat16)
    out = kernel(a)
    axis = 0 if transposed else 1
    expected = torch.roll(a, 8, dims=axis) if mode == "slice" else a
    torch.testing.assert_close(out[1], expected, rtol=0, atol=0)
    torch.testing.assert_close(out[0], torch.full_like(a, -7), rtol=0, atol=0)
