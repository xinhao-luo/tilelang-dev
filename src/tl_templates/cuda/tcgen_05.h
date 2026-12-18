#pragma once

#ifndef __CUDACC_RTC__
// NVRTC has no libstdc++; ``int*_t`` / ``uint*_t`` are provided by
// ``tl_templates/cuda/nvrtc_std.h`` (included from generated kernels).
#include <cstdint>
#include <cuda.h>
#endif

#include "common.h"
#include <cute/arch/cluster_sm90.hpp>

namespace tl {

template <bool use_2cta = false, bool kDependentFalse = false>
TL_DEVICE void tmem_allocate(void *dst_ptr, int num_columns) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  uint32_t dst_intptr = smem_ptr_to_uint(dst_ptr);
  if constexpr (use_2cta) {
    asm volatile(
        "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
        :
        : "r"(dst_intptr), "r"(num_columns)
        : "memory");
  } else {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
        :
        : "r"(dst_intptr), "r"(num_columns)
        : "memory");
    // 分配完立即交还申请权，对齐 flashinfer
    // `flashkda_bf16_fused_m128.cu:786`。这也是把 tcgen05.dealloc 从分配
    // warp 挪到别的 warp（FI 由 MMA warp 释放）的前提。
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
#else
  static_assert(kDependentFalse,
                "tl::tmem_allocate requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

template <bool use_2cta = false, bool kDependentFalse = false>
TL_DEVICE void tmem_deallocate(uint32_t *tmem_ptr, int num_columns) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  if constexpr (use_2cta) {
    // 释放前排空本 warp 的 TMEM 读写，并声明 memory clobber：
    // 地址是 tcgen05.alloc 写进 shared 的，不能让编译器用缓存值。
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("{\n\t"
                 "tcgen05.dealloc.cta_group::2.sync.aligned.b32  %0, %1; \n\t"
                 "}"
                 :
                 : "r"(*tmem_ptr), "r"(num_columns)
                 : "memory");
  } else {
    // 释放前排空本 warp 的 TMEM 读写，并声明 memory clobber：
    // 地址是 tcgen05.alloc 写进 shared 的，不能让编译器用缓存值。
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("{\n\t"
                 "tcgen05.dealloc.cta_group::1.sync.aligned.b32  %0, %1; \n\t"
                 "}"
                 :
                 : "r"(*tmem_ptr), "r"(num_columns)
                 : "memory");
  }
#else
  static_assert(kDependentFalse,
                "tl::tmem_deallocate requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

template <bool kDependentFalse = false>
TL_DEVICE void tcgen05_before_thread_sync() {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  asm volatile("tcgen05.fence::before_thread_sync;");
#else
  static_assert(kDependentFalse,
                "tl::tcgen05_before_thread_sync requires sm_100a or a "
                "compatible architecture-specific target");
#endif
}

template <bool kDependentFalse = false>
TL_DEVICE void tcgen05_after_thread_sync() {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  asm volatile("tcgen05.fence::after_thread_sync;");
#else
  static_assert(kDependentFalse,
                "tl::tcgen05_after_thread_sync requires sm_100a or a "
                "compatible architecture-specific target");
#endif
}

TL_DEVICE void fence_view_async_tmem_load() {
  asm volatile("tcgen05.wait::ld.sync.aligned; " ::);
}

TL_DEVICE void fence_view_async_tmem_store() {
  asm volatile("tcgen05.wait::st.sync.aligned; " ::);
}

// Wrapper for CUTLASS umma_arrive: elect one lane, then arrive the mbarrier
template <bool use_2cta = false, bool kDependentFalse = false>
TL_DEVICE void tcgen05_mma_arrive(void const *smem_ptr,
                                  const uint16_t cta_mask = 3) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  uint32_t bar_intptr = smem_ptr_to_uint(smem_ptr);
  if constexpr (use_2cta) {
    // Adapted from cute::arch::umma_arrive_multicast_2x1SM
    // Arrive at CTAs specified by cta_mask (default to both)
    if (cute::elect_one_sync()) {
      asm volatile("{\n\t"
                   "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::"
                   "cluster.multicast::cluster.b64 [%0], %1; \n\t"
                   "}"
                   :
                   : "r"(bar_intptr), "h"(cta_mask)
                   : "memory");
    }
  } else {
    if (cute::elect_one_sync()) {
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::"
                   "cluster.b64 [%0];"
                   :
                   : "r"(bar_intptr));
    }
  }
#else
  static_assert(kDependentFalse,
                "tl::tcgen05_mma_arrive requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

// UTCCP: Copy scale factors from shared memory to tensor memory.
// Must be called by one warp; only one elected thread issues the instruction.
template <bool use_2cta = false, bool kDependentFalse = false>
TL_DEVICE void tcgen05_cp(uint64_t const &smem_desc, uint32_t const &tmem_col) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  if (cute::elect_one_sync()) {
    if constexpr (use_2cta) {
      asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
                   :
                   : "r"(tmem_col), "l"(smem_desc));
    } else {
      asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                   :
                   : "r"(tmem_col), "l"(smem_desc));
    }
  }
#else
  static_assert(kDependentFalse,
                "tl::tcgen05_cp requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

// Warp-level transpose of 128 uint32 elements in shared memory for UTCCP.
// Each warp (32 threads) transposes a 4x32 block in-place.
// Must be called by exactly one warp. Call __syncwarp() is embedded.
TL_DEVICE void tcgen05_sf_warp_transpose(uint32_t *smem_ptr) {
  const uint32_t lane = threadIdx.x % 32;
  uint32_t values[4];
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i)
    values[i] = smem_ptr[(i ^ (lane >> 3)) * 32 + lane];
  __syncwarp();
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i)
    smem_ptr[lane * 4 + (i ^ (lane >> 3))] = values[i];
}

// Build a SMEM descriptor for UTCCP scale factor copy (no swizzle, K-major)
// SBO = 128 bytes (stride between atoms on MN), LBO = 0 (single K atom)
TL_DEVICE uint64_t make_sf_smem_desc(void *smem_ptr) {
  uint32_t uint_ptr = smem_ptr_to_uint(smem_ptr);
  // SmemDescriptor bit layout:
  // [0,14): start_address >> 4
  // [16,30): leading_byte_offset >> 4 = 0
  // [32,46): stride_byte_offset >> 4 = 128/16 = 8
  // [46,48): version = 1 (SM100)
  // [61,64): layout_type = 0 (SWIZZLE_NONE)
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>(uint_ptr >> 4) & 0x3FFFull; // start_address
  // leading_byte_offset = 0 (bits [16,30))
  desc |= static_cast<uint64_t>(8u) << 32; // stride_byte_offset >> 4 = 8
  desc |= static_cast<uint64_t>(1u) << 46; // version = 1
  // layout_type = 0 (SWIZZLE_NONE), base_offset = 0, lbo_mode = 0
  return desc;
}

// Tiled SMEM -> TMEM copy via tcgen05.cp (UTCCP) for general operand tiles.
// kShape:
//   0 -> 128x256b (4 subtiles/tile, desc_step=32, col_step=8)
//   1 -> 128x128b (8 subtiles/tile, desc_step=16, col_step=4)
//   2 -> 64x128b.warpx2::02_13 (8 subtiles/tile, desc_step=16, col_step=4)
template <int kShape, bool use_2cta, int kNumTiles, int kTileSmemBytes,
          int kTileTmemCols, int kLbo, int kSbo, int kSwizzle,
          bool kDependentFalse = false>
TL_DEVICE void tcgen05_cp_tile(void const *smem_ptr, uint32_t const *tmem_ptr,
                               uint32_t tmem_col_off) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  if (cute::elect_one_sync()) {
    uint32_t dst_base = (*tmem_ptr) + tmem_col_off;
    tl::Tcgen05SMemDescriptor desc;
    tl::initialize_tcgen05_descriptor(desc, smem_ptr, kLbo, kSbo, 0, 0,
                                      kSwizzle);
    constexpr int kSubTiles = (kShape == 0) ? 4 : 8;
    constexpr int kDescStep = (kShape == 0) ? 32 : 16;
    constexpr int kColStep = (kShape == 0) ? 8 : 4;
#pragma unroll
    for (int t = 0; t < kNumTiles; ++t) {
#pragma unroll
      for (int sub = 0; sub < kSubTiles; ++sub) {
        uint64_t src = uint64_t(desc + sub * kDescStep);
        uint32_t dst = dst_base + t * kTileTmemCols + sub * kColStep;
        if constexpr (kShape == 0 && !use_2cta) {
          asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;\n"
                       :: "r"(dst), "l"(src));
        } else if constexpr (kShape == 0 && use_2cta) {
          asm volatile("tcgen05.cp.cta_group::2.128x256b [%0], %1;\n"
                       :: "r"(dst), "l"(src));
        } else if constexpr (kShape == 1 && !use_2cta) {
          asm volatile("tcgen05.cp.cta_group::1.128x128b [%0], %1;\n"
                       :: "r"(dst), "l"(src));
        } else if constexpr (kShape == 1 && use_2cta) {
          asm volatile("tcgen05.cp.cta_group::2.128x128b [%0], %1;\n"
                       :: "r"(dst), "l"(src));
        } else if constexpr (kShape == 2 && !use_2cta) {
          asm volatile(
              "tcgen05.cp.cta_group::1.64x128b.warpx2::02_13 [%0], %1;\n"
              :: "r"(dst), "l"(src));
        } else if constexpr (kShape == 2 && use_2cta) {
          asm volatile(
              "tcgen05.cp.cta_group::2.64x128b.warpx2::02_13 [%0], %1;\n"
              :: "r"(dst), "l"(src));
        }
      }
      if constexpr (kTileSmemBytes != 0) {
        tl::increase_descriptor_offset<int>(desc, kTileSmemBytes);
      }
    }
  }
#else
  static_assert(kDependentFalse,
                "tl::tcgen05_cp_tile requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

} // namespace tl
