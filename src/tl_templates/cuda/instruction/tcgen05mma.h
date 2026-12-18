#pragma once

#include "../common.h"
#include <cute/arch/cluster_sm90.hpp>

namespace tl {

#ifndef TL_ALWAYS_FALSE_V_DEFINED
#define TL_ALWAYS_FALSE_V_DEFINED
template <class> inline constexpr bool always_false_v = false;
#endif

namespace detail {

// Generic declaration: unsupported by default
template <DataType C_type, bool use_2cta = false>
TL_DEVICE void
tcgen05mma_ss(uint64_t const & /*desc_a*/, uint64_t const & /*desc_b*/,
              uint32_t const & /*tmem_c*/, uint32_t const & /*scalec*/,
              uint32_t const & /*desc_val*/, int const & /*mask0*/,
              int const & /*mask1*/, int const & /*mask2*/,
              int const & /*mask3*/) {
  static_assert(
      always_false_v<std::integral_constant<int, static_cast<int>(C_type)>>,
      "tl::tcgen05mma_ss: unsupported accumulator type");
}

// TS variants: A from TMEM, B from SMEM (desc)
// Generic declaration: unsupported by default
template <DataType C_type, bool use_2cta = false>
TL_DEVICE void
tcgen05mma_ts(uint32_t const & /*tmem_a*/, uint64_t const & /*desc_b*/,
              uint32_t const & /*tmem_c*/, uint32_t const & /*scalec*/,
              uint32_t const & /*desc_val*/, int const & /*mask0*/,
              int const & /*mask1*/, int const & /*mask2*/,
              int const & /*mask3*/) {
  static_assert(
      always_false_v<std::integral_constant<int, static_cast<int>(C_type)>>,
      "tl::tcgen05mma_ts: unsupported accumulator type");
}

// F16/BF16 instruction kind (maps to kind::f16)
template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat16, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%5, "
                 "%6, %7, %8}, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "r"(tmem_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
  }
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat16, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  // NOTE(wt): 2cta tcgen05mma requires 8 masks.
  // To keep API compatible, we still pass 4 masks as 1cta for now, but don't
  // use them in PTX. We shall refactor this in the future.
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "r"(tmem_a), "l"(desc_b), "r"(desc_val), "r"(scalec));
  }
}

// BF16 maps to the same f16-kind instruction
template <>
TL_DEVICE void tcgen05mma_ts<DataType::kBFloat16, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat16, false>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kBFloat16, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat16, true>(tmem_a, desc_b, tmem_c, scalec,
                                          desc_val, mask0, mask1, mask2, mask3);
}

// TF32 instruction kind (2cta not supported currently)
template <>
TL_DEVICE void tcgen05mma_ts<DataType::kTensorFloat32>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::tf32 [%0], [%1], %2, %3, {%5, "
                 "%6, %7, %8}, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "r"(tmem_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
  }
}

// INT8 instruction kind (maps to kind::i8)
template <>
TL_DEVICE void tcgen05mma_ts<DataType::kInt8, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::i8 [%0], [%1], %2, %3, {%5, "
                 "%6, %7, %8}, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "r"(tmem_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
  }
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kInt8, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::2.kind::i8 [%0], [%1], %2, %3, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "r"(tmem_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec));
  }
}

// UINT8 maps to the same i8-kind instruction
template <>
TL_DEVICE void tcgen05mma_ts<DataType::kUInt8, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kInt8, false>(tmem_a, desc_b, tmem_c, scalec,
                                        desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kUInt8, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kInt8, true>(tmem_a, desc_b, tmem_c, scalec, desc_val,
                                       mask0, mask1, mask2, mask3);
}

// FP8 family instruction kind (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat8_e4m3, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, "
                 "{%5, %6, %7, %8}, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "r"(tmem_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
  }
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat8_e4m3, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [%1], %2, %3, p; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "r"(tmem_a), "l"(desc_b), "r"(desc_val), "r"(scalec));
  }
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat8_e5m2, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat8_e4m3, false>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat8_e5m2, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat8_e4m3, true>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// FP6 family instruction kind (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat6_e2m3fn, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat8_e4m3, false>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat6_e2m3fn, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat8_e4m3, true>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat6_e3m2fn, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat8_e4m3, false>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat6_e3m2fn, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat8_e4m3, true>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// FP4 family instruction kind (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat4_e2m1fn, false>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat8_e4m3, false>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ts<DataType::kFloat4_e2m1fn, true>(
    uint32_t const &tmem_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ts<DataType::kFloat8_e4m3, true>(
      tmem_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// F16/BF16 instruction kind (maps to kind::f16)
template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat16, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  // idescE upper 32 bits carry the instruction descriptor; lower 32 ignored for
  // SS Load TMEM base from shared memory slot handled by caller

  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, "
                 "%6, %7, %8}, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
  }
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat16, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  // idescE upper 32 bits carry the instruction descriptor; lower 32 ignored for
  // SS Load TMEM base from shared memory slot handled by caller

  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec));
  }
}

// BF16 maps to the same f16-kind instruction
template <>
TL_DEVICE void tcgen05mma_ss<DataType::kBFloat16, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat16, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kBFloat16, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat16, true>(desc_a, desc_b, tmem_c, scalec,
                                          desc_val, mask0, mask1, mask2, mask3);
}

// TF32 instruction kind
template <>
TL_DEVICE void tcgen05mma_ss<DataType::kTensorFloat32>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3, {%5, "
                 "%6, %7, %8}, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
  }
}

// INT8 instruction kind (maps to kind::i8)
template <>
TL_DEVICE void tcgen05mma_ss<DataType::kInt8, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, {%5, %6, "
                 "%7, %8}, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
  }
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kInt8, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::2.kind::i8 [%0], %1, %2, %3, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec));
  }
}

// UINT8 maps to the same i8-kind instruction
template <>
TL_DEVICE void tcgen05mma_ss<DataType::kUInt8, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kInt8, false>(desc_a, desc_b, tmem_c, scalec,
                                        desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kUInt8, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kInt8, true>(desc_a, desc_b, tmem_c, scalec, desc_val,
                                       mask0, mask1, mask2, mask3);
}

// FP8 family instruction kind (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat8_e4m3, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, "
                 "%6, %7, %8}, p; \n\t"
                 "}\n"
                 :
                 : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val),
                   "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
  }
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat8_e4m3, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val), "r"(scalec));
  }
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat8_e5m2, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat8_e4m3, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat8_e5m2, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat8_e4m3, true>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// FP6 family instruction kind (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat6_e2m3fn, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat8_e4m3, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat6_e2m3fn, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat8_e4m3, true>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat6_e3m2fn, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat8_e4m3, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat6_e3m2fn, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat8_e4m3, true>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// FP4 family instruction kind (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat4_e2m1fn, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat8_e4m3, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ss<DataType::kFloat4_e2m1fn, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ss<DataType::kFloat8_e4m3, true>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// WS variants: tcgen05.mma.ws.cta_group::1.kind::xxx
// Generic declaration falls back to static assert
template <DataType C_type>
TL_DEVICE void
tcgen05mma_ws_ss(uint64_t const & /*desc_a*/, uint64_t const & /*desc_b*/,
                 uint32_t const & /*tmem_c*/, uint32_t const & /*scalec*/,
                 uint32_t const & /*desc_val*/, int const & /*mask0*/,
                 int const & /*mask1*/, int const & /*mask2*/,
                 int const & /*mask3*/) {
  static_assert(
      always_false_v<std::integral_constant<int, static_cast<int>(C_type)>>,
      "tl::tcgen05mma_ws_ss: unsupported accumulator type");
}

// F16/BF16 ws
template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kFloat16>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, p, 0; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val), "r"(scalec));
  }
}

template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kBFloat16>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ws_ss<DataType::kFloat16>(desc_a, desc_b, tmem_c, scalec, desc_val,
                                       mask0, mask1, mask2, mask3);
}

// TF32 ws
template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kTensorFloat32>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.ws.cta_group::1.kind::tf32 [%0], %1, %2, %3, p, 0; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val), "r"(scalec));
  }
}

// INT8 ws
template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kInt8>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.ws.cta_group::1.kind::i8 [%0], %1, %2, %3, p, 0; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val), "r"(scalec));
  }
}

// UINT8 ws, maps to the same i8-kind instruction
template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kUInt8>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ws_ss<DataType::kInt8>(desc_a, desc_b, tmem_c, scalec, desc_val,
                                    mask0, mask1, mask2, mask3);
}

// FP8 ws (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kFloat8_e4m3>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.ws.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p, 0; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val), "r"(scalec));
  }
}

template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kFloat8_e5m2>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ws_ss<DataType::kFloat8_e4m3>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// FP6 ws (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kFloat6_e2m3fn>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ws_ss<DataType::kFloat8_e4m3>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kFloat6_e3m2fn>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ws_ss<DataType::kFloat8_e4m3>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// FP4 ws (maps to kind::f8f6f4)
template <>
TL_DEVICE void tcgen05mma_ws_ss<DataType::kFloat4_e2m1fn>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, int const &mask0,
    int const &mask1, int const &mask2, int const &mask3) {
  tcgen05mma_ws_ss<DataType::kFloat8_e4m3>(
      desc_a, desc_b, tmem_c, scalec, desc_val, mask0, mask1, mask2, mask3);
}

// ============================================================================
// Block-scaled MMA variants:
// tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale Used for MXFP8
// block-scaled GEMM with scale factors in TMEM.
// ============================================================================

// Generic declaration: unsupported by default
template <DataType C_type, bool use_2cta = false>
TL_DEVICE void tcgen05mma_blockscaled_ss(uint64_t const & /*desc_a*/,
                                         uint64_t const & /*desc_b*/,
                                         uint32_t const & /*tmem_c*/,
                                         uint32_t const & /*scalec*/,
                                         uint32_t const & /*desc_val*/,
                                         uint32_t const & /*tmem_sfa*/,
                                         uint32_t const & /*tmem_sfb*/) {
  static_assert(
      always_false_v<std::integral_constant<int, static_cast<int>(C_type)>>,
      "tl::tcgen05mma_blockscaled_ss: unsupported accumulator type");
}

// FP8 E4M3 block-scaled
template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, "
        "%3, [%5], [%6], p; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val), "r"(scalec),
          "r"(tmem_sfa), "r"(tmem_sfb));
  }
}

template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, "
        "%3, [%5], [%6], p; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val), "r"(scalec),
          "r"(tmem_sfa), "r"(tmem_sfb));
  }
}

// FP8 E5M2 maps to the same instruction
template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat8_e5m2, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
}

template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat8_e5m2, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, true>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
}

// FP6 block-scaled
template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat6_e2m3fn, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
}

template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat6_e2m3fn, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, true>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
}

template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat6_e3m2fn, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
}

template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat6_e3m2fn, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, true>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
}

// FP4 block-scaled
template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat4_e2m1fn, false>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, false>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
}

template <>
TL_DEVICE void tcgen05mma_blockscaled_ss<DataType::kFloat4_e2m1fn, true>(
    uint64_t const &desc_a, uint64_t const &desc_b, uint32_t const &tmem_c,
    uint32_t const &scalec, uint32_t const &desc_val, uint32_t const &tmem_sfa,
    uint32_t const &tmem_sfb) {
  tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, true>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
}


// ---------------------------------------------------------------------------
// Grouped TS issue.
//
// One warp election covers a whole run of K atoms; the A TMEM address and the
// B descriptor advance in registers between issues instead of being rebuilt
// per instruction.  This mirrors flashinfer's hand-written form in
// `flashkda_bf16_fused_m128.cu:1537-1595`, where a single `elect.sync` precedes
// eight `@leader tcgen05.mma` separated by `add.u32 ta, ta, 8` /
// `add.u32 blo, blo, <step>`.
//
// The B byte offset for atom k is  (k / kBPeriod) * kBBig + (k % kBPeriod) * kBSmall,
// which is the closed form the per-atom emitter already produces for the
// k-major case.  Only the f16/bf16 instruction kind is grouped; every other
// dtype keeps the per-atom path.
// ---------------------------------------------------------------------------
template <DataType C_type, bool use_2cta, int kNumK, int kAStep, int kBSmall,
          int kBBig, int kBPeriod, bool enable_ws = false>
TL_DEVICE void tcgen05mma_ts_group(uint32_t tmem_a, uint64_t desc_b,
                                   uint32_t tmem_c, uint32_t scalec_first,
                                   uint32_t desc_val, int mask0, int mask1,
                                   int mask2, int mask3) {
  static_assert(C_type == DataType::kFloat16 || C_type == DataType::kBFloat16,
                "tl::tcgen05mma_ts_group: only the f16/bf16 kind is grouped");
  static_assert(kNumK > 0, "tl::tcgen05mma_ts_group: empty group");
  static_assert(kBPeriod > 0, "tl::tcgen05mma_ts_group: bad B period");
  static_assert(!(use_2cta && enable_ws),
                "tl::tcgen05mma_ts_group: 2cta and ws are mutually exclusive");
  if (cute::elect_one_sync()) {
#pragma unroll
    for (int k = 0; k < kNumK; ++k) {
      uint32_t a_addr = tmem_a + static_cast<uint32_t>(k * kAStep);
      // Descriptor addresses are encoded in 16-byte units in the LOW word only
      // (Tcgen05SMemDescriptor::operator+ does `reg32_[0] += offset >> 4`).
      // Advance exactly like flashinfer's `add.u32 blo, blo, <step>`: a 32-bit
      // add on the low word, high word untouched.  Adding the raw byte offset
      // to the whole uint64 is off by 16x and carries into the high word.
      uint32_t b_lo = static_cast<uint32_t>(desc_b) +
                      static_cast<uint32_t>(((k / kBPeriod) * kBBig +
                                             (k % kBPeriod) * kBSmall) >>
                                            4);
      uint64_t b_desc =
          (static_cast<uint64_t>(static_cast<uint32_t>(desc_b >> 32)) << 32) |
          static_cast<uint64_t>(b_lo);
      uint32_t scalec = (k == 0) ? scalec_first : 1u;
      if constexpr (use_2cta) {
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %4, 0;\n\t"
                     "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, "
                     "p; \n\t"
                     "}\n"
                     :
                     : "r"(tmem_c), "r"(a_addr), "l"(b_desc), "r"(desc_val),
                       "r"(scalec));
      } else if constexpr (enable_ws) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], [%1], %2, %3, p, "
            "0;\n\t"
            "}\n"
            :
            : "r"(tmem_c), "r"(a_addr), "l"(b_desc), "r"(desc_val),
              "r"(scalec));
      } else {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%5, "
            "%6, %7, %8}, p; \n\t"
            "}\n"
            :
            : "r"(tmem_c), "r"(a_addr), "l"(b_desc), "r"(desc_val), "r"(scalec),
              "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
      }
    }
  }
}

template <DataType C_type, bool use_2cta, bool enable_ws, int kNumK, int kNumN,
          int kASmall, int kABig, int kAPeriod, int kBSmall, int kBBig,
          int kBPeriod, int kBNBytes, int kCNStep>
TL_DEVICE void tcgen05mma_ss_group(uint64_t desc_a, uint64_t desc_b,
                                   uint32_t tmem_c, uint32_t scalec_first,
                                   uint32_t desc_val, int mask0, int mask1,
                                   int mask2, int mask3) {
  static_assert(C_type == DataType::kFloat16 || C_type == DataType::kBFloat16,
                "tl::tcgen05mma_ss_group: only the f16/bf16 kind is grouped");
  static_assert(kNumK > 0 && kNumN > 0, "tl::tcgen05mma_ss_group: empty group");
  static_assert(kAPeriod > 0 && kBPeriod > 0,
                "tl::tcgen05mma_ss_group: bad period");
  static_assert(!(use_2cta && enable_ws),
                "tl::tcgen05mma_ss_group: 2cta and ws are mutually exclusive");
  if (cute::elect_one_sync()) {
#pragma unroll
    for (int k = 0; k < kNumK; ++k) {
      uint32_t a_lo = static_cast<uint32_t>(desc_a) +
                      static_cast<uint32_t>(((k / kAPeriod) * kABig +
                                             (k % kAPeriod) * kASmall) >>
                                            4);
      uint64_t a_desc =
          (static_cast<uint64_t>(static_cast<uint32_t>(desc_a >> 32)) << 32) |
          static_cast<uint64_t>(a_lo);
      int b_k_bytes = (k / kBPeriod) * kBBig + (k % kBPeriod) * kBSmall;
      uint32_t scalec = (k == 0) ? scalec_first : 1u;
#pragma unroll
      for (int nh = 0; nh < kNumN; ++nh) {
        uint32_t b_lo = static_cast<uint32_t>(desc_b) +
                        static_cast<uint32_t>((b_k_bytes + nh * kBNBytes) >> 4);
        uint64_t b_desc =
            (static_cast<uint64_t>(static_cast<uint32_t>(desc_b >> 32)) << 32) |
            static_cast<uint64_t>(b_lo);
        uint32_t c_addr = tmem_c + static_cast<uint32_t>(nh * kCNStep);
        if constexpr (use_2cta) {
          asm volatile("{\n\t"
                       ".reg .pred p;\n\t"
                       "setp.ne.b32 p, %4, 0;\n\t"
                       "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, "
                       "p;\n\t"
                       "}\n"
                       :
                       : "r"(c_addr), "l"(a_desc), "l"(b_desc), "r"(desc_val),
                         "r"(scalec));
        } else if constexpr (enable_ws) {
          asm volatile("{\n\t"
                       ".reg .pred p;\n\t"
                       "setp.ne.b32 p, %4, 0;\n\t"
                       "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, "
                       "%3, p, 0;\n\t"
                       "}\n"
                       :
                       : "r"(c_addr), "l"(a_desc), "l"(b_desc), "r"(desc_val),
                         "r"(scalec));
        } else {
          asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %4, 0;\n\t"
              "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, "
              "%6, %7, %8}, p;\n\t"
              "}\n"
              :
              : "r"(c_addr), "l"(a_desc), "l"(b_desc), "r"(desc_val),
                "r"(scalec), "r"(mask0), "r"(mask1), "r"(mask2), "r"(mask3));
        }
      }
    }
  }
}

} // namespace detail

template <DataType C_type, bool use_2cta = false, bool kDependentFalse = false>
TL_DEVICE void tcgen05mma_ss(uint64_t const &desc_a, uint64_t const &desc_b,
                             uint32_t const &tmem_c, uint32_t const &scalec,
                             uint32_t const &desc_val, int const &mask0,
                             int const &mask1, int const &mask2,
                             int const &mask3) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  detail::tcgen05mma_ss<C_type, use_2cta>(desc_a, desc_b, tmem_c, scalec,
                                          desc_val, mask0, mask1, mask2, mask3);
#else
  static_assert(kDependentFalse,
                "tl::tcgen05mma_ss requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

template <DataType C_type, bool use_2cta = false, bool kDependentFalse = false>
TL_DEVICE void tcgen05mma_ts(uint32_t const &tmem_a, uint64_t const &desc_b,
                             uint32_t const &tmem_c, uint32_t const &scalec,
                             uint32_t const &desc_val, int const &mask0,
                             int const &mask1, int const &mask2,
                             int const &mask3) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  detail::tcgen05mma_ts<C_type, use_2cta>(tmem_a, desc_b, tmem_c, scalec,
                                          desc_val, mask0, mask1, mask2, mask3);
#else
  static_assert(kDependentFalse,
                "tl::tcgen05mma_ts requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

template <DataType C_type, bool kDependentFalse = false>
TL_DEVICE void tcgen05mma_ws_ss(uint64_t const &desc_a, uint64_t const &desc_b,
                                uint32_t const &tmem_c, uint32_t const &scalec,
                                uint32_t const &desc_val, int const &mask0,
                                int const &mask1, int const &mask2,
                                int const &mask3) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  detail::tcgen05mma_ws_ss<C_type>(desc_a, desc_b, tmem_c, scalec, desc_val,
                                   mask0, mask1, mask2, mask3);
#else
  static_assert(kDependentFalse,
                "tl::tcgen05mma_ws_ss requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

template <DataType C_type, bool use_2cta = false, bool kDependentFalse = false>
TL_DEVICE void
tcgen05mma_blockscaled_ss(uint64_t const &desc_a, uint64_t const &desc_b,
                          uint32_t const &tmem_c, uint32_t const &scalec,
                          uint32_t const &desc_val, uint32_t const &tmem_sfa,
                          uint32_t const &tmem_sfb) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  detail::tcgen05mma_blockscaled_ss<C_type, use_2cta>(
      desc_a, desc_b, tmem_c, scalec, desc_val, tmem_sfa, tmem_sfb);
#else
  static_assert(
      kDependentFalse,
      "tl::tcgen05mma_blockscaled_ss requires sm_100a or a compatible "
      "architecture-specific target");
#endif
}

template <DataType C_type, bool use_2cta, int kNumK, int kAStep, int kBSmall,
          int kBBig, int kBPeriod, bool enable_ws = false,
          bool kDependentFalse = false>
TL_DEVICE void tcgen05mma_ts_group(uint32_t tmem_a, uint64_t desc_b,
                                   uint32_t tmem_c, uint32_t scalec_first,
                                   uint32_t desc_val, int mask0, int mask1,
                                   int mask2, int mask3) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  detail::tcgen05mma_ts_group<C_type, use_2cta, kNumK, kAStep, kBSmall, kBBig,
                              kBPeriod, enable_ws>(
      tmem_a, desc_b, tmem_c, scalec_first, desc_val, mask0, mask1, mask2,
      mask3);
#else
  static_assert(kDependentFalse,
                "tl::tcgen05mma_ts_group requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

template <DataType C_type, bool use_2cta, bool enable_ws, int kNumK, int kNumN,
          int kASmall, int kABig, int kAPeriod, int kBSmall, int kBBig,
          int kBPeriod, int kBNBytes, int kCNStep,
          bool kDependentFalse = false>
TL_DEVICE void tcgen05mma_ss_group(uint64_t desc_a, uint64_t desc_b,
                                   uint32_t tmem_c, uint32_t scalec_first,
                                   uint32_t desc_val, int mask0, int mask1,
                                   int mask2, int mask3) {
#if defined(TL_CUDA_ARCH_TCGEN05_ENABLED)
  detail::tcgen05mma_ss_group<C_type, use_2cta, enable_ws, kNumK, kNumN,
                              kASmall, kABig, kAPeriod, kBSmall, kBBig,
                              kBPeriod, kBNBytes, kCNStep>(
      desc_a, desc_b, tmem_c, scalec_first, desc_val, mask0, mask1, mask2,
      mask3);
#else
  static_assert(kDependentFalse,
                "tl::tcgen05mma_ss_group requires sm_100a or a compatible "
                "architecture-specific target");
#endif
}

} // namespace tl
