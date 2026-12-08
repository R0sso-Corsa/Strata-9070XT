// src/q4lite/q4_q56_dev.cuh - shared bit-unpack and signed int8 helpers for planar Q5_g64 (B=5) and Q6_g64 (B=6)
#pragma once

#include <cstdint>

namespace strata::q4lite::gpu::q56 {

template <int B>
__device__ __forceinline__ constexpr float xb_s_mul() {
    return (B == 5) ? 2.0f : 4.0f;
}

template <int B>
__device__ __forceinline__ void unpack_u8(uint32_t w, uint32_t hi, uint32_t& u0, uint32_t& u1) {
    const uint32_t lo0 = w & 0x0F0F0F0Fu;
    const uint32_t lo1 = (w >> 4) & 0x0F0F0F0Fu;
    if constexpr (B == 5) {
        const uint32_t h0 = (((hi & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
        const uint32_t h1 = ((((hi >> 4) & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
        u0 = lo0 | h0;
        u1 = lo1 | h1;
    } else {
        const uint32_t h0 = ((hi & 0x3u) << 4) | ((hi & 0xCu) << 10) | ((hi & 0x30u) << 16) | ((hi & 0xC0u) << 22);
        const uint32_t h1 = ((hi & 0x300u) >> 4) | ((hi & 0xC00u) << 2) | ((hi & 0x3000u) << 8) | ((hi & 0xC000u) << 14);
        u0 = lo0 | h0;
        u1 = lo1 | h1;
    }
}

template <int B>
__device__ __forceinline__ uint32_t u_to_s8(uint32_t u) {
    constexpr uint32_t kKc = (B == 5) ? 0x70707070u : 0x60606060u;
    return (u + kKc) ^ 0x80808080u;
}

template <int B>
__device__ __forceinline__ uint32_t load_hi_group(const uint8_t* hi_grp, int l8) {
    if constexpr (B == 5) {
        return hi_grp[l8];
    } else {
        return *reinterpret_cast<const uint16_t*>(hi_grp + l8 * 2);
    }
}

}  // namespace strata::q4lite::gpu::q56
