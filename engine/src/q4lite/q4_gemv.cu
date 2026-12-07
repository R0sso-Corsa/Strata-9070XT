// src/q4lite/q4_gemv.cu - GEMV over the packed S8_K matrices (Ling's repack_s8 layout: int8 codes [rows][K], fp32 group scales eff [rows][K / 64]) for 1..4 tokens.
//
// Ling's gemv_s8p1 gives one warp a whole row and unrolls the superblock loop by 2, so a 2 MB hyper-connection matrix (256 rows x 8192) runs as 64 blocks whose
// warps each walk 32 superblocks with two loads in flight: 12 us instead of the 3 us its bytes need.  Here WPR warps share a row (split along the superblocks,
// partial sums combined in a fixed order through shared memory) and the loop is unrolled far enough to keep all loads of a warp in flight; NT tokens share the weight
// reads (speculative verify windows).  The result differs from gemv_s8p1 only by the float summation order (rounding level, deterministic).
#include "q4_gemv.hpp"
#include "ling32_dev.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace strata::q4lite::gpu {

namespace {

template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8_split(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;                       // rows per block (4 warps per block)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q + static_cast<size_t>(row) * K;
        const float* er = ep + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float eff = er[sb * 4 + g];
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

// Wide windows (NT = 5..16 tokens, called with nv == NT): RB rows per warp share every activation load (one float4 pair per token and superblock for RB rows instead of one per row).  The arithmetic of each
// (row, token) is exactly that of k_s8_split: the same parity split of the superblocks over the WPR warps of a row, the same sequence per lane, the same butterfly and combine order.
template <int WPR, int NT, int RB, bool FILE>
__global__ void __launch_bounds__(128) k_s8_nt(const void* __restrict__ qv, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row0 = (blockIdx.x * RPB + row_in_block) * RB;
    const int nsb = K >> 8;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    if (row0 < rows) {
#pragma unroll 2
        for (int sb = part; sb < nsb; sb += WPR) {
            uint2 w[RB];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                if (FILE) {   // the file form: superblocks of 262 bytes, row = nsb of them
                    const uint8_t* sbp = static_cast<const uint8_t*>(qv) + (static_cast<size_t>(rr) * nsb + sb) * 262;
                    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
                    eff[r] = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
                    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
                    if (a & 2) {
                        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                        w[r].x = __funnelshift_r(w0, w1, 16);
                        w[r].y = __funnelshift_r(w1, w2, 16);
                    } else {
                        w[r].x = wp[0];
                        w[r].y = wp[1];
                    }
                } else {
                    eff[r] = ep[static_cast<size_t>(rr) * (K >> 6) + sb * 4 + g];
                    w[r] = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(qv) + static_cast<size_t>(rr) * K + sb * 256 + idx0);
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const uint32_t ww[2] = {w[r].x, w[r].y};
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                    acc[r][t] += eff[r] * s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    if (WPR == 1) {
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row0 + r] = acc[r][t];
    } else {
        __shared__ float part_sum[4][RB][NT];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (lane == 0) part_sum[warp][r][t] = acc[r][t];
        __syncthreads();
        if (lane == 0 && part == 0 && row0 < rows) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                                float v = part_sum[warp][r][t];
#pragma unroll
                        for (int p = 1; p < WPR; ++p) v += part_sum[warp + p][r][t];   // fixed order
                        out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
                    }
        }
    }
}

// The same GEMV straight over the FILE form of an S8_K matrix (262-byte superblocks: fp16 D, 4 group bytes u, 256 int8 codes; rows are nsb * 262 bytes, so a superblock starts 2 mod 4 bytes
// apart): the 8 codes of a lane are read as aligned 32-bit words (two words, or three and a funnel shift when the superblock phase is 2 mod 4: warp-uniform) and the group scale is
// computed with the expression of ling32's repack_s8 (Dh * (u / 255.0f)), so every result is bit-identical to k_s8_split over the packed copy.  No packed copy needed (cards that are short of VRAM).
template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8f_split(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const uint8_t* wr = W + static_cast<size_t>(row) * nsb * 262;
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * 262;
            const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
            const float eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
            uint32_t ww[2];
            if (a & 2) {
                const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                ww[0] = __funnelshift_r(w0, w1, 16);
                ww[1] = __funnelshift_r(w1, w2, 16);
            } else {
                ww[0] = wp[0];
                ww[1] = wp[1];
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8f_split_q8(const uint8_t* __restrict__ W, int rows, int K, const strata::ling32::gpu::Q8Blk* __restrict__ xq, float* __restrict__ out, int out_stride) {
    using Q8Blk = strata::ling32::gpu::Q8Blk;
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
        const uint8_t* wr = W + static_cast<size_t>(row) * nsb * 262;
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * 262;
            const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(sbp[0] | (sbp[1] << 8))));
            const float eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
            uint32_t ww[2];
            if (a & 2) {
                const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                ww[0] = __funnelshift_r(w0, w1, 16);
                ww[1] = __funnelshift_r(w1, w2, 16);
            } else {
                ww[0] = wp[0];
                ww[1] = wp[1];
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const Q8Blk& xb = xq[static_cast<size_t>(t) * (K >> 6) + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                int isum = __dp4a(static_cast<int>(ww[0]), x0, 0);
                isum = __dp4a(static_cast<int>(ww[1]), x1, isum);
                acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s6f_split_q8(const uint8_t* __restrict__ W, int rows, int K, const strata::ling32::gpu::Q8Blk* __restrict__ xq, float* __restrict__ out, int out_stride) {
    using Q8Blk = strata::ling32::gpu::Q8Blk;
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
        const uint8_t* wr = W + static_cast<size_t>(row) * nsb * 198;
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * 198;
            const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(sbp[0] | (sbp[1] << 8))));
            const float eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            uint32_t ww[2];
            strata::ling32::gpu::dev::load_w8<6>(sbp + 6, idx0, ww);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const Q8Blk& xb = xq[static_cast<size_t>(t) * (K >> 6) + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                int isum = __dp4a(static_cast<int>(ww[0]), x0, 0);
                isum = __dp4a(static_cast<int>(ww[1]), x1, isum);
                acc[t] = fmaf(eff, fmaf(xb.d, static_cast<float>(isum), -(31.5f * 0.125f) * xb.s), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

template <int NT>
void launch_s8f_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s8f_split_q8<4, 8, NT><<<rows, 128, 0, s>>>(W, rows, K, xq, out, out_stride);
    else if (nsb >= 4) k_s8f_split_q8<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(W, rows, K, xq, out, out_stride);
    else k_s8f_split_q8<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, xq, out, out_stride);
}

template <int NT>
void launch_s6f_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s6f_split_q8<4, 8, NT><<<rows, 128, 0, s>>>(W, rows, K, xq, out, out_stride);
    else if (nsb >= 4) k_s6f_split_q8<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(W, rows, K, xq, out, out_stride);
    else k_s6f_split_q8<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, xq, out, out_stride);
}

// ---- Phase 6: Planar Q4 lm_head quantizer, sdot4 screen, and top-512 exact S8_K rescore
__global__ void __launch_bounds__(128) k_build_head_q4(const uint8_t* __restrict__ W_s8f, int rows, int K, uint8_t* __restrict__ q4_qs, __half* __restrict__ q4_sc) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int sb = blockIdx.y, lane = threadIdx.x & 31, nsb = K >> 8;
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    const uint8_t* sbp = W_s8f + (static_cast<size_t>(row) * nsb + sb) * 262;
    const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(sbp[0] | (sbp[1] << 8))));
    const float eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
    float wv[8], amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = eff * static_cast<float>(static_cast<int8_t>(sbp[6 + idx0 + j]));
        wv[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d_q4 = amax / 7.0f;
    const float inv = d_q4 > 0.0f ? (1.0f / d_q4) : 0.0f;
    uint32_t u[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) u[j] = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(wv[j] * inv))) + 8);
    const uint32_t packed = (u[0] | (u[4] << 4)) | ((u[1] | (u[5] << 4)) << 8) | ((u[2] | (u[6] << 4)) << 16) | ((u[3] | (u[7] << 4)) << 24);
    *reinterpret_cast<uint32_t*>(q4_qs + static_cast<size_t>(row) * (K >> 1) + sb * 128 + g * 32 + (lane & 7) * 4) = packed;
    if ((lane & 7) == 0) q4_sc[static_cast<size_t>(row) * (K >> 6) + sb * 4 + g] = __float2half(d_q4);
}

template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_q4_head_q8(const uint8_t* __restrict__ q4_qs, const __half* __restrict__ q4_sc, int rows, int K,
                                                      const strata::ling32::gpu::Q8Blk* __restrict__ xq, float* __restrict__ out, int out_stride) {
    using Q8Blk = strata::ling32::gpu::Q8Blk;
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, in_g = (lane & 7) * 8;
        const uint8_t* qr = q4_qs + static_cast<size_t>(row) * (K >> 1);
        const __half* sr = q4_sc + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float d_q4 = __half2float(sr[sb * 4 + g]);
            const uint32_t w = *reinterpret_cast<const uint32_t*>(qr + sb * 128 + g * 32 + (lane & 7) * 4);
            const uint32_t w0 = w & 0x0F0F0F0Fu, w1 = (w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const Q8Blk& xb = xq[static_cast<size_t>(t) * (K >> 6) + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                int isum = __dp4a(static_cast<int>(w0), x0, 0);
                isum = __dp4a(static_cast<int>(w1), x1, isum);
                acc[t] = fmaf(d_q4, fmaf(xb.d, static_cast<float>(isum), -xb.s), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

template <int NT>
void launch_q4_head_q8(const uint8_t* q4_qs, const __half* q4_sc, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
    if (rows >= 32768 || nsb < 4) k_q4_head_q8<1, 8, NT><<<(rows + 3) / 4, 128, 0, s>>>(q4_qs, q4_sc, rows, K, xq, out, out_stride);
    else if (nsb >= 16) k_q4_head_q8<4, 8, NT><<<rows, 128, 0, s>>>(q4_qs, q4_sc, rows, K, xq, out, out_stride);
    else k_q4_head_q8<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(q4_qs, q4_sc, rows, K, xq, out, out_stride);
}

__global__ void __launch_bounds__(256) k_head_topk8(const float* __restrict__ lg, int V, int* __restrict__ cand_idx) {
    const int b = blockIdx.x, t = blockIdx.y;
    const float* row = lg + static_cast<size_t>(t) * V;
    const int per = (V + 63) / 64, lo = b * per, hi = min(V, lo + per);
    __shared__ int picked[8];
    __shared__ float sv[8];
    __shared__ int si[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int p = 0; p < 8; ++p) {
        float bv = -3.402823466e+38f;
        int bi = 0;
        for (int i = lo + threadIdx.x; i < hi; i += 256) {
            bool used = false;
#pragma unroll
            for (int k = 0; k < p; ++k) if (picked[k] == i) used = true;
            const float v = row[i];
            if (!used && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float v = lane < 8 ? sv[lane] : -3.402823466e+38f;
            int idx = lane < 8 ? si[lane] : 0;
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                picked[p] = idx;
                cand_idx[static_cast<size_t>(t) * 512 + b * 8 + p] = idx;
            }
        }
        __syncthreads();
    }
}

template <int WPR, int UNR>
__global__ void __launch_bounds__(128) k_head_rescore_s8f_q8(const uint8_t* __restrict__ W, int V, int K, const strata::ling32::gpu::Q8Blk* __restrict__ xq,
                                                              const int* __restrict__ cand_idx, float* __restrict__ lg) {
    using Q8Blk = strata::ling32::gpu::Q8Blk;
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int t = blockIdx.y, c = blockIdx.x * RPB + row_in_block;
    const int row = c < 512 ? cand_idx[static_cast<size_t>(t) * 512 + c] : -1;
    const int nsb = K >> 8;
    float acc = 0.0f;
    if (row >= 0 && row < V) {
        const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
        const uint8_t* wr = W + static_cast<size_t>(row) * nsb * 262;
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * 262;
            const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(sbp[0] | (sbp[1] << 8))));
            const float eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
            uint32_t ww[2];
            if (a & 2) {
                const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                ww[0] = __funnelshift_r(w0, w1, 16);
                ww[1] = __funnelshift_r(w1, w2, 16);
            } else {
                ww[0] = wp[0];
                ww[1] = wp[1];
            }
            const Q8Blk& xb = xq[static_cast<size_t>(t) * (K >> 6) + sb * 4 + g];
            const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
            const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
            int isum = __dp4a(static_cast<int>(ww[0]), x0, 0);
            isum = __dp4a(static_cast<int>(ww[1]), x1, isum);
            acc = fmaf(eff * xb.d, static_cast<float>(isum), acc);
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float part_sum[4];
    if (lane == 0) part_sum[warp] = acc;
    __syncthreads();
    if (lane == 0 && part == 0 && row >= 0 && row < V) {
        float r = part_sum[warp];
#pragma unroll
        for (int p = 1; p < WPR; ++p) r += part_sum[warp + p];
        lg[static_cast<size_t>(t) * V + row] = r;
    }
}

template <int NT>
void launch_f(const uint8_t* W, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    const int nsb = K >> 8;
    constexpr int kRB = NT >= 9 ? 4 : 2;   // rows per warp of the wide-window kernel
    if constexpr (NT > 4) {   // wide windows over the file form: the same row-blocked kernel (the one-row kernels below are only instantiated for NT <= 4)
        if (nsb >= 16) k_s8_nt<4, NT, kRB, true><<<(rows + kRB - 1) / kRB, 128, 0, s>>>(W, nullptr, rows, K, x, out, out_stride, nv);
        else if (nsb >= 4) k_s8_nt<2, NT, kRB, true><<<(rows + 2 * kRB - 1) / (2 * kRB), 128, 0, s>>>(W, nullptr, rows, K, x, out, out_stride, nv);
        else k_s8_nt<1, NT, kRB, true><<<(rows + 4 * kRB - 1) / (4 * kRB), 128, 0, s>>>(W, nullptr, rows, K, x, out, out_stride, nv);
        return;
    }
    if constexpr (NT <= 4) {
    if (nsb >= 16) k_s8f_split<4, 8, NT><<<rows, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8f_split<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
    else k_s8f_split<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
    }
}

template <int NT>
void launch(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    const int nsb = K >> 8;
    constexpr int kRB = NT >= 9 ? 4 : 2;   // rows per warp of the wide-window kernel
    if constexpr (NT > 4) {   // wide windows: two rows per warp share the activation loads (k_s8_nt, same arithmetic per row and token)
        if (nsb >= 16) k_s8_nt<4, NT, kRB, false><<<(rows + kRB - 1) / kRB, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
        else if (nsb >= 4) k_s8_nt<2, NT, kRB, false><<<(rows + 2 * kRB - 1) / (2 * kRB), 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
        else k_s8_nt<1, NT, kRB, false><<<(rows + 4 * kRB - 1) / (4 * kRB), 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
        return;
    }
    if constexpr (NT <= 4) {
    if (nsb >= 16) k_s8_split<4, 8, NT><<<rows, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8_split<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    else k_s8_split<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    }
}

}  // namespace

void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch_f<1>(W, rows, K, x, out, out_stride, N, s); break;
        case 2: launch_f<2>(W, rows, K, x, out, out_stride, N, s); break;
        case 3: launch_f<3>(W, rows, K, x, out, out_stride, N, s); break;
        case 4: launch_f<4>(W, rows, K, x, out, out_stride, N, s); break;
        case 5: launch_f<5>(W, rows, K, x, out, out_stride, N, s); break;
        case 6: launch_f<6>(W, rows, K, x, out, out_stride, N, s); break;
        case 7: launch_f<7>(W, rows, K, x, out, out_stride, N, s); break;
        case 8: launch_f<8>(W, rows, K, x, out, out_stride, N, s); break;
        case 9: launch_f<9>(W, rows, K, x, out, out_stride, N, s); break;
        case 10: launch_f<10>(W, rows, K, x, out, out_stride, N, s); break;
        case 11: launch_f<11>(W, rows, K, x, out, out_stride, N, s); break;
        case 12: launch_f<12>(W, rows, K, x, out, out_stride, N, s); break;
        case 13: launch_f<13>(W, rows, K, x, out, out_stride, N, s); break;
        case 14: launch_f<14>(W, rows, K, x, out, out_stride, N, s); break;
        case 15: launch_f<15>(W, rows, K, x, out, out_stride, N, s); break;
        case 16: launch_f<16>(W, rows, K, x, out, out_stride, N, s); break;
        default: launch_f<16>(W, rows, K, x, out, out_stride, N, s); break;
    }
}

void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch<1>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 2: launch<2>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 3: launch<3>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 4: launch<4>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 5: launch<5>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 6: launch<6>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 7: launch<7>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 8: launch<8>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 9: launch<9>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 10: launch<10>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 11: launch<11>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 12: launch<12>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 13: launch<13>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 14: launch<14>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 15: launch<15>(q, ep, rows, K, x, out, out_stride, N, s); break;
        case 16: launch<16>(q, ep, rows, K, x, out, out_stride, N, s); break;
        default: launch<16>(q, ep, rows, K, x, out, out_stride, N, s); break;
    }
}

void gemv_s8f_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch_s8f_q8<1>(W, rows, K, xq, out, out_stride, s); break;
        case 2: launch_s8f_q8<2>(W, rows, K, xq, out, out_stride, s); break;
        case 3: launch_s8f_q8<3>(W, rows, K, xq, out, out_stride, s); break;
        default: launch_s8f_q8<4>(W, rows, K, xq, out, out_stride, s); break;
    }
}

void gemv_s6f_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch_s6f_q8<1>(W, rows, K, xq, out, out_stride, s); break;
        case 2: launch_s6f_q8<2>(W, rows, K, xq, out, out_stride, s); break;
        case 3: launch_s6f_q8<3>(W, rows, K, xq, out, out_stride, s); break;
        default: launch_s6f_q8<4>(W, rows, K, xq, out, out_stride, s); break;
    }
}

void build_head_q4(const uint8_t* W_s8f, int rows, int K, uint8_t* q4_qs, void* q4_sc_half, cudaStream_t s) {
    k_build_head_q4<<<dim3((rows + 3) / 4, K >> 8), 128, 0, s>>>(W_s8f, rows, K, q4_qs, static_cast<__half*>(q4_sc_half));
}

void gemv_q4_head_q8(const uint8_t* q4_qs, const void* q4_sc_half, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s) {
    const __half* q4_sc = static_cast<const __half*>(q4_sc_half);
    switch (N) {
        case 1: launch_q4_head_q8<1>(q4_qs, q4_sc, rows, K, xq, out, out_stride, s); break;
        case 2: launch_q4_head_q8<2>(q4_qs, q4_sc, rows, K, xq, out, out_stride, s); break;
        case 3: launch_q4_head_q8<3>(q4_qs, q4_sc, rows, K, xq, out, out_stride, s); break;
        default: launch_q4_head_q8<4>(q4_qs, q4_sc, rows, K, xq, out, out_stride, s); break;
    }
}

void head_topk512_rescore_s8f_q8(const uint8_t* W_s8f, int V, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* lg, int* cand_idx, cudaStream_t s) {
    k_head_topk8<<<dim3(64, N), 256, 0, s>>>(lg, V, cand_idx);
    k_head_rescore_s8f_q8<2, 8><<<dim3(256, N), 128, 0, s>>>(W_s8f, V, K, xq, cand_idx, lg);
}

}  // namespace strata::q4lite::gpu
