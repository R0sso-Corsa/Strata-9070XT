// src/q4lite/q4_hc.hpp - see q4_hc.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_kernels.hpp"

namespace strata::q4lite::gpu {

// the fused read supports hc = 4, D = 2048, rank = 256, K = hc * D (Qwen4-35B-A3B) and 1..4 tokens
bool hc_fused_ok(int hc, int D, int rank, int K, int N);

// N tokens.  h [N][hc*D] -> x [N][D] (mixed input), raw [N][hc] (inject weights, when q_inj != null), through packed S8_K matrices (q int8 + ep fp32 scales).
// scratch: hn [N][hc*D], rot [N][hc*D], t [N][rank].  Same math as hc_norm + fwht128 + down GEMV + hc_down_act + fwht128 + up GEMV + hc_mix + inject GEMV.
void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s);

// one token, the same read over the FILE form of the three S8_K matrices (262-byte superblocks): cards without packed copies (STRATA_Q4_D_S8F=1); w_inj may be null (the final mixer)
void hc_read_fused_f(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, float* hn, float* rot, float* t, float* raw,
                     float* x, cudaStream_t s);

// 1..4 tokens, the same fused read over the FILE form of the three S8_K matrices using Q8_1 (Q8Blk) sdot4/__dp4a (Stage 5C)
void hc_read_fused_fq8(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn,
                       strata::ling32::gpu::Q8Blk* rot_q8, float* t, float* raw, float* x, cudaStream_t s);

// Fused hc_norm + fwht128 for any N >= 1 when D == 2048 (returns false if D != 2048).
bool hc_norm_rot(const float* h, const float* norm_w, int hc, int D, float eps, int N, float* hn, float* rot, cudaStream_t s);

// 1..4 tokens, the same fused read over planar Q5_g64 / Q6_g64 matrices using Q8_1 (Q8Blk) sdot4/__dp4a (Stage 7C.2)
void hc_read_fused_q_q8(const float* h, const float* norm_w,
                        const uint8_t* down_lo, const uint8_t* down_hi, const float* down_sc,
                        const uint8_t* up_lo, const uint8_t* up_hi, const float* up_sc,
                        const uint8_t* inj_lo, const uint8_t* inj_hi, const float* inj_sc,
                        int q_bits, int hc, int D, int rank, float eps, int N, float* hn,
                        strata::ling32::gpu::Q8Blk* rot_q8, float* t, float* raw, float* x, cudaStream_t s);

// 1..4 tokens, the same fused read over in-place planar S8_K matrices using Q8_1 (Q8Blk) sdot4/__dp4a (Stage 7C.2)
void hc_read_fused_pq8(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up,
                       const int8_t* q_inj, const float* e_inj, int hc, int D, int rank, float eps, int N, float* hn,
                       strata::ling32::gpu::Q8Blk* rot_q8, float* t, float* raw, float* x, cudaStream_t s);

}  // namespace strata::q4lite::gpu
