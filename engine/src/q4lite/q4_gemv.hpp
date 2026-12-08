// src/q4lite/q4_gemv.hpp - see q4_gemv.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_kernels.hpp"

namespace strata::q4lite::gpu {

// out[t * out_stride + r] = sum_k W[r][k] * x[t * K + k] for a packed S8_K matrix (q int8 [rows][K], ep fp32 [rows][K / 64]); N = 1..16 tokens (a token reads its own float row; the arithmetic per token is the same for every N), K % 256 == 0.
void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// the same over the file form of an S8_K matrix (262-byte superblocks), bit-identical to gemv_s8_split of the packed copy; N = 1..4, K % 256 == 0
void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// Q8_1 (64-wide Q8Blk) sdot4/__dp4a GEMV over the file form of S8_K (262-byte superblocks) and S6_K (198-byte superblocks); N = 1..4, K % 256 == 0.
void gemv_s8f_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s);
void gemv_s6f_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s);

// Phase 6: Planar 4-bit Q4 candidate screen for lm_head + top-512 exact S8_K rescore (N = 1..4, K % 256 == 0)
void build_head_q4(const uint8_t* W_s8f, int rows, int K, uint8_t* q4_qs, void* q4_sc_half, cudaStream_t s);
void gemv_q4_head_q8(const uint8_t* q4_qs, const void* q4_sc_half, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s);
void head_topk512_rescore_s8f_q8(const uint8_t* W_s8f, int V, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* lg, int* cand_idx, cudaStream_t s);

// Phase 7: Planar Q5_g64 / Q6_g64 dense trunk (FP32 scales), in-place planar S8_K Q8_1 GEMV, and fast rows<=4 prefill GEMV
void build_sk_q(const uint8_t* W_sk, int code, int q_bits, int rows, int K, uint8_t* q_lo, uint8_t* q_hi, float* q_sc, cudaStream_t s);
void gemv_q_q8(const uint8_t* q_lo, const uint8_t* q_hi, const float* q_sc, int q_bits, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s);
void gemv_q_f32(const uint8_t* q_lo, const uint8_t* q_hi, const float* q_sc, int q_bits, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
void gemv2_swiglu_q_q8(const uint8_t* g_lo, const uint8_t* g_hi, const float* g_sc, const uint8_t* u_lo, const uint8_t* u_hi, const float* u_sc,
                       int q_bits, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s);
void gemv2_swiglu_s8p_q8(const int8_t* g_qp, const float* g_ep, const int8_t* u_qp, const float* u_ep,
                         int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s);
void gemv_s8p_q8(const int8_t* qp, const float* ep, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int N, float* out, int out_stride, cudaStream_t s);
void gemv_rows4_s8f_f32(const uint8_t* W_s8f, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
void gemv_rows4_s8p_f32(const int8_t* qp, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
void gemv_rows4_q_f32(const uint8_t* q_lo, const uint8_t* q_hi, const float* q_sc, int q_bits, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
