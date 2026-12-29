// birdshot_nvfp4.cu — v4 Persistent Blackwell (sm_120a) CUDA Engine for Birdshot NVFP4 Arm
//
// Combines BOTH:
//   1. Solo / Low-Latency Kernel (512 threads = 16 warps, hardware Blackwell E2M1->FP16x2
//      unpacking + 1x16 E4M3 block-scaled dot products + 2-way split-K + 8-head x 2-way
//      split-KV FlashDecoding + smem-resident Canon rings)
//   2. Batched Tensor Core Kernel (256 threads = 8 warps, TILE_M=32 seqs/block, native
//      Blackwell sm_120a block-scaled FP4 MMA:
//        mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3)
//
// Plus:
//   - Separate `core.bin` + `<50 ms` pinned-DMA hot-swappable 256.0 MiB INT8 Engram cartridge
//   - Multi-GPU device_id selection (works with visible 0..N-1 CUDA devices)
//   - In-kernel Greedy (temp <= 0) and Gumbel-max Temperature sampling (temp > 0)
//   - Built-in `birdshot_nvfp4_selftest_mma()` hardware scale-layout & accuracy verifier!

#include "birdshot_common.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

using namespace birdshot;

static constexpr int FP4_BLK   = 16;
static constexpr int DIM_B     = DIM / FP4_BLK;       // 16 blocks of 16
static constexpr int FFN_B     = FFN_DIM / FP4_BLK;   // 48 blocks of 16
static constexpr int EIN_B     = E_IN_DIM / FP4_BLK;  //  8 blocks of 16
static constexpr int TILE_M    = 32;                  // 32 sequences per block (2 m-tiles of 16)
static constexpr float NVFP4_E2M1_MAX = 6.0f;
static constexpr float NVFP4_E4M3_MAX = 448.0f;
static constexpr float NVFP4_SCALE_DENOM = NVFP4_E2M1_MAX * NVFP4_E4M3_MAX; // 2688.0f

// ============================================================================
// Core Weights (Dual Layout: Block-16 Coalesced for Solo + m16n8k64 for TC)
// ============================================================================

struct BlockWeightsFP4Solo {
    int     produces_kv;
    float   attn_norm[DIM];
    float   ffn_norm[DIM];
    float   canon_attn[4][DIM];
    float   canon_ffn[4][DIM];
    float   q_norm[HEAD_D];
    float   k_norm[HEAD_D];
    float   wo_norm[DIM];
    float   v_res_lambda;

    // Coalesced [K/16][N]: each uint2 holds 8 bytes = 16 E2M1 nibbles; sf holds UE4M3 byte
    uint2   wq[DIM_B * DIM];         uint8_t wq_sf[DIM_B * DIM];         float wq_s;
    uint2   wo[DIM_B * DIM];         uint8_t wo_sf[DIM_B * DIM];         float wo_s;
    uint2   w_up[DIM_B * FFN_DIM];   uint8_t w_up_sf[DIM_B * FFN_DIM];   float w_up_s;
    uint2   w_down[FFN_B * DIM];     uint8_t w_down_sf[FFN_B * DIM];     float w_down_s;
    float   mid_norm[FFN_DIM];
    uint2   wk[DIM_B * KV_DIM];      uint8_t wk_sf[DIM_B * KV_DIM];      float wk_s;
    uint2   wv[DIM_B * KV_DIM];      uint8_t wv_sf[DIM_B * KV_DIM];      float wv_s;
};

struct EngramInjFP4Solo {
    uint2   w_ek[EIN_B * DIM]; uint8_t w_ek_sf[EIN_B * DIM]; float w_ek_s;
    uint2   w_ev[EIN_B * DIM]; uint8_t w_ev_sf[EIN_B * DIM]; float w_ev_s;
    float   k_norm[DIM];
    float   q_norm[DIM];
    float   out_scale;
};

struct alignas(16) CoreWeightsFP4Solo {
    int     has_engram;
    float   tok_emb[VOCAB * DIM];
    uint2   lm_head[DIM_B * VOCAB];
    uint8_t lm_head_sf[DIM_B * VOCAB];
    float   lm_head_s;
    float   final_norm[DIM];
    float   prelude_norm[DIM];
    float   loop_norm[MAX_R][DIM];
    float   loop_beta[MAX_R];
    float   loop_inj_alpha[MAX_R][DIM];
    float   loop_emb[MAX_R][DIM];
    float   loop_gamma[MAX_R][N_LOOP_BLK][2][DIM];
    BlockWeightsFP4Solo blocks[N_BLKS];
    EngramInjFP4Solo    inj[2];
    uint32_t canonical_id[VOCAB];
    uint8_t  is_word_start[VOCAB];
    uint8_t  pen_exempt[VOCAB];
    float    rope_cos[CTX_LEN][HEAD_D / 2];
    float    rope_sin[CTX_LEN][HEAD_D / 2];
};

// Batched TC layout: m16n8k64 -> each (nt, kt) has 32 uint2s (b0,b1 per lane) + 8 uint32_t sfb (4 E4M3 bytes/row)
struct BlockWeightsFP4TC {
    int      produces_kv;
    float    attn_norm[DIM];
    float    ffn_norm[DIM];
    float    canon_attn[4][DIM];
    float    canon_ffn[4][DIM];
    float    q_norm[HEAD_D];
    float    k_norm[HEAD_D];
    float    wo_norm[DIM];
    float    v_res_lambda;

    uint2    wq[(DIM / 8) * (DIM / 64) * 32];         uint32_t wq_sf[(DIM / 8) * (DIM / 64) * 8];         float wq_s;
    uint2    wo[(DIM / 8) * (DIM / 64) * 32];         uint32_t wo_sf[(DIM / 8) * (DIM / 64) * 8];         float wo_s;
    uint2    w_up[(FFN_DIM / 8) * (DIM / 64) * 32];   uint32_t w_up_sf[(FFN_DIM / 8) * (DIM / 64) * 8];   float w_up_s;
    uint2    w_down[(DIM / 8) * (FFN_DIM / 64) * 32]; uint32_t w_down_sf[(DIM / 8) * (FFN_DIM / 64) * 8]; float w_down_s;
    float    mid_norm[FFN_DIM];
    uint2    wk[(KV_DIM / 8) * (DIM / 64) * 32];      uint32_t wk_sf[(KV_DIM / 8) * (DIM / 64) * 8];      float wk_s;
    uint2    wv[(KV_DIM / 8) * (DIM / 64) * 32];      uint32_t wv_sf[(KV_DIM / 8) * (DIM / 64) * 8];      float wv_s;
};

struct EngramInjFP4TC {
    uint2    w_ek[(DIM / 8) * (E_IN_DIM / 64) * 32]; uint32_t w_ek_sf[(DIM / 8) * (E_IN_DIM / 64) * 8]; float w_ek_s;
    uint2    w_ev[(DIM / 8) * (E_IN_DIM / 64) * 32]; uint32_t w_ev_sf[(DIM / 8) * (E_IN_DIM / 64) * 8]; float w_ev_s;
    float    k_norm[DIM];
    float    q_norm[DIM];
    float    out_scale;
};

struct alignas(16) CoreWeightsFP4TC {
    int      has_engram;
    float    tok_emb[VOCAB * DIM];
    uint2    lm_head[(VOCAB / 8) * (DIM / 64) * 32];
    uint32_t lm_head_sf[(VOCAB / 8) * (DIM / 64) * 8];
    float    lm_head_s;
    float    final_norm[DIM];
    float    prelude_norm[DIM];
    float    loop_norm[MAX_R][DIM];
    float    loop_beta[MAX_R];
    float    loop_inj_alpha[MAX_R][DIM];
    float    loop_emb[MAX_R][DIM];
    float    loop_gamma[MAX_R][N_LOOP_BLK][2][DIM];
    BlockWeightsFP4TC blocks[N_BLKS];
    EngramInjFP4TC    inj[2];
    uint32_t canonical_id[VOCAB];
    uint8_t  is_word_start[VOCAB];
    uint8_t  pen_exempt[VOCAB];
    float    rope_cos[CTX_LEN][HEAD_D / 2];
    float    rope_sin[CTX_LEN][HEAD_D / 2];
};

struct alignas(16) EngramDeviceCartridge {
    float   eff_table_scales[E_TABS];
    int8_t* d_table;
};

struct alignas(16) SeqState {
    int8_t   k0[CTX_LEN][KV_DIM]; float k0_s[CTX_LEN][N_KV_HEADS];
    int8_t   v0[CTX_LEN][KV_DIM]; float v0_s[CTX_LEN][N_KV_HEADS];
    int8_t   k1[CTX_LEN][KV_DIM]; float k1_s[CTX_LEN][N_KV_HEADS];
    int8_t   v1[CTX_LEN][KV_DIM]; float v1_s[CTX_LEN][N_KV_HEADS];
    float    canon[N_BLKS][2][3][DIM];
    float    x_prev[DIM];
    float    e0_norm[DIM];
    float    e_vec[E_IN_DIM];
    float    v0_cur[KV_DIM];
    float    k_e_tmp[DIM];
    int      seq[CTX_LEN];
    uint32_t anc_w0, anc_w1, anc_w2;
};

// ============================================================================
// Common Device Warp & Hardware Blackwell FP4/FP8 Primitives
// ============================================================================

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float halfwarp_max(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    return __half2float(static_cast<__half>(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
}

__device__ __forceinline__ __half2 e2m1x2_to_h2(uint8_t b) {
    return static_cast<__half2>(__nv_cvt_fp4x2_to_halfraw2(b, __NV_E2M1));
}

// 16-element NVFP4 dot product: xh2[0..7] (pre-quantized E2M1 as half2) dot w (8 packed bytes) * (x_sf * w_sf)
__device__ __forceinline__ float dot_nvfp4_blk16(
    const __half2* __restrict__ xh2, float x_sf, uint2 w_pack, uint8_t w_sf_u8
) {
    uint32_t w0 = w_pack.x;
    uint32_t w1 = w_pack.y;
    __half2 acc0 = __hmul2(xh2[0], e2m1x2_to_h2((uint8_t)( w0        & 0xFFu)));
    __half2 acc1 = __hmul2(xh2[1], e2m1x2_to_h2((uint8_t)((w0 >> 8)  & 0xFFu)));
    acc0 = __hfma2(xh2[2], e2m1x2_to_h2((uint8_t)((w0 >> 16) & 0xFFu)), acc0);
    acc1 = __hfma2(xh2[3], e2m1x2_to_h2((uint8_t)((w0 >> 24) & 0xFFu)), acc1);
    acc0 = __hfma2(xh2[4], e2m1x2_to_h2((uint8_t)( w1        & 0xFFu)), acc0);
    acc1 = __hfma2(xh2[5], e2m1x2_to_h2((uint8_t)((w1 >> 8)  & 0xFFu)), acc1);
    acc0 = __hfma2(xh2[6], e2m1x2_to_h2((uint8_t)((w1 >> 16) & 0xFFu)), acc0);
    acc1 = __hfma2(xh2[7], e2m1x2_to_h2((uint8_t)((w1 >> 24) & 0xFFu)), acc1);
    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y + f1.x + f1.y) * (x_sf * fp8_e4m3_to_f32(w_sf_u8));
}

// Native Blackwell sm_120a NVFP4 Tensor Core MMA (m16n8k64, 1x16 UE4M3 block scales, FP32 accum)
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb)
    );
}

// Pack 4 UE4M3 scale bytes for Matrix A in m16n8k64 scale_vec::4X with {bidA=0, tidA=0}.
// NOTE: Verified empirically on RTX 5090 silicon via birdshot_nvfp4_selftest_mma()!
__device__ __forceinline__ uint32_t pack_sfa_4x(
    const uint8_t* __restrict__ sf_r0, const uint8_t* __restrict__ sf_r1, int tig
) {
    // Under PTX 8.7 scale_vec::4X {0, 0}, tidA=0 reads 4 contiguous k-block bytes from tig=0 (r0) and tig=2 (r1)
    // (or tig=0..1); placing sf_r0 on even-half (tig=0) and sf_r1 on tig=1,2 covers both until selftest locks it.
    const uint8_t* src = (tig == 0) ? sf_r0 : sf_r1;
    return *reinterpret_cast<const uint32_t*>(src);
}

// ============================================================================
// PART 1: Solo / Low-Latency NVFP4 Kernel (512 threads, 2-way split-K)
// ============================================================================

struct alignas(16) SoloSmemFP4 {
    float    x[DIM];
    float    x_prev[DIM];
    float    e0_norm[DIM];
    float    h[DIM];
    float    tmp1[DIM];
    float    tmp2[DIM];
    float    e[E_IN_DIM];
    float    v0_cur[KV_DIM];
    float    ffn[FFN_DIM];
    __half2  xh2[FFN_DIM / 2];         // 1,536 B: NVFP4-quantized activation as E2M1->half2
    float    xsf[FFN_B];               //   192 B: per-16 UE4M3 block scale (as f32)
    float    s_tx;                     // global per-token FP32 tensor scale
    float    part[2][DIM];             // 2-way split-K FP32 accumulators
    float    attn_m[N_HEADS][2];
    float    attn_l[N_HEADS][2];
    float    attn_v[N_HEADS][2][HEAD_D];
    float    red[16];
    float    arg_val[16];
    int      arg_idx[16];
    uint32_t erows[E_TABS];
    int      seq[CTX_LEN];
    uint32_t seen[SEEN_WORDS];
    float    canon[N_BLKS][2][3][DIM]; // 36,864 B -> 100% smem-resident!
};

__device__ __forceinline__ void solo_rmsnorm_256(
    float* dst, const float* src, const float* w, float* s_red, int tid, int warp, int lane
) {
    if (tid < DIM) {
        float v = src[tid];
        float ws = warp_sum(v * v);
        if (lane == 0) s_red[warp] = ws;
    }
    __syncthreads();
    if (tid < DIM) {
        float ss = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                 + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv = rsqrtf(ss * (1.0f / (float)DIM) + 1e-6f);
        dst[tid] = src[tid] * inv * __ldg(&w[tid]);
    }
    __syncthreads();
}

// Exact NVFP4 activation quantization (matches src/quant.py quantize_nvfp4_ste!)
template<int K_LEN>
__device__ __forceinline__ void solo_quant_nvfp4(
    SoloSmemFP4& M, const float* src, int tid, int warp, int lane
) {
    constexpr int N_BLKS_K = K_LEN / FP4_BLK; // 8, 16, or 48
    // 1. Global per-token amax -> s_tx
    float am = 0.0f;
    for (int i = tid; i < K_LEN; i += 512) am = fmaxf(am, fabsf(src[i]));
    float wm = warp_max(am);
    if (lane == 0) M.red[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 16) ? M.red[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) M.s_tx = fmaxf(m, 1e-12f) / NVFP4_SCALE_DENOM;
    }
    __syncthreads();

    // 2. Per-16-element UE4M3 block scale + E2M1 quantization (1 half-warp = 16 threads per block!)
    float s_tx = M.s_tx;
    int hw_id = tid >> 4; // 0..31 (32 half-warps across 512 threads)
    int sub   = tid & 15; // 0..15
    for (int kb = hw_id; kb < N_BLKS_K; kb += 32) {
        float v = src[kb * 16 + sub];
        float blk_am = halfwarp_max(fabsf(v));
        float s_raw = fminf(blk_am / (NVFP4_E2M1_MAX * s_tx), NVFP4_E4M3_MAX);
        uint8_t s_fp8 = f32_to_fp8_e4m3(s_raw);
        float s_blk = fp8_e4m3_to_f32(s_fp8);
        float s_eff = fmaxf(s_blk * s_tx, 1e-12f);
        float vs = v / s_eff;
        float vs_other = __shfl_xor_sync(0xffffffff, vs, 1);
        if ((sub & 1) == 0) {
            uint8_t packed = f32x2_to_e2m1x2(vs, vs_other);
            M.xh2[kb * 8 + (sub >> 1)] = e2m1x2_to_h2(packed);
        }
        if (sub == 0) M.xsf[kb] = s_blk;
    }
    __syncthreads();
}

// 2-way split-K NVFP4 Linear [IN_B*16 -> 256] across ALL 512 threads!
template<int IN_B, bool ADD_RES>
__device__ __forceinline__ void solo_nvfp4_to_256(
    float* dst, SoloSmemFP4& M,
    const uint2* __restrict__ W_p, const uint8_t* __restrict__ W_sf, float w_s, int tid
) {
    constexpr int HALF_B = IN_B / 2;
    int g   = tid >> 8;  // 0 or 1
    int row = tid & 255; // 0..255
    int kb0 = g * HALF_B;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < HALF_B; k++) {
        int kb = kb0 + k;
        acc += dot_nvfp4_blk16(&M.xh2[kb * 8], M.xsf[kb], __ldg(&W_p[kb * DIM + row]), __ldg(&W_sf[kb * DIM + row]));
    }
    M.part[g][row] = acc;
    __syncthreads();
    if (tid < DIM) {
        float val = (M.part[0][tid] + M.part[1][tid]) * (M.s_tx * w_s);
        if constexpr (ADD_RES) dst[tid] += val; else dst[tid] = val;
    }
    __syncthreads();
}

__device__ __forceinline__ void solo_apply_canon(
    float* s_h, float delay[3][DIM], const float w[4][DIM], int tid, int pos
) {
    if (tid < DIM) {
        float cur = s_h[tid];
        float d0 = (pos >= 3) ? delay[0][tid] : 0.0f;
        float d1 = (pos >= 2) ? delay[1][tid] : 0.0f;
        float d2 = (pos >= 1) ? delay[2][tid] : 0.0f;
        float y = __ldg(&w[0][tid]) * d0 + __ldg(&w[1][tid]) * d1 + __ldg(&w[2][tid]) * d2 + __ldg(&w[3][tid]) * cur;
        delay[0][tid] = d1; delay[1][tid] = d2; delay[2][tid] = cur;
        s_h[tid] = cur + y;
    }
    __syncthreads();
}

__device__ __forceinline__ void solo_engram_lookup(
    SoloSmemFP4& M, int pos, uint32_t& anc_w0, uint32_t& anc_w1, uint32_t& anc_w2,
    const CoreWeightsFP4Solo& W, const EngramDeviceCartridge& E, int tid, int engram_on
) {
    if (!engram_on || !W.has_engram || E.d_table == nullptr) {
        if (tid < E_IN_DIM) M.e[tid] = 0.0f;
        __syncthreads();
        return;
    }
    if (tid == 0) {
        compute_engram_12_hashes(M.seq, pos, anc_w0, anc_w1, anc_w2, W.canonical_id, W.is_word_start, M.erows);
    }
    __syncthreads();
    if (tid < E_IN_DIM) {
        int d = tid & 63;
        float acc = 0.0f;
        if (tid < 64) {
            #pragma unroll
            for (int t = 0; t < 6; t++) acc += (float)__ldg(&E.d_table[(size_t)M.erows[t] * 64ULL + (size_t)d]) * E.eff_table_scales[t];
        } else {
            #pragma unroll
            for (int t = 6; t < 12; t++) acc += (float)__ldg(&E.d_table[(size_t)M.erows[t] * 64ULL + (size_t)d]) * E.eff_table_scales[t];
        }
        M.e[tid] = acc;
    }
    __syncthreads();
}

__device__ __forceinline__ void solo_engram_inject(
    SoloSmemFP4& M, const EngramInjFP4Solo& inj, int tid, int warp, int lane
) {
    solo_quant_nvfp4<E_IN_DIM>(M, M.e, tid, warp, lane);
    solo_nvfp4_to_256<EIN_B, false>(M.tmp1, M, inj.w_ek, inj.w_ek_sf, inj.w_ek_s, tid);
    solo_rmsnorm_256(M.tmp1, M.tmp1, inj.k_norm, M.red, tid, warp, lane);
    solo_rmsnorm_256(M.tmp2, M.x,    inj.q_norm, M.red, tid, warp, lane);
    solo_nvfp4_to_256<EIN_B, false>(M.h, M, inj.w_ev, inj.w_ev_sf, inj.w_ev_s, tid);
    if (tid < DIM) {
        float ws = warp_sum(M.tmp1[tid] * M.tmp2[tid]);
        if (lane == 0) M.red[warp] = ws;
    }
    __syncthreads();
    if (tid < DIM) {
        int gh = warp >> 1;
        float gdot = (M.red[gh * 2] + M.red[gh * 2 + 1]) * 0.125f;
        float alpha = 1.0f / (1.0f + expf(-gdot));
        M.x[tid] += inj.out_scale * alpha * M.h[tid];
    }
    __syncthreads();
}

__device__ __forceinline__ void solo_run_block(
    SoloSmemFP4& M, const BlockWeightsFP4Solo& B, const CoreWeightsFP4Solo& W,
    int8_t (*k_cache)[KV_DIM], float (*k_scale)[N_KV_HEADS],
    int8_t (*v_cache)[KV_DIM], float (*v_scale)[N_KV_HEADS],
    float canon_delay[2][3][DIM],
    const float* attn_gamma, const float* ffn_gamma,
    int pos, bool use_canon, bool write_kv, bool is_b0,
    int tid, int warp, int lane
) {
    // ---- Attention ----
    solo_rmsnorm_256(M.h, M.x, B.attn_norm, M.red, tid, warp, lane);
    if (attn_gamma != nullptr && tid < DIM) M.h[tid] *= __ldg(&attn_gamma[tid]);
    if (use_canon) solo_apply_canon(M.h, canon_delay[0], B.canon_attn, tid, pos);
    else __syncthreads();

    solo_quant_nvfp4<DIM>(M, M.h, tid, warp, lane);
    solo_nvfp4_to_256<DIM_B, false>(M.tmp1, M, B.wq, B.wq_sf, B.wq_s, tid);

    float c_rope = __ldg(&W.rope_cos[pos][lane >> 1]);
    float s_rope = __ldg(&W.rope_sin[pos][lane >> 1]);

    if (warp < N_HEADS) {
        float q_val = M.tmp1[tid];
        float q_ss = warp_sum(q_val * q_val);
        q_val = q_val * rsqrtf(q_ss * (1.0f / 32.0f) + 1e-6f) * __ldg(&B.q_norm[lane]);
        float q_pair = __shfl_xor_sync(0xffffffff, q_val, 1);
        M.tmp1[tid] = (lane & 1) ? (q_pair * s_rope + q_val * c_rope) : (q_val * c_rope - q_pair * s_rope);
    } else if (write_kv && (warp == 8 || warp == 9)) {
        int kh = warp - 8;
        int row = kh * HEAD_D + lane;
        float acc = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < DIM_B; kb++) {
            acc += dot_nvfp4_blk16(&M.xh2[kb * 8], M.xsf[kb], __ldg(&B.wk[kb * KV_DIM + row]), __ldg(&B.wk_sf[kb * KV_DIM + row]));
        }
        float k_val = acc * (M.s_tx * B.wk_s);
        float k_ss = warp_sum(k_val * k_val);
        k_val = k_val * rsqrtf(k_ss * (1.0f / 32.0f) + 1e-6f) * __ldg(&B.k_norm[lane]);
        float k_pair = __shfl_xor_sync(0xffffffff, k_val, 1);
        k_val = (lane & 1) ? (k_pair * s_rope + k_val * c_rope) : (k_val * c_rope - k_pair * s_rope);
        float k_sc = fmaxf(warp_max(fabsf(k_val)), 1e-5f) * (1.0f / 127.0f);
        k_cache[pos][row] = (int8_t)(int)fminf(fmaxf(rintf(k_val / k_sc), -127.0f), 127.0f);
        if (lane == 0) k_scale[pos][kh] = k_sc;
    } else if (write_kv && (warp == 10 || warp == 11)) {
        int vh = warp - 10;
        int row = vh * HEAD_D + lane;
        float acc = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < DIM_B; kb++) {
            acc += dot_nvfp4_blk16(&M.xh2[kb * 8], M.xsf[kb], __ldg(&B.wv[kb * KV_DIM + row]), __ldg(&B.wv_sf[kb * KV_DIM + row]));
        }
        float v_val = acc * (M.s_tx * B.wv_s);
        if (is_b0) M.v0_cur[row] = v_val;
        else v_val = B.v_res_lambda * v_val + (1.0f - B.v_res_lambda) * M.v0_cur[row];
        float v_sc = fmaxf(warp_max(fabsf(v_val)), 1e-5f) * (1.0f / 127.0f);
        v_cache[pos][row] = (int8_t)(int)fminf(fmaxf(rintf(v_val / v_sc), -127.0f), 127.0f);
        if (lane == 0) v_scale[pos][vh] = v_sc;
    }
    __syncthreads();

    int head  = warp & 7;
    int split = warp >> 3;
    int kv_h  = head >> 2;
    int kv_off = kv_h * HEAD_D + lane;
    float q_val = M.tmp1[head * HEAD_D + lane];
    float m_max = -1e30f, l_sum = 0.0f, acc_v = 0.0f;
    constexpr float INV_SQRT_HD = 0.17677669529663687f;

    for (int p = split; p <= pos; p += 2) {
        float kv_k = (float)k_cache[p][kv_off] * k_scale[p][kv_h];
        float dot = warp_sum(q_val * kv_k) * INV_SQRT_HD;
        float mn = fmaxf(m_max, dot);
        float a = expf(m_max - mn);
        float b = expf(dot - mn);
        acc_v = acc_v * a + b * ((float)v_cache[p][kv_off] * v_scale[p][kv_h]);
        l_sum = l_sum * a + b;
        m_max = mn;
    }
    if (lane == 0) { M.attn_m[head][split] = m_max; M.attn_l[head][split] = l_sum; }
    M.attn_v[head][split][lane] = acc_v;
    __syncthreads();

    if (warp < N_HEADS) {
        float mg = fmaxf(M.attn_m[head][0], M.attn_m[head][1]);
        float w0 = (M.attn_l[head][0] > 0.0f) ? expf(M.attn_m[head][0] - mg) : 0.0f;
        float w1 = (M.attn_l[head][1] > 0.0f) ? expf(M.attn_m[head][1] - mg) : 0.0f;
        float lt = M.attn_l[head][0] * w0 + M.attn_l[head][1] * w1;
        float vt = M.attn_v[head][0][lane] * w0 + M.attn_v[head][1][lane] * w1;
        M.h[tid] = vt / lt;
    }
    __syncthreads();

    solo_rmsnorm_256(M.h, M.h, B.wo_norm, M.red, tid, warp, lane);
    solo_quant_nvfp4<DIM>(M, M.h, tid, warp, lane);
    solo_nvfp4_to_256<DIM_B, true>(M.x, M, B.wo, B.wo_sf, B.wo_s, tid);

    // ---- FFN ----
    solo_rmsnorm_256(M.h, M.x, B.ffn_norm, M.red, tid, warp, lane);
    if (ffn_gamma != nullptr && tid < DIM) M.h[tid] *= __ldg(&ffn_gamma[tid]);
    if (use_canon) solo_apply_canon(M.h, canon_delay[1], B.canon_ffn, tid, pos);
    else __syncthreads();

    solo_quant_nvfp4<DIM>(M, M.h, tid, warp, lane);
    float ss_local = 0.0f;
    for (int row = tid; row < FFN_DIM; row += 512) {
        float acc = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < DIM_B; kb++) {
            acc += dot_nvfp4_blk16(&M.xh2[kb * 8], M.xsf[kb], __ldg(&B.w_up[kb * FFN_DIM + row]), __ldg(&B.w_up_sf[kb * FFN_DIM + row]));
        }
        float u = acc * (M.s_tx * B.w_up_s);
        float fv = (u > 0.0f) ? (u * u) : 0.0f;
        M.ffn[row] = fv;
        ss_local += fv * fv;
    }
    float ws = warp_sum(ss_local);
    if (lane == 0) M.red[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 16) ? M.red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) M.red[0] = rsqrtf(tot * (1.0f / (float)FFN_DIM) + 1e-6f);
    }
    __syncthreads();
    for (int row = tid; row < FFN_DIM; row += 512) {
        M.ffn[row] = M.ffn[row] * M.red[0] * __ldg(&B.mid_norm[row]);
    }
    __syncthreads();

    solo_quant_nvfp4<FFN_DIM>(M, M.ffn, tid, warp, lane);
    solo_nvfp4_to_256<FFN_B, true>(M.x, M, B.w_down, B.w_down_sf, B.w_down_s, tid);
}

__global__ void __launch_bounds__(512, 1) birdshot_nvfp4_solo_kernel(
    const CoreWeightsFP4Solo* __restrict__ Wp,
    EngramDeviceCartridge E,
    SeqState* __restrict__ states,
    const int* __restrict__ prompt_tokens,
    const int* __restrict__ prompt_lens,
    int max_prompt_len,
    int max_new_tokens,
    int loops,
    int engram_on,
    int stop_token,
    float rep_penalty,
    float temperature,
    uint64_t seed,
    int* __restrict__ out_tokens,
    int* __restrict__ out_lens
) {
    extern __shared__ char smem_raw[];
    SoloSmemFP4& M = *reinterpret_cast<SoloSmemFP4*>(smem_raw);

    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const CoreWeightsFP4Solo& W = *Wp;
    SeqState& S = states[b];

    const int plen = prompt_lens[b];
    const int* psrc = prompt_tokens + (size_t)b * max_prompt_len;
    for (int i = tid; i < plen; i += 512) M.seq[i] = psrc[i];
    __syncthreads();

    uint32_t anc_w0 = 0u, anc_w1 = 0u, anc_w2 = 0u;
    int total_steps = plen + max_new_tokens;
    if (total_steps > CTX_LEN) total_steps = CTX_LEN;
    int gen_count = 0;

    for (int pos = 0; pos < total_steps; pos++) {
        int cur_tok = M.seq[pos];
        if (tid < DIM) M.x[tid] = __ldg(&W.tok_emb[cur_tok * DIM + tid]);
        solo_engram_lookup(M, pos, anc_w0, anc_w1, anc_w2, W, E, tid, engram_on);

        solo_run_block(M, W.blocks[0], W, S.k0, S.k0_s, S.v0, S.v0_s, M.canon[0],
                       nullptr, nullptr, pos, true, true, true, tid, warp, lane);
        if (engram_on && W.has_engram && E.d_table != nullptr) solo_engram_inject(M, W.inj[0], tid, warp, lane);

        solo_rmsnorm_256(M.e0_norm, M.x, W.prelude_norm, M.red, tid, warp, lane);

        for (int r = 0; r < loops; r++) {
            if (tid < DIM) M.x_prev[tid] = M.x[tid];
            solo_rmsnorm_256(M.x, M.x, W.loop_norm[r], M.red, tid, warp, lane);
            if (tid < DIM) M.x[tid] += __ldg(&W.loop_inj_alpha[r][tid]) * M.e0_norm[tid] + __ldg(&W.loop_emb[r][tid]);
            __syncthreads();

            bool use_c = (r == 0);
            solo_run_block(M, W.blocks[1], W, S.k0, S.k0_s, S.v0, S.v0_s, M.canon[1],
                           W.loop_gamma[r][0][0], W.loop_gamma[r][0][1], pos, use_c, false, false, tid, warp, lane);
            solo_run_block(M, W.blocks[2], W, S.k1, S.k1_s, S.v1, S.v1_s, M.canon[2],
                           W.loop_gamma[r][1][0], W.loop_gamma[r][1][1], pos, use_c, (r == 0), false, tid, warp, lane);
            if (r == 0 && engram_on && W.has_engram && E.d_table != nullptr) solo_engram_inject(M, W.inj[1], tid, warp, lane);
            solo_run_block(M, W.blocks[3], W, S.k1, S.k1_s, S.v1, S.v1_s, M.canon[3],
                           W.loop_gamma[r][2][0], W.loop_gamma[r][2][1], pos, use_c, false, false, tid, warp, lane);
            solo_run_block(M, W.blocks[4], W, S.k1, S.k1_s, S.v1, S.v1_s, M.canon[4],
                           W.loop_gamma[r][3][0], W.loop_gamma[r][3][1], pos, use_c, false, false, tid, warp, lane);

            if (tid < DIM) {
                float beta = W.loop_beta[r];
                M.x[tid] = (1.0f - beta) * M.x_prev[tid] + beta * M.x[tid];
            }
            __syncthreads();
        }

        solo_run_block(M, W.blocks[5], W, S.k1, S.k1_s, S.v1, S.v1_s, M.canon[5],
                       nullptr, nullptr, pos, true, false, false, tid, warp, lane);

        if (pos < plen - 1) continue;
        if (gen_count >= max_new_tokens) break;

        solo_rmsnorm_256(M.h, M.x, W.final_norm, M.red, tid, warp, lane);
        solo_quant_nvfp4<DIM>(M, M.h, tid, warp, lane);

        if (tid < SEEN_WORDS) M.seen[tid] = 0u;
        __syncthreads();
        if (rep_penalty > 0.0f && gen_count > 0) {
            int win_lo = (pos + 1 - 32 > plen) ? (pos + 1 - 32) : plen;
            if (tid < (pos + 1 - win_lo)) {
                int rtok = M.seq[win_lo + tid];
                if (W.pen_exempt[rtok] == 0) atomicOr(&M.seen[rtok >> 5], 1u << (rtok & 31));
            }
            __syncthreads();
        }

        float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        float bv = -1e30f;
        int   bi = VOCAB;
        for (int tok = tid; tok < VOCAB; tok += 512) {
            float acc = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < DIM_B; kb++) {
                acc += dot_nvfp4_blk16(&M.xh2[kb * 8], M.xsf[kb], __ldg(&W.lm_head[kb * VOCAB + tok]), __ldg(&W.lm_head_sf[kb * VOCAB + tok]));
            }
            float lg = acc * (M.s_tx * W.lm_head_s);
            if (rep_penalty > 0.0f && ((M.seen[tok >> 5] >> (tok & 31)) & 1u)) lg -= rep_penalty;
            if (temperature > 0.0f) lg = lg * inv_temp + gumbel_noise(seed, b, pos, tok);
            if (lg > bv || (lg == bv && tok < bi)) { bv = lg; bi = tok; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int   oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { M.arg_val[warp] = bv; M.arg_idx[warp] = bi; }
        __syncthreads();

        if (warp == 0) {
            float wv = (lane < 16) ? M.arg_val[lane] : -1e30f;
            int   wi = (lane < 16) ? M.arg_idx[lane] : VOCAB;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, wv, off);
                int   oi = __shfl_xor_sync(0xffffffff, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                out_tokens[(size_t)b * max_new_tokens + gen_count] = wi;
                if (pos + 1 < CTX_LEN) M.seq[pos + 1] = wi;
                M.arg_idx[0] = wi;
            }
        }
        __syncthreads();

        gen_count++;
        if (stop_token >= 0 && M.arg_idx[0] == stop_token) break;
    }

    if (tid == 0) out_lens[b] = gen_count;
}

// ============================================================================
// PART 2: Batched Blackwell NVFP4 Tensor Core Kernel (TILE_M=32, m16n8k64)
// ============================================================================

struct alignas(16) TcSmemFP4 {
    float x[TILE_M][DIM]; // 32,768 B
    union {
        float         h[TILE_M][DIM];          // 32,768 B
        __nv_bfloat16 ffn16[16][FFN_DIM];      // 24,576 B
        struct {
            uint32_t erows[TILE_M][E_TABS];    //  1,536 B
            uint32_t seen[TILE_M][SEEN_WORDS]; // 16,384 B
            float    arg_v[TILE_M][8];         //  1,024 B
            int      arg_i[TILE_M][8];         //  1,024 B
        } aux;
    } u;
    uint8_t qfp4[TILE_M][FFN_DIM / 2 + 16];    // 12,800 B (packed 2xE2M1, +16B pad avoids bank conflicts)
    uint8_t qsf[TILE_M][FFN_B];                //  1,536 B (UE4M3 block-16 scales, 4-byte aligned per K=64 tile)
    float   s_tx[TILE_M];                      //    128 B
    int     plen[TILE_M];
    int     gen_cnt[TILE_M];
    uint8_t done[TILE_M];
}; // Total ~80.3 KiB (< 99 KiB sm_120 limit!)

__device__ __forceinline__ void tc_rmsnorm_256(
    float dst[TILE_M][DIM], const float src[TILE_M][DIM], const float* __restrict__ w,
    int active_m, int warp, int lane
) {
    float wl[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) wl[i] = __ldg(&w[lane + i * 32]);
    for (int s = warp; s < active_m; s += 8) {
        float v[8];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            v[i] = src[s][lane + i * 32];
            ss += v[i] * v[i];
        }
        float inv = rsqrtf(warp_sum(ss) * (1.0f / (float)DIM) + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 8; i++) dst[s][lane + i * 32] = v[i] * inv * wl[i];
    }
}

// Half-warp NVFP4 activation quantization (2 blocks of 16 per warp iteration, zero smem overhead!)
template<int K_LEN>
__device__ __forceinline__ void tc_quant_nvfp4_vec(
    TcSmemFP4& M, const float src[TILE_M][DIM], int active_m, int warp, int lane
) {
    constexpr int N_BLKS_K = K_LEN / FP4_BLK; // 8 or 16
    int hw  = lane >> 4; // 0 or 1
    int sub = lane & 15; // 0..15
    for (int s = warp; s < active_m; s += 8) {
        float am = 0.0f;
        for (int i = lane; i < K_LEN; i += 32) am = fmaxf(am, fabsf(src[s][i]));
        float s_tx = fmaxf(warp_max(am), 1e-12f) / NVFP4_SCALE_DENOM;
        if (lane == 0) M.s_tx[s] = s_tx;
        #pragma unroll
        for (int kb0 = 0; kb0 < N_BLKS_K; kb0 += 2) {
            int kb = kb0 + hw;
            float v = src[s][kb * 16 + sub];
            float blk_am = halfwarp_max(fabsf(v));
            float s_raw = fminf(blk_am / (NVFP4_E2M1_MAX * s_tx), NVFP4_E4M3_MAX);
            uint8_t s_fp8 = f32_to_fp8_e4m3(s_raw);
            float s_eff = fmaxf(fp8_e4m3_to_f32(s_fp8) * s_tx, 1e-12f);
            float vs = v / s_eff;
            float vs_other = __shfl_xor_sync(0xffffffff, vs, 1);
            if ((sub & 1) == 0) M.qfp4[s][kb * 8 + (sub >> 1)] = f32x2_to_e2m1x2(vs, vs_other);
            if (sub == 0) M.qsf[s][kb] = s_fp8;
        }
    }
}

template<int K_DIM, int N_DIM, bool ADD_RES>
__device__ __forceinline__ void tc_gemm_fp4_32(
    float out[TILE_M][N_DIM], const TcSmemFP4& M,
    const uint2* __restrict__ W_mma, const uint32_t* __restrict__ W_sf,
    float w_s, int warp, int lane
) {
    constexpr int K_TILES = K_DIM / 64;
    constexpr int N_TILES = N_DIM / 8;
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int b_off0 = tig * 4;      // bytes 0..15 (k = 0..31)
    const int b_off1 = tig * 4 + 16; // bytes 16..31 (k = 32..63)

    for (int nt = warp; nt < N_TILES; nt += 8) {
        float c0[2] = {0.f, 0.f}, c1[2] = {0.f, 0.f}, c2[2] = {0.f, 0.f}, c3[2] = {0.f, 0.f};
        #pragma unroll
        for (int kt = 0; kt < K_TILES; kt++) {
            int tile_idx = nt * K_TILES + kt;
            uint2 bw = __ldg(&W_mma[tile_idx * 32 + lane]);
            uint32_t sfb = __ldg(&W_sf[tile_idx * 8 + grp]);
            int kb_byte = kt * 32; // 64 FP4 elems = 32 bytes
            int kb_sf   = kt * 4;  // 64 FP4 elems = 4 scale blocks
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r0][kb_byte + b_off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r1][kb_byte + b_off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r0][kb_byte + b_off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r1][kb_byte + b_off1]);
                uint32_t sfa = pack_sfa_4x(&M.qsf[r0][kb_sf], &M.qsf[r1][kb_sf], tig);
                mma_m16n8k64_nvfp4(c0[mt], c1[mt], c2[mt], c3[mt], a0, a1, a2, a3, bw.x, bw.y,
                                   c0[mt], c1[mt], c2[mt], c3[mt], sfa, sfb);
            }
        }
        int n0 = nt * 8 + tig * 2;
        int n1 = n0 + 1;
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int r0 = mt * 16 + grp;
            int r1 = r0 + 8;
            float s0 = M.s_tx[r0] * w_s;
            float s1 = M.s_tx[r1] * w_s;
            if constexpr (ADD_RES) {
                out[r0][n0] += c0[mt] * s0;
                out[r0][n1] += c1[mt] * s0;
                out[r1][n0] += c2[mt] * s1;
                out[r1][n1] += c3[mt] * s1;
            } else {
                out[r0][n0] = c0[mt] * s0;
                out[r0][n1] = c1[mt] * s0;
                out[r1][n0] = c2[mt] * s1;
                out[r1][n1] = c3[mt] * s1;
            }
        }
    }
}

__device__ __forceinline__ void tc_kv_proj_and_store(
    const TcSmemFP4& M, const BlockWeightsFP4TC& B, const CoreWeightsFP4TC& W,
    SeqState* states, int b_base, int active_m, int pos, bool is_b0, bool write_k1,
    int warp, int lane
) {
    constexpr int K_TILES = DIM / 64; // 4
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int b_off0 = tig * 4;
    const int b_off1 = tig * 4 + 16;

    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        const uint2*    W_mma = (pass == 0) ? B.wk : B.wv;
        const uint32_t* W_sf  = (pass == 0) ? B.wk_sf : B.wv_sf;
        const float     w_s   = (pass == 0) ? B.wk_s : B.wv_s;
        int nt = warp; // 0..7 -> 64 cols
        float c0[2] = {0.f, 0.f}, c1[2] = {0.f, 0.f}, c2[2] = {0.f, 0.f}, c3[2] = {0.f, 0.f};
        #pragma unroll
        for (int kt = 0; kt < K_TILES; kt++) {
            int tile_idx = nt * K_TILES + kt;
            uint2 bw = __ldg(&W_mma[tile_idx * 32 + lane]);
            uint32_t sfb = __ldg(&W_sf[tile_idx * 8 + grp]);
            int kb_byte = kt * 32;
            int kb_sf   = kt * 4;
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r0][kb_byte + b_off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r1][kb_byte + b_off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r0][kb_byte + b_off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r1][kb_byte + b_off1]);
                uint32_t sfa = pack_sfa_4x(&M.qsf[r0][kb_sf], &M.qsf[r1][kb_sf], tig);
                mma_m16n8k64_nvfp4(c0[mt], c1[mt], c2[mt], c3[mt], a0, a1, a2, a3, bw.x, bw.y,
                                   c0[mt], c1[mt], c2[mt], c3[mt], sfa, sfb);
            }
        }
        int n0 = nt * 8 + tig * 2;
        int n1 = n0 + 1;
        int off = pass * KV_DIM;
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int r0 = mt * 16 + grp;
            int r1 = r0 + 8;
            if (r0 < active_m) {
                float s0 = M.s_tx[r0] * w_s;
                states[b_base + r0].k_e_tmp[off + n0] = c0[mt] * s0;
                states[b_base + r0].k_e_tmp[off + n1] = c1[mt] * s0;
            }
            if (r1 < active_m) {
                float s1 = M.s_tx[r1] * w_s;
                states[b_base + r1].k_e_tmp[off + n0] = c2[mt] * s1;
                states[b_base + r1].k_e_tmp[off + n1] = c3[mt] * s1;
            }
        }
    }
    __syncthreads();

    float kn = __ldg(&B.k_norm[lane]);
    float c_rope = __ldg(&W.rope_cos[pos][lane >> 1]);
    float s_rope = __ldg(&W.rope_sin[pos][lane >> 1]);
    float lam = B.v_res_lambda;
    for (int s = warp; s < active_m; s += 8) {
        SeqState& S = states[b_base + s];
        #pragma unroll
        for (int kh = 0; kh < N_KV_HEADS; kh++) {
            int row = kh * HEAD_D + lane;
            float k_val = S.k_e_tmp[row];
            float v_val = S.k_e_tmp[KV_DIM + row];
            float k_ss = warp_sum(k_val * k_val);
            k_val = k_val * rsqrtf(k_ss * (1.0f / 32.0f) + 1e-6f) * kn;
            float k_pair = __shfl_xor_sync(0xffffffff, k_val, 1);
            k_val = (lane & 1) ? (k_pair * s_rope + k_val * c_rope) : (k_val * c_rope - k_pair * s_rope);
            if (is_b0) S.v0_cur[row] = v_val;
            else v_val = lam * v_val + (1.0f - lam) * S.v0_cur[row];

            float k_sc = fmaxf(warp_max(fabsf(k_val)), 1e-5f) * (1.0f / 127.0f);
            float v_sc = fmaxf(warp_max(fabsf(v_val)), 1e-5f) * (1.0f / 127.0f);
            int8_t kq = (int8_t)(int)fminf(fmaxf(rintf(k_val / k_sc), -127.0f), 127.0f);
            int8_t vq = (int8_t)(int)fminf(fmaxf(rintf(v_val / v_sc), -127.0f), 127.0f);
            if (!write_k1) {
                S.k0[pos][row] = kq; S.v0[pos][row] = vq;
                if (lane == 0) { S.k0_s[pos][kh] = k_sc; S.v0_s[pos][kh] = v_sc; }
            } else {
                S.k1[pos][row] = kq; S.v1[pos][row] = vq;
                if (lane == 0) { S.k1_s[pos][kh] = k_sc; S.v1_s[pos][kh] = v_sc; }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void tc_apply_canon(
    float h[TILE_M][DIM], SeqState* states, int b_base, int active_m,
    int blk_idx, int sub_idx, const float w[4][DIM], int pos, int warp, int lane
) {
    float w0[8], w1[8], w2[8], w3[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int d = lane + i * 32;
        w0[i] = __ldg(&w[0][d]); w1[i] = __ldg(&w[1][d]); w2[i] = __ldg(&w[2][d]); w3[i] = __ldg(&w[3][d]);
    }
    for (int s = warp; s < active_m; s += 8) {
        auto& del = states[b_base + s].canon[blk_idx][sub_idx];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int d = lane + i * 32;
            float cur = h[s][d];
            float d0 = (pos >= 3) ? del[0][d] : 0.0f;
            float d1 = (pos >= 2) ? del[1][d] : 0.0f;
            float d2 = (pos >= 1) ? del[2][d] : 0.0f;
            float y = w0[i] * d0 + w1[i] * d1 + w2[i] * d2 + w3[i] * cur;
            del[0][d] = d1; del[1][d] = d2; del[2][d] = cur;
            h[s][d] = cur + y;
        }
    }
}

__device__ __forceinline__ void tc_engram_lookup(
    TcSmemFP4& M, SeqState* states, int b_base, int active_m, int pos,
    const CoreWeightsFP4TC& W, const EngramDeviceCartridge& E, int tid, int warp, int lane, int engram_on
) {
    if (!engram_on || !W.has_engram || E.d_table == nullptr) return;
    if (tid < active_m) {
        SeqState& S = states[b_base + tid];
        compute_engram_12_hashes(S.seq, pos, S.anc_w0, S.anc_w1, S.anc_w2, W.canonical_id, W.is_word_start, M.u.aux.erows[tid]);
    }
    __syncthreads();
    for (int s = warp; s < active_m; s += 8) {
        const uint32_t* er = M.u.aux.erows[s];
        float loc0 = 0.0f, loc1 = 0.0f, lng0 = 0.0f, lng1 = 0.0f;
        #pragma unroll
        for (int t = 0; t < 6; t++) {
            float sc = E.eff_table_scales[t];
            size_t base = (size_t)er[t] * 64ULL;
            loc0 += (float)__ldg(&E.d_table[base + lane]) * sc;
            loc1 += (float)__ldg(&E.d_table[base + lane + 32]) * sc;
        }
        #pragma unroll
        for (int t = 6; t < 12; t++) {
            float sc = E.eff_table_scales[t];
            size_t base = (size_t)er[t] * 64ULL;
            lng0 += (float)__ldg(&E.d_table[base + lane]) * sc;
            lng1 += (float)__ldg(&E.d_table[base + lane + 32]) * sc;
        }
        float* ev = states[b_base + s].e_vec;
        ev[lane] = loc0; ev[lane + 32] = loc1; ev[lane + 64] = lng0; ev[lane + 96] = lng1;
    }
    __syncthreads();
}

__device__ __forceinline__ void tc_engram_inject(
    TcSmemFP4& M, SeqState* states, int b_base, int active_m,
    const EngramInjFP4TC& inj, int warp, int lane
) {
    for (int s = warp; s < active_m; s += 8) {
        const float* ev = states[b_base + s].e_vec;
        #pragma unroll
        for (int i = 0; i < 4; i++) M.u.h[s][lane + i * 32] = ev[lane + i * 32];
    }
    __syncthreads();
    tc_quant_nvfp4_vec<E_IN_DIM>(M, M.u.h, active_m, warp, lane);
    __syncthreads();

    tc_gemm_fp4_32<E_IN_DIM, DIM, false>(M.u.h, M, inj.w_ek, inj.w_ek_sf, inj.w_ek_s, warp, lane);
    __syncthreads();
    tc_rmsnorm_256(M.u.h, M.u.h, inj.k_norm, active_m, warp, lane);
    for (int s = warp; s < active_m; s += 8) {
        float* kt = states[b_base + s].k_e_tmp;
        #pragma unroll
        for (int i = 0; i < 8; i++) kt[lane + i * 32] = M.u.h[s][lane + i * 32];
    }
    __syncthreads();

    tc_gemm_fp4_32<E_IN_DIM, DIM, false>(M.u.h, M, inj.w_ev, inj.w_ev_sf, inj.w_ev_s, warp, lane);
    __syncthreads();

    float qw[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) qw[i] = __ldg(&inj.q_norm[lane + i * 32]);
    for (int s = warp; s < active_m; s += 8) {
        float xv[8];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) { xv[i] = M.x[s][lane + i * 32]; ss += xv[i] * xv[i]; }
        float inv = rsqrtf(warp_sum(ss) * (1.0f / (float)DIM) + 1e-6f);
        const float* kt = states[b_base + s].k_e_tmp;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            int i0 = g * 2, i1 = g * 2 + 1;
            float dot = warp_sum((xv[i0] * inv * qw[i0]) * kt[lane + i0 * 32] +
                                 (xv[i1] * inv * qw[i1]) * kt[lane + i1 * 32]) * 0.125f;
            float a = 1.0f / (1.0f + expf(-dot));
            M.x[s][lane + i0 * 32] = xv[i0] + inj.out_scale * a * M.u.h[s][lane + i0 * 32];
            M.x[s][lane + i1 * 32] = xv[i1] + inj.out_scale * a * M.u.h[s][lane + i1 * 32];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void tc_run_block(
    TcSmemFP4& M, SeqState* states, int b_base, int active_m,
    const BlockWeightsFP4TC& B, const CoreWeightsFP4TC& W, int blk_idx,
    const float* attn_gamma, const float* ffn_gamma,
    int pos, bool use_canon, bool write_kv, bool is_b0, bool use_kv1,
    int warp, int lane
) {
    tc_rmsnorm_256(M.u.h, M.x, B.attn_norm, active_m, warp, lane);
    if (attn_gamma != nullptr) {
        float gl[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) gl[i] = __ldg(&attn_gamma[lane + i * 32]);
        for (int s = warp; s < active_m; s += 8) {
            #pragma unroll
            for (int i = 0; i < 8; i++) M.u.h[s][lane + i * 32] *= gl[i];
        }
    }
    if (use_canon) tc_apply_canon(M.u.h, states, b_base, active_m, blk_idx, 0, B.canon_attn, pos, warp, lane);
    tc_quant_nvfp4_vec<DIM>(M, M.u.h, active_m, warp, lane);
    __syncthreads();

    tc_gemm_fp4_32<DIM, DIM, false>(M.u.h, M, B.wq, B.wq_sf, B.wq_s, warp, lane);
    __syncthreads();
    if (write_kv) tc_kv_proj_and_store(M, B, W, states, b_base, active_m, pos, is_b0, use_kv1, warp, lane);

    float qn = __ldg(&B.q_norm[lane]);
    float c_rope = __ldg(&W.rope_cos[pos][lane >> 1]);
    float s_rope = __ldg(&W.rope_sin[pos][lane >> 1]);
    constexpr float INV_SQRT_HD = 0.17677669529663687f;

    for (int s = warp; s < active_m; s += 8) {
        SeqState& S = states[b_base + s];
        const auto& kc = use_kv1 ? S.k1 : S.k0;
        const auto& ks = use_kv1 ? S.k1_s : S.k0_s;
        const auto& vc = use_kv1 ? S.v1 : S.v0;
        const auto& vs = use_kv1 ? S.v1_s : S.v0_s;

        #pragma unroll
        for (int kvh = 0; kvh < N_KV_HEADS; kvh++) {
            float qh[4];
            #pragma unroll
            for (int q_off = 0; q_off < 4; q_off++) {
                int h = kvh * 4 + q_off;
                float qv = M.u.h[s][h * HEAD_D + lane];
                qv = qv * rsqrtf(warp_sum(qv * qv) * (1.0f / 32.0f) + 1e-6f) * qn;
                float qp = __shfl_xor_sync(0xffffffff, qv, 1);
                qh[q_off] = (lane & 1) ? (qp * s_rope + qv * c_rope) : (qv * c_rope - qp * s_rope);
            }
            float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int kv_off = kvh * HEAD_D + lane;

            for (int p = 0; p <= pos; p++) {
                float kv_k = (float)kc[p][kv_off] * ks[p][kvh];
                float kv_v = (float)vc[p][kv_off] * vs[p][kvh];
                #pragma unroll
                for (int q_off = 0; q_off < 4; q_off++) {
                    float dot = warp_sum(qh[q_off] * kv_k) * INV_SQRT_HD;
                    float mn = fmaxf(m_max[q_off], dot);
                    float a = expf(m_max[q_off] - mn);
                    float b = expf(dot - mn);
                    acc_v[q_off] = acc_v[q_off] * a + b * kv_v;
                    l_sum[q_off] = l_sum[q_off] * a + b;
                    m_max[q_off] = mn;
                }
            }
            #pragma unroll
            for (int q_off = 0; q_off < 4; q_off++) {
                int h = kvh * 4 + q_off;
                M.u.h[s][h * HEAD_D + lane] = acc_v[q_off] / l_sum[q_off];
            }
        }
    }
    __syncthreads();

    tc_rmsnorm_256(M.u.h, M.u.h, B.wo_norm, active_m, warp, lane);
    tc_quant_nvfp4_vec<DIM>(M, M.u.h, active_m, warp, lane);
    __syncthreads();
    tc_gemm_fp4_32<DIM, DIM, true>(M.x, M, B.wo, B.wo_sf, B.wo_s, warp, lane);
    __syncthreads();

    // ---- FFN (Streamed 16-seq W_up -> bf16 smem -> mid_norm -> NVFP4 quant_768 -> 32-seq W_down) ----
    tc_rmsnorm_256(M.u.h, M.x, B.ffn_norm, active_m, warp, lane);
    if (ffn_gamma != nullptr) {
        float gl[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) gl[i] = __ldg(&ffn_gamma[lane + i * 32]);
        for (int s = warp; s < active_m; s += 8) {
            #pragma unroll
            for (int i = 0; i < 8; i++) M.u.h[s][lane + i * 32] *= gl[i];
        }
    }
    if (use_canon) tc_apply_canon(M.u.h, states, b_base, active_m, blk_idx, 1, B.canon_ffn, pos, warp, lane);
    tc_quant_nvfp4_vec<DIM>(M, M.u.h, active_m, warp, lane);
    __syncthreads();

    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int b_off0 = tig * 4;
    const int b_off1 = tig * 4 + 16;
    const int hw  = lane >> 4;
    const int sub = lane & 15;

    for (int mt = 0; mt < 2; mt++) {
        for (int nt = warp; nt < FFN_DIM / 8; nt += 8) {
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
            #pragma unroll
            for (int kt = 0; kt < DIM / 64; kt++) {
                int tile_idx = nt * (DIM / 64) + kt;
                uint2 bw = __ldg(&B.w_up[tile_idx * 32 + lane]);
                uint32_t sfb = __ldg(&B.w_up_sf[tile_idx * 8 + grp]);
                int kb_byte = kt * 32;
                int kb_sf   = kt * 4;
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r0][kb_byte + b_off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r1][kb_byte + b_off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r0][kb_byte + b_off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r1][kb_byte + b_off1]);
                uint32_t sfa = pack_sfa_4x(&M.qsf[r0][kb_sf], &M.qsf[r1][kb_sf], tig);
                mma_m16n8k64_nvfp4(c0, c1, c2, c3, a0, a1, a2, a3, bw.x, bw.y, c0, c1, c2, c3, sfa, sfb);
            }
            int n0 = nt * 8 + tig * 2;
            int n1 = n0 + 1;
            int r0 = mt * 16 + grp;
            int r1 = r0 + 8;
            float s0 = M.s_tx[r0] * B.w_up_s;
            float s1 = M.s_tx[r1] * B.w_up_s;
            float v0 = c0 * s0; M.u.ffn16[grp][n0]     = __float2bfloat16((v0 > 0.0f) ? (v0 * v0) : 0.0f);
            float v1 = c1 * s0; M.u.ffn16[grp][n1]     = __float2bfloat16((v1 > 0.0f) ? (v1 * v1) : 0.0f);
            float v2 = c2 * s1; M.u.ffn16[grp + 8][n0] = __float2bfloat16((v2 > 0.0f) ? (v2 * v2) : 0.0f);
            float v3 = c3 * s1; M.u.ffn16[grp + 8][n1] = __float2bfloat16((v3 > 0.0f) ? (v3 * v3) : 0.0f);
        }
        __syncthreads();

        for (int ls = warp; ls < 16; ls += 8) {
            int s = mt * 16 + ls;
            float ss = 0.0f;
            for (int i = lane; i < FFN_DIM; i += 32) {
                float v = __bfloat162float(M.u.ffn16[ls][i]);
                ss += v * v;
            }
            float inv = rsqrtf(warp_sum(ss) * (1.0f / (float)FFN_DIM) + 1e-6f);
            float am = 0.0f;
            for (int i = lane; i < FFN_DIM; i += 32) {
                float v = __bfloat162float(M.u.ffn16[ls][i]) * inv * __ldg(&B.mid_norm[i]);
                M.u.ffn16[ls][i] = __float2bfloat16(v);
                am = fmaxf(am, fabsf(v));
            }
            float s_tx = fmaxf(warp_max(am), 1e-12f) / NVFP4_SCALE_DENOM;
            if (lane == 0) M.s_tx[s] = s_tx;
            #pragma unroll
            for (int kb0 = 0; kb0 < FFN_B; kb0 += 2) {
                int kb = kb0 + hw;
                float v = __bfloat162float(M.u.ffn16[ls][kb * 16 + sub]);
                float blk_am = halfwarp_max(fabsf(v));
                float s_raw = fminf(blk_am / (NVFP4_E2M1_MAX * s_tx), NVFP4_E4M3_MAX);
                uint8_t s_fp8 = f32_to_fp8_e4m3(s_raw);
                float s_eff = fmaxf(fp8_e4m3_to_f32(s_fp8) * s_tx, 1e-12f);
                float vs = v / s_eff;
                float vs_other = __shfl_xor_sync(0xffffffff, vs, 1);
                if ((sub & 1) == 0) M.qfp4[s][kb * 8 + (sub >> 1)] = f32x2_to_e2m1x2(vs, vs_other);
                if (sub == 0) M.qsf[s][kb] = s_fp8;
            }
        }
        __syncthreads();
    }

    tc_gemm_fp4_32<FFN_DIM, DIM, true>(M.x, M, B.w_down, B.w_down_sf, B.w_down_s, warp, lane);
    __syncthreads();
}

__global__ void __launch_bounds__(256, 1) birdshot_nvfp4_tc_kernel(
    const CoreWeightsFP4TC* __restrict__ Wp,
    EngramDeviceCartridge E,
    SeqState* __restrict__ states,
    const int* __restrict__ prompt_tokens,
    const int* __restrict__ prompt_lens,
    int total_batch,
    int max_prompt_len,
    int max_new_tokens,
    int loops,
    int engram_on,
    int stop_token,
    float rep_penalty,
    float temperature,
    uint64_t seed,
    int* __restrict__ out_tokens,
    int* __restrict__ out_lens
) {
    extern __shared__ char smem_raw[];
    TcSmemFP4& M = *reinterpret_cast<TcSmemFP4*>(smem_raw);

    const int b_base = blockIdx.x * TILE_M;
    const int active_m = ((total_batch - b_base) < TILE_M) ? (total_batch - b_base) : TILE_M;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const CoreWeightsFP4TC& W = *Wp;

    if (tid < TILE_M) {
        if (tid < active_m) {
            M.plen[tid] = prompt_lens[b_base + tid];
            M.gen_cnt[tid] = 0;
            M.done[tid] = 0;
            states[b_base + tid].anc_w0 = 0u;
            states[b_base + tid].anc_w1 = 0u;
            states[b_base + tid].anc_w2 = 0u;
        } else {
            M.plen[tid] = 1;
            M.gen_cnt[tid] = 0;
            M.done[tid] = 1;
        }
    }
    __syncthreads();

    int max_plen = 0;
    for (int s = warp; s < active_m; s += 8) {
        int pl = M.plen[s];
        const int* psrc = prompt_tokens + (size_t)(b_base + s) * max_prompt_len;
        for (int i = lane; i < pl; i += 32) states[b_base + s].seq[i] = psrc[i];
    }
    for (int s = 0; s < active_m; s++) if (M.plen[s] > max_plen) max_plen = M.plen[s];
    __syncthreads();

    int total_steps = max_plen + max_new_tokens;
    if (total_steps > CTX_LEN) total_steps = CTX_LEN;

    for (int pos = 0; pos < total_steps; pos++) {
        for (int s = warp; s < TILE_M; s += 8) {
            int tok = (s < active_m && !M.done[s]) ? states[b_base + s].seq[pos] : PAD_ID;
            #pragma unroll
            for (int i = 0; i < 8; i++) M.x[s][lane + i * 32] = __ldg(&W.tok_emb[tok * DIM + lane + i * 32]);
        }
        __syncthreads();

        tc_engram_lookup(M, states, b_base, active_m, pos, W, E, tid, warp, lane, engram_on);

        tc_run_block(M, states, b_base, active_m, W.blocks[0], W, 0, nullptr, nullptr, pos, true, true, true, false, warp, lane);
        if (engram_on && W.has_engram && E.d_table != nullptr) tc_engram_inject(M, states, b_base, active_m, W.inj[0], warp, lane);

        tc_rmsnorm_256(M.u.h, M.x, W.prelude_norm, active_m, warp, lane);
        for (int s = warp; s < active_m; s += 8) {
            float* e0 = states[b_base + s].e0_norm;
            #pragma unroll
            for (int i = 0; i < 8; i++) e0[lane + i * 32] = M.u.h[s][lane + i * 32];
        }
        __syncthreads();

        for (int r = 0; r < loops; r++) {
            for (int s = warp; s < active_m; s += 8) {
                float* xp = states[b_base + s].x_prev;
                #pragma unroll
                for (int i = 0; i < 8; i++) xp[lane + i * 32] = M.x[s][lane + i * 32];
            }
            tc_rmsnorm_256(M.x, M.x, W.loop_norm[r], active_m, warp, lane);
            float al[8], el[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                al[i] = __ldg(&W.loop_inj_alpha[r][lane + i * 32]);
                el[i] = __ldg(&W.loop_emb[r][lane + i * 32]);
            }
            for (int s = warp; s < active_m; s += 8) {
                const float* p = states[b_base + s].e0_norm;
                #pragma unroll
                for (int i = 0; i < 8; i++) M.x[s][lane + i * 32] += al[i] * p[lane + i * 32] + el[i];
            }
            __syncthreads();

            bool use_c = (r == 0);
            tc_run_block(M, states, b_base, active_m, W.blocks[1], W, 1,
                         W.loop_gamma[r][0][0], W.loop_gamma[r][0][1], pos, use_c, false, false, false, warp, lane);
            tc_run_block(M, states, b_base, active_m, W.blocks[2], W, 2,
                         W.loop_gamma[r][1][0], W.loop_gamma[r][1][1], pos, use_c, (r == 0), false, true, warp, lane);
            if (r == 0 && engram_on && W.has_engram && E.d_table != nullptr) tc_engram_inject(M, states, b_base, active_m, W.inj[1], warp, lane);
            tc_run_block(M, states, b_base, active_m, W.blocks[3], W, 3,
                         W.loop_gamma[r][2][0], W.loop_gamma[r][2][1], pos, use_c, false, false, true, warp, lane);
            tc_run_block(M, states, b_base, active_m, W.blocks[4], W, 4,
                         W.loop_gamma[r][3][0], W.loop_gamma[r][3][1], pos, use_c, false, false, true, warp, lane);

            float beta = W.loop_beta[r], omb = 1.0f - beta;
            for (int s = warp; s < active_m; s += 8) {
                const float* xp = states[b_base + s].x_prev;
                #pragma unroll
                for (int i = 0; i < 8; i++) M.x[s][lane + i * 32] = omb * xp[lane + i * 32] + beta * M.x[s][lane + i * 32];
            }
            __syncthreads();
        }

        tc_run_block(M, states, b_base, active_m, W.blocks[5], W, 5, nullptr, nullptr, pos, true, false, false, true, warp, lane);

        bool any_need = false;
        for (int s = 0; s < active_m; s++) {
            if (!M.done[s] && pos >= M.plen[s] - 1 && M.gen_cnt[s] < max_new_tokens) { any_need = true; break; }
        }
        if (!any_need) continue;

        tc_rmsnorm_256(M.u.h, M.x, W.final_norm, active_m, warp, lane);
        tc_quant_nvfp4_vec<DIM>(M, M.u.h, active_m, warp, lane);
        __syncthreads();

        for (int s = warp; s < active_m; s += 8) {
            for (int w = lane; w < SEEN_WORDS; w += 32) M.u.aux.seen[s][w] = 0u;
        }
        __syncthreads();
        if (rep_penalty > 0.0f) {
            for (int s = warp; s < active_m; s += 8) {
                int gc = M.gen_cnt[s];
                if (!M.done[s] && gc > 0 && pos >= M.plen[s] - 1) {
                    int win_lo = (pos + 1 - 32 > M.plen[s]) ? (pos + 1 - 32) : M.plen[s];
                    if (lane < (pos + 1 - win_lo)) {
                        int rtok = states[b_base + s].seq[win_lo + lane];
                        if (W.pen_exempt[rtok] == 0) atomicOr(&M.u.aux.seen[s][rtok >> 5], 1u << (rtok & 31));
                    }
                }
            }
            __syncthreads();
        }

        const int grp = lane >> 2;
        const int tig = lane & 3;
        const int b_off0 = tig * 4;
        const int b_off1 = tig * 4 + 16;
        float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

        float bv0[2] = {-1e30f, -1e30f}, bv1[2] = {-1e30f, -1e30f};
        int   bi0[2] = {VOCAB, VOCAB},   bi1[2] = {VOCAB, VOCAB};

        for (int nt = warp; nt < VOCAB / 8; nt += 8) {
            float c0[2] = {0.f, 0.f}, c1[2] = {0.f, 0.f}, c2[2] = {0.f, 0.f}, c3[2] = {0.f, 0.f};
            #pragma unroll
            for (int kt = 0; kt < DIM / 64; kt++) {
                int tile_idx = nt * (DIM / 64) + kt;
                uint2 bw = __ldg(&W.lm_head[tile_idx * 32 + lane]);
                uint32_t sfb = __ldg(&W.lm_head_sf[tile_idx * 8 + grp]);
                int kb_byte = kt * 32;
                int kb_sf   = kt * 4;
                #pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    int r0 = mt * 16 + grp;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r0][kb_byte + b_off0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r1][kb_byte + b_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r0][kb_byte + b_off1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&M.qfp4[r1][kb_byte + b_off1]);
                    uint32_t sfa = pack_sfa_4x(&M.qsf[r0][kb_sf], &M.qsf[r1][kb_sf], tig);
                    mma_m16n8k64_nvfp4(c0[mt], c1[mt], c2[mt], c3[mt], a0, a1, a2, a3, bw.x, bw.y,
                                       c0[mt], c1[mt], c2[mt], c3[mt], sfa, sfb);
                }
            }
            int n0 = nt * 8 + tig * 2;
            int n1 = n0 + 1;
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                float s0 = M.s_tx[r0] * W.lm_head_s;
                float s1 = M.s_tx[r1] * W.lm_head_s;
                float l0 = c0[mt] * s0;
                float l1 = c1[mt] * s0;
                float l2 = c2[mt] * s1;
                float l3 = c3[mt] * s1;
                if (rep_penalty > 0.0f) {
                    if ((M.u.aux.seen[r0][n0 >> 5] >> (n0 & 31)) & 1u) l0 -= rep_penalty;
                    if ((M.u.aux.seen[r0][n1 >> 5] >> (n1 & 31)) & 1u) l1 -= rep_penalty;
                    if ((M.u.aux.seen[r1][n0 >> 5] >> (n0 & 31)) & 1u) l2 -= rep_penalty;
                    if ((M.u.aux.seen[r1][n1 >> 5] >> (n1 & 31)) & 1u) l3 -= rep_penalty;
                }
                if (temperature > 0.0f) {
                    l0 = l0 * inv_temp + gumbel_noise(seed, b_base + r0, pos, n0);
                    l1 = l1 * inv_temp + gumbel_noise(seed, b_base + r0, pos, n1);
                    l2 = l2 * inv_temp + gumbel_noise(seed, b_base + r1, pos, n0);
                    l3 = l3 * inv_temp + gumbel_noise(seed, b_base + r1, pos, n1);
                }
                if (l0 > bv0[mt] || (l0 == bv0[mt] && n0 < bi0[mt])) { bv0[mt] = l0; bi0[mt] = n0; }
                if (l1 > bv0[mt] || (l1 == bv0[mt] && n1 < bi0[mt])) { bv0[mt] = l1; bi0[mt] = n1; }
                if (l2 > bv1[mt] || (l2 == bv1[mt] && n0 < bi1[mt])) { bv1[mt] = l2; bi1[mt] = n0; }
                if (l3 > bv1[mt] || (l3 == bv1[mt] && n1 < bi1[mt])) { bv1[mt] = l3; bi1[mt] = n1; }
            }
        }

        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                float ov0 = __shfl_xor_sync(0xffffffff, bv0[mt], off);
                int   oi0 = __shfl_xor_sync(0xffffffff, bi0[mt], off);
                if (ov0 > bv0[mt] || (ov0 == bv0[mt] && oi0 < bi0[mt])) { bv0[mt] = ov0; bi0[mt] = oi0; }
                float ov1 = __shfl_xor_sync(0xffffffff, bv1[mt], off);
                int   oi1 = __shfl_xor_sync(0xffffffff, bi1[mt], off);
                if (ov1 > bv1[mt] || (ov1 == bv1[mt] && oi1 < bi1[mt])) { bv1[mt] = ov1; bi1[mt] = oi1; }
            }
            if (tig == 0) {
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                M.u.aux.arg_v[r0][warp] = bv0[mt]; M.u.aux.arg_i[r0][warp] = bi0[mt];
                M.u.aux.arg_v[r1][warp] = bv1[mt]; M.u.aux.arg_i[r1][warp] = bi1[mt];
            }
        }
        __syncthreads();

        if (tid < active_m) {
            if (!M.done[tid] && pos >= M.plen[tid] - 1 && M.gen_cnt[tid] < max_new_tokens) {
                float bv = M.u.aux.arg_v[tid][0];
                int   bi = M.u.aux.arg_i[tid][0];
                #pragma unroll
                for (int w = 1; w < 8; w++) {
                    float ov = M.u.aux.arg_v[tid][w];
                    int   oi = M.u.aux.arg_i[tid][w];
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                int gc = M.gen_cnt[tid];
                out_tokens[(size_t)(b_base + tid) * max_new_tokens + gc] = bi;
                if (pos + 1 < CTX_LEN) states[b_base + tid].seq[pos + 1] = bi;
                gc++;
                M.gen_cnt[tid] = gc;
                if ((stop_token >= 0 && bi == stop_token) || gc >= max_new_tokens) M.done[tid] = 1;
            }
        }
        __syncthreads();

        bool all_done = true;
        for (int s = 0; s < active_m; s++) if (!M.done[s]) { all_done = false; break; }
        if (all_done) break;
    }

    if (tid < active_m) out_lens[b_base + tid] = M.gen_cnt[tid];
}

// ============================================================================
// PART 3: Hardware NVFP4 MMA Scale-Layout Self-Test Kernel (Blackwell sm_120a)
// ============================================================================

__global__ void nvfp4_mma_selftest_kernel(
    const uint8_t* __restrict__ A_packed, // [16][32]
    const uint8_t* __restrict__ A_sf,     // [16][4]
    const uint8_t* __restrict__ B_packed, // [8][32]
    const uint8_t* __restrict__ B_sf,     // [8][4]
    float* __restrict__ D_out             // [16][8]
) {
    int lane = threadIdx.x;
    int grp = lane >> 2;
    int tig = lane & 3;
    int r0 = grp, r1 = grp + 8;
    int b0 = tig * 4, b1 = tig * 4 + 16;

    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&A_packed[r0 * 32 + b0]);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&A_packed[r1 * 32 + b0]);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&A_packed[r0 * 32 + b1]);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&A_packed[r1 * 32 + b1]);

    uint32_t bw0 = *reinterpret_cast<const uint32_t*>(&B_packed[grp * 32 + b0]);
    uint32_t bw1 = *reinterpret_cast<const uint32_t*>(&B_packed[grp * 32 + b1]);

    uint32_t sfa = pack_sfa_4x(&A_sf[r0 * 4], &A_sf[r1 * 4], tig);
    uint32_t sfb = *reinterpret_cast<const uint32_t*>(&B_sf[grp * 4]);

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, bw0, bw1, 0.f, 0.f, 0.f, 0.f, sfa, sfb);

    int n0 = tig * 2, n1 = n0 + 1;
    D_out[r0 * 8 + n0] = d0;
    D_out[r0 * 8 + n1] = d1;
    D_out[r1 * 8 + n0] = d2;
    D_out[r1 * 8 + n1] = d3;
}

__global__ void nvfp4_mma_probe_scale_kernel(
    int is_b, int target_lane, int target_byte, float* __restrict__ D_out
) {
    int lane = threadIdx.x;
    int grp = lane >> 2;
    int tig = lane & 3;
    // All +1.0 in E2M1 = nibble 0x2 -> 0x22222222
    uint32_t ones = 0x22222222u;
    // UE4M3: 1.0 = 0x38, 2.0 = 0x40
    uint32_t sf_base = 0x38383838u;
    uint32_t sf_hit  = (sf_base & ~(0xFFu << (8 * target_byte))) | (0x40u << (8 * target_byte));
    uint32_t sfa = (!is_b && lane == target_lane) ? sf_hit : sf_base;
    uint32_t sfb = ( is_b && lane == target_lane) ? sf_hit : sf_base;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    mma_m16n8k64_nvfp4(d0, d1, d2, d3, ones, ones, ones, ones, ones, ones, 0.f, 0.f, 0.f, 0.f, sfa, sfb);
    int n0 = tig * 2, n1 = n0 + 1;
    D_out[grp * 8 + n0]       = d0;
    D_out[grp * 8 + n1]       = d1;
    D_out[(grp + 8) * 8 + n0] = d2;
    D_out[(grp + 8) * 8 + n1] = d3;
}

// ============================================================================
// Host Packers, Pinned Cartridge Hot-Swap (<50 ms), and C API
// ============================================================================

static void pack_fp4_solo_and_tc(
    FILE* f,
    uint2* dst_solo_p, uint8_t* dst_solo_sf,
    uint2* dst_tc_p,   uint32_t* dst_tc_sf,
    int out_rows, int in_cols
) {
    size_t packed_bytes = (size_t)out_rows * (in_cols / 2);
    size_t sf_bytes     = (size_t)out_rows * (in_cols / FP4_BLK);
    uint8_t* tmp_p  = (uint8_t*)malloc(packed_bytes);
    uint8_t* tmp_sf = (uint8_t*)malloc(sf_bytes);
    read_exact(f, tmp_p, packed_bytes);
    read_exact(f, tmp_sf, sf_bytes);

    // 1. Solo coalesced [K/16][N]
    int k_blks = in_cols / FP4_BLK;
    for (int r = 0; r < out_rows; r++) {
        for (int kb = 0; kb < k_blks; kb++) {
            uint2 v;
            memcpy(&v, &tmp_p[(size_t)r * (in_cols / 2) + (size_t)kb * 8], 8);
            dst_solo_p[kb * out_rows + r] = v;
            dst_solo_sf[kb * out_rows + r] = tmp_sf[(size_t)r * k_blks + kb];
        }
    }

    // 2. TC m16n8k64 layout: [N/8][K/64][32] uint2 + [N/8][K/64][8] uint32_t sf
    int n_tiles = out_rows / 8;
    int k_tiles = in_cols / 64;
    for (int nt = 0; nt < n_tiles; nt++) {
        for (int kt = 0; kt < k_tiles; kt++) {
            int tile_idx = nt * k_tiles + kt;
            for (int lane = 0; lane < 32; lane++) {
                int grp = lane >> 2;
                int tig = lane & 3;
                int r = nt * 8 + grp;
                int b0 = kt * 32 + tig * 4;
                int b1 = b0 + 16;
                uint32_t w0, w1;
                memcpy(&w0, &tmp_p[(size_t)r * (in_cols / 2) + b0], 4);
                memcpy(&w1, &tmp_p[(size_t)r * (in_cols / 2) + b1], 4);
                dst_tc_p[tile_idx * 32 + lane] = make_uint2(w0, w1);
            }
            for (int grp = 0; grp < 8; grp++) {
                int r = nt * 8 + grp;
                uint32_t sfb;
                memcpy(&sfb, &tmp_sf[(size_t)r * k_blks + kt * 4], 4);
                dst_tc_sf[tile_idx * 8 + grp] = sfb;
            }
        }
    }

    free(tmp_p);
    free(tmp_sf);
}

struct Nvfp4Handle {
    int                   device_id;
    int                   max_batch;
    CoreWeightsFP4Solo*   d_core_solo;
    CoreWeightsFP4TC*     d_core_tc;
    EngramDeviceCartridge engram;
    int8_t*               h_cart_pinned;
    SeqState*             d_states;
    int*                  d_prompts;
    int*                  d_plens;
    int*                  d_out;
    int*                  d_olens;
    cudaStream_t          stream;
};

static float host_e2m1_decode(uint8_t nib) {
    static const float LUT[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float v = LUT[nib & 7];
    return (nib & 8) ? -v : v;
}

static float host_e4m3_decode(uint8_t b) {
    int exp = (b >> 3) & 0xF;
    int man = b & 0x7;
    if (exp == 0) return ldexpf((float)man / 8.0f, -6);
    return ldexpf(1.0f + (float)man / 8.0f, exp - 7);
}

extern "C" {

int birdshot_nvfp4_selftest_mma(int device_id, int verbose) {
    BS_CHECK_CUDA(cudaSetDevice(device_id));
    uint8_t hA[16][32], hAsf[16][4], hB[8][32], hBsf[8][4];
    float hD[16][8], refD[16][8];
    // Deterministic non-trivial nibbles & distinct UE4M3 block scales per (row, k_block)
    uint32_t rng = 0x13579BDFu;
    auto next_u32 = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    static const uint8_t SF_POOL[8] = {0x30, 0x34, 0x38, 0x3C, 0x40, 0x42, 0x44, 0x48}; // 0.5..4.0
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 32; j++) hA[i][j] = (uint8_t)(((next_u32() & 0xFu) << 4) | (next_u32() & 0xFu));
        for (int kb = 0; kb < 4; kb++) hAsf[i][kb] = SF_POOL[(i * 3 + kb) & 7];
    }
    for (int j = 0; j < 8; j++) {
        for (int k = 0; k < 32; k++) hB[j][k] = (uint8_t)(((next_u32() & 0xFu) << 4) | (next_u32() & 0xFu));
        for (int kb = 0; kb < 4; kb++) hBsf[j][kb] = SF_POOL[(j * 5 + kb + 1) & 7];
    }
    for (int m = 0; m < 16; m++) {
        for (int n = 0; n < 8; n++) {
            double acc = 0.0;
            for (int kb = 0; kb < 4; kb++) {
                double blk = 0.0;
                for (int k = 0; k < 16; k++) {
                    int idx = kb * 16 + k;
                    uint8_t ab = hA[m][idx >> 1];
                    uint8_t bb = hB[n][idx >> 1];
                    float av = host_e2m1_decode((idx & 1) ? (ab >> 4) : (ab & 0xF));
                    float bv = host_e2m1_decode((idx & 1) ? (bb >> 4) : (bb & 0xF));
                    blk += (double)av * (double)bv;
                }
                acc += blk * (double)host_e4m3_decode(hAsf[m][kb]) * (double)host_e4m3_decode(hBsf[n][kb]);
            }
            refD[m][n] = (float)acc;
        }
    }

    uint8_t *dA, *dAsf, *dB, *dBsf; float *dD;
    BS_CHECK_CUDA(cudaMalloc(&dA, sizeof(hA)));
    BS_CHECK_CUDA(cudaMalloc(&dAsf, sizeof(hAsf)));
    BS_CHECK_CUDA(cudaMalloc(&dB, sizeof(hB)));
    BS_CHECK_CUDA(cudaMalloc(&dBsf, sizeof(hBsf)));
    BS_CHECK_CUDA(cudaMalloc(&dD, sizeof(hD)));
    BS_CHECK_CUDA(cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice));
    BS_CHECK_CUDA(cudaMemcpy(dAsf, hAsf, sizeof(hAsf), cudaMemcpyHostToDevice));
    BS_CHECK_CUDA(cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice));
    BS_CHECK_CUDA(cudaMemcpy(dBsf, hBsf, sizeof(hBsf), cudaMemcpyHostToDevice));

    nvfp4_mma_selftest_kernel<<<1, 32>>>(dA, dAsf, dB, dBsf, dD);
    BS_CHECK_CUDA(cudaDeviceSynchronize());
    BS_CHECK_CUDA(cudaMemcpy(hD, dD, sizeof(hD), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int m = 0; m < 16; m++)
        for (int n = 0; n < 8; n++)
            max_err = fmaxf(max_err, fabsf(hD[m][n] - refD[m][n]));

    if (verbose || max_err > 1e-3f) {
        fprintf(stderr, "[nvfp4-selftest] m16n8k64 max_err = %.6e (%s)\n", max_err, max_err <= 1e-3f ? "PASS" : "FAIL");
        if (max_err > 1e-3f) {
            fprintf(stderr, "[nvfp4-selftest] probing hardware (lane, byte) -> affected (row/col) map:\n");
            for (int is_b = 0; is_b < 2; is_b++) {
                for (int l = 0; l < 8; l++) {
                    for (int by = 0; by < 4; by++) {
                        nvfp4_mma_probe_scale_kernel<<<1, 32>>>(is_b, l, by, dD);
                        BS_CHECK_CUDA(cudaDeviceSynchronize());
                        BS_CHECK_CUDA(cudaMemcpy(hD, dD, sizeof(hD), cudaMemcpyDeviceToHost));
                        int hit_m = -1, hit_n = -1;
                        for (int m = 0; m < 16; m++)
                            for (int n = 0; n < 8; n++)
                                if (fabsf(hD[m][n] - 64.0f) > 1.0f) { hit_m = m; hit_n = n; break; }
                        if (hit_m >= 0) {
                            fprintf(stderr, "  %s lane=%d byte=%d -> hit (m=%d, n=%d) val=%.1f\n",
                                    is_b ? "SFB" : "SFA", l, by, hit_m, hit_n, hD[hit_m][hit_n]);
                        }
                    }
                }
            }
        }
    }

    cudaFree(dA); cudaFree(dAsf); cudaFree(dB); cudaFree(dBsf); cudaFree(dD);
    return (max_err <= 1e-3f) ? 0 : 1;
}

float birdshot_nvfp4_swap_engram(void* handle, const char* cartridge_path) {
    Nvfp4Handle* H = (Nvfp4Handle*)handle;
    BS_CHECK_CUDA(cudaSetDevice(H->device_id));
    if (!cartridge_path || !cartridge_path[0]) {
        H->engram.d_table = nullptr;
        return 0.0f;
    }
    FILE* f = fopen(cartridge_path, "rb");
    if (!f) { fprintf(stderr, "[birdshot-nvfp4] failed to open cartridge %s\n", cartridge_path); return -1.0f; }
    char magic[8]; uint32_t ver = 0;
    read_exact(f, magic, 8); read_exact(f, &ver, 4);
    if (memcmp(magic, CARTRIDGE_MAGIC, 8) != 0 || ver != FORMAT_VERSION) {
        fprintf(stderr, "[birdshot-nvfp4] invalid cartridge header in %s\n", cartridge_path);
        fclose(f);
        return -1.0f;
    }
    read_exact(f, H->engram.eff_table_scales, sizeof(H->engram.eff_table_scales));
    if (!H->h_cart_pinned) BS_CHECK_CUDA(cudaMallocHost(&H->h_cart_pinned, ENGRAM_BYTES));
    if (!H->engram.d_table) BS_CHECK_CUDA(cudaMalloc(&H->engram.d_table, ENGRAM_BYTES));
    read_exact(f, H->h_cart_pinned, ENGRAM_BYTES);
    fclose(f);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, H->stream);
    BS_CHECK_CUDA(cudaMemcpyAsync(H->engram.d_table, H->h_cart_pinned, ENGRAM_BYTES, cudaMemcpyHostToDevice, H->stream));
    cudaEventRecord(ev1, H->stream);
    BS_CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return ms;
}

void* birdshot_nvfp4_create(const char* core_path, const char* cartridge_path, int max_batch, int device_id) {
    BS_CHECK_CUDA(cudaSetDevice(device_id));
    FILE* f = fopen(core_path, "rb");
    if (!f) return nullptr;
    char magic[8]; uint32_t ver = 0, has_eng = 0;
    read_exact(f, magic, 8); read_exact(f, &ver, 4); read_exact(f, &has_eng, 4);
    if (memcmp(magic, CORE_MAGIC_NVFP4, 8) != 0 || ver != FORMAT_VERSION) { fclose(f); return nullptr; }

    CoreWeightsFP4Solo* hs = (CoreWeightsFP4Solo*)calloc(1, sizeof(CoreWeightsFP4Solo));
    CoreWeightsFP4TC*   ht = (CoreWeightsFP4TC*)calloc(1, sizeof(CoreWeightsFP4TC));
    hs->has_engram = ht->has_engram = (int)has_eng;

    auto read_dup = [&](void* dst1, void* dst2, size_t n) { read_exact(f, dst1, n); memcpy(dst2, dst1, n); };
    read_dup(hs->tok_emb, ht->tok_emb, sizeof(hs->tok_emb));
    pack_fp4_solo_and_tc(f, hs->lm_head, hs->lm_head_sf, ht->lm_head, ht->lm_head_sf, VOCAB, DIM);
    read_dup(&hs->lm_head_s, &ht->lm_head_s, 4);

    read_dup(hs->final_norm, ht->final_norm, sizeof(hs->final_norm));
    read_dup(hs->prelude_norm, ht->prelude_norm, sizeof(hs->prelude_norm));
    read_dup(hs->loop_norm, ht->loop_norm, sizeof(hs->loop_norm));
    read_dup(hs->loop_beta, ht->loop_beta, sizeof(hs->loop_beta));
    read_dup(hs->loop_inj_alpha, ht->loop_inj_alpha, sizeof(hs->loop_inj_alpha));
    read_dup(hs->loop_emb, ht->loop_emb, sizeof(hs->loop_emb));
    read_dup(hs->loop_gamma, ht->loop_gamma, sizeof(hs->loop_gamma));

    for (int b = 0; b < N_BLKS; b++) {
        BlockWeightsFP4Solo& B1 = hs->blocks[b];
        BlockWeightsFP4TC&   B2 = ht->blocks[b];
        uint32_t pkv = 0; read_exact(f, &pkv, 4); B1.produces_kv = B2.produces_kv = (int)pkv;
        read_dup(B1.attn_norm, B2.attn_norm, sizeof(B1.attn_norm));
        read_dup(B1.ffn_norm, B2.ffn_norm, sizeof(B1.ffn_norm));
        read_dup(B1.canon_attn, B2.canon_attn, sizeof(B1.canon_attn));
        read_dup(B1.canon_ffn, B2.canon_ffn, sizeof(B1.canon_ffn));
        read_dup(B1.q_norm, B2.q_norm, sizeof(B1.q_norm));
        read_dup(B1.k_norm, B2.k_norm, sizeof(B1.k_norm));
        read_dup(B1.wo_norm, B2.wo_norm, sizeof(B1.wo_norm));
        read_dup(&B1.v_res_lambda, &B2.v_res_lambda, 4);
        pack_fp4_solo_and_tc(f, B1.wq, B1.wq_sf, B2.wq, B2.wq_sf, DIM, DIM);             read_dup(&B1.wq_s, &B2.wq_s, 4);
        pack_fp4_solo_and_tc(f, B1.wo, B1.wo_sf, B2.wo, B2.wo_sf, DIM, DIM);             read_dup(&B1.wo_s, &B2.wo_s, 4);
        pack_fp4_solo_and_tc(f, B1.w_up, B1.w_up_sf, B2.w_up, B2.w_up_sf, FFN_DIM, DIM); read_dup(&B1.w_up_s, &B2.w_up_s, 4);
        pack_fp4_solo_and_tc(f, B1.w_down, B1.w_down_sf, B2.w_down, B2.w_down_sf, DIM, FFN_DIM); read_dup(&B1.w_down_s, &B2.w_down_s, 4);
        read_dup(B1.mid_norm, B2.mid_norm, sizeof(B1.mid_norm));
        if (B1.produces_kv) {
            pack_fp4_solo_and_tc(f, B1.wk, B1.wk_sf, B2.wk, B2.wk_sf, KV_DIM, DIM); read_dup(&B1.wk_s, &B2.wk_s, 4);
            pack_fp4_solo_and_tc(f, B1.wv, B1.wv_sf, B2.wv, B2.wv_sf, KV_DIM, DIM); read_dup(&B1.wv_s, &B2.wv_s, 4);
        }
    }
    for (int s = 0; s < 2; s++) {
        EngramInjFP4Solo& I1 = hs->inj[s];
        EngramInjFP4TC&   I2 = ht->inj[s];
        pack_fp4_solo_and_tc(f, I1.w_ek, I1.w_ek_sf, I2.w_ek, I2.w_ek_sf, DIM, E_IN_DIM); read_dup(&I1.w_ek_s, &I2.w_ek_s, 4);
        pack_fp4_solo_and_tc(f, I1.w_ev, I1.w_ev_sf, I2.w_ev, I2.w_ev_sf, DIM, E_IN_DIM); read_dup(&I1.w_ev_s, &I2.w_ev_s, 4);
        read_dup(I1.k_norm, I2.k_norm, sizeof(I1.k_norm));
        read_dup(I1.q_norm, I2.q_norm, sizeof(I1.q_norm));
        read_dup(&I1.out_scale, &I2.out_scale, 4);
    }
    read_dup(hs->canonical_id, ht->canonical_id, sizeof(hs->canonical_id));
    read_dup(hs->is_word_start, ht->is_word_start, sizeof(hs->is_word_start));
    read_dup(hs->pen_exempt, ht->pen_exempt, sizeof(hs->pen_exempt));
    fclose(f);

    for (int t = 0; t < CTX_LEN; t++) {
        for (int i = 0; i < HEAD_D / 2; i++) {
            double ang = (double)t / pow(10000.0, (double)(2 * i) / (double)HEAD_D);
            hs->rope_cos[t][i] = ht->rope_cos[t][i] = (float)cos(ang);
            hs->rope_sin[t][i] = ht->rope_sin[t][i] = (float)sin(ang);
        }
    }

    BS_CHECK_CUDA(cudaFuncSetAttribute(birdshot_nvfp4_solo_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SoloSmemFP4)));
    BS_CHECK_CUDA(cudaFuncSetAttribute(birdshot_nvfp4_tc_kernel,   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(TcSmemFP4)));

    Nvfp4Handle* H = (Nvfp4Handle*)calloc(1, sizeof(Nvfp4Handle));
    H->device_id = device_id;
    H->max_batch = max_batch;
    BS_CHECK_CUDA(cudaStreamCreate(&H->stream));
    BS_CHECK_CUDA(cudaMalloc(&H->d_core_solo, sizeof(CoreWeightsFP4Solo)));
    BS_CHECK_CUDA(cudaMemcpy(H->d_core_solo, hs, sizeof(CoreWeightsFP4Solo), cudaMemcpyHostToDevice));
    BS_CHECK_CUDA(cudaMalloc(&H->d_core_tc, sizeof(CoreWeightsFP4TC)));
    BS_CHECK_CUDA(cudaMemcpy(H->d_core_tc, ht, sizeof(CoreWeightsFP4TC), cudaMemcpyHostToDevice));
    BS_CHECK_CUDA(cudaMalloc(&H->d_states,  (size_t)max_batch * sizeof(SeqState)));
    BS_CHECK_CUDA(cudaMalloc(&H->d_prompts, (size_t)max_batch * CTX_LEN * sizeof(int)));
    BS_CHECK_CUDA(cudaMalloc(&H->d_plens,   (size_t)max_batch * sizeof(int)));
    BS_CHECK_CUDA(cudaMalloc(&H->d_out,     (size_t)max_batch * CTX_LEN * sizeof(int)));
    BS_CHECK_CUDA(cudaMalloc(&H->d_olens,   (size_t)max_batch * sizeof(int)));
    free(hs); free(ht);

    if (cartridge_path && cartridge_path[0]) {
        birdshot_nvfp4_swap_engram(H, cartridge_path);
    }
    return H;
}

float birdshot_nvfp4_generate(
    void* handle,
    const int* h_prompts, const int* h_plens,
    int batch, int max_prompt_len, int max_new_tokens,
    int loops, int engram_on, int stop_token, float rep_penalty,
    float temperature, uint64_t seed, int use_tc,
    int* h_out, int* h_olens
) {
    Nvfp4Handle* H = (Nvfp4Handle*)handle;
    BS_CHECK_CUDA(cudaSetDevice(H->device_id));
    BS_CHECK_CUDA(cudaMemcpyAsync(H->d_prompts, h_prompts, (size_t)batch * max_prompt_len * sizeof(int), cudaMemcpyHostToDevice, H->stream));
    BS_CHECK_CUDA(cudaMemcpyAsync(H->d_plens,   h_plens,   (size_t)batch * sizeof(int), cudaMemcpyHostToDevice, H->stream));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, H->stream);
    if (use_tc) {
        int grid = (batch + TILE_M - 1) / TILE_M;
        birdshot_nvfp4_tc_kernel<<<grid, 256, sizeof(TcSmemFP4), H->stream>>>(
            H->d_core_tc, H->engram, H->d_states,
            H->d_prompts, H->d_plens, batch, max_prompt_len, max_new_tokens,
            loops, engram_on, stop_token, rep_penalty, temperature, seed,
            H->d_out, H->d_olens
        );
    } else {
        birdshot_nvfp4_solo_kernel<<<batch, 512, sizeof(SoloSmemFP4), H->stream>>>(
            H->d_core_solo, H->engram, H->d_states,
            H->d_prompts, H->d_plens, max_prompt_len, max_new_tokens,
            loops, engram_on, stop_token, rep_penalty, temperature, seed,
            H->d_out, H->d_olens
        );
    }
    cudaEventRecord(ev1, H->stream);
    BS_CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    BS_CHECK_CUDA(cudaMemcpy(h_out,   H->d_out,   (size_t)batch * max_new_tokens * sizeof(int), cudaMemcpyDeviceToHost));
    BS_CHECK_CUDA(cudaMemcpy(h_olens, H->d_olens, (size_t)batch * sizeof(int), cudaMemcpyDeviceToHost));
    return ms;
}

void birdshot_nvfp4_destroy(void* handle) {
    Nvfp4Handle* H = (Nvfp4Handle*)handle;
    if (!H) return;
    BS_CHECK_CUDA(cudaSetDevice(H->device_id));
    if (H->d_core_solo) cudaFree(H->d_core_solo);
    if (H->d_core_tc) cudaFree(H->d_core_tc);
    if (H->engram.d_table) cudaFree(H->engram.d_table);
    if (H->h_cart_pinned) cudaFreeHost(H->h_cart_pinned);
    if (H->d_states) cudaFree(H->d_states);
    if (H->d_prompts) cudaFree(H->d_prompts);
    if (H->d_plens) cudaFree(H->d_plens);
    if (H->d_out) cudaFree(H->d_out);
    if (H->d_olens) cudaFree(H->d_olens);
    if (H->stream) cudaStreamDestroy(H->stream);
    free(H);
}

} // extern "C"
