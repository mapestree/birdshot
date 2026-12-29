// birdshot_ternary.cu — v4 Persistent Blackwell (sm_120) CUDA Engine for Birdshot Ternary Arm
//
// Combines BOTH:
//   1. Solo / Low-Latency Kernel (512 threads = 16 warps, 2-bit zero-borrow ternary + 2-way split-K
//      + 8-head x 2-way split-KV FlashDecoding + smem-resident Canon rings)
//   2. Batched Tensor Core Kernel (256 threads = 8 warps, TILE_M=32 seqs/block, native sm_120
//      INT8 MMA m16n8k32 with coalesced int2 weight tiles & bank-conflict-free smem)
//
// Plus:
//   - Separate `core.bin` + `<50 ms` pinned-DMA hot-swappable 256.0 MiB INT8 Engram cartridge
//   - Multi-GPU device_id selection (works with visible 0..N-1 CUDA devices)
//   - In-kernel Greedy (temp <= 0) and Gumbel-max Temperature sampling (temp > 0) for Best-of-N & GRPO!

#include "birdshot_common.h"
#include <cuda_bf16.h>

using namespace birdshot;

static constexpr int DIM_G   = DIM / 16;       // 16 uint32_t per 256-dim row (2 bits/trit)
static constexpr int FFN_G   = FFN_DIM / 16;   // 48 uint32_t per 768-dim row
static constexpr int EIN_G   = E_IN_DIM / 16;  //  8 uint32_t per 128-dim row
static constexpr int TILE_M  = 32;             // 32 sequences per block (2 m-tiles of 16!)

// ============================================================================
// Core Weights (Dual Layout: 2-bit U2 for Solo + MMA int2 for Batched TC)
// ============================================================================

struct BlockWeightsU2 {
    int      produces_kv;
    float    attn_norm[DIM];
    float    ffn_norm[DIM];
    float    canon_attn[4][DIM];
    float    canon_ffn[4][DIM];
    float    q_norm[HEAD_D];
    float    k_norm[HEAD_D];
    float    wo_norm[DIM];
    float    v_res_lambda;
    uint32_t wq[DIM_G * DIM];          float wq_s;
    uint32_t wo[DIM_G * DIM];          float wo_s;
    uint32_t w_up[DIM_G * FFN_DIM];    float w_up_s;
    uint32_t w_down[FFN_G * DIM];      float w_down_s;
    float    mid_norm[FFN_DIM];
    uint32_t wk[DIM_G * KV_DIM];       float wk_s;
    uint32_t wv[DIM_G * KV_DIM];       float wv_s;
};

struct EngramInjU2 {
    uint32_t w_ek[EIN_G * DIM]; float w_ek_s;
    uint32_t w_ev[EIN_G * DIM]; float w_ev_s;
    float    k_norm[DIM];
    float    q_norm[DIM];
    float    out_scale;
};

struct alignas(16) CoreWeightsU2 {
    int      has_engram;
    float    tok_emb[VOCAB * DIM];
    uint32_t lm_head[DIM_G * VOCAB];
    float    lm_head_s;
    float    final_norm[DIM];
    float    prelude_norm[DIM];
    float    loop_norm[MAX_R][DIM];
    float    loop_beta[MAX_R];
    float    loop_inj_alpha[MAX_R][DIM];
    float    loop_emb[MAX_R][DIM];
    float    loop_gamma[MAX_R][N_LOOP_BLK][2][DIM];
    BlockWeightsU2 blocks[N_BLKS];
    EngramInjU2    inj[2];
    uint32_t canonical_id[VOCAB];
    uint8_t  is_word_start[VOCAB];
    uint8_t  pen_exempt[VOCAB];
    float    rope_cos[CTX_LEN][HEAD_D / 2];
    float    rope_sin[CTX_LEN][HEAD_D / 2];
};

struct BlockWeightsTC {
    int   produces_kv;
    float attn_norm[DIM];
    float ffn_norm[DIM];
    float canon_attn[4][DIM];
    float canon_ffn[4][DIM];
    float q_norm[HEAD_D];
    float k_norm[HEAD_D];
    float wo_norm[DIM];
    float v_res_lambda;
    int2  wq[(DIM / 8) * (DIM / 32) * 32];         float wq_s;
    int2  wo[(DIM / 8) * (DIM / 32) * 32];         float wo_s;
    int2  w_up[(FFN_DIM / 8) * (DIM / 32) * 32];   float w_up_s;
    int2  w_down[(DIM / 8) * (FFN_DIM / 32) * 32]; float w_down_s;
    float mid_norm[FFN_DIM];
    int2  wk[(KV_DIM / 8) * (DIM / 32) * 32];      float wk_s;
    int2  wv[(KV_DIM / 8) * (DIM / 32) * 32];      float wv_s;
};

struct EngramInjTC {
    int2  w_ek[(DIM / 8) * (E_IN_DIM / 32) * 32]; float w_ek_s;
    int2  w_ev[(DIM / 8) * (E_IN_DIM / 32) * 32]; float w_ev_s;
    float k_norm[DIM];
    float q_norm[DIM];
    float out_scale;
};

struct alignas(16) CoreWeightsTC {
    int   has_engram;
    float tok_emb[VOCAB * DIM];
    int2  lm_head[(VOCAB / 8) * (DIM / 32) * 32];
    float lm_head_s;
    float final_norm[DIM];
    float prelude_norm[DIM];
    float loop_norm[MAX_R][DIM];
    float loop_beta[MAX_R];
    float loop_inj_alpha[MAX_R][DIM];
    float loop_emb[MAX_R][DIM];
    float loop_gamma[MAX_R][N_LOOP_BLK][2][DIM];
    BlockWeightsTC blocks[N_BLKS];
    EngramInjTC    inj[2];
    uint32_t canonical_id[VOCAB];
    uint8_t  is_word_start[VOCAB];
    uint8_t  pen_exempt[VOCAB];
    float    rope_cos[CTX_LEN][HEAD_D / 2];
    float    rope_sin[CTX_LEN][HEAD_D / 2];
};

// Hot-swappable 256.0 MiB Engram cartridge header + data on device
struct alignas(16) EngramDeviceCartridge {
    float  eff_table_scales[E_TABS];
    int8_t* d_table; // points to 256.0 MiB [4,194,304, 64] int8 on device
};

// Per-sequence YOCO KV + workspace state in global/L2 memory (~320 KiB/seq for full ctx=1024)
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
// Common Device Warp Primitives
// ============================================================================

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ int32_t dp4a_u2_16(const int32_t* x4, uint32_t p, int32_t acc) {
    acc = __dp4a(x4[0], (int32_t)( p        & 0x03030303u), acc);
    acc = __dp4a(x4[1], (int32_t)((p >> 2)  & 0x03030303u), acc);
    acc = __dp4a(x4[2], (int32_t)((p >> 4)  & 0x03030303u), acc);
    acc = __dp4a(x4[3], (int32_t)((p >> 6)  & 0x03030303u), acc);
    return acc;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

// ============================================================================
// PART 1: Solo / Low-Latency Kernel (512 threads, 2-bit U2, Canon in Smem)
// ============================================================================

struct alignas(16) SoloSmem {
    float    x[DIM];
    float    x_prev[DIM];
    float    e0_norm[DIM];
    float    h[DIM];
    float    tmp1[DIM];
    float    tmp2[DIM];
    float    e[E_IN_DIM];
    float    v0_cur[KV_DIM];
    float    ffn[FFN_DIM];
    int8_t   qi8[FFN_DIM];
    int32_t  part[2][DIM];             // 2-way split-K accumulators
    float    attn_m[N_HEADS][2];       // 8 heads x 2 KV splits
    float    attn_l[N_HEADS][2];
    float    attn_v[N_HEADS][2][HEAD_D];
    float    sc;
    int32_t  xsum_g[2];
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

__device__ __forceinline__ void solo_quant_128_u2(SoloSmem& M, const float* src, int tid, int warp, int lane) {
    float x = 0.0f;
    if (tid < E_IN_DIM) {
        x = src[tid];
        float wm = warp_max(fabsf(x));
        if (lane == 0) M.red[warp] = wm;
    }
    __syncthreads();
    if (tid < E_IN_DIM) {
        float am = fmaxf(fmaxf(M.red[0], M.red[1]), fmaxf(M.red[2], M.red[3]));
        float sc = fmaxf(am, 1e-5f) * (1.0f / 127.0f);
        int q = (int)fminf(fmaxf(rintf(x / sc), -127.0f), 127.0f);
        M.qi8[tid] = (int8_t)q;
        int32_t ws = warp_sum_i32(q);
        if (lane == 0) M.red[warp + 8] = __int_as_float(ws);
        if (tid == 0) M.sc = sc;
    }
    __syncthreads();
    if (tid == 0) {
        M.xsum_g[0] = __float_as_int(M.red[8])  + __float_as_int(M.red[9]);
        M.xsum_g[1] = __float_as_int(M.red[10]) + __float_as_int(M.red[11]);
    }
    __syncthreads();
}

__device__ __forceinline__ void solo_quant_256_u2(SoloSmem& M, const float* src, int tid, int warp, int lane) {
    float x = 0.0f;
    if (tid < DIM) {
        x = src[tid];
        float wm = warp_max(fabsf(x));
        if (lane == 0) M.red[warp] = wm;
    }
    __syncthreads();
    if (tid < DIM) {
        float m0 = fmaxf(fmaxf(M.red[0], M.red[1]), fmaxf(M.red[2], M.red[3]));
        float m1 = fmaxf(fmaxf(M.red[4], M.red[5]), fmaxf(M.red[6], M.red[7]));
        float sc = fmaxf(fmaxf(m0, m1), 1e-5f) * (1.0f / 127.0f);
        int q = (int)fminf(fmaxf(rintf(x / sc), -127.0f), 127.0f);
        M.qi8[tid] = (int8_t)q;
        int32_t ws = warp_sum_i32(q);
        if (lane == 0) M.red[warp + 8] = __int_as_float(ws);
        if (tid == 0) M.sc = sc;
    }
    __syncthreads();
    if (tid == 0) {
        M.xsum_g[0] = __float_as_int(M.red[8])  + __float_as_int(M.red[9])  + __float_as_int(M.red[10]) + __float_as_int(M.red[11]);
        M.xsum_g[1] = __float_as_int(M.red[12]) + __float_as_int(M.red[13]) + __float_as_int(M.red[14]) + __float_as_int(M.red[15]);
    }
    __syncthreads();
}

__device__ __forceinline__ void solo_quant_768_u2(SoloSmem& M, const float* src, int tid, int warp, int lane) {
    float am = 0.0f;
    for (int i = tid; i < FFN_DIM; i += 512) am = fmaxf(am, fabsf(src[i]));
    float wm = warp_max(am);
    if (lane == 0) M.red[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 16) ? M.red[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) M.sc = fmaxf(m, 1e-5f) * (1.0f / 127.0f);
    }
    __syncthreads();
    float inv = 1.0f / M.sc;
    for (int i = tid; i < FFN_DIM; i += 512) {
        M.qi8[i] = (int8_t)(int)fminf(fmaxf(rintf(src[i] * inv), -127.0f), 127.0f);
    }
    __syncthreads();
    // 2 split-K halves of 384 elements each (warps 0 and 1)
    if (warp < 2) {
        int base = warp * 384;
        int32_t s = 0;
        for (int i = lane; i < 384; i += 32) s += (int32_t)M.qi8[base + i];
        s = warp_sum_i32(s);
        if (lane == 0) M.xsum_g[warp] = s;
    }
    __syncthreads();
}

// 2-way split-K BitLinear [IN -> 256] across ALL 512 threads!
template<int IN_G, bool ADD_RES>
__device__ __forceinline__ void solo_bitlinear_to_256(
    float* dst, SoloSmem& M, const uint32_t* __restrict__ W_u2, float w_s, int tid
) {
    constexpr int HALF_G = IN_G / 2;
    int g   = tid >> 8;  // 0 or 1
    int row = tid & 255; // 0..255
    const int32_t* x4 = reinterpret_cast<const int32_t*>(M.qi8) + g * HALF_G * 4;
    int32_t acc = 0;
    #pragma unroll
    for (int kg = 0; kg < HALF_G; kg++) {
        acc = dp4a_u2_16(x4 + kg * 4, __ldg(&W_u2[(g * HALF_G + kg) * DIM + row]), acc);
    }
    M.part[g][row] = acc - M.xsum_g[g];
    __syncthreads();
    if (tid < DIM) {
        float val = (float)(M.part[0][tid] + M.part[1][tid]) * (M.sc * w_s);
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
        delay[0][tid] = d1;
        delay[1][tid] = d2;
        delay[2][tid] = cur;
        s_h[tid] = cur + y;
    }
    __syncthreads();
}

__device__ __forceinline__ void solo_engram_lookup(
    SoloSmem& M, int pos, uint32_t& anc_w0, uint32_t& anc_w1, uint32_t& anc_w2,
    const CoreWeightsU2& W, const EngramDeviceCartridge& E, int tid, int engram_on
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
    SoloSmem& M, const EngramInjU2& inj, int tid, int warp, int lane
) {
    solo_quant_128_u2(M, M.e, tid, warp, lane);
    solo_bitlinear_to_256<EIN_G, false>(M.tmp1, M, inj.w_ek, inj.w_ek_s, tid);
    solo_rmsnorm_256(M.tmp1, M.tmp1, inj.k_norm, M.red, tid, warp, lane);
    solo_rmsnorm_256(M.tmp2, M.x,    inj.q_norm, M.red, tid, warp, lane);
    solo_bitlinear_to_256<EIN_G, false>(M.h, M, inj.w_ev, inj.w_ev_s, tid);
    // 4 gate heads of 64 dims each (2 consecutive warps per gate head!)
    if (tid < DIM) {
        float ws = warp_sum(M.tmp1[tid] * M.tmp2[tid]);
        if (lane == 0) M.red[warp] = ws;
    }
    __syncthreads();
    if (tid < DIM) {
        int gh = warp >> 1; // 0..3
        float gdot = (M.red[gh * 2] + M.red[gh * 2 + 1]) * 0.125f; // 1/sqrt(64) = 0.125
        float alpha = 1.0f / (1.0f + expf(-gdot));
        M.x[tid] += inj.out_scale * alpha * M.h[tid];
    }
    __syncthreads();
}

__device__ __forceinline__ void solo_run_block(
    SoloSmem& M, const BlockWeightsU2& B, const CoreWeightsU2& W,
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

    solo_quant_256_u2(M, M.h, tid, warp, lane);
    solo_bitlinear_to_256<DIM_G, false>(M.tmp1, M, B.wq, B.wq_s, tid);

    float c_rope = __ldg(&W.rope_cos[pos][lane >> 1]);
    float s_rope = __ldg(&W.rope_sin[pos][lane >> 1]);

    // Warps 0..7: Q RMSNorm + RoPE (8 Q heads); Warps 8..9: K (2 KV heads); Warps 10..11: V (2 KV heads) simultaneously!
    if (warp < N_HEADS) {
        float q_val = M.tmp1[tid];
        float q_ss = warp_sum(q_val * q_val);
        q_val = q_val * rsqrtf(q_ss * (1.0f / 32.0f) + 1e-6f) * __ldg(&B.q_norm[lane]);
        float q_pair = __shfl_xor_sync(0xffffffff, q_val, 1);
        M.tmp1[tid] = (lane & 1) ? (q_pair * s_rope + q_val * c_rope) : (q_val * c_rope - q_pair * s_rope);
    } else if (write_kv && (warp == 8 || warp == 9)) {
        int kh = warp - 8; // 0 or 1
        int row = kh * HEAD_D + lane;
        const int32_t* x4 = reinterpret_cast<const int32_t*>(M.qi8);
        int32_t acc = 0;
        #pragma unroll
        for (int kg = 0; kg < DIM_G; kg++) acc = dp4a_u2_16(x4 + kg * 4, __ldg(&B.wk[kg * KV_DIM + row]), acc);
        float k_val = (float)(acc - (M.xsum_g[0] + M.xsum_g[1])) * (M.sc * B.wk_s);
        float k_ss = warp_sum(k_val * k_val);
        k_val = k_val * rsqrtf(k_ss * (1.0f / 32.0f) + 1e-6f) * __ldg(&B.k_norm[lane]);
        float k_pair = __shfl_xor_sync(0xffffffff, k_val, 1);
        k_val = (lane & 1) ? (k_pair * s_rope + k_val * c_rope) : (k_val * c_rope - k_pair * s_rope);
        float k_sc = fmaxf(warp_max(fabsf(k_val)), 1e-5f) * (1.0f / 127.0f);
        k_cache[pos][row] = (int8_t)(int)fminf(fmaxf(rintf(k_val / k_sc), -127.0f), 127.0f);
        if (lane == 0) k_scale[pos][kh] = k_sc;
    } else if (write_kv && (warp == 10 || warp == 11)) {
        int vh = warp - 10; // 0 or 1
        int row = vh * HEAD_D + lane;
        const int32_t* x4 = reinterpret_cast<const int32_t*>(M.qi8);
        int32_t acc = 0;
        #pragma unroll
        for (int kg = 0; kg < DIM_G; kg++) acc = dp4a_u2_16(x4 + kg * 4, __ldg(&B.wv[kg * KV_DIM + row]), acc);
        float v_val = (float)(acc - (M.xsum_g[0] + M.xsum_g[1])) * (M.sc * B.wv_s);
        if (is_b0) {
            M.v0_cur[row] = v_val;
        } else {
            float lam = B.v_res_lambda;
            v_val = lam * v_val + (1.0f - lam) * M.v0_cur[row];
        }
        float v_sc = fmaxf(warp_max(fabsf(v_val)), 1e-5f) * (1.0f / 127.0f);
        v_cache[pos][row] = (int8_t)(int)fminf(fmaxf(rintf(v_val / v_sc), -127.0f), 127.0f);
        if (lane == 0) v_scale[pos][vh] = v_sc;
    }
    __syncthreads();

    // 8 heads x 2-way Split-KV FlashDecoding across ALL 16 warps!
    int head  = warp & 7;  // 0..7
    int split = warp >> 3; // 0 or 1
    int kv_h  = head >> 2; // GQA 4:1 -> Q 0..3 use KV 0, Q 4..7 use KV 1
    int kv_off = kv_h * HEAD_D + lane;
    float q_val = M.tmp1[head * HEAD_D + lane];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_v = 0.0f;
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
    if (lane == 0) {
        M.attn_m[head][split] = m_max;
        M.attn_l[head][split] = l_sum;
    }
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
    solo_quant_256_u2(M, M.h, tid, warp, lane);
    solo_bitlinear_to_256<DIM_G, true>(M.x, M, B.wo, B.wo_s, tid);

    // ---- FFN (256 -> 768 ReLU^2 -> mid_norm -> 768 -> 256) ----
    solo_rmsnorm_256(M.h, M.x, B.ffn_norm, M.red, tid, warp, lane);
    if (ffn_gamma != nullptr && tid < DIM) M.h[tid] *= __ldg(&ffn_gamma[tid]);
    if (use_canon) solo_apply_canon(M.h, canon_delay[1], B.canon_ffn, tid, pos);
    else __syncthreads();

    solo_quant_256_u2(M, M.h, tid, warp, lane);
    const int32_t* fx4 = reinterpret_cast<const int32_t*>(M.qi8);
    int32_t xtot = M.xsum_g[0] + M.xsum_g[1];
    float ss_local = 0.0f;
    for (int row = tid; row < FFN_DIM; row += 512) {
        int32_t acc = 0;
        #pragma unroll
        for (int kg = 0; kg < DIM_G; kg++) acc = dp4a_u2_16(fx4 + kg * 4, __ldg(&B.w_up[kg * FFN_DIM + row]), acc);
        float u = (float)(acc - xtot) * (M.sc * B.w_up_s);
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

    solo_quant_768_u2(M, M.ffn, tid, warp, lane);
    solo_bitlinear_to_256<FFN_G, true>(M.x, M, B.w_down, B.w_down_s, tid);
}

__global__ void __launch_bounds__(512, 1) birdshot_ternary_solo_kernel(
    const CoreWeightsU2* __restrict__ Wp,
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
    SoloSmem& M = *reinterpret_cast<SoloSmem*>(smem_raw);

    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const CoreWeightsU2& W = *Wp;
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

        // B0 Prelude
        solo_run_block(M, W.blocks[0], W, S.k0, S.k0_s, S.v0, S.v0_s, M.canon[0],
                       nullptr, nullptr, pos, true, true, true, tid, warp, lane);
        if (engram_on && W.has_engram && E.d_table != nullptr) solo_engram_inject(M, W.inj[0], tid, warp, lane);

        solo_rmsnorm_256(M.e0_norm, M.x, W.prelude_norm, M.red, tid, warp, lane);

        // B1..B4 Looped Core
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

        // B5 Coda
        solo_run_block(M, W.blocks[5], W, S.k1, S.k1_s, S.v1, S.v1_s, M.canon[5],
                       nullptr, nullptr, pos, true, false, false, tid, warp, lane);

        if (pos < plen - 1) continue;
        if (gen_count >= max_new_tokens) break;

        // LM Head (256 -> 4096): 8 vocab cols/thread + fused Gumbel-max sampling!
        solo_rmsnorm_256(M.h, M.x, W.final_norm, M.red, tid, warp, lane);
        solo_quant_256_u2(M, M.h, tid, warp, lane);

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

        const int32_t* hx4 = reinterpret_cast<const int32_t*>(M.qi8);
        int32_t xtot = M.xsum_g[0] + M.xsum_g[1];
        float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        float bv = -1e30f;
        int   bi = VOCAB;

        for (int tok = tid; tok < VOCAB; tok += 512) {
            int32_t acc = 0;
            #pragma unroll
            for (int kg = 0; kg < DIM_G; kg++) acc = dp4a_u2_16(hx4 + kg * 4, __ldg(&W.lm_head[kg * VOCAB + tok]), acc);
            float lg = (float)(acc - xtot) * (M.sc * W.lm_head_s);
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
// PART 2: Batched Tensor Core Kernel (256 threads, TILE_M=32, mma.m16n8k32)
// ============================================================================

struct alignas(16) TcSmem {
    float x[TILE_M][DIM]; // 32,768 B
    union {
        float         h[TILE_M][DIM];          // 32,768 B
        __nv_bfloat16 ffn16[16][FFN_DIM];      // 24,576 B (streamed 16 seqs/tile)
        struct {
            uint32_t erows[TILE_M][E_TABS];    //  1,536 B
            uint32_t seen[TILE_M][SEEN_WORDS]; // 16,384 B
            float    arg_v[TILE_M][8];         //  1,024 B
            int      arg_i[TILE_M][8];         //  1,024 B
        } aux;
    } u;
    int8_t  qi8[TILE_M][FFN_DIM + 16]; // 25,088 B (+16 pad prevents bank conflicts!)
    float   sc[TILE_M];
    int     plen[TILE_M];
    int     gen_cnt[TILE_M];
    uint8_t done[TILE_M];
}; // Total ~91.6 KiB (< 99 KiB sm_120 limit!)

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

__device__ __forceinline__ void tc_quant_vec(
    TcSmem& M, const float src[TILE_M][DIM], int len_k, int active_m, int warp, int lane
) {
    for (int s = warp; s < active_m; s += 8) {
        float am = 0.0f;
        for (int i = lane; i < len_k; i += 32) am = fmaxf(am, fabsf(src[s][i]));
        float sc = fmaxf(warp_max(am), 1e-5f) * (1.0f / 127.0f);
        float inv = 1.0f / sc;
        for (int i = lane; i < len_k; i += 32) {
            M.qi8[s][i] = (int8_t)(int)fminf(fmaxf(rintf(src[s][i] * inv), -127.0f), 127.0f);
        }
        if (lane == 0) M.sc[s] = sc;
    }
}

template<int K_DIM, int N_DIM, bool ADD_RES>
__device__ __forceinline__ void tc_gemm_32(
    float out[TILE_M][N_DIM], const TcSmem& M, const int2* __restrict__ W_mma,
    float w_s, int warp, int lane
) {
    constexpr int K_TILES = K_DIM / 32;
    constexpr int N_TILES = N_DIM / 8;
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int k_off0 = tig * 4;
    const int k_off1 = tig * 4 + 16;

    for (int nt = warp; nt < N_TILES; nt += 8) {
        int32_t c0[2] = {0,0}, c1[2] = {0,0}, c2[2] = {0,0}, c3[2] = {0,0};
        #pragma unroll
        for (int kt = 0; kt < K_TILES; kt++) {
            int2 b = __ldg(&W_mma[(nt * K_TILES + kt) * 32 + lane]);
            uint32_t b0 = (uint32_t)b.x;
            uint32_t b1 = (uint32_t)b.y;
            int kb = kt * 32;
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&M.qi8[r0][kb + k_off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&M.qi8[r1][kb + k_off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&M.qi8[r0][kb + k_off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&M.qi8[r1][kb + k_off1]);
                mma_m16n8k32_s8(c0[mt], c1[mt], c2[mt], c3[mt], a0, a1, a2, a3, b0, b1, c0[mt], c1[mt], c2[mt], c3[mt]);
            }
        }
        int n0 = nt * 8 + tig * 2;
        int n1 = n0 + 1;
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int r0 = mt * 16 + grp;
            int r1 = r0 + 8;
            float s0 = M.sc[r0] * w_s;
            float s1 = M.sc[r1] * w_s;
            if constexpr (ADD_RES) {
                out[r0][n0] += (float)c0[mt] * s0;
                out[r0][n1] += (float)c1[mt] * s0;
                out[r1][n0] += (float)c2[mt] * s1;
                out[r1][n1] += (float)c3[mt] * s1;
            } else {
                out[r0][n0] = (float)c0[mt] * s0;
                out[r0][n1] = (float)c1[mt] * s0;
                out[r1][n0] = (float)c2[mt] * s1;
                out[r1][n1] = (float)c3[mt] * s1;
            }
        }
    }
}

// K & V projections (256 -> 64 each, 8 n-tiles each) + per-head k_norm, RoPE, V-res, INT8 KV store
__device__ __forceinline__ void tc_kv_proj_and_store(
    const TcSmem& M, const BlockWeightsTC& B, const CoreWeightsTC& W,
    SeqState* states, int b_base, int active_m, int pos, bool is_b0, bool write_k1,
    int warp, int lane
) {
    constexpr int K_TILES = DIM / 32; // 8
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int k_off0 = tig * 4;
    const int k_off1 = tig * 4 + 16;

    // Pass 0: K (8 warps -> 8 n-tiles of 8 = 64 cols) -> states[].k_e_tmp[0..63]
    // Pass 1: V (8 warps -> 8 n-tiles of 8 = 64 cols) -> states[].k_e_tmp[64..127]
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        const int2* W_mma = (pass == 0) ? B.wk : B.wv;
        const float w_s   = (pass == 0) ? B.wk_s : B.wv_s;
        int nt = warp; // 0..7
        int32_t c0[2] = {0,0}, c1[2] = {0,0}, c2[2] = {0,0}, c3[2] = {0,0};
        #pragma unroll
        for (int kt = 0; kt < K_TILES; kt++) {
            int2 bw = __ldg(&W_mma[(nt * K_TILES + kt) * 32 + lane]);
            int kb = kt * 32;
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&M.qi8[r0][kb + k_off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&M.qi8[r1][kb + k_off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&M.qi8[r0][kb + k_off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&M.qi8[r1][kb + k_off1]);
                mma_m16n8k32_s8(c0[mt], c1[mt], c2[mt], c3[mt], a0, a1, a2, a3, (uint32_t)bw.x, (uint32_t)bw.y, c0[mt], c1[mt], c2[mt], c3[mt]);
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
                float s0 = M.sc[r0] * w_s;
                states[b_base + r0].k_e_tmp[off + n0] = (float)c0[mt] * s0;
                states[b_base + r0].k_e_tmp[off + n1] = (float)c1[mt] * s0;
            }
            if (r1 < active_m) {
                float s1 = M.sc[r1] * w_s;
                states[b_base + r1].k_e_tmp[off + n0] = (float)c2[mt] * s1;
                states[b_base + r1].k_e_tmp[off + n1] = (float)c3[mt] * s1;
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
    TcSmem& M, SeqState* states, int b_base, int active_m, int pos,
    const CoreWeightsTC& W, const EngramDeviceCartridge& E, int tid, int warp, int lane, int engram_on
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
    TcSmem& M, SeqState* states, int b_base, int active_m,
    const EngramInjTC& inj, int warp, int lane
) {
    for (int s = warp; s < active_m; s += 8) {
        const float* ev = states[b_base + s].e_vec;
        #pragma unroll
        for (int i = 0; i < 4; i++) M.u.h[s][lane + i * 32] = ev[lane + i * 32];
    }
    __syncthreads();
    tc_quant_vec(M, M.u.h, E_IN_DIM, active_m, warp, lane);
    __syncthreads();

    tc_gemm_32<E_IN_DIM, DIM, false>(M.u.h, M, inj.w_ek, inj.w_ek_s, warp, lane);
    __syncthreads();
    tc_rmsnorm_256(M.u.h, M.u.h, inj.k_norm, active_m, warp, lane);
    for (int s = warp; s < active_m; s += 8) {
        float* kt = states[b_base + s].k_e_tmp;
        #pragma unroll
        for (int i = 0; i < 8; i++) kt[lane + i * 32] = M.u.h[s][lane + i * 32];
    }
    __syncthreads();

    tc_gemm_32<E_IN_DIM, DIM, false>(M.u.h, M, inj.w_ev, inj.w_ev_s, warp, lane);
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
        // 4 gate heads of 64 dims each (2 chunks of 32 per head)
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
    TcSmem& M, SeqState* states, int b_base, int active_m,
    const BlockWeightsTC& B, const CoreWeightsTC& W, int blk_idx,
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
    tc_quant_vec(M, M.u.h, DIM, active_m, warp, lane);
    __syncthreads();

    tc_gemm_32<DIM, DIM, false>(M.u.h, M, B.wq, B.wq_s, warp, lane);
    __syncthreads();
    if (write_kv) tc_kv_proj_and_store(M, B, W, states, b_base, active_m, pos, is_b0, use_kv1, warp, lane);

    // Warp-per-sequence GQA FlashAttention (8 Q heads grouped into 2 KV heads, 4x KV reuse per head!)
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
    tc_quant_vec(M, M.u.h, DIM, active_m, warp, lane);
    __syncthreads();
    tc_gemm_32<DIM, DIM, true>(M.x, M, B.wo, B.wo_s, warp, lane);
    __syncthreads();

    // ---- FFN (Streamed 16-seq W_up -> bf16 smem -> mid_norm -> quant_768 -> 32-seq W_down) ----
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
    tc_quant_vec(M, M.u.h, DIM, active_m, warp, lane);
    __syncthreads();

    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int k_off0 = tig * 4;
    const int k_off1 = tig * 4 + 16;

    for (int mt = 0; mt < 2; mt++) {
        for (int nt = warp; nt < FFN_DIM / 8; nt += 8) {
            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            #pragma unroll
            for (int kt = 0; kt < DIM / 32; kt++) {
                int2 bw = __ldg(&B.w_up[(nt * (DIM / 32) + kt) * 32 + lane]);
                int kb = kt * 32;
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&M.qi8[r0][kb + k_off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&M.qi8[r1][kb + k_off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&M.qi8[r0][kb + k_off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&M.qi8[r1][kb + k_off1]);
                mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, (uint32_t)bw.x, (uint32_t)bw.y, c0, c1, c2, c3);
            }
            int n0 = nt * 8 + tig * 2;
            int n1 = n0 + 1;
            int r0 = mt * 16 + grp;
            int r1 = r0 + 8;
            float s0 = M.sc[r0] * B.w_up_s;
            float s1 = M.sc[r1] * B.w_up_s;
            float v0 = (float)c0 * s0; M.u.ffn16[grp][n0]     = __float2bfloat16((v0 > 0.0f) ? (v0 * v0) : 0.0f);
            float v1 = (float)c1 * s0; M.u.ffn16[grp][n1]     = __float2bfloat16((v1 > 0.0f) ? (v1 * v1) : 0.0f);
            float v2 = (float)c2 * s1; M.u.ffn16[grp + 8][n0] = __float2bfloat16((v2 > 0.0f) ? (v2 * v2) : 0.0f);
            float v3 = (float)c3 * s1; M.u.ffn16[grp + 8][n1] = __float2bfloat16((v3 > 0.0f) ? (v3 * v3) : 0.0f);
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
            float sc = fmaxf(warp_max(am), 1e-5f) * (1.0f / 127.0f);
            float qinv = 1.0f / sc;
            for (int i = lane; i < FFN_DIM; i += 32) {
                float v = __bfloat162float(M.u.ffn16[ls][i]);
                M.qi8[s][i] = (int8_t)(int)fminf(fmaxf(rintf(v * qinv), -127.0f), 127.0f);
            }
            if (lane == 0) M.sc[s] = sc;
        }
        __syncthreads();
    }

    tc_gemm_32<FFN_DIM, DIM, true>(M.x, M, B.w_down, B.w_down_s, warp, lane);
    __syncthreads();
}

__global__ void __launch_bounds__(256, 1) birdshot_ternary_tc_kernel(
    const CoreWeightsTC* __restrict__ Wp,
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
    TcSmem& M = *reinterpret_cast<TcSmem*>(smem_raw);

    const int b_base = blockIdx.x * TILE_M;
    const int active_m = ((total_batch - b_base) < TILE_M) ? (total_batch - b_base) : TILE_M;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const CoreWeightsTC& W = *Wp;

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
        tc_quant_vec(M, M.u.h, DIM, active_m, warp, lane);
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
        const int k_off0 = tig * 4;
        const int k_off1 = tig * 4 + 16;
        float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

        float bv0[2] = {-1e30f, -1e30f}, bv1[2] = {-1e30f, -1e30f};
        int   bi0[2] = {VOCAB, VOCAB},   bi1[2] = {VOCAB, VOCAB};

        for (int nt = warp; nt < VOCAB / 8; nt += 8) {
            int32_t c0[2] = {0,0}, c1[2] = {0,0}, c2[2] = {0,0}, c3[2] = {0,0};
            #pragma unroll
            for (int kt = 0; kt < DIM / 32; kt++) {
                int2 bw = __ldg(&W.lm_head[(nt * (DIM / 32) + kt) * 32 + lane]);
                int kb = kt * 32;
                #pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    int r0 = mt * 16 + grp;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&M.qi8[r0][kb + k_off0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&M.qi8[r1][kb + k_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&M.qi8[r0][kb + k_off1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&M.qi8[r1][kb + k_off1]);
                    mma_m16n8k32_s8(c0[mt], c1[mt], c2[mt], c3[mt], a0, a1, a2, a3, (uint32_t)bw.x, (uint32_t)bw.y, c0[mt], c1[mt], c2[mt], c3[mt]);
                }
            }
            int n0 = nt * 8 + tig * 2;
            int n1 = n0 + 1;
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                int r0 = mt * 16 + grp;
                int r1 = r0 + 8;
                float s0 = M.sc[r0] * W.lm_head_s;
                float s1 = M.sc[r1] * W.lm_head_s;
                float l0 = (float)c0[mt] * s0;
                float l1 = (float)c1[mt] * s0;
                float l2 = (float)c2[mt] * s1;
                float l3 = (float)c3[mt] * s1;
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
// Host Packers, Pinned Cartridge Hot-Swap (<50 ms), and C API
// ============================================================================

static void pack_u2_and_mma(FILE* f, uint32_t* dst_u2, int2* dst_mma, int out_rows, int in_cols) {
    int8_t* tmp = (int8_t*)malloc((size_t)out_rows * in_cols);
    read_exact(f, tmp, (size_t)out_rows * in_cols);

    // 1. 2-bit zero-borrow coalesced layout for solo
    int k_grps = in_cols / 16;
    for (int r = 0; r < out_rows; r++) {
        for (int kg = 0; kg < k_grps; kg++) {
            uint32_t p = 0u;
            for (int j = 0; j < 4; j++) {
                for (int b = 0; b < 4; b++) {
                    int col = kg * 16 + j * 4 + b;
                    uint32_t u2 = (uint32_t)((int)tmp[r * in_cols + col] + 1);
                    p |= (u2 << (8 * b + 2 * j));
                }
            }
            dst_u2[kg * out_rows + r] = p;
        }
    }

    // 2. MMA m16n8k32 int2 layout for batched TC
    int n_tiles = out_rows / 8;
    int k_tiles = in_cols / 32;
    for (int nt = 0; nt < n_tiles; nt++) {
        for (int kt = 0; kt < k_tiles; kt++) {
            for (int lane = 0; lane < 32; lane++) {
                int grp = lane >> 2;
                int tig = lane & 3;
                int r = nt * 8 + grp;
                int k0 = kt * 32 + tig * 4;
                int k1 = k0 + 16;
                int32_t b0, b1;
                memcpy(&b0, &tmp[r * in_cols + k0], 4);
                memcpy(&b1, &tmp[r * in_cols + k1], 4);
                dst_mma[(nt * k_tiles + kt) * 32 + lane] = make_int2(b0, b1);
            }
        }
    }
    free(tmp);
}

struct TernaryHandle {
    int                   device_id;
    int                   max_batch;
    CoreWeightsU2*        d_core_u2;
    CoreWeightsTC*        d_core_tc;
    EngramDeviceCartridge engram;
    int8_t*               h_cart_pinned; // pinned staging buffer for <20ms DMA cartridge hot-swap!
    SeqState*             d_states;
    int*                  d_prompts;
    int*                  d_plens;
    int*                  d_out;
    int*                  d_olens;
    cudaStream_t          stream;
};

extern "C" {

float birdshot_ternary_swap_engram(void* handle, const char* cartridge_path) {
    TernaryHandle* H = (TernaryHandle*)handle;
    BS_CHECK_CUDA(cudaSetDevice(H->device_id));
    if (!cartridge_path || !cartridge_path[0]) {
        H->engram.d_table = nullptr;
        return 0.0f;
    }
    FILE* f = fopen(cartridge_path, "rb");
    if (!f) { fprintf(stderr, "[birdshot-ternary] failed to open cartridge %s\n", cartridge_path); return -1.0f; }
    char magic[8]; uint32_t ver = 0;
    read_exact(f, magic, 8); read_exact(f, &ver, 4);
    if (memcmp(magic, CARTRIDGE_MAGIC, 8) != 0 || ver != FORMAT_VERSION) {
        fprintf(stderr, "[birdshot-ternary] invalid cartridge header in %s\n", cartridge_path);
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

void* birdshot_ternary_create(const char* core_path, const char* cartridge_path, int max_batch, int device_id) {
    BS_CHECK_CUDA(cudaSetDevice(device_id));
    FILE* f = fopen(core_path, "rb");
    if (!f) return nullptr;
    char magic[8]; uint32_t ver = 0, has_eng = 0;
    read_exact(f, magic, 8); read_exact(f, &ver, 4); read_exact(f, &has_eng, 4);
    if (memcmp(magic, CORE_MAGIC_TERNARY, 8) != 0 || ver != FORMAT_VERSION) { fclose(f); return nullptr; }

    CoreWeightsU2* hu2 = (CoreWeightsU2*)calloc(1, sizeof(CoreWeightsU2));
    CoreWeightsTC* htc = (CoreWeightsTC*)calloc(1, sizeof(CoreWeightsTC));
    hu2->has_engram = htc->has_engram = (int)has_eng;

    read_exact(f, hu2->tok_emb, sizeof(hu2->tok_emb));
    memcpy(htc->tok_emb, hu2->tok_emb, sizeof(hu2->tok_emb));
    pack_u2_and_mma(f, hu2->lm_head, htc->lm_head, VOCAB, DIM);
    read_exact(f, &hu2->lm_head_s, 4); htc->lm_head_s = hu2->lm_head_s;

    auto read_dup = [&](void* dst1, void* dst2, size_t n) { read_exact(f, dst1, n); memcpy(dst2, dst1, n); };
    read_dup(hu2->final_norm, htc->final_norm, sizeof(hu2->final_norm));
    read_dup(hu2->prelude_norm, htc->prelude_norm, sizeof(hu2->prelude_norm));
    read_dup(hu2->loop_norm, htc->loop_norm, sizeof(hu2->loop_norm));
    read_dup(hu2->loop_beta, htc->loop_beta, sizeof(hu2->loop_beta));
    read_dup(hu2->loop_inj_alpha, htc->loop_inj_alpha, sizeof(hu2->loop_inj_alpha));
    read_dup(hu2->loop_emb, htc->loop_emb, sizeof(hu2->loop_emb));
    read_dup(hu2->loop_gamma, htc->loop_gamma, sizeof(hu2->loop_gamma));

    for (int b = 0; b < N_BLKS; b++) {
        BlockWeightsU2& B1 = hu2->blocks[b];
        BlockWeightsTC& B2 = htc->blocks[b];
        uint32_t pkv = 0; read_exact(f, &pkv, 4); B1.produces_kv = B2.produces_kv = (int)pkv;
        read_dup(B1.attn_norm, B2.attn_norm, sizeof(B1.attn_norm));
        read_dup(B1.ffn_norm, B2.ffn_norm, sizeof(B1.ffn_norm));
        read_dup(B1.canon_attn, B2.canon_attn, sizeof(B1.canon_attn));
        read_dup(B1.canon_ffn, B2.canon_ffn, sizeof(B1.canon_ffn));
        read_dup(B1.q_norm, B2.q_norm, sizeof(B1.q_norm));
        read_dup(B1.k_norm, B2.k_norm, sizeof(B1.k_norm));
        read_dup(B1.wo_norm, B2.wo_norm, sizeof(B1.wo_norm));
        read_dup(&B1.v_res_lambda, &B2.v_res_lambda, 4);
        pack_u2_and_mma(f, B1.wq, B2.wq, DIM, DIM);         read_dup(&B1.wq_s, &B2.wq_s, 4);
        pack_u2_and_mma(f, B1.wo, B2.wo, DIM, DIM);         read_dup(&B1.wo_s, &B2.wo_s, 4);
        pack_u2_and_mma(f, B1.w_up, B2.w_up, FFN_DIM, DIM); read_dup(&B1.w_up_s, &B2.w_up_s, 4);
        pack_u2_and_mma(f, B1.w_down, B2.w_down, DIM, FFN_DIM); read_dup(&B1.w_down_s, &B2.w_down_s, 4);
        read_dup(B1.mid_norm, B2.mid_norm, sizeof(B1.mid_norm));
        if (B1.produces_kv) {
            pack_u2_and_mma(f, B1.wk, B2.wk, KV_DIM, DIM); read_dup(&B1.wk_s, &B2.wk_s, 4);
            pack_u2_and_mma(f, B1.wv, B2.wv, KV_DIM, DIM); read_dup(&B1.wv_s, &B2.wv_s, 4);
        }
    }
    for (int s = 0; s < 2; s++) {
        EngramInjU2& I1 = hu2->inj[s];
        EngramInjTC& I2 = htc->inj[s];
        pack_u2_and_mma(f, I1.w_ek, I2.w_ek, DIM, E_IN_DIM); read_dup(&I1.w_ek_s, &I2.w_ek_s, 4);
        pack_u2_and_mma(f, I1.w_ev, I2.w_ev, DIM, E_IN_DIM); read_dup(&I1.w_ev_s, &I2.w_ev_s, 4);
        read_dup(I1.k_norm, I2.k_norm, sizeof(I1.k_norm));
        read_dup(I1.q_norm, I2.q_norm, sizeof(I1.q_norm));
        read_dup(&I1.out_scale, &I2.out_scale, 4);
    }
    read_dup(hu2->canonical_id, htc->canonical_id, sizeof(hu2->canonical_id));
    read_dup(hu2->is_word_start, htc->is_word_start, sizeof(hu2->is_word_start));
    read_dup(hu2->pen_exempt, htc->pen_exempt, sizeof(hu2->pen_exempt));
    fclose(f);

    for (int t = 0; t < CTX_LEN; t++) {
        for (int i = 0; i < HEAD_D / 2; i++) {
            double ang = (double)t / pow(10000.0, (double)(2 * i) / (double)HEAD_D);
            hu2->rope_cos[t][i] = htc->rope_cos[t][i] = (float)cos(ang);
            hu2->rope_sin[t][i] = htc->rope_sin[t][i] = (float)sin(ang);
        }
    }

    BS_CHECK_CUDA(cudaFuncSetAttribute(birdshot_ternary_solo_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SoloSmem)));
    BS_CHECK_CUDA(cudaFuncSetAttribute(birdshot_ternary_tc_kernel,   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(TcSmem)));

    TernaryHandle* H = (TernaryHandle*)calloc(1, sizeof(TernaryHandle));
    H->device_id = device_id;
    H->max_batch = max_batch;
    BS_CHECK_CUDA(cudaStreamCreate(&H->stream));
    BS_CHECK_CUDA(cudaMalloc(&H->d_core_u2, sizeof(CoreWeightsU2)));
    BS_CHECK_CUDA(cudaMemcpy(H->d_core_u2, hu2, sizeof(CoreWeightsU2), cudaMemcpyHostToDevice));
    BS_CHECK_CUDA(cudaMalloc(&H->d_core_tc, sizeof(CoreWeightsTC)));
    BS_CHECK_CUDA(cudaMemcpy(H->d_core_tc, htc, sizeof(CoreWeightsTC), cudaMemcpyHostToDevice));
    BS_CHECK_CUDA(cudaMalloc(&H->d_states,  (size_t)max_batch * sizeof(SeqState)));
    BS_CHECK_CUDA(cudaMalloc(&H->d_prompts, (size_t)max_batch * CTX_LEN * sizeof(int)));
    BS_CHECK_CUDA(cudaMalloc(&H->d_plens,   (size_t)max_batch * sizeof(int)));
    BS_CHECK_CUDA(cudaMalloc(&H->d_out,     (size_t)max_batch * CTX_LEN * sizeof(int)));
    BS_CHECK_CUDA(cudaMalloc(&H->d_olens,   (size_t)max_batch * sizeof(int)));
    free(hu2); free(htc);

    if (cartridge_path && cartridge_path[0]) {
        birdshot_ternary_swap_engram(H, cartridge_path);
    }
    return H;
}

float birdshot_ternary_generate(
    void* handle,
    const int* h_prompts, const int* h_plens,
    int batch, int max_prompt_len, int max_new_tokens,
    int loops, int engram_on, int stop_token, float rep_penalty,
    float temperature, uint64_t seed, int use_tc,
    int* h_out, int* h_olens
) {
    TernaryHandle* H = (TernaryHandle*)handle;
    BS_CHECK_CUDA(cudaSetDevice(H->device_id));
    BS_CHECK_CUDA(cudaMemcpyAsync(H->d_prompts, h_prompts, (size_t)batch * max_prompt_len * sizeof(int), cudaMemcpyHostToDevice, H->stream));
    BS_CHECK_CUDA(cudaMemcpyAsync(H->d_plens,   h_plens,   (size_t)batch * sizeof(int), cudaMemcpyHostToDevice, H->stream));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, H->stream);
    if (use_tc) {
        int grid = (batch + TILE_M - 1) / TILE_M;
        birdshot_ternary_tc_kernel<<<grid, 256, sizeof(TcSmem), H->stream>>>(
            H->d_core_tc, H->engram, H->d_states,
            H->d_prompts, H->d_plens, batch, max_prompt_len, max_new_tokens,
            loops, engram_on, stop_token, rep_penalty, temperature, seed,
            H->d_out, H->d_olens
        );
    } else {
        birdshot_ternary_solo_kernel<<<batch, 512, sizeof(SoloSmem), H->stream>>>(
            H->d_core_u2, H->engram, H->d_states,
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

void birdshot_ternary_destroy(void* handle) {
    TernaryHandle* H = (TernaryHandle*)handle;
    if (!H) return;
    BS_CHECK_CUDA(cudaSetDevice(H->device_id));
    if (H->d_core_u2) cudaFree(H->d_core_u2);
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
