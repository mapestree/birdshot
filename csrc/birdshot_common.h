// birdshot_common.h — Shared constants, binary format headers, Engram hashing, and sampling RNG
// for Birdshot v4 Blackwell (sm_120) persistent CUDA engines (Ternary & NVFP4).

#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

namespace birdshot {

#ifndef BS_DIM
#define BS_DIM 256
#endif
#ifndef BS_FFN
#define BS_FFN 768
#endif
#ifndef BS_HEADS
#define BS_HEADS 8
#endif
#ifndef BS_KV_HEADS
#define BS_KV_HEADS 2
#endif
#ifndef BS_E_GATES
#define BS_E_GATES (BS_DIM / 64)
#endif
#ifndef BS_BLKS
#define BS_BLKS 6
#endif
#ifndef BS_ENGRAM_MB
#define BS_ENGRAM_MB 256
#endif

static constexpr int VOCAB      = 4096;
static constexpr int DIM        = BS_DIM;
static constexpr int FFN_DIM    = BS_FFN;
static constexpr int N_HEADS    = BS_HEADS;
static constexpr int N_KV_HEADS = BS_KV_HEADS;
static constexpr int HEAD_D     = DIM / N_HEADS;       // 32
static constexpr int KV_DIM     = N_KV_HEADS * HEAD_D; // 64 or 128
static constexpr int CTX_LEN    = 1024;
static constexpr int N_BLKS     = BS_BLKS;             // B0 prelude, B1..(N_BLKS-2) looped core, B_{N_BLKS-1} coda
static constexpr int N_LOOP_BLK = N_BLKS - 2;
static constexpr int MAX_R      = 3;
static constexpr int E_TABS     = 12;
static constexpr int E_DIM      = 64;
static constexpr int E_IN_DIM   = 128; // concat(e_local[64], e_long[64])
static constexpr int E_GATES    = BS_E_GATES;
static constexpr int E_GATE_DIM = DIM / E_GATES; // 64
static constexpr int PAD_ID     = 0;
static constexpr int BOS_ID     = 1;
static constexpr int EOS_ID     = 2;
static constexpr int SEEN_WORDS = VOCAB / 32; // 128 uint32_t (512 bytes)

static constexpr size_t ENGRAM_ROWS  = (size_t)BS_ENGRAM_MB * 16384ULL; // 64M->1M, 256M->4M, 1024M->16M
static constexpr size_t ENGRAM_BYTES = ENGRAM_ROWS * (size_t)E_DIM;     // Exact 64 / 256 / 1024 MiB

// Binary file magic headers (separate core.bin + engram_<domain>.bin for <50 ms hot-swap!)
static constexpr char CORE_MAGIC_TERNARY[8] = {'B','S','V','4','T','E','R','N'};
static constexpr char CORE_MAGIC_NVFP4[8]   = {'B','S','V','4','F','P','4',' '};
static constexpr char CARTRIDGE_MAGIC[8]    = {'B','S','E','N','G','2','5','6'};
static constexpr uint32_t FORMAT_VERSION    = 1u;

#define BS_CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[birdshot-cuda] error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static inline void read_exact(FILE* f, void* dst, size_t n) {
    if (fread(dst, 1, n, f) != n) {
        fprintf(stderr, "[birdshot-cuda] unexpected EOF reading %zu bytes\n", n);
        exit(1);
    }
}

// Fast stateless Philox-like hash for in-kernel Gumbel-max temperature sampling (deterministic per seed/seq/pos/tok)
__device__ __forceinline__ float gumbel_noise(uint64_t seed, int seq_id, int pos, int tok_id) {
    uint32_t h = (uint32_t)(seed ^ (seed >> 32));
    h ^= (uint32_t)seq_id * 0x9E3779B1u;
    h ^= (uint32_t)pos    * 0x85EBCA77u;
    h ^= (uint32_t)tok_id * 0xC2B2AE3Du;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    // Uniform u in (2^-24, 1 - 2^-24) -> Gumbel(-log(-log(u)))
    float u = ((float)(h & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

// Shared Birdshot 12-head Engram hash function (exact match to src/model.py EngramMemory.compute_all_hashes!)
__device__ __forceinline__ void compute_engram_12_hashes(
    const int* __restrict__ seq,
    int pos,
    uint32_t& anc_w0,
    uint32_t& anc_w1,
    uint32_t& anc_w2,
    const uint32_t* __restrict__ canonical_id,
    const uint8_t* __restrict__ is_word_start,
    uint32_t out_rows[E_TABS]
) {
    constexpr uint32_t HMULT[5] = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu, 0x165667B1u};
    constexpr uint32_t HSALT[12] = {
        0x00000000u, 0xA5A55A5Au, 0x3C6EF372u, 0xBB67AE85u,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
        0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u
    };
    constexpr uint32_t BIG_ROWS   = (uint32_t)((524288ULL * (uint64_t)BS_ENGRAM_MB) / 256ULL);
    constexpr uint32_t SMALL_ROWS = (uint32_t)((262144ULL * (uint64_t)BS_ENGRAM_MB) / 256ULL);
    constexpr uint32_t BIG_MASK   = BIG_ROWS - 1u;
    constexpr uint32_t SMALL_MASK = SMALL_ROWS - 1u;
    constexpr uint32_t OFFSETS[12] = {
        0u,
        BIG_ROWS,
        BIG_ROWS + SMALL_ROWS,
        BIG_ROWS + 2u * SMALL_ROWS,
        BIG_ROWS + 3u * SMALL_ROWS,
        BIG_ROWS + 4u * SMALL_ROWS,
        BIG_ROWS + 5u * SMALL_ROWS,
        2u * BIG_ROWS + 5u * SMALL_ROWS,
        3u * BIG_ROWS + 5u * SMALL_ROWS,
        4u * BIG_ROWS + 5u * SMALL_ROWS,
        4u * BIG_ROWS + 6u * SMALL_ROWS,
        4u * BIG_ROWS + 7u * SMALL_ROWS
    };

    int tok_t    = seq[pos];
    int prev_raw = (pos > 0) ? seq[pos - 1] : PAD_ID;
    uint32_t prev_c = canonical_id[prev_raw];
    uint32_t curr_c = canonical_id[tok_t];
    // 12-bit token IDs for 4,096 vocab -> 24-bit word-start pair signature
    uint32_t pair_val = ((prev_c & 0xFFFu) << 12) | (curr_c & 0xFFFu);

    bool is_reset  = (tok_t == EOS_ID) || (tok_t == PAD_ID);
    bool is_anchor = (is_word_start[prev_raw] != 0) && (!is_reset) && (prev_raw != PAD_ID);
    if (is_reset) {
        anc_w0 = 0u; anc_w1 = 0u; anc_w2 = 0u;
    } else if (is_anchor) {
        anc_w2 = anc_w1; anc_w1 = anc_w0; anc_w0 = pair_val;
    }
    uint32_t anc[3] = {anc_w0, anc_w1, anc_w2};

    uint32_t c_lag[8];
    #pragma unroll
    for (int l = 0; l < 8; l++) {
        c_lag[l] = (pos >= l) ? canonical_id[seq[pos - l]] : (uint32_t)PAD_ID;
    }

    // T00: exact raw 2-gram (BIG_ROWS)
    {
        uint32_t raw_pair = (((uint32_t)prev_raw & 0xFFFu) << 12) | ((uint32_t)tok_t & 0xFFFu);
        uint32_t h = (raw_pair * HMULT[0]) ^ (raw_pair >> 7);
        out_rows[0] = ((h ^ (h >> 16)) & BIG_MASK) + OFFSETS[0];
    }
    auto h2 = [&](int ti, int l0, int l1, uint32_t mask) {
        uint32_t h = HSALT[ti] ^ (c_lag[l0] * HMULT[ti % 5]) ^ (c_lag[l1] * HMULT[(ti + 1) % 5]);
        return ((h ^ (h >> 16)) & mask) + OFFSETS[ti];
    };
    auto h3 = [&](int ti, int l0, int l1, int l2, uint32_t mask) {
        uint32_t h = HSALT[ti] ^ (c_lag[l0] * HMULT[ti % 5]) ^ (c_lag[l1] * HMULT[(ti + 1) % 5]) ^ (c_lag[l2] * HMULT[(ti + 2) % 5]);
        return ((h ^ (h >> 16)) & mask) + OFFSETS[ti];
    };
    auto h4 = [&](int ti, int l0, int l1, int l2, int l3, uint32_t mask) {
        uint32_t h = HSALT[ti] ^ (c_lag[l0] * HMULT[ti % 5]) ^ (c_lag[l1] * HMULT[(ti + 1) % 5]) ^ (c_lag[l2] * HMULT[(ti + 2) % 5]) ^ (c_lag[l3] * HMULT[(ti + 3) % 5]);
        return ((h ^ (h >> 16)) & mask) + OFFSETS[ti];
    };
    auto h5 = [&](int ti, int l0, int l1, int l2, int l3, int l4, uint32_t mask) {
        uint32_t h = HSALT[ti] ^ (c_lag[l0] * HMULT[ti % 5]) ^ (c_lag[l1] * HMULT[(ti + 1) % 5]) ^ (c_lag[l2] * HMULT[(ti + 2) % 5]) ^ (c_lag[l3] * HMULT[(ti + 3) % 5]) ^ (c_lag[l4] * HMULT[(ti + 4) % 5]);
        return ((h ^ (h >> 16)) & mask) + OFFSETS[ti];
    };
    // Local group (T01..T05)
    out_rows[1] = h2(1, 0, 1, SMALL_MASK);
    out_rows[2] = h3(2, 0, 1, 2, SMALL_MASK);
    out_rows[3] = h3(3, 0, 1, 2, SMALL_MASK);
    out_rows[4] = h4(4, 0, 1, 2, 3, SMALL_MASK);
    out_rows[5] = h4(5, 0, 1, 2, 3, SMALL_MASK);
    // Long / skip group (T06..T08)
    out_rows[6] = h5(6, 0, 1, 2, 3, 5, BIG_MASK);
    out_rows[7] = h5(7, 0, 1, 2, 4, 6, BIG_MASK);
    out_rows[8] = h5(8, 0, 1, 3, 5, 7, BIG_MASK);
    // Causal anchor ring (T09..T11)
    {
        uint32_t h = HSALT[9] ^ (curr_c * HMULT[9 % 5]) ^ (anc[0] * HMULT[10 % 5]) ^ (anc[1] * HMULT[11 % 5]) ^ (anc[2] * HMULT[12 % 5]);
        out_rows[9] = ((h ^ (h >> 16)) & SMALL_MASK) + OFFSETS[9];
    }
    {
        uint32_t h = HSALT[10] ^ (curr_c * HMULT[10 % 5]) ^ (anc[0] * HMULT[11 % 5]) ^ (anc[1] * HMULT[12 % 5]);
        out_rows[10] = ((h ^ (h >> 16)) & SMALL_MASK) + OFFSETS[10];
    }
    {
        uint32_t h = HSALT[11] ^ (curr_c * HMULT[11 % 5]) ^ (anc[0] * HMULT[12 % 5]) ^ (anc[1] * HMULT[13 % 5]) ^ (anc[2] * HMULT[14 % 5]);
        out_rows[11] = ((h ^ (h >> 16)) & SMALL_MASK) + OFFSETS[11];
    }
}

} // namespace birdshot
