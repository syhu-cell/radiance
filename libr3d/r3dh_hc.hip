/* r3dh_hc.hip -- the gated residual's (hyper-connection) entry op for RDNA3.
 *
 * Ported from libref/ref_hc.cpp's ref_hc_enter (the host oracle) and libr4d's
 * r4d_rad_hc_enter. `hc_enter` writes hc identical copies of each row of x into
 * the wide residual stream h, whose row is hc*n wide:
 *
 *     h[r*hrow + (c*n + i)] = x[r*xrow + i]      for c in [0, hc), i in [0, n)
 *
 * bf16 in and out; every copy is a bit-exact duplicate of x.
 */
#include "r3dh_args.h"
#include "r3dh_wmma.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

constexpr uint32_t kThreads = 256;

__global__ void hc_enter_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ h,
                                long long rows, long long n, int hc,
                                long long xrow, long long hrow) {
    const long long r = blockIdx.y;
    if (r >= rows) return;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint16_t v = x[r * xrow + i];
    const long long hb = r * hrow;
    for (int c = 0; c < hc; ++c) h[hb + (long long)c * n + i] = v;
}

}  /* namespace */

extern "C" int r3dh_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = r3dh_opt(a, 0);
    const RadTensor* h = r3dh_opt(a, 1);
    if (!x || !h) return RAD_E_INVAL;
    if (!r3dh_p(x) || !r3dh_wp(h)) return RAD_E_INVAL;

    const long long n  = r3dh_geti_or(a, "n", 0);
    const long long hc = r3dh_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2) return RAD_E_SHAPE;

    long long xrows = 0, hrows = 0;
    const long long xrow = r3dh_rows_pitch(x, n, &xrows);
    const long long hrow = r3dh_rows_pitch(h, hc * n, &hrows);
    if (xrow < 0 || hrow < 0) return RAD_E_STRIDE;
    if (xrows < hrows) return RAD_E_SHAPE;
    const long long rows = hrows;

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_enter_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)s, (const uint16_t*)r3dh_p(x), (uint16_t*)r3dh_wp(h),
                       rows, n, (int)hc, xrow, hrow);
    return (int)hipGetLastError();
}

/* ------------------------------------------------------------------ hc_write */
/* h[s] += inj[s] * y, in place on the unnormed stream the paired read was given:
 *
 *     h[r*hrow + (c*n + i)] += inj[r*irow + c] * y[r*yrow + i]     for each stream c
 *
 * bf16 in and out; the sum is taken in f32 and rounded once to bf16, as every store in
 * this library rounds (libref's ref_hc_write agrees on the operands and the order). */
namespace {

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__global__ void hc_write_kernel(const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj,
                                uint16_t* __restrict__ h,
                                long long rows, long long n, int hc,
                                long long yrow, long long irow, long long hrow) {
    const long long r = blockIdx.y;
    if (r >= rows) return;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float yv = bf2f(y[r * yrow + i]);
    for (int c = 0; c < hc; ++c) {
        const float g = bf2f(inj[r * irow + c]);
        const long long j = r * hrow + (long long)c * n + i;
        h[j] = f2bf(bf2f(h[j]) + g * yv);
    }
}

}  /* namespace */

extern "C" int r3dh_rad_hc_write(const RadArgs* a, RadStream s) {
    const RadTensor* y   = r3dh_opt(a, 0);
    const RadTensor* inj = r3dh_opt(a, 1);
    const RadTensor* h   = r3dh_opt(a, 2);
    if (!y || !inj || !h) return RAD_E_INVAL;

    const long long n  = r3dh_geti_or(a, "n", 0);
    const long long hc = r3dh_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2) return RAD_E_SHAPE;

    long long yrows = 0, irows = 0, hrows = 0;
    const long long yrow = r3dh_rows_pitch(y, n, &yrows);
    const long long irow = r3dh_rows_pitch(inj, hc, &irows);
    const long long hrow = r3dh_rows_pitch(h, hc * n, &hrows);
    if (yrow < 0 || irow < 0 || hrow < 0) return RAD_E_STRIDE;
    long long rows = yrows;
    if (irows < rows) rows = irows;
    if (hrows < rows) rows = hrows;

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_write_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)s, (const uint16_t*)r3dh_p(y), (const uint16_t*)r3dh_p(inj),
                       (uint16_t*)r3dh_wp(h), rows, n, (int)hc, yrow, irow, hrow);
    return (int)hipGetLastError();
}

/* ------------------------------------------------------------------ qsa_score */
/* The QSA indexer's block score, from libref/ref_qsa.cpp's ref_qsa_score:
 *
 *     score[m][b] = (sum over heads h of relu(q[m][h] . bk[bt[seq(m)][b]])) / sqrt(n)
 *
 * b runs below min(nc[seq], the table's width, the score plane's width); a negative page id
 * scores -inf. Columns past the bound and rows no sequence of `cu` holds are not written.
 *
 * One workgroup per (query row, 16-block tile): four waves, each owning four blocks. A block key
 * is read once for all heads; each head's dot is a wave reduction over the n dims.
 */
namespace {

constexpr int kWaveSize = 32;
constexpr int kWavesPerBlock = 4;
constexpr int kBlocksPerWave = 4;
constexpr int kBlocksPerWg = kWavesPerBlock * kBlocksPerWave;

__device__ __forceinline__ float qsa_wave_reduce(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ int qsa_seq_of(const int* cu, int n_seq, long long m) {
    int lo = 0, hi = n_seq;              /* invariant: cu[lo] <= m < cu[hi] */
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if ((long long)cu[mid] <= m) lo = mid; else hi = mid;
    }
    return lo;
}




/* ------------------------------------------------------------------ qsa_score v3 (WMMA)
 *
 * One wave owns a 16-query x 16-block tile: q and the block keys are staged in LDS
 * once, then every head is a 16x16x16 bf16 wave MMA over the n dims. The score is
 * sum_h relu(dot_h) / sqrt(n), so the four accumulators fold together in registers
 * at the end. A tile whose rows do not all belong to one sequence (a batch straddling
 * two requests) falls back to the scalar form for the rows that differ.
 */
/* The staged tiles carry a pad of 8 elements on each row pitch: a row start then lands
 * four 32-bit banks away from the next instead of on the same one, which is what turns the
 * fragment gather from a 32-way bank conflict into a 4-way one. 16-byte aligned, so a
 * 16-wide bf16 fragment is two uint4 loads. */
constexpr int kQsaPad        = 8;
constexpr int kQsaV3Rows    = 16;   /* queries a workgroup owns */
constexpr int kQsaV3Cols    = 16;   /* blocks a workgroup owns */
constexpr int kQsaV3Threads = 32;   /* one wave */

__device__ __forceinline__ float qsa_v3_scalar_row(const uint16_t* __restrict__ q, long long q_rs,
                                                   const uint16_t* __restrict__ bk, long long pg_rs,
                                                   const int* __restrict__ bt, long long bt_rs,
                                                   long long bt_cs, long long row, long long seq,
                                                   long long b, int n, int heads, float rn) {
    /* bt is indexed by sequence, never by row: a row is only how we name the query. */
    const int pg = (seq >= 0) ? bt[seq * bt_rs + b * bt_cs] : -1;
    if (pg < 0) return -INFINITY;
    const uint16_t* kp = bk + (long long)pg * pg_rs;
    float sum = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const uint16_t* qp = q + row * q_rs + (long long)h * n;
        float d = 0.0f;
        for (int i = 0; i < n; ++i) d += bf2f(qp[i]) * bf2f(kp[i]);
        sum += fmaxf(d, 0.0f);
    }
    return sum / rn;
}

__device__ __forceinline__ v16bf qsa_ld_frag(const __bf16* p) {
    union { uint4 v[2]; v16bf f; } q;
    q.v[0] = *reinterpret_cast<const uint4*>(p);
    q.v[1] = *reinterpret_cast<const uint4*>(p + 8);
    return q.f;
}

__global__ void qsa_score_kernel_v3(const uint16_t* __restrict__ q, long long q_rs,
                                    const uint16_t* __restrict__ bk, long long pg_rs,
                                    const int* __restrict__ bt, long long bt_rs, long long bt_cs,
                                    const int* __restrict__ cu, const int* __restrict__ nc,
                                    float* __restrict__ o, long long o_rs,
                                    long long M, long long nb, int n, int heads,
                                    long long n_seq, float rn) {
    extern __shared__ __bf16 sh[];
    const int qn   = heads * n;
    const int qpit = qn + kQsaPad;            /* elements a staged query row occupies */
    const int kpit = n + kQsaPad;             /* elements a staged block key occupies */
    __bf16* q_sh = sh;                        /* kQsaV3Rows * qpit */
    __bf16* k_sh = sh + (long long)kQsaV3Rows * qpit;   /* kQsaV3Cols * kpit */

    const int lane = threadIdx.x;
    const long long m0 = (long long)blockIdx.y * kQsaV3Rows;
    const long long b0 = (long long)blockIdx.x * kQsaV3Cols;

    __shared__ int s_row[kQsaV3Rows];
    __shared__ int nbs_row[kQsaV3Rows];
    __shared__ int pg_col[kQsaV3Cols];

    if (lane == 0) {
        for (int r = 0; r < kQsaV3Rows; ++r) {
            const long long m = m0 + r;
            const int sq = (m < M) ? qsa_seq_of(cu, (int)n_seq, m) : -1;
            s_row[r] = sq;
            long long nb_r = 0;
            if (sq >= 0) { nb_r = nc[sq]; if (nb_r > nb) nb_r = nb; }
            nbs_row[r] = (int)nb_r;
        }
        const int sq0 = s_row[0];
        for (int c = 0; c < kQsaV3Cols; ++c) {
            const long long b = b0 + c;
            int pg = -1;
            if (sq0 >= 0 && b < nbs_row[0]) pg = bt[sq0 * bt_rs + b * bt_cs];
            pg_col[c] = pg;
        }
    }
    __syncthreads();

    const int s0 = s_row[0];

    /* stage q rows (only those the wave can use share s0; mixed rows recompute later) */
    {
        const int chunks = qn / 8;                     /* per row */
        for (int r = 0; r < kQsaV3Rows; ++r) {
            const long long m = m0 + r;
            for (int t = lane; t < chunks; t += kQsaV3Threads) {
                const int e0 = t * 8;
                uint4 v;
                if (m < M) v = *reinterpret_cast<const uint4*>(q + m * q_rs + e0);
                else       v = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(q_sh + (long long)r * qpit + e0) = v;
            }
        }
    }
    /* stage the 16 block keys; a column with no page stages zeros */
    {
        const int chunks = n / 8;                      /* per column */
        for (int c = 0; c < kQsaV3Cols; ++c) {
            const int pg = pg_col[c];
            for (int t = lane; t < chunks; t += kQsaV3Threads) {
                const int e0 = t * 8;
                uint4 v;
                if (pg >= 0) v = *reinterpret_cast<const uint4*>(bk + (long long)pg * pg_rs + e0);
                else         v = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(k_sh + (long long)c * kpit + e0) = v;
            }
        }
    }
    __syncthreads();
    (void)s0;

    const int prow = lane & 15;    /* A: the query row this lane holds */
    const int pcol = lane & 15;    /* B: the block column this lane holds */
    v8f acc[8];
    for (int h = 0; h < heads && h < 8; ++h) {
        v8f a = {0,0,0,0,0,0,0,0};
        const __bf16* qrow = q_sh + (long long)prow * qpit + (long long)h * n;
        const __bf16* krow = k_sh + (long long)pcol * kpit;
        for (int kt = 0; kt + 16 <= n; kt += 16) {
            const v16bf fa = qsa_ld_frag(qrow + kt);
            const v16bf fb = qsa_ld_frag(krow + kt);
            a = halo::mma(fa, fb, a);
        }
        acc[h] = a;
    }
    for (int h = heads; h < 8; ++h) { for (int e = 0; e < 8; ++e) acc[h][e] = 0.0f; }

    const int half = lane >> 4;
    for (int e = 0; e < 8; ++e) {
        const int r = 2 * e + half;
        const long long m = m0 + r;
        if (m >= M) continue;
        const long long b = b0 + pcol;
        if (b >= nbs_row[r]) continue;
        float v;
        if (s_row[r] != s0) {
            v = qsa_v3_scalar_row(q, q_rs, bk, pg_rs, bt, bt_rs, bt_cs, m, s_row[r], b, n, heads, rn);
        } else if (pg_col[pcol] < 0) {
            v = -INFINITY;
        } else {
            float sum = 0.0f;
            for (int h = 0; h < heads && h < 8; ++h) sum += fmaxf(acc[h][e], 0.0f);
            v = sum / rn;
        }
        o[m * o_rs + b] = v;
    }
}

/* ------------------------------------------------------------------ qsa_score v5
 *
 * v4 gave each workgroup one wave and one 16-block tile: 32 threads, 20 KiB of LDS, so a
 * CU held about three workgroups and the wave MMA latency never hid. v5 widens the tile
 * instead of shrinking it: eight waves share ONE staged query tile and each owns its own
 * 16 blocks, so the query tile is staged once for 128 blocks instead of once per 16, the
 * grid is eight times smaller, and a CU now runs eight waves of work.
 */
constexpr int kQsaV5Waves = 8;
constexpr int kQsaV5Cols  = kQsaV5Waves * 16;     /* blocks a workgroup owns */
constexpr int kQsaV5Threads = kQsaV5Waves * 32;

__global__ void qsa_score_kernel_v5(const uint16_t* __restrict__ q, long long q_rs,
                                    const uint16_t* __restrict__ bk, long long pg_rs,
                                    const int* __restrict__ bt, long long bt_rs, long long bt_cs,
                                    const int* __restrict__ cu, const int* __restrict__ nc,
                                    float* __restrict__ o, long long o_rs,
                                    long long M, long long nb, int n, int heads,
                                    long long n_seq, float rn) {
    extern __shared__ __bf16 sh[];
    const int qn   = heads * n;
    const int qpit = qn + kQsaPad;
    const int kpit = n + kQsaPad;
    __bf16* q_sh = sh;                                     /* kQsaV3Rows * qpit */
    __bf16* k_sh = sh + (long long)kQsaV3Rows * qpit;      /* kQsaV5Cols * kpit */

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const long long m0 = (long long)blockIdx.y * kQsaV3Rows;
    const long long b0 = (long long)blockIdx.x * kQsaV5Cols;

    __shared__ int s_row[kQsaV3Rows];
    __shared__ int nbs_row[kQsaV3Rows];
    __shared__ int pg_col[kQsaV5Cols];

    if (tid == 0) {
        for (int r = 0; r < kQsaV3Rows; ++r) {
            const long long m = m0 + r;
            const int sq = (m < M) ? qsa_seq_of(cu, (int)n_seq, m) : -1;
            s_row[r] = sq;
            long long nb_r = 0;
            if (sq >= 0) { nb_r = nc[sq]; if (nb_r > nb) nb_r = nb; }
            nbs_row[r] = (int)nb_r;
        }
    }
    __syncthreads();

    /* every column's page id, one thread a column */
    {
        const int sq0 = s_row[0];
        const long long b = b0 + tid;
        int pg = -1;
        if (tid < kQsaV5Cols && sq0 >= 0 && b < (long long)nbs_row[0])
            pg = bt[sq0 * bt_rs + b * bt_cs];
        if (tid < kQsaV5Cols) pg_col[tid] = pg;
    }
    __syncthreads();

    const int s0 = s_row[0];

    /* stage the 16 query rows once for all eight waves */
    {
        const int chunks = qn / 8;
        for (int r = 0; r < kQsaV3Rows; ++r) {
            const long long m = m0 + r;
            for (int t = tid; t < chunks; t += kQsaV5Threads) {
                const int e0 = t * 8;
                uint4 v;
                if (m < M) v = *reinterpret_cast<const uint4*>(q + m * q_rs + e0);
                else       v = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(q_sh + (long long)r * qpit + e0) = v;
            }
        }
        /* this wave's own sixteen block keys */
        const int base = wave * 16;
        const int kchunks = n / 8;
        for (int c = 0; c < 16; ++c) {
            const int pg = pg_col[base + c];
            const __bf16* dst = k_sh + (long long)(base + c) * kpit;
            for (int t = lane; t < kchunks; t += 32) {
                const int e0 = t * 8;
                uint4 v;
                if (pg >= 0) v = *reinterpret_cast<const uint4*>(bk + (long long)pg * pg_rs + e0);
                else         v = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(const_cast<__bf16*>(dst) + e0) = v;
            }
        }
    }
    __syncthreads();

    const int prow = lane & 15;
    const int pcol = lane & 15;
    const int col_base = wave * 16;
    v8f acc[8];
    for (int h = 0; h < heads && h < 8; ++h) {
        v8f a = {0,0,0,0,0,0,0,0};
        const __bf16* qrow = q_sh + (long long)prow * qpit + (long long)h * n;
        const __bf16* krow = k_sh + (long long)(col_base + pcol) * kpit;
        for (int kt = 0; kt + 16 <= n; kt += 16) {
            const v16bf fa = qsa_ld_frag(qrow + kt);
            const v16bf fb = qsa_ld_frag(krow + kt);
            a = halo::mma(fa, fb, a);
        }
        acc[h] = a;
    }
    for (int h = heads; h < 8; ++h) { for (int e = 0; e < 8; ++e) acc[h][e] = 0.0f; }

    const int half = lane >> 4;
    for (int e = 0; e < 8; ++e) {
        const int r = 2 * e + half;
        const long long m = m0 + r;
        if (m >= M) continue;
        const long long b = b0 + col_base + pcol;
        if (b >= (long long)nbs_row[r]) continue;
        float v;
        if (s_row[r] != s0) {
            v = qsa_v3_scalar_row(q, q_rs, bk, pg_rs, bt, bt_rs, bt_cs, m, s_row[r], b, n, heads, rn);
        } else if (pg_col[col_base + pcol] < 0) {
            v = -INFINITY;
        } else {
            float sum = 0.0f;
            for (int h = 0; h < heads && h < 8; ++h) sum += fmaxf(acc[h][e], 0.0f);
            v = sum / rn;
        }
        o[m * o_rs + b] = v;
    }
}


/* v2: one thread per (query row, block). The whole dot of one block lives in one lane,
 * so no wave reduction is needed, and a page key is read with 16-byte loads. The
 * page id is read once and the same key vector serves every head, as ref_qsa_score. */
__device__ __forceinline__ float qsa_dot8_bf16(const uint4& a, const uint4& b) {
    return bf2f((uint16_t)(a.x & 0xffffu)) * bf2f((uint16_t)(b.x & 0xffffu))
         + bf2f((uint16_t)(a.x >> 16))      * bf2f((uint16_t)(b.x >> 16))
         + bf2f((uint16_t)(a.y & 0xffffu)) * bf2f((uint16_t)(b.y & 0xffffu))
         + bf2f((uint16_t)(a.y >> 16))      * bf2f((uint16_t)(b.y >> 16))
         + bf2f((uint16_t)(a.z & 0xffffu)) * bf2f((uint16_t)(b.z & 0xffffu))
         + bf2f((uint16_t)(a.z >> 16))      * bf2f((uint16_t)(b.z >> 16))
         + bf2f((uint16_t)(a.w & 0xffffu)) * bf2f((uint16_t)(b.w & 0xffffu))
         + bf2f((uint16_t)(a.w >> 16))      * bf2f((uint16_t)(b.w >> 16));
}

/* ------------------------------------------------------------------ qsa_score v6 (decode)
 *
 * A decode step hands this op one row per sequence against the whole block table, so the live
 * work is (rows x blocks) and the per-thread form leaves the card idle: a few hundred workgroups,
 * each thread walking sixteen 16-byte loads in a chain. v6 turns the shape around: a warp owns one
 * block, its 32 lanes split the heads*n elements sixteen apiece (one head a lane group of eight),
 * and five shuffles close the four head dots. The grid is then (blocks/8, rows) warps deep, which
 * is what the card wants at 75k blocks.
 */
constexpr int kQsaV6Warps = 8;

__global__ void qsa_score_kernel_v6(const uint16_t* __restrict__ q, long long q_rs,
                                    const uint16_t* __restrict__ bk, long long pg_rs,
                                    const int* __restrict__ bt, long long bt_rs, long long bt_cs,
                                    const int* __restrict__ cu, const int* __restrict__ nc,
                                    float* __restrict__ o, long long o_rs,
                                    long long M, long long nb, int n, int heads,
                                    long long n_seq, float rn) {
    const long long m = blockIdx.y;
    if (m >= M) return;

    __shared__ int s_seq;
    if (threadIdx.x == 0) s_seq = qsa_seq_of(cu, (int)n_seq, m);
    __syncthreads();
    const int s = s_seq;
    if (s < 0) return;

    long long nbs = nc[s];
    if (nbs > nb) nbs = nb;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long b = (long long)blockIdx.x * kQsaV6Warps + warp;
    if (b >= nbs) return;

    const int pg = bt[s * bt_rs + b * bt_cs];
    if (pg < 0) { if (lane == 0) o[m * o_rs + b] = -INFINITY; return; }

    /* lane l covers elements [16l, 16l + 16) of the heads*n space; n is a multiple of 128, so a
     * lane's sixteen lie inside head l / (n / 16). */
    const int per = n / 16;                 /* lanes a head spans */
    const int h = lane / per;               /* the head this lane contributes to */
    const int off = (lane % per) * 16;      /* its sixteen elements inside that head */
    const uint16_t* kp = bk + (long long)pg * pg_rs;
    const uint16_t* qp = q + m * q_rs + (long long)h * n + off;
    float d = 0.0f;
    if (((q_rs & 7) == 0) && ((pg_rs & 7) == 0) && ((off & 7) == 0)) {
        const uint4 a0 = *reinterpret_cast<const uint4*>(qp);
        const uint4 b0 = *reinterpret_cast<const uint4*>(kp + off);
        const uint4 a1 = *reinterpret_cast<const uint4*>(qp + 8);
        const uint4 b1 = *reinterpret_cast<const uint4*>(kp + off + 8);
        d = qsa_dot8_bf16(a0, b0) + qsa_dot8_bf16(a1, b1);
    } else {
        for (int i = 0; i < 16; ++i) d += bf2f(qp[i]) * bf2f(kp[off + i]);
    }
    /* Close the head inside its lane group (per lanes), then the heads over the warp. Every
     * lane of a group ends with that head's full dot, so the cross-group sum counts each head
     * `per` times and the store divides it back out. */
    for (int mask = 1; mask < per; mask <<= 1) d += __shfl_xor(d, mask);
    float rf = fmaxf(d, 0.0f);
    for (int mask = per; mask < 32; mask <<= 1) rf += __shfl_xor(rf, mask);
    if (lane == 0) o[m * o_rs + b] = rf / ((float)per * rn);
}


/* ------------------------------------------------------------------ qsa_score v7
 *
 * v5 stages the query tile once for 128 blocks. v7 doubles the blocks a workgroup owns (two
 * 16-block tiles per wave) without growing LDS: the key buffer is reused, one round a tile, so
 * the query tile is staged once for 256 blocks and the grid halves again.
 */
constexpr int kQsaV7Tiles = 2;                      /* 16-block tiles a wave walks */
constexpr int kQsaV7Cols  = kQsaV5Waves * 16 * kQsaV7Tiles;

__global__ void qsa_score_kernel_v7(const uint16_t* __restrict__ q, long long q_rs,
                                    const uint16_t* __restrict__ bk, long long pg_rs,
                                    const int* __restrict__ bt, long long bt_rs, long long bt_cs,
                                    const int* __restrict__ cu, const int* __restrict__ nc,
                                    float* __restrict__ o, long long o_rs,
                                    long long M, long long nb, int n, int heads,
                                    long long n_seq, float rn) {
    extern __shared__ __bf16 sh[];
    const int qn   = heads * n;
    const int qpit = qn + kQsaPad;
    const int kpit = n + kQsaPad;
    __bf16* q_sh = sh;                                      /* kQsaV3Rows * qpit */
    __bf16* k_sh = sh + (long long)kQsaV3Rows * qpit;       /* 128 * kpit (reused a round) */

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const long long m0 = (long long)blockIdx.y * kQsaV3Rows;
    const long long b0 = (long long)blockIdx.x * kQsaV7Cols;

    __shared__ int s_row[kQsaV3Rows];
    __shared__ int nbs_row[kQsaV3Rows];
    __shared__ int pg_col[kQsaV5Cols];

    if (tid == 0) {
        for (int r = 0; r < kQsaV3Rows; ++r) {
            const long long m = m0 + r;
            const int sq = (m < M) ? qsa_seq_of(cu, (int)n_seq, m) : -1;
            s_row[r] = sq;
            long long nb_r = 0;
            if (sq >= 0) { nb_r = nc[sq]; if (nb_r > nb) nb_r = nb; }
            nbs_row[r] = (int)nb_r;
        }
    }
    __syncthreads();

    const int s0 = s_row[0];

    /* stage the query rows once for both rounds */
    {
        const int chunks = qn / 8;
        for (int r = 0; r < kQsaV3Rows; ++r) {
            const long long m = m0 + r;
            for (int t = tid; t < chunks; t += kQsaV5Threads) {
                const int e0 = t * 8;
                uint4 v;
                if (m < M) v = *reinterpret_cast<const uint4*>(q + m * q_rs + e0);
                else       v = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(q_sh + (long long)r * qpit + e0) = v;
            }
        }
    }
    __syncthreads();

    const int prow = lane & 15;
    const int pcol = lane & 15;
    const int half = lane >> 4;
    const int kchunks = n / 8;

    for (int tile = 0; tile < kQsaV7Tiles; ++tile) {
        const int col_base = wave * 16 * kQsaV7Tiles + tile * 16;
        /* stage this wave's sixteen keys for the round into its slice */
        for (int c = 0; c < 16; ++c) {
            const long long b = b0 + col_base + c;
            int pg = -1;
            if (s0 >= 0 && b < (long long)nbs_row[0]) pg = bt[s0 * bt_rs + b * bt_cs];
            pg_col[wave * 16 + c] = pg;
            const __bf16* dst = k_sh + (long long)(wave * 16 + c) * kpit;
            for (int t = lane; t < kchunks; t += 32) {
                const int e0 = t * 8;
                uint4 v;
                if (pg >= 0) v = *reinterpret_cast<const uint4*>(bk + (long long)pg * pg_rs + e0);
                else         v = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(const_cast<__bf16*>(dst) + e0) = v;
            }
        }
        __syncthreads();

        v8f acc[8];
        for (int h = 0; h < heads && h < 8; ++h) {
            v8f a = {0,0,0,0,0,0,0,0};
            const __bf16* qrow = q_sh + (long long)prow * qpit + (long long)h * n;
            const __bf16* krow = k_sh + (long long)(wave * 16 + pcol) * kpit;
            for (int kt = 0; kt + 16 <= n; kt += 16) {
                const v16bf fa = qsa_ld_frag(qrow + kt);
                const v16bf fb = qsa_ld_frag(krow + kt);
                a = halo::mma(fa, fb, a);
            }
            acc[h] = a;
        }
        for (int h = heads; h < 8; ++h) { for (int e = 0; e < 8; ++e) acc[h][e] = 0.0f; }

        for (int e = 0; e < 8; ++e) {
            const int r = 2 * e + half;
            const long long m = m0 + r;
            if (m >= M) continue;
            const long long b = b0 + col_base + pcol;
            if (b >= (long long)nbs_row[r]) continue;
            float v;
            if (s_row[r] != s0) {
                v = qsa_v3_scalar_row(q, q_rs, bk, pg_rs, bt, bt_rs, bt_cs, m, s_row[r], b, n, heads, rn);
            } else if (pg_col[wave * 16 + pcol] < 0) {
                v = -INFINITY;
            } else {
                float sum = 0.0f;
                for (int h = 0; h < heads && h < 8; ++h) sum += fmaxf(acc[h][e], 0.0f);
                v = sum / rn;
            }
            o[m * o_rs + b] = v;
        }
        __syncthreads();      /* the key buffer is reused next round */
    }
}

__global__ void qsa_score_kernel_v2(const uint16_t* __restrict__ q, long long q_rs,
                                    const uint16_t* __restrict__ bk, long long pg_rs,
                                    const int* __restrict__ bt, long long bt_rs, long long bt_cs,
                                    const int* __restrict__ cu, const int* __restrict__ nc,
                                    float* __restrict__ o, long long o_rs,
                                    long long M, long long nb, int n, int heads,
                                    long long n_seq, float rn) {
    const long long m = blockIdx.y;
    if (m >= M) return;

    __shared__ int s_seq;
    if (threadIdx.x == 0) s_seq = qsa_seq_of(cu, (int)n_seq, m);
    __syncthreads();
    const int s = s_seq;
    if (s < 0) return;

    long long nbs = nc[s];
    if (nbs > nb) nbs = nb;

    const long long b = (long long)blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (b >= nbs) return;

    const int pg = bt[s * bt_rs + b * bt_cs];
    if (pg < 0) { o[m * o_rs + b] = -INFINITY; return; }

    const uint16_t* kp = bk + (long long)pg * pg_rs;
    const uint16_t* qb = q + m * q_rs;
    float sum = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const uint16_t* qp = qb + (long long)h * n;
        float d = 0.0f;
        for (int i = 0; i + 8 <= n; i += 8) {
            const uint4 av = *reinterpret_cast<const uint4*>(qp + i);
            const uint4 bv = *reinterpret_cast<const uint4*>(kp + i);
            d += qsa_dot8_bf16(av, bv);
        }
        sum += fmaxf(d, 0.0f);
    }
    o[m * o_rs + b] = sum / rn;
}

__global__ void qsa_score_kernel(const uint16_t* __restrict__ q, long long q_rs,
                                 const uint16_t* __restrict__ bk, long long pg_rs,
                                 const int* __restrict__ bt, long long bt_rs, long long bt_cs,
                                 const int* __restrict__ cu, const int* __restrict__ nc,
                                 float* __restrict__ o, long long o_rs,
                                 long long M, long long nb, int n, int heads,
                                 long long n_seq, float rn) {
    const long long m = blockIdx.y;
    if (m >= M) return;

    __shared__ int s_seq;
    if (threadIdx.x == 0) s_seq = qsa_seq_of(cu, (int)n_seq, m);
    __syncthreads();
    const int s = s_seq;
    if (s < 0) return;

    long long nbs = nc[s];
    if (nbs > nb) nbs = nb;
    const long long nbs2 = nbs;

    const int lane = threadIdx.x & (kWaveSize - 1);
    const int wave = threadIdx.x / kWaveSize;

    for (int k = 0; k < kBlocksPerWave; ++k) {
        const long long b = (long long)blockIdx.x * kBlocksPerWg + wave * kBlocksPerWave + k;
        if (b >= nbs2) continue;
        const int pg = bt[s * bt_rs + b * bt_cs];
        if (pg < 0) {
            if (lane == 0) o[m * o_rs + b] = -INFINITY;
            continue;
        }
        float sum = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const uint16_t* qp = q + m * q_rs + (long long)h * n;
            const uint16_t* kp = bk + (long long)pg * pg_rs;
            float d = 0.0f;
            for (int i = lane; i < n; i += kWaveSize)
                d += bf2f(qp[i]) * bf2f(kp[i]);
            d = qsa_wave_reduce(d);
            sum += fmaxf(d, 0.0f);
        }
        if (lane == 0) o[m * o_rs + b] = sum / rn;
    }
}

}  /* namespace */

extern "C" int r3dh_rad_qsa_score(const RadArgs* a, RadStream st) {
    const RadTensor* q  = r3dh_opt(a, 0);
    const RadTensor* bk = r3dh_opt(a, 1);
    const RadTensor* bt = r3dh_opt(a, 2);
    const RadTensor* cu = r3dh_opt(a, 3);
    const RadTensor* nc = r3dh_opt(a, 4);
    const RadTensor* o  = r3dh_opt(a, 5);
    if (!q || !bk || !bt || !cu || !nc || !o) return RAD_E_INVAL;
    if (bt->rank != 2 || o->rank != 2 || bk->rank < 2) return RAD_E_SHAPE;

    const long long n     = r3dh_geti_or(a, "n", 0);
    const int       heads = (int)r3dh_geti_or(a, "heads", 0);
    if (n <= 0 || heads <= 0) return RAD_E_SHAPE;

    const long long M    = o->shape[0];
    const long long nb   = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    const long long n_seq = r3dh_numel(cu) - 1;
    const long long pages = bk->shape[0];
    if (M <= 0 || nb <= 0 || n_seq <= 0 || pages <= 0) return RAD_E_SHAPE;

    long long qrows = 0, qn = 0;
    if (r3dh_rows_of(q, &qrows, &qn) != RAD_OK) return RAD_E_SHAPE;
    if (qrows < M || qn != heads * n) return RAD_E_SHAPE;
    if (r3dh_numel(bk) / pages != n) return RAD_E_SHAPE;

    const long long q_rs  = r3dh_row_pitch(q);
    const long long pg_rs = bk->stride[0];
    const long long bt_rs = bt->stride[0], bt_cs = bt->stride[1];
    const long long o_rs  = o->stride[0];
    const float rn = sqrtf((float)n);

    static const bool qsa_v1 = std::getenv("R3D_QSA_V1") != nullptr;
    static const bool qsa_v2 = std::getenv("R3D_QSA_V2") != nullptr;
    const bool qsa_vec = ((n % 8) == 0) && ((q_rs % 8) == 0) && ((pg_rs % 8) == 0);
    /* A decode step hands this op one row per sequence (M is small); a 16-row tile would
     * compute fifteen rows nobody reads, so the per-thread form owns that case. */
    const bool qsa_wmma = ((n % 16) == 0) && heads >= 1 && heads <= 8 && qsa_vec && !qsa_v2 &&
                          (M >= kQsaV3Rows);
    /* A decode step (few rows, the whole block table) fills a warp a block. */
    const int qsa_per = n / 16;
    const bool qsa_dec = !qsa_wmma && !qsa_v2 && !qsa_v1 && qsa_vec &&
                         ((n % 16) == 0) && heads >= 1 && heads <= 8 && (M < kQsaV3Rows) &&
                         qsa_per >= 1 && (qsa_per & (qsa_per - 1)) == 0 && qsa_per * heads <= 32;
    const bool qsa_v5 = qsa_wmma && !std::getenv("R3D_QSA_V4");
    /* v7 measured 5650 against v5 5649 tok/s at 300K: the query tile is already amortised at
     * 128 blocks a workgroup, so this stays opt-in. */
    const bool qsa_v7 = qsa_v5 && std::getenv("R3D_QSA_V7");
    if (qsa_v7) {
    const size_t shb = (size_t)(kQsaV3Rows * (heads * n + kQsaPad) +
                               kQsaV5Cols * (n + kQsaPad)) * sizeof(__bf16);
    const unsigned gx = (unsigned)((nb + kQsaV7Cols - 1) / kQsaV7Cols);
    const unsigned gy = (unsigned)((M + kQsaV3Rows - 1) / kQsaV3Rows);
    qsa_score_kernel_v7<<<dim3(gx, gy), dim3(kQsaV5Threads), shb, (hipStream_t)st>>>(
        (const uint16_t*)r3dh_p(q), q_rs,
        (const uint16_t*)r3dh_p(bk), pg_rs,
        (const int*)r3dh_p(bt), bt_rs, bt_cs,
        (const int*)r3dh_p(cu), (const int*)r3dh_p(nc),
        (float*)r3dh_wp(o), o_rs,
        M, nb, (int)n, heads, n_seq, rn);
    } else if (qsa_dec) {
    const unsigned gx = (unsigned)((nb + kQsaV6Warps - 1) / kQsaV6Warps);
    qsa_score_kernel_v6<<<dim3(gx, (unsigned)M), dim3(kQsaV6Warps * 32), 0, (hipStream_t)st>>>(
        (const uint16_t*)r3dh_p(q), q_rs,
        (const uint16_t*)r3dh_p(bk), pg_rs,
        (const int*)r3dh_p(bt), bt_rs, bt_cs,
        (const int*)r3dh_p(cu), (const int*)r3dh_p(nc),
        (float*)r3dh_wp(o), o_rs,
        M, nb, (int)n, heads, n_seq, rn);
    } else if (qsa_v5) {
    const size_t shb = (size_t)(kQsaV3Rows * (heads * n + kQsaPad) +
                               kQsaV5Cols * (n + kQsaPad)) * sizeof(__bf16);
    const unsigned gx = (unsigned)((nb + kQsaV5Cols - 1) / kQsaV5Cols);
    const unsigned gy = (unsigned)((M + kQsaV3Rows - 1) / kQsaV3Rows);
    qsa_score_kernel_v5<<<dim3(gx, gy), dim3(kQsaV5Threads), shb, (hipStream_t)st>>>(
        (const uint16_t*)r3dh_p(q), q_rs,
        (const uint16_t*)r3dh_p(bk), pg_rs,
        (const int*)r3dh_p(bt), bt_rs, bt_cs,
        (const int*)r3dh_p(cu), (const int*)r3dh_p(nc),
        (float*)r3dh_wp(o), o_rs,
        M, nb, (int)n, heads, n_seq, rn);
    } else if (qsa_wmma) {
    const size_t shb = (size_t)(kQsaV3Rows * (heads * n + kQsaPad) +
                            kQsaV3Cols * (n + kQsaPad)) * sizeof(__bf16);
    const unsigned gx = (unsigned)((nb + kQsaV3Cols - 1) / kQsaV3Cols);
    const unsigned gy = (unsigned)((M + kQsaV3Rows - 1) / kQsaV3Rows);
    qsa_score_kernel_v3<<<dim3(gx, gy), dim3(kQsaV3Threads), shb, (hipStream_t)st>>>(
        (const uint16_t*)r3dh_p(q), q_rs,
        (const uint16_t*)r3dh_p(bk), pg_rs,
        (const int*)r3dh_p(bt), bt_rs, bt_cs,
        (const int*)r3dh_p(cu), (const int*)r3dh_p(nc),
        (float*)r3dh_wp(o), o_rs,
        M, nb, (int)n, heads, n_seq, rn);
    } else if (qsa_v1 || !qsa_vec) {
    const unsigned gx = (unsigned)((nb + kBlocksPerWg - 1) / kBlocksPerWg);
    qsa_score_kernel<<<dim3(gx, (unsigned)M), dim3(kWaveSize * kWavesPerBlock), 0,
                       (hipStream_t)st>>>(
        (const uint16_t*)r3dh_p(q), q_rs,
        (const uint16_t*)r3dh_p(bk), pg_rs,
        (const int*)r3dh_p(bt), bt_rs, bt_cs,
        (const int*)r3dh_p(cu), (const int*)r3dh_p(nc),
        (float*)r3dh_wp(o), o_rs,
        M, nb, (int)n, heads, n_seq, rn);
    } else {
    const unsigned gx = (unsigned)((nb + 255) / 256);
    qsa_score_kernel_v2<<<dim3(gx, (unsigned)M), dim3(256), 0,
                          (hipStream_t)st>>>(
        (const uint16_t*)r3dh_p(q), q_rs,
        (const uint16_t*)r3dh_p(bk), pg_rs,
        (const int*)r3dh_p(bt), bt_rs, bt_cs,
        (const int*)r3dh_p(cu), (const int*)r3dh_p(nc),
        (float*)r3dh_wp(o), o_rs,
        M, nb, (int)n, heads, n_seq, rn);
    }
    return (int)hipGetLastError();
}

