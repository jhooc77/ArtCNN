// SM89 Tensor Core convolution with register-packed B and two activation stages for ArtCNN's residual body.
// Adapted from vsgmfss-fortuna-sm89 gridnet_l2_engine.cu (see SM89-LICENSE).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, int valid) {
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void prefetch_global_l2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
}
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void st_global_wb_u4(void* ptr, uint4 v) {
    *reinterpret_cast<uint4*>(ptr) = v;
}
__device__ __forceinline__ void st_global_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void store_u4(void* ptr, uint4 v, int stream_out) {
    if (stream_out) {
        st_global_cs_u4(ptr, v);
    } else {
        st_global_wb_u4(ptr, v);
    }
}
__device__ __forceinline__ float silu_fast(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

constexpr int kHaloPixels = 180;
constexpr int kAStageBytes = kHaloPixels * 32 * sizeof(half);                              // 11,520 B
constexpr int kActivationSharedBytes = 2 * kAStageBytes + kHaloPixels * sizeof(uint32_t);  // 23,760 B
constexpr int kSharedBytes96 = 128 * (96 + 8) * sizeof(half);                              // 26,624 B
constexpr int kSharedBytes64 = kActivationSharedBytes;                                     // 23,760 B
constexpr int kSharedBytes32 = 340 * 32 * sizeof(half);                                    // 21,760 B
static_assert(kActivationSharedBytes <= kSharedBytes96, "C=96 activation stages must fit in epilogue SMEM");
static_assert(128 * (64 + 8) * sizeof(half) <= kSharedBytes64, "C=64 epilogue must fit in activation SMEM");
static_assert(256 * (32 + 8) * sizeof(half) <= kSharedBytes32, "C=32 epilogue must fit in activation SMEM");

// Direct 3x3 C in {96, 64} Tensor Core convolution (FP16 inputs/weights, FP32 accum).
// MODE: 0 = Bias + SiLU, 1 = Bias + Skip-Add (full-tile post-mainloop cp.async, safe for out == skip), 2 = Bias only.
// Note: skip_in and out_buf intentionally omit __restrict__ so aliased in-place calls (out_buf == skip_in)
// have well-defined C++/CUDA semantics; callers using out_buf == skip_in must pass identical skip/out geometry
// and keep x0_in disjoint from out_buf.
template<int CO, int MODE>
__global__ __launch_bounds__((CO / 32) * 64, (CO == 96) ? 3 : 4) void direct_tile(
    const half* __restrict__ x0_in, int in_h, int in_w, int in_oy, int in_ox,
    const half* __restrict__ w_in, const float* __restrict__ bias,
    const half* skip_in, int skip_h, int skip_w, int skip_oy, int skip_ox,
    half* out_buf, int out_h, int out_w, int out_oy, int out_ox,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,
    int sw_shift, int stream_out) {
    static_assert(CO == 96 || CO == 64, "direct_tile supports C=96 and C=64");
    constexpr int TH = 8, TW = 16, BM = 128, BK = 32;
    constexpr int NW = CO / 32;       // 3 for C=96, 2 for C=64
    constexpr int CI_BLKS = CO / BK;  // 3 for C=96, 2 for C=64
    constexpr int BT = NW * 64;       // 192 (6 warps) for C=96, 128 (4 warps) for C=64
    constexpr int C8_PER_PX = CO / 8; // 12 for C=96, 8 for C=64
    constexpr int W_HALO = 18, IM_TILES = 4, A_CHUNKS = 720;
    constexpr int A_ITERS = (A_CHUNKS + BT - 1) / BT; // 4 for C=96, 6 for C=64
    constexpr int ROW_BYTES = 1152;
    constexpr int OUT_STRIDE = CO + 8;

    extern __shared__ __align__(128) char smem_raw[];
    __half* A_smem = reinterpret_cast<__half*>(smem_raw);
    uint32_t* smem_pix = reinterpret_cast<uint32_t*>(smem_raw + 2 * kAStageBytes);

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int wm = warp_id / NW, wn = warp_id % NW;

    {
        const int ox_tile0 = roi_x0 + static_cast<int>(blockIdx.y >> sw_shift) * TW;
        const int oy_tile0 = roi_y0 + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
        if (oy_tile0 >= roi_y1 || ox_tile0 >= roi_x1) return;
        for (int p = tid; p < kHaloPixels; p += BT) {
            const uint32_t up = static_cast<uint32_t>(p);
            const uint32_t hy = (up * 3641u) >> 16, hx = up - hy * 18u;
            const int gy = oy_tile0 + static_cast<int>(hy) - 1;
            const int gx = ox_tile0 + static_cast<int>(hx) - 1;
            const int ly = gy - in_oy;
            const int lx = gx - in_ox;
            const bool ok = (gy >= 0 && gy < frame_h && gx >= 0 && gx < frame_w
                             && ly >= 0 && ly < in_h && lx >= 0 && lx < in_w);
            const uint32_t hxsw = (hx >> 1) & 3u;
            smem_pix[p] = ok
                ? ((hxsw << 24) | static_cast<uint32_t>(ly * in_w + lx))
                : (0x80000000u | (hxsw << 24));
        }
    }
    __syncthreads();

    const uint32_t A_base = smem_u32(A_smem);
    // The pack puts each warp's two 16-byte vectors per K half in lane order.
    const uint4* w_base = reinterpret_cast<const uint4*>(w_in);
    int w_idx = wn * 128 + lane;

    auto load_A_all = [&](int ci, uint32_t stage) {
        const int c_off = ci * BK + (tid & 3) * 8;
        #pragma unroll 2
        for (int it = 0; it < A_ITERS; ++it) {
            const int idx = tid + it * BT;
            if (idx < A_CHUNKS) {
                const int p = idx >> 2;
                const uint32_t pk = smem_pix[p];
                const int valid = (static_cast<int32_t>(pk) >= 0);
                const int32_t pix0 = static_cast<int32_t>(pk & 0x00FFFFFFu);
                const uint32_t soff = static_cast<uint32_t>((p * BK + ((tid & 3) ^ static_cast<int>((pk >> 24) & 3u)) * 8) * sizeof(__half));
                const __half* src = valid ? (x0_in + static_cast<size_t>(pix0) * CO + c_off) : x0_in;
                cp_async_cg_16(stage + soff, src, valid);
            }
        }
    };

    const int oy_base = wm * IM_TILES;
    uint32_t a_ldm_kx[3];
    #pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
        const int hx = (lane & 15) + kx;
        a_ldm_kx[kx] = static_cast<uint32_t>(((oy_base * W_HALO + hx) * BK + ((lane >> 4) ^ ((hx >> 1) & 3)) * 8) * sizeof(__half));
    }
    // Prime both slots. Only the first one has to be ready for slice 0.
    load_A_all(0, A_base);
    cp_async_commit();
    load_A_all(1, A_base + kAStageBytes);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    float acc_f[IM_TILES][4][4];
    #pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc_f[im][in][0] = acc_f[im][in][1] = acc_f[im][in][2] = acc_f[im][in][3] = 0.0f;

    #pragma unroll 1
    for (int ci = 0; ci < CI_BLKS; ++ci) {
        const uint32_t A_read = A_base + (ci & 1) * kAStageBytes;
        if constexpr (CI_BLKS == 3) {
            if (ci == 1) {
                // Slice 0 has finished using slot 0. Prefetch slice 2 into it.
                load_A_all(2, A_base);
                cp_async_commit();
            }
        }

        // Rolling the rows keeps all epilogues spill-free on SM89.
        #pragma unroll 1
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t aks0 = A_read + a_ldm_kx[kx] + static_cast<uint32_t>(ky * ROW_BYTES);
                const uint32_t aks1 = A_read + (a_ldm_kx[kx] ^ 32u) + static_cast<uint32_t>(ky * ROW_BYTES);
                uint32_t af[2][4];
                ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], aks0);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t aks = ks ? aks1 : aks0;
                    const uint4 first = __ldg(w_base + w_idx + ks * 64);
                    const uint4 second = __ldg(w_base + w_idx + ks * 64 + 32);
                    const uint32_t bf[4][2] = {
                        {first.x, first.y}, {first.z, first.w},
                        {second.x, second.y}, {second.z, second.w},
                    };
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        const int c = im & 1, n = c ^ 1;
                        if (im + 1 < 4)
                            ldmatrix_x4(af[n][0], af[n][1], af[n][2], af[n][3], aks + static_cast<uint32_t>((im + 1) * ROW_BYTES));
                        else if (ks == 0)
                            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], aks1);
                        #pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            mma_m16n8k16_f32(acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3],
                                             af[c][0], af[c][1], af[c][2], af[c][3], bf[in][0], bf[in][1]);
                        }
                    }
                }
                w_idx += NW * 128;
            }
        }
        if (ci + 1 < CI_BLKS) {
            cp_async_wait<0>();
        }
        // Final iteration barrier hands activation SMEM cleanly to epilogue.
        __syncthreads();
    }

    const int ox_tile = roi_x0 + static_cast<int>(blockIdx.y >> sw_shift) * TW;
    const int oy_tile = roi_y0 + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
    const int grp = lane >> 2, col_in = (lane & 3) * 2;
    __half* smem_out = reinterpret_cast<__half*>(smem_raw);

    if constexpr (MODE == 1) {
        // Pointwise full-tile skip load completes before any output write -> 100% safe for out_buf == skip_in.
        const uint32_t out_saddr = smem_u32(smem_out);
        #pragma unroll 1
        for (int idx = tid; idx < BM * C8_PER_PX; idx += BT) {
            const int m = idx / C8_PER_PX, c8 = idx % C8_PER_PX;
            const int gy = oy_tile + (m >> 4), gx = ox_tile + (m & 15);
            const int sy = gy - skip_oy, sx = gx - skip_ox;
            const int ok = (gy < roi_y1 && gx < roi_x1 && sy >= 0 && sy < skip_h && sx >= 0 && sx < skip_w);
            const __half* sptr = ok
                ? (skip_in + (static_cast<size_t>(sy) * skip_w + sx) * CO + (c8 << 3))
                : skip_in;
            cp_async_cg_16(out_saddr + static_cast<uint32_t>((m * OUT_STRIDE + (c8 << 3)) * 2), sptr, ok);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    constexpr bool SKIP = (MODE == 1);
    constexpr bool USE_SILU = (MODE == 0);
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = wn * 32 + in * 8 + col_in;
        const float b0 = __ldg(bias + c0);
        const float b1 = __ldg(bias + c0 + 1);
        #pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
            const int r0 = (oy_base + im) * 16 + grp, r1 = r0 + 8;
            float v0 = acc_f[im][in][0] + b0, v1 = acc_f[im][in][1] + b1;
            float v2 = acc_f[im][in][2] + b0, v3 = acc_f[im][in][3] + b1;
            if constexpr (SKIP) {
                const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r0 * OUT_STRIDE + c0));
                const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r1 * OUT_STRIDE + c0));
                v0 += s0.x; v1 += s0.y; v2 += s1.x; v3 += s1.y;
            }
            if constexpr (USE_SILU) {
                v0 = silu_fast(v0); v1 = silu_fast(v1);
                v2 = silu_fast(v2); v3 = silu_fast(v3);
            }
            *reinterpret_cast<half2*>(smem_out + r0 * OUT_STRIDE + c0) = __floats2half2_rn(v0, v1);
            *reinterpret_cast<half2*>(smem_out + r1 * OUT_STRIDE + c0) = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < BM * C8_PER_PX; idx += BT) {
        const int m = idx / C8_PER_PX, c8 = idx % C8_PER_PX;
        const int gy = oy_tile + (m >> 4), gx = ox_tile + (m & 15);
        const int dy = gy - out_oy, dx = gx - out_ox;
        if (gy < roi_y1 && gx < roi_x1 && dy >= 0 && dy < out_h && dx >= 0 && dx < out_w) {
            const uint4 v = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + (c8 << 3));
            store_u4(out_buf + (static_cast<size_t>(dy) * out_w + dx) * CO + (c8 << 3), v, stream_out);
        }
    }
}

// High-occupancy Direct 3x3 C=32 Tensor Core convolution (TH=8, TW=32 = 256 px/CTA, 128T, 4 CTAs/SM, 21.25 KB SMEM).
// MODE: 0 = Bias + SiLU, 1 = Bias + Skip (L2-prefetched, safe for out == skip), 2 = Bias only, 3 = Bias + ReLU (C4F32).
// skip_in and out_buf omit __restrict__ so aliased in-place calls (out_buf == skip_in) are well-defined.
template<int MODE>
__global__ __launch_bounds__(128, 4) void direct_tile_c32(
    const half* __restrict__ x0_in, int in_h, int in_w, int in_oy, int in_ox,
    const half* __restrict__ w_in, const float* __restrict__ bias,
    const half* skip_in, int skip_h, int skip_w, int skip_oy, int skip_ox,
    half* out_buf, int out_h, int out_w, int out_oy, int out_ox,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,
    int sw_shift, int stream_out) {
    constexpr int CO = 32, BK = 32, BT = 128;
    constexpr int TH = 8, TW = 32;                        // 256 pixels/CTA
    constexpr int HALO_H = TH + 2, HALO_W = TW + 2;       // 10 x 34 = 340 halo pixels
    constexpr int HALO_PX = HALO_H * HALO_W;              // 340
    constexpr int A_CHUNKS = HALO_PX * 4;                 // 1,360 uint4s (21,760 B)
    constexpr int ROW_BYTES = HALO_W * BK * 2;            // 2,176 B
    constexpr int IM_TILES = 4, OUT_STRIDE = CO + 8;      // 40 halves/px -> 20,480 B <= 21,760 B

    extern __shared__ __align__(128) char smem_raw[];
    __half* A_smem = reinterpret_cast<__half*>(smem_raw);

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int wm = warp_id >> 1; // 0 or 1 (rows 0..3 or 4..7)
    const int wx = warp_id & 1;  // 0 or 1 (cols 0..15 or 16..31)

    const int ox_tile = roi_x0 + static_cast<int>(blockIdx.y >> sw_shift) * TW;
    const int oy_tile = roi_y0 + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
    if (oy_tile >= roi_y1 || ox_tile >= roi_x1) return;

    const uint32_t A_base = smem_u32(A_smem);
    const int c8 = tid & 3;
    #pragma unroll 2
    for (int it = 0; it < 11; ++it) {
        const int idx = tid + it * BT;
        if (idx < A_CHUNKS) {
            const int p = idx >> 2;
            const int hy = static_cast<int>((static_cast<uint32_t>(p) * 1928u) >> 16);
            const int hx = p - hy * HALO_W;
            const int gy = oy_tile + hy - 1;
            const int gx = ox_tile + hx - 1;
            const int ly = gy - in_oy;
            const int lx = gx - in_ox;
            const int valid = (gy >= 0 && gy < frame_h && gx >= 0 && gx < frame_w
                               && ly >= 0 && ly < in_h && lx >= 0 && lx < in_w);
            const int phys_c8 = c8 ^ ((hx >> 1) & 3);
            const uint32_t soff = static_cast<uint32_t>((p * BK + (phys_c8 << 3)) * sizeof(__half));
            const __half* src = valid
                ? (x0_in + (static_cast<size_t>(ly) * in_w + lx) * CO + (c8 << 3))
                : x0_in;
            cp_async_cg_16(A_base + soff, src, valid);
        }
    }
    cp_async_commit();

    if constexpr (MODE == 1) {
        // 256 px * 64 B = 16,384 B = exact 128 cache lines (1 prefetch.global.L2 per thread!)
        const int r = tid >> 4;
        const int cl = tid & 15;
        const int gy = oy_tile + r;
        const int sy = gy - skip_oy;
        const int sx0 = ox_tile - skip_ox;
        if (gy < roi_y1 && sy >= 0 && sy < skip_h && sx0 >= 0 && sx0 + TW <= skip_w) {
            prefetch_global_l2(skip_in + (static_cast<size_t>(sy) * skip_w + sx0) * CO + cl * 64);
        }
    }

    const int oy_base = wm * IM_TILES;
    const int ox_base = wx << 4;
    uint32_t a_ldm_kx[3];
    #pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
        const int hx = ox_base + (lane & 15) + kx;
        a_ldm_kx[kx] = static_cast<uint32_t>(
            ((oy_base * HALO_W + hx) * BK + (((lane >> 4) ^ ((hx >> 1) & 3)) << 3)) * sizeof(__half));
    }

    const uint4* w_base = reinterpret_cast<const uint4*>(w_in);
    int w_idx = lane;

    float acc_f[IM_TILES][4][4];
    #pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc_f[im][in][0] = acc_f[im][in][1] = acc_f[im][in][2] = acc_f[im][in][3] = 0.0f;

    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const uint32_t aks0 = A_base + a_ldm_kx[kx] + static_cast<uint32_t>(ky * ROW_BYTES);
            const uint32_t aks1 = A_base + (a_ldm_kx[kx] ^ 32u) + static_cast<uint32_t>(ky * ROW_BYTES);
            uint32_t af[2][4];
            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], aks0);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t aks = ks ? aks1 : aks0;
                const uint4 first = __ldg(w_base + w_idx + ks * 64);
                const uint4 second = __ldg(w_base + w_idx + ks * 64 + 32);
                const uint32_t bf[4][2] = {
                    {first.x, first.y}, {first.z, first.w},
                    {second.x, second.y}, {second.z, second.w},
                };
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const int c = im & 1, n = c ^ 1;
                    if (im + 1 < 4)
                        ldmatrix_x4(af[n][0], af[n][1], af[n][2], af[n][3], aks + static_cast<uint32_t>((im + 1) * ROW_BYTES));
                    else if (ks == 0)
                        ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3], aks1);
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        mma_m16n8k16_f32(acc_f[im][in][0], acc_f[im][in][1], acc_f[im][in][2], acc_f[im][in][3],
                                         af[c][0], af[c][1], af[c][2], af[c][3], bf[in][0], bf[in][1]);
                    }
                }
            }
            w_idx += 128;
        }
    }
    __syncthreads();

    __half* smem_out = reinterpret_cast<__half*>(smem_raw);
    if constexpr (MODE == 1) {
        // Load all 256 px of skip into smem_out before any write (safe for out == skip).
        const uint32_t out_saddr = smem_u32(smem_out);
        #pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * BT; // exact 256 * 4 = 1,024 = 8 * 128
            const int m = idx >> 2, c8s = idx & 3;
            const int gy = oy_tile + (m >> 5), gx = ox_tile + (m & 31);
            const int sy = gy - skip_oy, sx = gx - skip_ox;
            const int ok = (gy < roi_y1 && gx < roi_x1 && sy >= 0 && sy < skip_h && sx >= 0 && sx < skip_w);
            const __half* sptr = ok
                ? (skip_in + (static_cast<size_t>(sy) * skip_w + sx) * CO + (c8s << 3))
                : skip_in;
            cp_async_cg_16(out_saddr + static_cast<uint32_t>((m * OUT_STRIDE + (c8s << 3)) * 2), sptr, ok);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    const int grp = lane >> 2, col_in = (lane & 3) * 2;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int c0 = in * 8 + col_in;
        const float b0 = __ldg(bias + c0);
        const float b1 = __ldg(bias + c0 + 1);
        #pragma unroll
        for (int im = 0; im < IM_TILES; ++im) {
            const int r0 = (oy_base + im) * TW + ox_base + grp;
            const int r1 = r0 + 8;
            float v0 = acc_f[im][in][0] + b0, v1 = acc_f[im][in][1] + b1;
            float v2 = acc_f[im][in][2] + b0, v3 = acc_f[im][in][3] + b1;
            if constexpr (MODE == 1) {
                const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r0 * OUT_STRIDE + c0));
                const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r1 * OUT_STRIDE + c0));
                v0 += s0.x; v1 += s0.y; v2 += s1.x; v3 += s1.y;
            } else if constexpr (MODE == 0) {
                v0 = silu_fast(v0); v1 = silu_fast(v1);
                v2 = silu_fast(v2); v3 = silu_fast(v3);
            } else if constexpr (MODE == 3) {
                v0 = fmaxf(0.0f, v0); v1 = fmaxf(0.0f, v1);
                v2 = fmaxf(0.0f, v2); v3 = fmaxf(0.0f, v3);
            }
            *reinterpret_cast<half2*>(smem_out + r0 * OUT_STRIDE + c0) = __floats2half2_rn(v0, v1);
            *reinterpret_cast<half2*>(smem_out + r1 * OUT_STRIDE + c0) = __floats2half2_rn(v2, v3);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * BT; // exact 256 * 4 = 1,024 = 8 * 128
        const int m = idx >> 2, c8s = idx & 3;
        const int gy = oy_tile + (m >> 5), gx = ox_tile + (m & 31);
        const int dy = gy - out_oy, dx = gx - out_ox;
        if (gy < roi_y1 && gx < roi_x1 && dy >= 0 && dy < out_h && dx >= 0 && dx < out_w) {
            const uint4 v = *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + (c8s << 3));
            store_u4(out_buf + (static_cast<size_t>(dy) * out_w + dx) * CO + (c8s << 3), v, stream_out);
        }
    }
}

cudaError_t configure_conv96_carveout() {
    auto cfg = [](const void* fn) -> cudaError_t {
        return cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    cudaError_t err = cudaSuccess;
    if ((err = cfg((const void*)direct_tile<96, 0>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile<96, 1>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile<96, 2>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile<64, 0>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile<64, 1>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile<64, 2>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile_c32<0>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile_c32<1>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile_c32<2>)) != cudaSuccess) return err;
    if ((err = cfg((const void*)direct_tile_c32<3>)) != cudaSuccess) return err;
    return cudaSuccess;
}

void ensure_conv96_attrs_once() {
    static std::once_flag once;
    std::call_once(once, []() { (void)configure_conv96_carveout(); });
}

template <int CO>
int launch_conv_direct_tile(
    const half* input, int in_h, int in_w, int in_origin_y, int in_origin_x,
    const half* weights, const float* bias,
    const half* skip, int skip_h, int skip_w, int skip_origin_y, int skip_origin_x,
    half* output, int out_h, int out_w, int out_origin_y, int out_origin_x,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,
    int mode, int swizzle, cudaStream_t stream) {
    if (!input || !weights || !bias || !output) return cudaErrorInvalidValue;
    if (mode == 1 && !skip) return cudaErrorInvalidValue;
    if (mode < 0 || mode > 2 || swizzle < 0 || swizzle > 4) return cudaErrorInvalidValue;
    if (in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0 || frame_h <= 0 || frame_w <= 0)
        return cudaErrorInvalidValue;
    // smem_pix packs the linear input pixel index into 24 bits (max 16,777,215 pixels).
    if (static_cast<long long>(in_h) * in_w > 0x00FFFFFFLL) return cudaErrorInvalidValue;
    if (roi_y0 < 0 || roi_y1 > frame_h || roi_y0 >= roi_y1) return cudaErrorInvalidValue;
    if (roi_x0 < 0 || roi_x1 > frame_w || roi_x0 >= roi_x1) return cudaErrorInvalidValue;

    ensure_conv96_attrs_once();

    const int roi_h = roi_y1 - roi_y0;
    const int roi_w = roi_x1 - roi_x0;
    const int tiles_x = (roi_w + 15) / 16;
    const int tiles_y = (roi_h + 7) / 8;
    const int group = 1 << swizzle;
    dim3 grid(1, tiles_x * group, (tiles_y + group - 1) / group);
    constexpr int kThreads = (CO / 32) * 64;
    constexpr int kSmem = (CO == 96) ? kSharedBytes96 : kSharedBytes64;
    // Store-policy threshold: when ROI output footprint exceeds 16 MiB (e.g., full-frame planes),
    // emit evict-first st.global.cs.v4.u32 so output writes avoid displacing input halo/weights in L2;
    // for compact <= 16 MiB tiles, emit standard write-back STG.E.128 to favor L2 reuse.
    const int stream_out = (static_cast<long long>(roi_h) * roi_w * CO * 2 > (16LL << 20)) ? 1 : 0;

    if (mode == 1) {
        direct_tile<CO, 1><<<grid, kThreads, kSmem, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x,
            weights, bias,
            skip, skip_h, skip_w, skip_origin_y, skip_origin_x,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, swizzle, stream_out);
    } else if (mode == 2) {
        direct_tile<CO, 2><<<grid, kThreads, kSmem, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x,
            weights, bias,
            nullptr, 0, 0, 0, 0,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, swizzle, stream_out);
    } else {
        direct_tile<CO, 0><<<grid, kThreads, kSmem, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x,
            weights, bias,
            nullptr, 0, 0, 0, 0,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, swizzle, stream_out);
    }
    return cudaGetLastError();
}

}  // namespace

extern "C" __declspec(dllexport) int conv96_init() {
    return static_cast<int>(configure_conv96_carveout());
}

// General 2D-tile direct 3x3 C=96 Tensor Core convolution.
// mode: 0 = bias + SiLU, 1 = bias + skip (safe for output == skip), 2 = bias only.
// Raw C ABI preconditions: input/skip/output allocations must cover in_h*in_w*96, skip_h*skip_w*96 (mode 1),
// and out_h*out_w*96 half elements; in_h*in_w <= 16,777,215 (24-bit smem_pix index); output must be disjoint
// from input, and in-place output == skip requires identical skip/out extents and origins.
extern "C" __declspec(dllexport) int conv96_register_tile(
    const half* input, int in_h, int in_w, int in_origin_y, int in_origin_x,
    const half* weights, const float* bias,
    const half* skip, int skip_h, int skip_w, int skip_origin_y, int skip_origin_x,
    half* output, int out_h, int out_w, int out_origin_y, int out_origin_x,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,
    int mode, int swizzle, cudaStream_t stream) {
    return launch_conv_direct_tile<96>(
        input, in_h, in_w, in_origin_y, in_origin_x,
        weights, bias,
        skip, skip_h, skip_w, skip_origin_y, skip_origin_x,
        output, out_h, out_w, out_origin_y, out_origin_x,
        frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, mode, swizzle, stream);
}

// General 2D-tile direct 3x3 C=64 Tensor Core convolution (R8F64 body & L25 Direct).
// mode: 0 = bias + SiLU, 1 = bias + skip (safe for output == skip), 2 = bias only.
// Raw C ABI preconditions: same allocation, 24-bit in_h*in_w limit, and in-place skip/out rules as conv96_register_tile.
extern "C" __declspec(dllexport) int conv64_register_tile(
    const half* input, int in_h, int in_w, int in_origin_y, int in_origin_x,
    const half* weights, const float* bias,
    const half* skip, int skip_h, int skip_w, int skip_origin_y, int skip_origin_x,
    half* output, int out_h, int out_w, int out_origin_y, int out_origin_x,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,
    int mode, int swizzle, cudaStream_t stream) {
    return launch_conv_direct_tile<64>(
        input, in_h, in_w, in_origin_y, in_origin_x,
        weights, bias,
        skip, skip_h, skip_w, skip_origin_y, skip_origin_x,
        output, out_h, out_w, out_origin_y, out_origin_x,
        frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, mode, swizzle, stream);
}

// General 2D-tile direct 3x3 C=32 Tensor Core convolution (C4F32 ReLU + skip body).
// mode: 0 = bias + SiLU, 1 = bias + skip (safe for output == skip), 2 = bias only, 3 = bias + ReLU.
// Raw C ABI preconditions: allocations must cover in_h*in_w*32, skip_h*skip_w*32 (mode 1), and out_h*out_w*32
// half elements; output must be disjoint from input, and output == skip requires matching skip/out geometry/origins.
extern "C" __declspec(dllexport) int conv32_register_tile(
    const half* input, int in_h, int in_w, int in_origin_y, int in_origin_x,
    const half* weights, const float* bias,
    const half* skip, int skip_h, int skip_w, int skip_origin_y, int skip_origin_x,
    half* output, int out_h, int out_w, int out_origin_y, int out_origin_x,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,
    int mode, int swizzle, cudaStream_t stream) {
    if (!input || !weights || !bias || !output) return cudaErrorInvalidValue;
    if (mode == 1 && !skip) return cudaErrorInvalidValue;
    if (mode < 0 || mode > 3 || swizzle < 0 || swizzle > 4) return cudaErrorInvalidValue;
    if (in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0 || frame_h <= 0 || frame_w <= 0)
        return cudaErrorInvalidValue;
    if (roi_y0 < 0 || roi_y1 > frame_h || roi_y0 >= roi_y1) return cudaErrorInvalidValue;
    if (roi_x0 < 0 || roi_x1 > frame_w || roi_x0 >= roi_x1) return cudaErrorInvalidValue;

    ensure_conv96_attrs_once();

    const int roi_h = roi_y1 - roi_y0;
    const int roi_w = roi_x1 - roi_x0;
    const int tiles_x = (roi_w + 31) / 32;
    const int tiles_y = (roi_h + 7) / 8;
    const int group = 1 << swizzle;
    dim3 grid(1, tiles_x * group, (tiles_y + group - 1) / group);
    const int stream_out = (static_cast<long long>(roi_h) * roi_w * 32 * 2 > (16LL << 20)) ? 1 : 0;

    if (mode == 3) {
        direct_tile_c32<3><<<grid, 128, kSharedBytes32, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x,
            weights, bias,
            nullptr, 0, 0, 0, 0,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, swizzle, stream_out);
    } else if (mode == 1) {
        direct_tile_c32<1><<<grid, 128, kSharedBytes32, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x,
            weights, bias,
            skip, skip_h, skip_w, skip_origin_y, skip_origin_x,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, swizzle, stream_out);
    } else if (mode == 0) {
        direct_tile_c32<0><<<grid, 128, kSharedBytes32, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x,
            weights, bias,
            nullptr, 0, 0, 0, 0,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, swizzle, stream_out);
    } else {
        direct_tile_c32<2><<<grid, 128, kSharedBytes32, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x,
            weights, bias,
            nullptr, 0, 0, 0, 0,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, swizzle, stream_out);
    }
    return cudaGetLastError();
}

// Backward-compatible full-width band entry point (existing C ABI preserved unchanged).
extern "C" __declspec(dllexport) int conv96_register(
    const half* input, const half* weights, const float* bias, const half* skip,
    half* output, int height, int width, int first_row, int end_row, int swizzle,
    cudaStream_t stream) {
    return conv96_register_tile(
        input, height, width, 0, 0,
        weights, bias,
        skip, height, width, 0, 0,
        output, height, width, 0, 0,
        height, width,
        first_row, end_row, 0, width,
        skip != nullptr ? 1 : 0, swizzle, stream);
}
