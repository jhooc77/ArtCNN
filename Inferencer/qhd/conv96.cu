// SM89 Tensor Core convolution with register-packed B and two activation stages for ArtCNN's residual body.
// Adapted from vsgmfss-fortuna-sm89 gridnet_l2_engine.cu (see SM89-LICENSE).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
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
__device__ __forceinline__ float silu(float x) {return x/(1.f+__expf(-x));}

constexpr int kHaloPixels = 180;
constexpr int kAStageBytes = kHaloPixels * 32 * sizeof(half);
constexpr int kSharedBytes = 128 * (96 + 8) * sizeof(half);
static_assert(2 * kAStageBytes + kHaloPixels * sizeof(uint32_t) <= kSharedBytes, "Activation stages must fit in epilogue shared memory");

template<bool SKIP, bool StoreDirect = false>
__global__ __launch_bounds__(192, 3) void direct(
    const half* __restrict__ x0_in, const half* __restrict__ w_in, const float* bias,
    const half* __restrict__ skip_in, half* __restrict__ out_band,
    int W_DIM, int y_in_valid_hi, int y_out_lo, int y_out_hi, int sw_shift) {
    constexpr int TH=8,TW=16,BM=128,BK=32,CO=96,BT=192;
    constexpr int W_HALO=18,IM_TILES=4,A_CHUNKS=720,A_ITERS=4;
    constexpr int ROW_BYTES=1152,OUT_STRIDE=CO+8;
    extern __shared__ __align__(128) char smem_raw[];
    __half* A_smem = reinterpret_cast<__half*>(smem_raw);
    uint32_t* smem_pix = reinterpret_cast<uint32_t*>(smem_raw + 2 * kAStageBytes);

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int wm = warp_id / 3, wn = warp_id % 3;

    {
        const int ox_tile0 = static_cast<int>(blockIdx.y >> sw_shift) * TW;
        const int oy_tile0 = y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
        if (oy_tile0 >= y_out_hi) return;
        // Halo coordinates use the full input frame, including rows outside the output band.
        for (int p = tid; p < kHaloPixels; p += BT) {
            const uint32_t up = static_cast<uint32_t>(p);
            const uint32_t hy = (up * 3641u) >> 16, hx = up - hy * 18u;
            const int iy = oy_tile0 + static_cast<int>(hy) - 1, ix = ox_tile0 + static_cast<int>(hx) - 1;
            const bool ok = (iy >= 0 && iy < y_in_valid_hi && ix >= 0 && ix < W_DIM);
            const uint32_t hxsw = (hx >> 1) & 3u;
            smem_pix[p] = ok
                ? ((hxsw << 24) | static_cast<uint32_t>(iy * W_DIM + ix))
                : (0x80000000u | (hxsw << 24));
        }
    }
    __syncthreads();

    constexpr int ci_blks = 3;

    const uint32_t A_base = smem_u32(A_smem);
    // The pack puts each warp's two 16-byte vectors per K half in lane order.
    const uint4* weight = reinterpret_cast<const uint4*>(w_in) + wn * 128 + lane;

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
    for (int ci = 0; ci < ci_blks; ++ci) {
        const uint32_t A_read = A_base + (ci & 1) * kAStageBytes;
        if (ci == 1) {
            // Slice 0 has finished using slot 0. Prefetch slice 2 into it.
            load_A_all(2, A_base);
            cp_async_commit();
        }

        // Rolling the rows keeps both epilogues spill-free on SM89.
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
                    const uint4 first = __ldg(weight + ks * 64);
                    const uint4 second = __ldg(weight + ks * 64 + 32);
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
                weight += 3 * 128;
            }
        }
        if (ci + 1 < ci_blks) cp_async_wait<0>();
        // One CTA barrier publishes the prefetched slot and retires reads
        // from the old slot. The last barrier hands storage to the epilogue.
        __syncthreads();
    }

    const int ox_tile = static_cast<int>(blockIdx.y >> sw_shift) * TW;
    const int oy_tile = y_out_lo + static_cast<int>((blockIdx.z << sw_shift) | (blockIdx.y & ((1u << sw_shift) - 1u))) * TH;
    __half* smem_out = reinterpret_cast<__half*>(smem_raw);
    const int grp = lane >> 2, col_in = (lane & 3) * 2;
    if constexpr (SKIP) {
        const uint32_t out_saddr = smem_u32(smem_out);
        #pragma unroll 1
        for (int idx = tid; idx < BM * 12; idx += BT) {
            const int m = idx / 12, c8 = idx % 12;
            const int oy = oy_tile + (m >> 4), ox = ox_tile + (m & 15);
            const int ok = (oy < y_out_hi && ox < W_DIM);
            const __half* sptr = ok
                ? (skip_in + (static_cast<size_t>(oy) * W_DIM + ox) * CO + (c8 << 3))
                : skip_in;
            cp_async_cg_16(out_saddr + static_cast<uint32_t>((m * OUT_STRIDE + (c8 << 3)) * 2), sptr, ok);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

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
                float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r0 * OUT_STRIDE + c0));
                float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(smem_out + r1 * OUT_STRIDE + c0));
                v0 += s0.x; v1 += s0.y; v2 += s1.x; v3 += s1.y;
            }
            if constexpr (!SKIP) {
                v0 = silu(v0); v1 = silu(v1);
                v2 = silu(v2); v3 = silu(v3);
            }
            const half2 first = __floats2half2_rn(v0, v1);
            const half2 second = __floats2half2_rn(v2, v3);
            if constexpr (StoreDirect) {
                // MMA rows correspond to the two 8-pixel halves of this scanline.
                const int x = ox_tile + grp, y = oy_tile + oy_base + im;
                const size_t index = (static_cast<size_t>(y) * W_DIM + x) * CO + c0;
                if (y < y_out_hi && x < W_DIM)
                    *reinterpret_cast<half2*>(out_band + index) = first;
                if (y < y_out_hi && x + 8 < W_DIM)
                    *reinterpret_cast<half2*>(out_band + index + 8 * CO) = second;
            } else {
                *reinterpret_cast<half2*>(smem_out + r0 * OUT_STRIDE + c0) = first;
                *reinterpret_cast<half2*>(smem_out + r1 * OUT_STRIDE + c0) = second;
            }
        }
    }
    if constexpr (StoreDirect) return;
    __syncthreads();

    #pragma unroll
    for (int idx = tid; idx < BM * 12; idx += BT) {
        const int m = idx / 12, c8 = idx % 12;
        const int oy = oy_tile + (m >> 4), ox = ox_tile + (m & 15);
        if (oy < y_out_hi && ox < W_DIM) {
            *reinterpret_cast<uint4*>(out_band + (static_cast<size_t>(oy) * W_DIM + ox) * CO + (c8 << 3)) =
                *reinterpret_cast<const uint4*>(smem_out + m * OUT_STRIDE + (c8 << 3));
        }
    }
}
// Each block computes all 96 output features of an 8 by 16 spatial tile.
// The three 32-channel input slices share a single spatial halo.
extern "C" __declspec(dllexport) int conv96_register(
    const half* input, const half* weights, const float* bias, const half* skip,
    half* output, int height, int width, int first_row, int end_row, int swizzle,
    cudaStream_t stream) {
    const int tiles_y = (end_row - first_row + 7) / 8;
    const int group = 1 << swizzle;
    dim3 grid(1, ((width + 15) / 16) * group, (tiles_y + group - 1) / group);
    if (skip != nullptr) {
        direct<true><<<grid,192,kSharedBytes,stream>>>(
            input, weights, bias, skip, output, width, height, first_row, end_row, swizzle);
    } else if (width == 1920 && height == 1080) {
        direct<false, true><<<grid,192,kSharedBytes,stream>>>(
            input, weights, bias, nullptr, output, width, height, first_row, end_row, swizzle);
    } else {
        direct<false><<<grid,192,kSharedBytes,stream>>>(
            input, weights, bias, nullptr, output, width, height, first_row, end_row, swizzle);
    }
    return cudaGetLastError();
}
