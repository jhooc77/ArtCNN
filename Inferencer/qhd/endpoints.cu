#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace {

constexpr int kChannels = 96;
constexpr int kFilter = 3;
constexpr int kTaps = kFilter * kFilter;
constexpr int kPhases = 4;
constexpr int kWarp = 32;

constexpr int kHeadPixels = 8;
constexpr int kHeadGroups = 2;
constexpr int kHeadThreads = kHeadGroups * kChannels;
constexpr int kHeadTileWidth = kHeadGroups * kHeadPixels;

constexpr int kTailPixels = 8;
constexpr int kTailWarpsX = 4;
constexpr int kTailTileHeight = 2;
constexpr int kTailThreads = kTailWarpsX * kTailTileHeight * kWarp;
constexpr int kTailTileWidth = kTailWarpsX * kTailPixels;

struct FrameParams {
    int black;
    int span;
    float inv_span;
    int pad;
};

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

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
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

__device__ __forceinline__ void st_global_cg_u4(void* ptr, uint4 v) {
    __stcg(reinterpret_cast<uint4*>(ptr), v);
}

__device__ __forceinline__ float as_float(float value) {
    return value;
}

__device__ __forceinline__ float as_float(half value) {
    return __half2float(value);
}

__device__ __forceinline__ float clamp_unit(float value) {
    return fminf(1.0f, fmaxf(0.0f, value));
}

// Bit-exact match to luma_io.cu encode_codes (separate FP32 mul + add before ties-to-even round).
__device__ __forceinline__ int encode_luma_code(float value, int black, int span) {
    const float v = clamp_unit(value);
    const float code = __fadd_rn(__fmul_rn(v, static_cast<float>(span)), static_cast<float>(black));
    return __float2int_rn(code);
}

constexpr float kWLoScale = 2048.0f;
constexpr float kWLoInvScale = 1.0f / 2048.0f;

// Pack stock FP32 tail weights ([C/32_grp, 3_ky, 3_kx, 32_lane, 4_phase] float4) into bank-conflict-free
// 2-term FP16-pair SMEM B[9_tap][C/16_ks][8_n][16_k] where n=0..3 holds W_hi and n=4..7 holds
// W_lo * 2048 (avoiding FP16 subnormal loss on small tail weights -> full 22-bit FP32 precision!).
template <int C>
__device__ __forceinline__ void load_tail_weights_2term_smem(
    const float4* __restrict__ weights, half (&smem_B)[9][C / 16][8][16], int tid, int nthreads) {
    constexpr int kElems = (C / 32) * 9 * 32; // 864 (C=96), 576 (C=64), 288 (C=32)
    for (int idx = tid; idx < kElems; idx += nthreads) {
        const int lane_w = idx & 31;
        const int t_all = idx >> 5;
        const int group = t_all / 9;
        const int tap = t_all - group * 9;
        const int c = (group << 5) + lane_w;
        const int ks = c >> 4;
        const int k_in16 = c & 15;
        const int k8 = k_in16 >> 3;
        const int k_sub = k_in16 & 7;
        const int col_hi = (k8 << 3) + k_sub;
        const int col_lo = ((k8 ^ 1) << 3) + k_sub;

        const float4 w = __ldg(weights + idx);
        const half h0 = __float2half_rn(w.x), l0 = __float2half_rn((w.x - __half2float(h0)) * kWLoScale);
        const half h1 = __float2half_rn(w.y), l1 = __float2half_rn((w.y - __half2float(h1)) * kWLoScale);
        const half h2 = __float2half_rn(w.z), l2 = __float2half_rn((w.z - __half2float(h2)) * kWLoScale);
        const half h3 = __float2half_rn(w.w), l3 = __float2half_rn((w.w - __half2float(h3)) * kWLoScale);

        smem_B[tap][ks][0][col_hi] = h0;
        smem_B[tap][ks][1][col_hi] = h1;
        smem_B[tap][ks][2][col_hi] = h2;
        smem_B[tap][ks][3][col_hi] = h3;
        smem_B[tap][ks][4][col_lo] = l0;
        smem_B[tap][ks][5][col_lo] = l1;
        smem_B[tap][ks][6][col_lo] = l2;
        smem_B[tap][ks][7][col_lo] = l3;
    }
}

// ============================================================================
// Backward-compatible stock kernels (head96 & tail96_packed)
// ============================================================================

template <int Pixels, int Channels, typename T>
__device__ __forceinline__ void load_patch_row(
    const T* input, int y, int x, int channel, int height, int width,
    float (&samples)[Pixels + 2]) {
    if (y >= 0 && y < height) {
        const std::size_t row = static_cast<std::size_t>(y) * width;
        const T* center = input + (row + x) * Channels + channel;
        const int columns = width - x;
        if (x > 0 && columns > Pixels) {
            #pragma unroll
            for (int i = 0; i < Pixels + 2; ++i) {
                samples[i] = as_float(center[(i - 1) * Channels]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < Pixels + 2; ++i) {
                samples[i] = (i - 1 >= -x && i - 1 < columns)
                    ? as_float(center[(i - 1) * Channels]) : 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < Pixels + 2; ++i) {
            samples[i] = 0.0f;
        }
    }
}

__global__ void head_kernel(
    const float* __restrict__ input, const float* __restrict__ weights,
    const float* __restrict__ bias, half* __restrict__ output,
    int height, int width, int tiles_x) {
    const int tile = blockIdx.x;
    const int y = tile / tiles_x;
    const int group = threadIdx.x / kChannels;
    const int channel = threadIdx.x % kChannels;
    const int x = (tile % tiles_x) * kHeadTileWidth + group * kHeadPixels;
    if (x >= width) {
        return;
    }

    const float* filter = weights + channel * kTaps;
    float accum[kHeadPixels] = {};
    #pragma unroll
    for (int ky = 0; ky < kFilter; ++ky) {
        float samples[kHeadPixels + 2];
        load_patch_row<kHeadPixels, 1>(input, y + (ky - 1), x, 0, height, width, samples);
        const float left = filter[ky * kFilter];
        const float middle = filter[ky * kFilter + 1];
        const float right = filter[ky * kFilter + 2];
        #pragma unroll
        for (int pixel = 0; pixel < kHeadPixels; ++pixel) {
            accum[pixel] = fmaf(samples[pixel], left, accum[pixel]);
            accum[pixel] = fmaf(samples[pixel + 1], middle, accum[pixel]);
            accum[pixel] = fmaf(samples[pixel + 2], right, accum[pixel]);
        }
    }

    const float channel_bias = bias[channel];
    half* destination = output + (static_cast<std::size_t>(y) * width + x) * kChannels + channel;
    #pragma unroll
    for (int pixel = 0; pixel < kHeadPixels; ++pixel) {
        if (pixel < width - x) {
            destination[pixel * kChannels] = __float2half_rn(accum[pixel] + channel_bias);
        }
    }
}

__global__ __launch_bounds__(kTailThreads, 3) void tail_kernel(
    const half* __restrict__ input, const float4* __restrict__ weights,
    const float* __restrict__ bias, float* __restrict__ output,
    int height, int width, int tiles_x) {
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const int tile = blockIdx.x;
    const int x = ((tile % tiles_x) * kTailWarpsX + warp % kTailWarpsX) * kTailPixels;
    const int y = (tile / tiles_x) * kTailTileHeight + warp / kTailWarpsX;
    if (x >= width || y >= height) {
        return;
    }

    float accum[4][kTailPixels] = {};
    #pragma unroll 1
    for (int group = 0; group < kChannels / kWarp; ++group) {
        const int channel = group * kWarp + lane;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            float samples[kTailPixels + 2];
            load_patch_row<kTailPixels, kChannels>(input, y + (ky - 1), x, channel, height, width, samples);
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const float4 taps = __ldg(weights + ((group * 3 + ky) * 3 + kx) * kWarp + lane);
                #pragma unroll
                for (int p = 0; p < kTailPixels; ++p) {
                    const float sample = samples[p + kx];
                    accum[0][p] = fmaf(sample, taps.x, accum[0][p]);
                    accum[1][p] = fmaf(sample, taps.y, accum[1][p]);
                    accum[2][p] = fmaf(sample, taps.z, accum[2][p]);
                    accum[3][p] = fmaf(sample, taps.w, accum[3][p]);
                }
            }
        }
    }

    #pragma unroll
    for (int phase = 0; phase < 4; ++phase) {
        #pragma unroll
        for (int p = 0; p < kTailPixels; ++p) {
            float value = accum[phase][p];
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                value += __shfl_xor_sync(0xffffffffu, value, offset);
            }
            accum[phase][p] = value;
        }
    }

    const int local_pixel = lane / 2;
    const int dx = lane % 2;
    const std::size_t row_stride = static_cast<std::size_t>(width) * 2;
    #pragma unroll
    for (int base = 0; base < kTailPixels; base += 4) {
        if (local_pixel < 4 && base + local_pixel < width - x) {
            float top = 0.0f;
            float bottom = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p == local_pixel) {
                    top = dx ? accum[1][base + p] : accum[0][base + p];
                    bottom = dx ? accum[3][base + p] : accum[2][base + p];
                }
            }
            float* dst = output + (static_cast<std::size_t>(y) * 2) * row_stride
                + static_cast<std::size_t>(x) * 2 + base * 2 + lane;
            dst[0] = clamp_unit(top + bias[dx]);
            dst[row_stride] = clamp_unit(bottom + bias[2 + dx]);
        }
    }
}

// ============================================================================
// 1. Vectorized FP32 head_tile<C> (C in {96, 64, 32}; SMEM halo, 16x weight reuse, uint4 st.cg)
//    INPUT_MODE: 0 = FP32 normalized, 1 = uint8 codes, 2 = uint16 codes
// ============================================================================
template <int C, int INPUT_MODE>
__global__ __launch_bounds__((C == 96) ? 192 : 128, (C == 96) ? 6 : 8) void head_tile_kernel(
    const void* __restrict__ input, int in_stride_elems,
    const FrameParams* __restrict__ params, int black_arg, float inv_span_arg,
    const float* __restrict__ weights, const float* __restrict__ bias,
    half* __restrict__ output, int out_h, int out_w, int out_oy, int out_ox,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1) {
    static_assert(C == 96 || C == 64 || C == 32, "head_tile supports C=96, 64, 32");
    constexpr int GROUPS = (C == 32) ? 4 : 2;
    constexpr int BT = GROUPS * C;          // 192 (C=96), 128 (C=64, C=32)
    constexpr int TH = 2, TW = GROUPS * 8;  // 16 (C=96, 64), 32 (C=32)
    constexpr int HALO_H = TH + 2, HALO_W = TW + 2;
    constexpr int HALO_ELEMS = HALO_H * HALO_W; // 72 (C=96, 64), 136 (C=32)
    constexpr int C8_PER_PX = C / 8;            // 12 (C=96), 8 (C=64), 4 (C=32)
    constexpr int STORE_ITERS = (TH * TW * C8_PER_PX) / BT; // 2 for all C in {96, 64, 32}

    __shared__ float smem_in[HALO_H][HALO_W];
    __shared__ __align__(128) half smem_out[TH * TW][C];

    const int tid = threadIdx.x;
    const int ox0 = roi_x0 + static_cast<int>(blockIdx.x) * TW;
    const int oy0 = roi_y0 + static_cast<int>(blockIdx.y) * TH;

    int black = black_arg;
    float inv_span = inv_span_arg;
    if constexpr (INPUT_MODE != 0) {
        if (params != nullptr) {
            black = params->black;
            inv_span = params->inv_span;
        }
    }

    for (int hidx = tid; hidx < HALO_ELEMS; hidx += BT) {
        const int hy = hidx / HALO_W;
        const int hx = hidx - hy * HALO_W;
        const int gy = oy0 + hy - 1;
        const int gx = ox0 + hx - 1;
        float val = 0.0f;
        if (gy >= 0 && gy < frame_h && gx >= 0 && gx < frame_w) {
            const std::size_t off = static_cast<std::size_t>(gy) * in_stride_elems + gx;
            if constexpr (INPUT_MODE == 0) {
                val = static_cast<const float*>(input)[off];
            } else if constexpr (INPUT_MODE == 1) {
                const int code = static_cast<int>(static_cast<const uint8_t*>(input)[off]);
                val = clamp_unit((code - black) * inv_span);
            } else {
                const int code = static_cast<int>(static_cast<const uint16_t*>(input)[off]);
                val = clamp_unit((code - black) * inv_span);
            }
        }
        smem_in[hy][hx] = val;
    }
    __syncthreads();

    const int grp = tid / C;
    const int ch = tid - grp * C;
    const float* filter = weights + ch * kTaps;
    float w[9];
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        w[t] = __ldg(filter + t);
    }
    const float ch_bias = __ldg(bias + ch);

    const int x_off = grp * 8;
    #pragma unroll
    for (int py = 0; py < TH; ++py) {
        float acc[8] = {};
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const float* row = smem_in[py + ky] + x_off;
            const float w0 = w[ky * 3 + 0];
            const float w1 = w[ky * 3 + 1];
            const float w2 = w[ky * 3 + 2];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                acc[p] = fmaf(row[p + 0], w0, acc[p]);
                acc[p] = fmaf(row[p + 1], w1, acc[p]);
                acc[p] = fmaf(row[p + 2], w2, acc[p]);
            }
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            smem_out[py * TW + x_off + p][ch] = __float2half_rn(acc[p] + ch_bias);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < STORE_ITERS; ++it) {
        const int idx = tid + it * BT;
        const int pix = idx / C8_PER_PX;
        const int c8 = idx - pix * C8_PER_PX;
        const int py = pix / TW;
        const int px = pix - py * TW;
        const int gy = oy0 + py;
        const int gx = ox0 + px;
        if (gy < roi_y1 && gx < roi_x1) {
            const int dy = gy - out_oy;
            const int dx = gx - out_ox;
            if (dy >= 0 && dy < out_h && dx >= 0 && dx < out_w) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smem_out[pix][c8 << 3]);
                st_global_cg_u4(output + (static_cast<std::size_t>(dy) * out_w + dx) * C + (c8 << 3), v);
            }
        }
    }
}

// ============================================================================
// 2. Tensor Core 2-Term FP16-Pair HMMA.16816.F32 tail_native_tile<C> (C in {96, 64, 32})
//    22-bit FP32 weight precision ([W_hi[0..3], W_lo[0..3]*2048] + 2-MMA RN fold!)
//    OUTPUT_MODE: 0 = FP32, 1 = uint8 codes, 2 = uint16 codes
// ============================================================================
template <int C, int OUTPUT_MODE>
__global__ __launch_bounds__(256, 2) void tail_native_tile_kernel(
    const half* __restrict__ input, int in_h, int in_w, int in_oy, int in_ox,
    const float4* __restrict__ weights, const float* __restrict__ bias,
    void* __restrict__ output, int out_stride_elems, int out_oy, int out_ox,
    const FrameParams* __restrict__ params, int black_arg, int span_arg,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1) {
    static_assert(C == 96 || C == 64 || C == 32, "tail_native_tile supports C=96, 64, 32");
    constexpr int G = C / 32;              // 3 (C=96), 2 (C=64), 1 (C=32)
    constexpr int KS_TOTAL = C / 16;       // 6 (C=96), 4 (C=64), 2 (C=32)
    constexpr int A_STAGES = (G > 1) ? 2 : 1;
    constexpr int TH = 8, TW = 16;
    constexpr int HALO_H = TH + 2, HALO_W = TW + 2, HALO_PX = HALO_H * HALO_W; // 10 x 18 = 180
    constexpr int BK = 32;
    constexpr int A_CHUNKS = HALO_PX * 4;     // 720 uint4s/stage = 11,520 B
    constexpr int ROW_BYTES = HALO_W * BK * 2; // 1,152 B

    __shared__ __align__(128) half smem_A[A_STAGES][HALO_PX * BK];
    __shared__ __align__(128) half smem_B[9][KS_TOTAL][8][16];

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7 == feature row ly
    const int lane = tid & 31;
    const int ox0 = roi_x0 + static_cast<int>(blockIdx.x) * TW;
    const int oy0 = roi_y0 + static_cast<int>(blockIdx.y) * TH;

    const uint32_t A0_base = smem_u32(smem_A[0]);
    const uint32_t A1_base = (A_STAGES > 1) ? smem_u32(smem_A[1]) : A0_base;

    auto load_A = [&](int ci, uint32_t stage_addr) {
        const int c_off = ci * BK;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = tid + (it << 8);
            if (idx < A_CHUNKS) {
                const int p = idx >> 2;
                const int c8 = idx & 3;
                const int hy = (static_cast<uint32_t>(p) * 3641u) >> 16;
                const int hx = p - hy * HALO_W;
                const int gy = oy0 + hy - 1;
                const int gx = ox0 + hx - 1;
                const int sy = gy - in_oy;
                const int sx = gx - in_ox;
                const int valid = (gy >= 0 && gy < frame_h && gx >= 0 && gx < frame_w
                                   && sy >= 0 && sy < in_h && sx >= 0 && sx < in_w);
                const int phys_c8 = c8 ^ ((hx >> 1) & 3);
                const uint32_t soff = static_cast<uint32_t>((p * BK + (phys_c8 << 3)) * sizeof(half));
                const half* src = valid
                    ? (input + (static_cast<std::size_t>(sy) * in_w + sx) * C + c_off + (c8 << 3))
                    : input;
                cp_async_cg_16(stage_addr + soff, src, valid);
            }
        }
    };

    load_A(0, A0_base);
    cp_async_commit();
    if constexpr (G >= 2) {
        load_A(1, A1_base);
        cp_async_commit();
    }
    load_tail_weights_2term_smem<C>(weights, smem_B, tid, 256);
    if constexpr (G >= 2) {
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    uint32_t a_ldm_kx[3];
    #pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
        const int hx = (lane & 15) + kx;
        a_ldm_kx[kx] = static_cast<uint32_t>(
            ((warp * HALO_W + hx) * BK + (((lane >> 4) ^ ((hx >> 1) & 3)) << 3)) * sizeof(half));
    }
    const int b_n = lane & 7;
    const int b_k8 = ((lane >> 3) & 1) ^ ((b_n >> 2) & 1);
    const uint32_t B_lane_base = smem_u32(&smem_B[0][0][b_n][b_k8 << 3]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    #pragma unroll 1
    for (int ci = 0; ci < G; ++ci) {
        const uint32_t A_read = (ci & 1) ? A1_base : A0_base;
        if constexpr (G == 3) {
            if (ci == 1) {
                load_A(2, A0_base);
                cp_async_commit();
            }
        }
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int tap = ky * 3 + kx;
                const uint32_t aks0 = A_read + a_ldm_kx[kx] + static_cast<uint32_t>(ky * ROW_BYTES);
                const uint32_t aks1 = A_read + (a_ldm_kx[kx] ^ 32u) + static_cast<uint32_t>(ky * ROW_BYTES);
                const uint32_t b_tap_ci = B_lane_base + static_cast<uint32_t>((tap * KS_TOTAL + ci * 2) * 256);

                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, aks0);
                ldmatrix_x2(b0, b1, b_tap_ci);
                mma_m16n8k16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);

                ldmatrix_x4(a0, a1, a2, a3, aks1);
                ldmatrix_x2(b0, b1, b_tap_ci + 256u);
                mma_m16n8k16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);

                d0 += p0; d1 += p1; d2 += p2; d3 += p3;
            }
        }
        if constexpr (G >= 2) {
            if (ci < G - 1) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    // Combine W_hi (t=0,1) + W_lo * 2^-11 (t=2,3) in 4 shuffles -> exact 22-bit FP32 result!
    // t=0 holds (phase0, phase1) [top row]; t=1 holds (phase2, phase3) [bottom row]!
    d0 = fmaf(__shfl_xor_sync(0xffffffffu, d0, 2), kWLoInvScale, d0);
    d1 = fmaf(__shfl_xor_sync(0xffffffffu, d1, 2), kWLoInvScale, d1);
    d2 = fmaf(__shfl_xor_sync(0xffffffffu, d2, 2), kWLoInvScale, d2);
    d3 = fmaf(__shfl_xor_sync(0xffffffffu, d3, 2), kWLoInvScale, d3);

    const int g = lane >> 2; // pixel 0..7 (d0,d1) and pixel 8..15 (d2,d3)
    const int t = lane & 3;  // t=0: top (phases 0,1), t=1: bottom (phases 2,3)
    const float b_even = __ldg(bias + ((t & 1) << 1));
    const float b_odd  = __ldg(bias + ((t & 1) << 1) + 1);
    const float v0 = clamp_unit(d0 + b_even);
    const float v1 = clamp_unit(d1 + b_odd);
    const float v2 = clamp_unit(d2 + b_even);
    const float v3 = clamp_unit(d3 + b_odd);

    if constexpr (OUTPUT_MODE == 0) {
        const int gy = oy0 + warp;
        if (t < 2 && gy < roi_y1) {
            const int dy = (gy << 1) + t - out_oy;
            float* row_dst = static_cast<float*>(output) + static_cast<std::size_t>(dy) * out_stride_elems;
            const int gx0 = ox0 + g;
            if (gx0 < roi_x1) {
                float* p0 = row_dst + ((gx0 << 1) - out_ox);
                if ((reinterpret_cast<std::uintptr_t>(p0) & 7u) == 0u) {
                    *reinterpret_cast<float2*>(p0) = make_float2(v0, v1);
                } else {
                    p0[0] = v0; p0[1] = v1;
                }
            }
            const int gx1 = ox0 + g + 8;
            if (gx1 < roi_x1) {
                float* p1 = row_dst + ((gx1 << 1) - out_ox);
                if ((reinterpret_cast<std::uintptr_t>(p1) & 7u) == 0u) {
                    *reinterpret_cast<float2*>(p1) = make_float2(v2, v3);
                } else {
                    p1[0] = v2; p1[1] = v3;
                }
            }
        }
    } else {
        int black = black_arg;
        int span = span_arg;
        if (params != nullptr) {
            black = params->black;
            span = params->span;
        }
        __syncthreads();
        const int valid_h = min(TH, roi_y1 - oy0) << 1;
        const int valid_w = min(TW, roi_x1 - ox0) << 1;
        const int base_dy = (oy0 << 1) - out_oy;
        const int base_dx = (ox0 << 1) - out_ox;

        if constexpr (OUTPUT_MODE == 1) {
            uint8_t* s_out = reinterpret_cast<uint8_t*>(smem_A); // 16 x 32 = 512 B
            if (t < 2) {
                const int r = (warp << 1) + t;
                s_out[r * 32 + (g << 1) + 0] = static_cast<uint8_t>(encode_luma_code(v0, black, span));
                s_out[r * 32 + (g << 1) + 1] = static_cast<uint8_t>(encode_luma_code(v1, black, span));
                s_out[r * 32 + ((g + 8) << 1) + 0] = static_cast<uint8_t>(encode_luma_code(v2, black, span));
                s_out[r * 32 + ((g + 8) << 1) + 1] = static_cast<uint8_t>(encode_luma_code(v3, black, span));
            }
            __syncthreads();
            uint8_t* dst_base = static_cast<uint8_t*>(output)
                + static_cast<std::size_t>(base_dy) * out_stride_elems + base_dx;
            const bool aligned16 = (valid_w == 32)
                && ((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u)
                && ((out_stride_elems & 15) == 0);
            if (aligned16) {
                if (tid < valid_h * 2) {
                    const int r = tid >> 1;
                    const int seg = tid & 1;
                    *reinterpret_cast<uint4*>(dst_base + static_cast<std::size_t>(r) * out_stride_elems + (seg << 4)) =
                        *reinterpret_cast<const uint4*>(s_out + r * 32 + (seg << 4));
                }
            } else {
                for (int idx = tid; idx < valid_h * valid_w; idx += 256) {
                    const int r = idx / valid_w;
                    const int c = idx - r * valid_w;
                    dst_base[static_cast<std::size_t>(r) * out_stride_elems + c] = s_out[r * 32 + c];
                }
            }
        } else {
            uint16_t* s_out = reinterpret_cast<uint16_t*>(smem_A); // 16 x 32 x 2 = 1,024 B
            if (t < 2) {
                const int r = (warp << 1) + t;
                s_out[r * 32 + (g << 1) + 0] = static_cast<uint16_t>(encode_luma_code(v0, black, span));
                s_out[r * 32 + (g << 1) + 1] = static_cast<uint16_t>(encode_luma_code(v1, black, span));
                s_out[r * 32 + ((g + 8) << 1) + 0] = static_cast<uint16_t>(encode_luma_code(v2, black, span));
                s_out[r * 32 + ((g + 8) << 1) + 1] = static_cast<uint16_t>(encode_luma_code(v3, black, span));
            }
            __syncthreads();
            uint16_t* dst_base = static_cast<uint16_t*>(output)
                + static_cast<std::size_t>(base_dy) * out_stride_elems + base_dx;
            const bool aligned16 = (valid_w == 32)
                && ((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u)
                && ((out_stride_elems & 7) == 0);
            if (aligned16) {
                if (tid < valid_h * 4) {
                    const int r = tid >> 2;
                    const int seg = tid & 3;
                    *reinterpret_cast<uint4*>(dst_base + static_cast<std::size_t>(r) * out_stride_elems + (seg << 3)) =
                        *reinterpret_cast<const uint4*>(s_out + r * 32 + (seg << 3));
                }
            } else {
                for (int idx = tid; idx < valid_h * valid_w; idx += 256) {
                    const int r = idx / valid_w;
                    const int c = idx - r * valid_w;
                    dst_base[static_cast<std::size_t>(r) * out_stride_elems + c] = s_out[r * 32 + c];
                }
            }
        }
    }
}

// ============================================================================
// 3. Tensor Core 2-Term HMMA.16816.F32 tail{96,64,32} + Exact 4K->QHD Antialiased Bicubic
//    24x40 QHD CTA = exact 20x32 feature pixels (5 slabs x 8 warps = 100% warp util!)
//    Emitted static SMEM (incl. 128B alignment pad): 48,672 B (C=96) / 44,064 B (C=64) / 39,456 B (C=32) -> 2 CTAs/SM!
// ============================================================================

// Exact IEEE-754 float32 impulse weights verified 0.00e+00 vs PyTorch CPU F.interpolate
// on both 3840->2560 and 2160->1440 (3/2 exact scale, a = -0.5 Catmull-Rom/Keys cubic, antialias=True).
__device__ __forceinline__ float bicubic_aa_1d_3to2(
    const float* __restrict__ line, int stride, int q_idx, int q_dim, int n_origin) {
    constexpr float wE0 = -4.166667163e-02f;
    constexpr float wE1 =  8.796291798e-02f;
    constexpr float wE2 =  6.250001192e-01f;
    constexpr float wE3 =  3.750000596e-01f;
    constexpr float wE4 = -3.858026490e-02f;
    constexpr float wE5 = -7.716180291e-03f;

    if (q_idx >= 2 && q_idx < q_dim - 2) {
        const int k = q_idx >> 1;
        if ((q_idx & 1) == 0) {
            const int i0 = 3 * k - 2 - n_origin;
            float acc = line[(i0 + 0) * stride] * wE0;
            acc = fmaf(line[(i0 + 1) * stride], wE1, acc);
            acc = fmaf(line[(i0 + 2) * stride], wE2, acc);
            acc = fmaf(line[(i0 + 3) * stride], wE3, acc);
            acc = fmaf(line[(i0 + 4) * stride], wE4, acc);
            acc = fmaf(line[(i0 + 5) * stride], wE5, acc);
            return acc;
        } else {
            const int i0 = 3 * k - 1 - n_origin;
            float acc = line[(i0 + 0) * stride] * wE5;
            acc = fmaf(line[(i0 + 1) * stride], wE4, acc);
            acc = fmaf(line[(i0 + 2) * stride], wE3, acc);
            acc = fmaf(line[(i0 + 3) * stride], wE2, acc);
            acc = fmaf(line[(i0 + 4) * stride], wE1, acc);
            acc = fmaf(line[(i0 + 5) * stride], wE0, acc);
            return acc;
        }
    }

    constexpr float w0_0 =  6.553398967e-01f;
    constexpr float w0_1 =  3.932039440e-01f;
    constexpr float w0_2 = -4.045309126e-02f;
    constexpr float w0_3 = -8.090752177e-03f;

    constexpr float w1_0 = -3.828485310e-02f;
    constexpr float w1_1 =  3.721286356e-01f;
    constexpr float w1_2 =  6.202144027e-01f;
    constexpr float w1_3 =  8.728937805e-02f;
    constexpr float w1_4 = -4.134762660e-02f;

    const int n_dim = (q_dim * 3) >> 1;
    if (q_idx == 0) {
        const int i0 = 0 - n_origin;
        float acc = line[(i0 + 0) * stride] * w0_0;
        acc = fmaf(line[(i0 + 1) * stride], w0_1, acc);
        acc = fmaf(line[(i0 + 2) * stride], w0_2, acc);
        acc = fmaf(line[(i0 + 3) * stride], w0_3, acc);
        return acc;
    } else if (q_idx == 1) {
        const int i0 = 0 - n_origin;
        float acc = line[(i0 + 0) * stride] * w1_0;
        acc = fmaf(line[(i0 + 1) * stride], w1_1, acc);
        acc = fmaf(line[(i0 + 2) * stride], w1_2, acc);
        acc = fmaf(line[(i0 + 3) * stride], w1_3, acc);
        acc = fmaf(line[(i0 + 4) * stride], w1_4, acc);
        return acc;
    } else if (q_idx == q_dim - 2) {
        const int i0 = (n_dim - 5) - n_origin;
        float acc = line[(i0 + 0) * stride] * w1_4;
        acc = fmaf(line[(i0 + 1) * stride], w1_3, acc);
        acc = fmaf(line[(i0 + 2) * stride], w1_2, acc);
        acc = fmaf(line[(i0 + 3) * stride], w1_1, acc);
        acc = fmaf(line[(i0 + 4) * stride], w1_0, acc);
        return acc;
    } else {
        const int i0 = (n_dim - 4) - n_origin;
        float acc = line[(i0 + 0) * stride] * w0_3;
        acc = fmaf(line[(i0 + 1) * stride], w0_2, acc);
        acc = fmaf(line[(i0 + 2) * stride], w0_1, acc);
        acc = fmaf(line[(i0 + 3) * stride], w0_0, acc);
        return acc;
    }
}

template <int C, int OUTPUT_MODE>
__global__ __launch_bounds__(256, 2) void tail_bicubic_qhd_tile_kernel(
    const half* __restrict__ input, int in_h, int in_w, int in_oy, int in_ox,
    const float4* __restrict__ weights, const float* __restrict__ bias,
    void* __restrict__ output, int out_stride_elems, int out_oy, int out_ox,
    const FrameParams* __restrict__ params, int black_arg, int span_arg,
    int frame_h, int frame_w,
    int qhd_roi_y0, int qhd_roi_y1, int qhd_roi_x0, int qhd_roi_x1,
    int qy_base, int qx_base) {
    // 24x40 QHD CTA = exact 20x32 feature pixels = 5 full slabs of 4 rows x 8 warps (100% warp util!).
    // Works uniformly for C in {96, 64, 32} (G = C/32 in {3, 2, 1}, TOTAL_STEPS = 5*G).
    // Emitted static SMEM (incl. 96 B 128B-alignment pad): 48,672 B (C=96) / 44,064 B (C=64) / 39,456 B (C=32) -> 2 CTAs/SM.
    static_assert(C == 96 || C == 64 || C == 32, "tail_bicubic_qhd_tile supports C=96, 64, 32");
    constexpr int G = C / 32;            // 3 (C=96), 2 (C=64), 1 (C=32)
    constexpr int KS_TOTAL = C / 16;     // 6 (C=96), 4 (C=64), 2 (C=32)
    constexpr int TOTAL_STEPS = 5 * G;   // 15 (C=96), 10 (C=64), 5 (C=32)
    constexpr int QH_BLK = 24, QW_BLK = 40;
    constexpr int N4K_H = 40, N4K_STRIDE = 65;
    constexpr int SLAB_H = 4;
    constexpr int HALO_H = SLAB_H + 2, HALO_W = 34, HALO_PX = HALO_H * HALO_W; // 6 x 34 = 204
    constexpr int BK = 32;
    constexpr int A_CHUNKS = HALO_PX * 4;       // 816 uint4s/stage = 13,056 B
    constexpr int ROW_BYTES = HALO_W * BK * 2;  // 2,176 B
    constexpr int H_STRIDE = QW_BLK + 1;        // 41

    __shared__ __align__(128) half smem_A[2][HALO_PX * BK];        // 26,112 B
    __shared__ __align__(128) half smem_B[9][KS_TOTAL][8][16];     // 13,824 / 9,216 / 4,608 B
    __shared__ __align__(128) float smem_slab4k[8][N4K_STRIDE];    //  2,080 B
    __shared__ __align__(128) float smem_hz[N4K_H][H_STRIDE];      //  6,560 B

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wy = warp >> 1;    // 0..3 (feature row within 4-row slab)
    const int wx = (warp & 1) << 4; // 0 or 16 (two M=16 X-tiles covering all 32 feature cols)

    const int qy0 = qy_base + static_cast<int>(blockIdx.y) * QH_BLK;
    const int qx0 = qx_base + static_cast<int>(blockIdx.x) * QW_BLK;
    const int my = qy0 >> 2;
    const int mx = qx0 >> 2;

    const int f_y0 = 3 * my - 1;
    const int f_x0 = 3 * mx - 1;
    const int n_y0 = 6 * my - 2;
    const int n_x0 = 6 * mx - 2;
    const int qhd_h = (frame_h * 4) / 3;
    const int qhd_w = (frame_w * 4) / 3;
    const int native_h = frame_h << 1;

    const uint32_t A0_base = smem_u32(smem_A[0]);
    const uint32_t A1_base = smem_u32(smem_A[1]);

    auto load_A_slab = [&](int slab_fy0, int ci, uint32_t stage_addr) {
        const int c_off = ci * BK;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + (it << 8);
            if (idx < A_CHUNKS) {
                const int p = idx >> 2;
                const int c8 = idx & 3;
                const int hy = p / HALO_W;
                const int hx = p - hy * HALO_W;
                const int gy = f_y0 + slab_fy0 + hy - 1;
                const int gx = f_x0 + hx - 1;
                const int sy = gy - in_oy;
                const int sx = gx - in_ox;
                const int valid = (gy >= 0 && gy < frame_h && gx >= 0 && gx < frame_w
                                   && sy >= 0 && sy < in_h && sx >= 0 && sx < in_w);
                const int phys_c8 = c8 ^ ((hx >> 1) & 3);
                const uint32_t soff = static_cast<uint32_t>((p * BK + (phys_c8 << 3)) * sizeof(half));
                const half* src = valid
                    ? (input + (static_cast<std::size_t>(sy) * in_w + sx) * C + c_off + (c8 << 3))
                    : input;
                cp_async_cg_16(stage_addr + soff, src, valid);
            }
        }
    };

    // Pack FP32 weights ONCE into smem_B (reused across all 5 slabs = 640 px!) while priming steps 0 & 1!
    load_A_slab(0, 0, A0_base);
    cp_async_commit();
    load_A_slab((1 / G) << 2, 1 % G, A1_base);
    cp_async_commit();
    load_tail_weights_2term_smem<C>(weights, smem_B, tid, 256);
    cp_async_wait<1>();
    __syncthreads();

    uint32_t a_ldm_kx[3];
    #pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
        const int hx = wx + (lane & 15) + kx;
        a_ldm_kx[kx] = static_cast<uint32_t>(
            ((wy * HALO_W + hx) * BK + (((lane >> 4) ^ ((hx >> 1) & 3)) << 3)) * sizeof(half));
    }
    const int b_n = lane & 7;
    const int b_k8 = ((lane >> 3) & 1) ^ ((b_n >> 2) & 1);
    const uint32_t B_lane_base = smem_u32(&smem_B[0][0][b_n][b_k8 << 3]);

    const int g = lane >> 2;
    const int t = lane & 3;
    const float b_even = __ldg(bias + ((t & 1) << 1));
    const float b_odd  = __ldg(bias + ((t & 1) << 1) + 1);

    #pragma unroll 1
    for (int slab = 0; slab < 5; ++slab) {
        const int slab_fy0 = slab << 2;
        const int fy = slab_fy0 + wy;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll 1
        for (int ci = 0; ci < G; ++ci) {
            const int step = slab * G + ci;
            const uint32_t A_read = (step & 1) ? A1_base : A0_base;

            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const int tap = ky * 3 + kx;
                    const uint32_t aks0 = A_read + a_ldm_kx[kx] + static_cast<uint32_t>(ky * ROW_BYTES);
                    const uint32_t aks1 = A_read + (a_ldm_kx[kx] ^ 32u) + static_cast<uint32_t>(ky * ROW_BYTES);
                    const uint32_t b_tap_ci = B_lane_base + static_cast<uint32_t>((tap * KS_TOTAL + ci * 2) * 256);

                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, aks0);
                    ldmatrix_x2(b0, b1, b_tap_ci);
                    mma_m16n8k16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);

                    ldmatrix_x4(a0, a1, a2, a3, aks1);
                    ldmatrix_x2(b0, b1, b_tap_ci + 256u);
                    mma_m16n8k16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);

                    d0 += p0; d1 += p1; d2 += p2; d3 += p3;
                }
            }

            if (step < TOTAL_STEPS - 1) {
                __syncthreads();
                if (step + 2 < TOTAL_STEPS) {
                    const int nxt = step + 2;
                    load_A_slab((nxt / G) << 2, nxt % G, A_read);
                    cp_async_commit();
                }
                if constexpr (G >= 2) {
                    if (ci < G - 1) {
                        if (step + 2 < TOTAL_STEPS) {
                            cp_async_wait<1>();
                        } else {
                            cp_async_wait<0>();
                        }
                        __syncthreads();
                    }
                }
            }
        }

        // Write 8x64 4K slab + run horizontal bicubic -> smem_hz (overlapped with next slab cp.async!)
        d0 = fmaf(__shfl_xor_sync(0xffffffffu, d0, 2), kWLoInvScale, d0);
        d1 = fmaf(__shfl_xor_sync(0xffffffffu, d1, 2), kWLoInvScale, d1);
        d2 = fmaf(__shfl_xor_sync(0xffffffffu, d2, 2), kWLoInvScale, d2);
        d3 = fmaf(__shfl_xor_sync(0xffffffffu, d3, 2), kWLoInvScale, d3);

        if (t < 2) {
            const int gy_feat = f_y0 + fy;
            const bool y_ok = (gy_feat >= 0 && gy_feat < frame_h);
            const int r8 = (wy << 1) + t;
            const int fx0 = wx + g;
            const int gx0 = f_x0 + fx0;
            const bool ok0 = y_ok && (gx0 >= 0 && gx0 < frame_w);
            smem_slab4k[r8][(fx0 << 1) + 0] = ok0 ? clamp_unit(d0 + b_even) : 0.0f;
            smem_slab4k[r8][(fx0 << 1) + 1] = ok0 ? clamp_unit(d1 + b_odd)  : 0.0f;

            const int fx1 = wx + g + 8;
            const int gx1 = f_x0 + fx1;
            const bool ok1 = y_ok && (gx1 >= 0 && gx1 < frame_w);
            smem_slab4k[r8][(fx1 << 1) + 0] = ok1 ? clamp_unit(d2 + b_even) : 0.0f;
            smem_slab4k[r8][(fx1 << 1) + 1] = ok1 ? clamp_unit(d3 + b_odd)  : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + (it << 8);
            if (idx < 8 * QW_BLK) {
                const int r8 = idx / QW_BLK;
                const int lx = idx - r8 * QW_BLK;
                const int ry = (slab << 3) + r8;
                const int qx = qx0 + lx;
                const int ny = n_y0 + ry;
                float val = 0.0f;
                if (qx < qhd_w && ny >= 0 && ny < native_h) {
                    val = bicubic_aa_1d_3to2(smem_slab4k[r8], 1, qx, qhd_w, n_x0);
                }
                smem_hz[ry][lx] = val;
            }
        }
        if (slab < 4) {
            const int step_end = slab * G + (G - 1);
            if (step_end + 2 < TOTAL_STEPS) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    const bool full_tile = (qy0 >= qhd_roi_y0 && qy0 + QH_BLK <= qhd_roi_y1
                            && qx0 >= qhd_roi_x0 && qx0 + QW_BLK <= qhd_roi_x1);

    if constexpr (OUTPUT_MODE == 0) {
        float* s_out = reinterpret_cast<float*>(smem_A); // 24 x 40 x 4 = 3,840 B
        for (int idx = tid; idx < QH_BLK * QW_BLK; idx += 256) {
            const int ly = idx / QW_BLK;
            const int lx = idx - ly * QW_BLK;
            const int qy = qy0 + ly;
            const int qx = qx0 + lx;
            const bool in_roi = (qy >= qhd_roi_y0 && qy < qhd_roi_y1 && qx >= qhd_roi_x0 && qx < qhd_roi_x1);
            s_out[idx] = in_roi ? clamp_unit(bicubic_aa_1d_3to2(&smem_hz[0][lx], H_STRIDE, qy, qhd_h, n_y0)) : 0.0f;
        }
        __syncthreads();
        float* dst_base = static_cast<float*>(output)
            + static_cast<std::size_t>(qy0 - out_oy) * out_stride_elems + (qx0 - out_ox);
        const bool aligned16 = full_tile
            && ((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u)
            && ((out_stride_elems & 3) == 0);
        if (aligned16) {
            if (tid < QH_BLK * 10) {
                const int r = tid / 10;
                const int seg = tid - r * 10;
                *reinterpret_cast<float4*>(dst_base + static_cast<std::size_t>(r) * out_stride_elems + (seg << 2)) =
                    *reinterpret_cast<const float4*>(s_out + r * QW_BLK + (seg << 2));
            }
        } else {
            for (int idx = tid; idx < QH_BLK * QW_BLK; idx += 256) {
                const int ly = idx / QW_BLK;
                const int lx = idx - ly * QW_BLK;
                const int qy = qy0 + ly;
                const int qx = qx0 + lx;
                if (qy >= qhd_roi_y0 && qy < qhd_roi_y1 && qx >= qhd_roi_x0 && qx < qhd_roi_x1) {
                    static_cast<float*>(output)[static_cast<std::size_t>(qy - out_oy) * out_stride_elems + (qx - out_ox)] = s_out[idx];
                }
            }
        }
    } else {
        int black = black_arg;
        int span = span_arg;
        if (params != nullptr) {
            black = params->black;
            span = params->span;
        }

        if constexpr (OUTPUT_MODE == 1) {
            uint8_t* s_out = reinterpret_cast<uint8_t*>(smem_A); // 24 x 40 = 960 B
            for (int idx = tid; idx < QH_BLK * QW_BLK; idx += 256) {
                const int ly = idx / QW_BLK;
                const int lx = idx - ly * QW_BLK;
                const int qy = qy0 + ly;
                const int qx = qx0 + lx;
                const bool in_roi = (qy >= qhd_roi_y0 && qy < qhd_roi_y1 && qx >= qhd_roi_x0 && qx < qhd_roi_x1);
                const float qval = in_roi ? clamp_unit(bicubic_aa_1d_3to2(&smem_hz[0][lx], H_STRIDE, qy, qhd_h, n_y0)) : 0.0f;
                s_out[idx] = static_cast<uint8_t>(in_roi ? encode_luma_code(qval, black, span) : 0);
            }
            __syncthreads();
            uint8_t* dst_base = static_cast<uint8_t*>(output)
                + static_cast<std::size_t>(qy0 - out_oy) * out_stride_elems + (qx0 - out_ox);
            const bool aligned8 = full_tile
                && ((reinterpret_cast<std::uintptr_t>(dst_base) & 7u) == 0u)
                && ((out_stride_elems & 7) == 0);
            if (aligned8) {
                if (tid < QH_BLK * 5) {
                    const int r = tid / 5;
                    const int seg = tid - r * 5;
                    *reinterpret_cast<uint2*>(dst_base + static_cast<std::size_t>(r) * out_stride_elems + (seg << 3)) =
                        *reinterpret_cast<const uint2*>(s_out + r * QW_BLK + (seg << 3));
                }
            } else {
                for (int idx = tid; idx < QH_BLK * QW_BLK; idx += 256) {
                    const int ly = idx / QW_BLK;
                    const int lx = idx - ly * QW_BLK;
                    const int qy = qy0 + ly;
                    const int qx = qx0 + lx;
                    if (qy >= qhd_roi_y0 && qy < qhd_roi_y1 && qx >= qhd_roi_x0 && qx < qhd_roi_x1) {
                        static_cast<uint8_t*>(output)[static_cast<std::size_t>(qy - out_oy) * out_stride_elems + (qx - out_ox)] = s_out[idx];
                    }
                }
            }
        } else {
            uint16_t* s_out = reinterpret_cast<uint16_t*>(smem_A); // 24 x 40 x 2 = 1,920 B
            for (int idx = tid; idx < QH_BLK * QW_BLK; idx += 256) {
                const int ly = idx / QW_BLK;
                const int lx = idx - ly * QW_BLK;
                const int qy = qy0 + ly;
                const int qx = qx0 + lx;
                const bool in_roi = (qy >= qhd_roi_y0 && qy < qhd_roi_y1 && qx >= qhd_roi_x0 && qx < qhd_roi_x1);
                const float qval = in_roi ? clamp_unit(bicubic_aa_1d_3to2(&smem_hz[0][lx], H_STRIDE, qy, qhd_h, n_y0)) : 0.0f;
                s_out[idx] = static_cast<uint16_t>(in_roi ? encode_luma_code(qval, black, span) : 0);
            }
            __syncthreads();
            uint16_t* dst_base = static_cast<uint16_t*>(output)
                + static_cast<std::size_t>(qy0 - out_oy) * out_stride_elems + (qx0 - out_ox);
            const bool aligned16 = full_tile
                && ((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u)
                && ((out_stride_elems & 7) == 0);
            if (aligned16) {
                if (tid < QH_BLK * 5) {
                    const int r = tid / 5;
                    const int seg = tid - r * 5;
                    *reinterpret_cast<uint4*>(dst_base + static_cast<std::size_t>(r) * out_stride_elems + (seg << 3)) =
                        *reinterpret_cast<const uint4*>(s_out + r * QW_BLK + (seg << 3));
                }
            } else {
                for (int idx = tid; idx < QH_BLK * QW_BLK; idx += 256) {
                    const int ly = idx / QW_BLK;
                    const int lx = idx - ly * QW_BLK;
                    const int qy = qy0 + ly;
                    const int qx = qx0 + lx;
                    if (qy >= qhd_roi_y0 && qy < qhd_roi_y1 && qx >= qhd_roi_x0 && qx < qhd_roi_x1) {
                        static_cast<uint16_t*>(output)[static_cast<std::size_t>(qy - out_oy) * out_stride_elems + (qx - out_ox)] = s_out[idx];
                    }
                }
            }
        }
    }
}

int tile_count(int length, int tile_size) {
    return 1 + (length - 1) / tile_size;
}

template <int C>
cudaError_t configure_tail_carveout_for_c() {
    auto cfg = [](const void* fn, int pct) -> cudaError_t {
        return cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    };
    cudaError_t err = cudaSuccess;
    if ((err = cfg((const void*)tail_native_tile_kernel<C, 0>, 100)) != cudaSuccess) return err;
    if ((err = cfg((const void*)tail_native_tile_kernel<C, 1>, 100)) != cudaSuccess) return err;
    if ((err = cfg((const void*)tail_native_tile_kernel<C, 2>, 100)) != cudaSuccess) return err;
    if ((err = cfg((const void*)tail_bicubic_qhd_tile_kernel<C, 0>, 100)) != cudaSuccess) return err;
    if ((err = cfg((const void*)tail_bicubic_qhd_tile_kernel<C, 1>, 100)) != cudaSuccess) return err;
    if ((err = cfg((const void*)tail_bicubic_qhd_tile_kernel<C, 2>, 100)) != cudaSuccess) return err;
    return cudaSuccess;
}

cudaError_t configure_endpoints_carveout() {
    cudaError_t err = cudaSuccess;
    if ((err = configure_tail_carveout_for_c<96>()) != cudaSuccess) return err;
    if ((err = configure_tail_carveout_for_c<64>()) != cudaSuccess) return err;
    if ((err = configure_tail_carveout_for_c<32>()) != cudaSuccess) return err;
    return cudaSuccess;
}

void ensure_endpoints_attrs_once() {
    static std::once_flag once;
    std::call_once(once, []() { (void)configure_endpoints_carveout(); });
}

template <int C>
int launch_head_tile(
    const void* input, int in_stride_elems, int input_mode,
    const void* frame_params, int black, float inv_span,
    const float* weights, const float* bias,
    half* output, int out_h, int out_w, int out_origin_y, int out_origin_x,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,
    cudaStream_t stream) {
    if (!input || !weights || !bias || !output) return cudaErrorInvalidValue;
    if (input_mode < 0 || input_mode > 2 || in_stride_elems < frame_w) return cudaErrorInvalidValue;
    if (out_h <= 0 || out_w <= 0 || frame_h <= 0 || frame_w <= 0) return cudaErrorInvalidValue;
    if (roi_y0 < 0 || roi_y1 > frame_h || roi_y0 >= roi_y1) return cudaErrorInvalidValue;
    if (roi_x0 < 0 || roi_x1 > frame_w || roi_x0 >= roi_x1) return cudaErrorInvalidValue;

    constexpr int kTW = (C == 32) ? 32 : 16;
    constexpr int kBT = (C == 96) ? 192 : 128;
    const dim3 grid(tile_count(roi_x1 - roi_x0, kTW), tile_count(roi_y1 - roi_y0, 2), 1);
    const auto* fp = static_cast<const FrameParams*>(frame_params);

    if (input_mode == 0) {
        head_tile_kernel<C, 0><<<grid, kBT, 0, stream>>>(
            input, in_stride_elems, fp, black, inv_span, weights, bias,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1);
    } else if (input_mode == 1) {
        head_tile_kernel<C, 1><<<grid, kBT, 0, stream>>>(
            input, in_stride_elems, fp, black, inv_span, weights, bias,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1);
    } else {
        head_tile_kernel<C, 2><<<grid, kBT, 0, stream>>>(
            input, in_stride_elems, fp, black, inv_span, weights, bias,
            output, out_h, out_w, out_origin_y, out_origin_x,
            frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1);
    }
    return cudaGetLastError();
}

template <int C>
int launch_tail_native_tile(
    const half* input, int in_h, int in_w, int in_origin_y, int in_origin_x,
    const float* weights, const float* bias,
    void* output, int out_stride_elems, int out_origin_y, int out_origin_x,
    int output_mode, const void* frame_params, int black, int span,
    int frame_h, int frame_w,
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,
    cudaStream_t stream) {
    if (!input || !weights || !bias || !output) return cudaErrorInvalidValue;
    if (reinterpret_cast<std::size_t>(weights) % alignof(float4) != 0) return cudaErrorInvalidValue;
    if (output_mode < 0 || output_mode > 2 || out_stride_elems <= 0) return cudaErrorInvalidValue;
    if (in_h <= 0 || in_w <= 0 || frame_h <= 0 || frame_w <= 0) return cudaErrorInvalidValue;
    if (roi_y0 < 0 || roi_y1 > frame_h || roi_y0 >= roi_y1) return cudaErrorInvalidValue;
    if (roi_x0 < 0 || roi_x1 > frame_w || roi_x0 >= roi_x1) return cudaErrorInvalidValue;
    if (out_origin_y > roi_y0 * 2 || out_origin_x > roi_x0 * 2) return cudaErrorInvalidValue;
    if (out_stride_elems < roi_x1 * 2 - out_origin_x) return cudaErrorInvalidValue;

    ensure_endpoints_attrs_once();

    const dim3 grid(tile_count(roi_x1 - roi_x0, 16), tile_count(roi_y1 - roi_y0, 8), 1);
    const auto* w4 = reinterpret_cast<const float4*>(weights);
    const auto* fp = static_cast<const FrameParams*>(frame_params);

    if (output_mode == 0) {
        tail_native_tile_kernel<C, 0><<<grid, 256, 0, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x, w4, bias,
            output, out_stride_elems, out_origin_y, out_origin_x,
            fp, black, span, frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1);
    } else if (output_mode == 1) {
        tail_native_tile_kernel<C, 1><<<grid, 256, 0, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x, w4, bias,
            output, out_stride_elems, out_origin_y, out_origin_x,
            fp, black, span, frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1);
    } else {
        tail_native_tile_kernel<C, 2><<<grid, 256, 0, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x, w4, bias,
            output, out_stride_elems, out_origin_y, out_origin_x,
            fp, black, span, frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1);
    }
    return cudaGetLastError();
}

template <int C>
int launch_tail_bicubic_qhd_tile(
    const half* input, int in_h, int in_w, int in_origin_y, int in_origin_x,
    const float* weights, const float* bias,
    void* output, int out_stride_elems, int out_origin_y, int out_origin_x,
    int output_mode, const void* frame_params, int black, int span,
    int frame_h, int frame_w,
    int qhd_roi_y0, int qhd_roi_y1, int qhd_roi_x0, int qhd_roi_x1,
    cudaStream_t stream) {
    if (!input || !weights || !bias || !output) return cudaErrorInvalidValue;
    if (reinterpret_cast<std::size_t>(weights) % alignof(float4) != 0) return cudaErrorInvalidValue;
    if (output_mode < 0 || output_mode > 2 || out_stride_elems <= 0) return cudaErrorInvalidValue;
    if (in_h <= 0 || in_w <= 0 || frame_h <= 0 || frame_w <= 0) return cudaErrorInvalidValue;
    if ((frame_h % 3) != 0 || (frame_w % 3) != 0) return cudaErrorInvalidValue;

    const int qhd_h = (frame_h * 4) / 3;
    const int qhd_w = (frame_w * 4) / 3;
    if (qhd_h < 4 || qhd_w < 4) return cudaErrorInvalidValue;
    if (qhd_roi_y0 < 0 || qhd_roi_y1 > qhd_h || qhd_roi_y0 >= qhd_roi_y1) return cudaErrorInvalidValue;
    if (qhd_roi_x0 < 0 || qhd_roi_x1 > qhd_w || qhd_roi_x0 >= qhd_roi_x1) return cudaErrorInvalidValue;
    if (out_origin_y > qhd_roi_y0 || out_origin_x > qhd_roi_x0) return cudaErrorInvalidValue;
    if (out_stride_elems < qhd_roi_x1 - out_origin_x) return cudaErrorInvalidValue;

    ensure_endpoints_attrs_once();

    const int qy_base = qhd_roi_y0 & ~3;
    const int qx_base = qhd_roi_x0 & ~3;
    const dim3 grid(tile_count(qhd_roi_x1 - qx_base, 40), tile_count(qhd_roi_y1 - qy_base, 24), 1);
    const auto* w4 = reinterpret_cast<const float4*>(weights);
    const auto* fp = static_cast<const FrameParams*>(frame_params);

    if (output_mode == 0) {
        tail_bicubic_qhd_tile_kernel<C, 0><<<grid, 256, 0, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x, w4, bias,
            output, out_stride_elems, out_origin_y, out_origin_x,
            fp, black, span, frame_h, frame_w,
            qhd_roi_y0, qhd_roi_y1, qhd_roi_x0, qhd_roi_x1, qy_base, qx_base);
    } else if (output_mode == 1) {
        tail_bicubic_qhd_tile_kernel<C, 1><<<grid, 256, 0, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x, w4, bias,
            output, out_stride_elems, out_origin_y, out_origin_x,
            fp, black, span, frame_h, frame_w,
            qhd_roi_y0, qhd_roi_y1, qhd_roi_x0, qhd_roi_x1, qy_base, qx_base);
    } else {
        tail_bicubic_qhd_tile_kernel<C, 2><<<grid, 256, 0, stream>>>(
            input, in_h, in_w, in_origin_y, in_origin_x, w4, bias,
            output, out_stride_elems, out_origin_y, out_origin_x,
            fp, black, span, frame_h, frame_w,
            qhd_roi_y0, qhd_roi_y1, qhd_roi_x0, qhd_roi_x1, qy_base, qx_base);
    }
    return cudaGetLastError();
}

}  // namespace

extern "C" __declspec(dllexport) int endpoints_init() {
    return static_cast<int>(configure_endpoints_carveout());
}

extern "C" __declspec(dllexport) int head96(
    const float* input, const float* weights, const float* bias, half* output,
    int height, int width, cudaStream_t stream) {
    if (!input || !weights || !bias || !output || height <= 0 || width <= 0) {
        return cudaErrorInvalidValue;
    }

    const int tiles_x = tile_count(width, kHeadTileWidth);
    const auto blocks = static_cast<long long>(tiles_x) * height;
    if (blocks > INT_MAX) {
        return cudaErrorInvalidConfiguration;
    }
    head_kernel<<<static_cast<int>(blocks), kHeadThreads, 0, stream>>>(
        input, weights, bias, output, height, width, tiles_x);
    return cudaGetLastError();
}

extern "C" __declspec(dllexport) int tail96_packed(
    const half* input, const float* weights, const float* bias, float* output,
    int height, int width, cudaStream_t stream) {
    if (!input || !weights || !bias || !output || height <= 0 || width <= 0
        || reinterpret_cast<std::size_t>(weights) % alignof(float4) != 0) {
        return cudaErrorInvalidValue;
    }

    const int tiles_x = tile_count(width, kTailTileWidth);
    const auto blocks = static_cast<long long>(tiles_x) * tile_count(height, kTailTileHeight);
    if (blocks > INT_MAX) {
        return cudaErrorInvalidConfiguration;
    }
    tail_kernel<<<static_cast<int>(blocks), kTailThreads, 0, stream>>>(
        input, reinterpret_cast<const float4*>(weights), bias, output, height, width, tiles_x);
    return cudaGetLastError();
}

// ============================================================================
// Exported C ABI: head{96,64,32}_tile, tail{96,64,32}_native_tile, tail{96,64,32}_bicubic_qhd_tile
// Raw C ABI geometry preconditions:
// - Callers must provide device/mapped allocations covering all indexed rows and columns:
//   * head{C}_tile: input covers frame_h * in_stride_elems elements; output covers out_h * out_w * C halves.
//   * tail{C}_native_tile: input covers in_h * in_w * C halves; output has origin (out_origin_y, out_origin_x)
//     <= (roi_y0*2, roi_x0*2), row pitch out_stride_elems >= roi_x1*2 - out_origin_x, and >= roi_y1*2 - out_origin_y rows.
//   * tail{C}_bicubic_qhd_tile: input covers in_h * in_w * C halves; output has origin <= (qhd_roi_y0, qhd_roi_x0),
//     row pitch out_stride_elems >= qhd_roi_x1 - out_origin_x, and >= qhd_roi_y1 - out_origin_y rows.
// ============================================================================

#define DEFINE_ENDPOINT_EXPORTS(C)                                                                       \
extern "C" __declspec(dllexport) int head##C##_tile(                                                     \
    const void* input, int in_stride_elems, int input_mode,                                              \
    const void* frame_params, int black, float inv_span,                                                 \
    const float* weights, const float* bias,                                                             \
    half* output, int out_h, int out_w, int out_origin_y, int out_origin_x,                              \
    int frame_h, int frame_w,                                                                            \
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,                                                      \
    cudaStream_t stream) {                                                                               \
    return launch_head_tile<C>(                                                                          \
        input, in_stride_elems, input_mode, frame_params, black, inv_span, weights, bias,                \
        output, out_h, out_w, out_origin_y, out_origin_x,                                                \
        frame_h, frame_w, roi_y0, roi_y1, roi_x0, roi_x1, stream);                                       \
}                                                                                                        \
extern "C" __declspec(dllexport) int tail##C##_native_tile(                                              \
    const half* input, int in_h, int in_w, int in_origin_y, int in_origin_x,                             \
    const float* weights, const float* bias,                                                             \
    void* output, int out_stride_elems, int out_origin_y, int out_origin_x,                              \
    int output_mode, const void* frame_params, int black, int span,                                      \
    int frame_h, int frame_w,                                                                            \
    int roi_y0, int roi_y1, int roi_x0, int roi_x1,                                                      \
    cudaStream_t stream) {                                                                               \
    return launch_tail_native_tile<C>(                                                                   \
        input, in_h, in_w, in_origin_y, in_origin_x, weights, bias,                                      \
        output, out_stride_elems, out_origin_y, out_origin_x,                                            \
        output_mode, frame_params, black, span, frame_h, frame_w,                                        \
        roi_y0, roi_y1, roi_x0, roi_x1, stream);                                                         \
}                                                                                                        \
extern "C" __declspec(dllexport) int tail##C##_bicubic_qhd_tile(                                         \
    const half* input, int in_h, int in_w, int in_origin_y, int in_origin_x,                             \
    const float* weights, const float* bias,                                                             \
    void* output, int out_stride_elems, int out_origin_y, int out_origin_x,                              \
    int output_mode, const void* frame_params, int black, int span,                                      \
    int frame_h, int frame_w,                                                                            \
    int qhd_roi_y0, int qhd_roi_y1, int qhd_roi_x0, int qhd_roi_x1,                                      \
    cudaStream_t stream) {                                                                               \
    return launch_tail_bicubic_qhd_tile<C>(                                                              \
        input, in_h, in_w, in_origin_y, in_origin_x, weights, bias,                                      \
        output, out_stride_elems, out_origin_y, out_origin_x,                                            \
        output_mode, frame_params, black, span, frame_h, frame_w,                                        \
        qhd_roi_y0, qhd_roi_y1, qhd_roi_x0, qhd_roi_x1, stream);                                         \
}

DEFINE_ENDPOINT_EXPORTS(96)
DEFINE_ENDPOINT_EXPORTS(64)
DEFINE_ENDPOINT_EXPORTS(32)
#undef DEFINE_ENDPOINT_EXPORTS
