#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>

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
__device__ __forceinline__ float as_float(float value) {
    return value;
}

__device__ __forceinline__ float as_float(half value) {
    return __half2float(value);
}

__device__ __forceinline__ float clamp_unit(float value) {
    return value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
}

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

    // Use the stock writer lane even for the second set of four pixels.
    // This preserves the reduction operands seen by each emitted phase.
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

int tile_count(int length, int tile_size) {
    return 1 + (length - 1) / tile_size;
}

}  // namespace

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
