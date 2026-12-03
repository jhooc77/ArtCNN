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

constexpr int kTailPixels = 4;
constexpr int kTailWarpsX = 4;
constexpr int kTailTileHeight = 2;
constexpr int kTailThreads = kTailWarpsX * kTailTileHeight * kWarp;
constexpr int kTailTileWidth = kTailWarpsX * kTailPixels;
// Padding reduces bank conflicts when transposing the OIHW weights into shared memory.
constexpr int kWeightStride = kChannels + 4;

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

__global__ void tail_kernel(
    const half* __restrict__ input, const float* __restrict__ weights,
    const float* __restrict__ bias, float* __restrict__ output,
    int height, int width, int tiles_x) {
    __shared__ float filters[kPhases][kTaps][kWeightStride];
    for (int index = threadIdx.x; index < kPhases * kChannels * kTaps; index += kTailThreads) {
        const int phase = index / (kChannels * kTaps);
        const int channel = index / kTaps % kChannels;
        const int tap = index % kTaps;
        filters[phase][tap][channel] = weights[index];
    }
    __syncthreads();

    const int tile = blockIdx.x;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const int x = (tile % tiles_x) * kTailTileWidth + (warp % kTailWarpsX) * kTailPixels;
    const int y = (tile / tiles_x) * kTailTileHeight + warp / kTailWarpsX;
    if (x >= width || y >= height) {
        return;
    }

    // Each warp shares weights and overlapping input samples across four adjacent pixels.
    float accum[kPhases][kTailPixels] = {};
    #pragma unroll 1
    for (int channel = lane; channel < kChannels; channel += kWarp) {
        #pragma unroll
        for (int ky = 0; ky < kFilter; ++ky) {
            float samples[kTailPixels + 2];
            load_patch_row<kTailPixels, kChannels>(input, y + (ky - 1), x, channel, height, width, samples);
            #pragma unroll
            for (int phase = 0; phase < kPhases; ++phase) {
                const float left = filters[phase][ky * kFilter][channel];
                const float middle = filters[phase][ky * kFilter + 1][channel];
                const float right = filters[phase][ky * kFilter + 2][channel];
                #pragma unroll
                for (int pixel = 0; pixel < kTailPixels; ++pixel) {
                    accum[phase][pixel] = fmaf(samples[pixel], left, accum[phase][pixel]);
                    accum[phase][pixel] = fmaf(samples[pixel + 1], middle, accum[phase][pixel]);
                    accum[phase][pixel] = fmaf(samples[pixel + 2], right, accum[phase][pixel]);
                }
            }
        }
    }

    // All lanes receive the channel sums. The first eight lanes store adjacent DCR columns.
    #pragma unroll
    for (int phase = 0; phase < kPhases; ++phase) {
        #pragma unroll
        for (int pixel = 0; pixel < kTailPixels; ++pixel) {
            float value = accum[phase][pixel];
            #pragma unroll
            for (int offset = kWarp / 2; offset > 0; offset /= 2) {
                value += __shfl_xor_sync(0xffffffffu, value, offset);
            }
            accum[phase][pixel] = value;
        }
    }

    const int pixel = lane / 2;
    if (pixel < kTailPixels && pixel < width - x) {
        const int dx = lane % 2;
        float top = 0.0f;
        float bottom = 0.0f;
        #pragma unroll
        for (int i = 0; i < kTailPixels; ++i) {
            if (i == pixel) {
                top = dx ? accum[1][i] : accum[0][i];
                bottom = dx ? accum[3][i] : accum[2][i];
            }
        }

        const std::size_t row_stride = static_cast<std::size_t>(width) * 2;
        float* destination = output + (static_cast<std::size_t>(y) * 2) * row_stride
            + static_cast<std::size_t>(x) * 2 + lane;
        destination[0] = clamp_unit(top + bias[dx]);
        destination[row_stride] = clamp_unit(bottom + bias[2 + dx]);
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

extern "C" __declspec(dllexport) int tail96(
    const half* input, const float* weights, const float* bias, float* output,
    int height, int width, cudaStream_t stream) {
    if (!input || !weights || !bias || !output || height <= 0 || width <= 0) {
        return cudaErrorInvalidValue;
    }

    const int tiles_x = tile_count(width, kTailTileWidth);
    const auto blocks = static_cast<long long>(tiles_x) * tile_count(height, kTailTileHeight);
    if (blocks > INT_MAX) {
        return cudaErrorInvalidConfiguration;
    }
    tail_kernel<<<static_cast<int>(blocks), kTailThreads, 0, stream>>>(
        input, weights, bias, output, height, width, tiles_x);
    return cudaGetLastError();
}
