#include <cuda_runtime.h>
#include <cstdint>

namespace {
template <class T>
__global__ void decode_codes(const T* input, float* output, int count, int black, float inv_span) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        output[i] = fminf(1.0f, fmaxf(0.0f, (static_cast<int>(input[i]) - black) * inv_span));
    }
}

template <class T>
__global__ void encode_codes(const float* input, T* output, int count, int black, int span) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float value = fminf(1.0f, fmaxf(0.0f, input[i]));
        // Preserve separate FP32 multiply and add before PyTorch's ties-to-even round.
        const float code = __fadd_rn(__fmul_rn(value, static_cast<float>(span)), static_cast<float>(black));
        output[i] = static_cast<T>(__float2int_rn(code));
    }
}
}  // namespace

// The VapourSynth host planes can have a padded row pitch. The CUDA scratch is dense.
extern "C" __declspec(dllexport) int upload_luma(
    const void* host, size_t pitch, void* codes, float* normalized,
    int width, int height, int bytes, int black, int span, cudaStream_t stream) {
    const size_t row = static_cast<size_t>(width) * bytes;
    auto err = cudaMemcpy2DAsync(codes, row, host, pitch, row, height, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;

    const int count = width * height;
    const int blocks = (count + 255) / 256;
    const float inv_span = 1.0f / span;
    if (bytes == 1) {
        decode_codes<<<blocks, 256, 0, stream>>>(static_cast<uint8_t*>(codes), normalized, count, black, inv_span);
    } else {
        decode_codes<<<blocks, 256, 0, stream>>>(static_cast<uint16_t*>(codes), normalized, count, black, inv_span);
    }
    return cudaGetLastError();
}

extern "C" __declspec(dllexport) int download_luma(
    const float* normalized, void* codes, void* host, size_t pitch,
    int width, int height, int bytes, int black, int span, cudaStream_t stream) {
    const int count = width * height;
    const int blocks = (count + 255) / 256;
    if (bytes == 1) {
        encode_codes<<<blocks, 256, 0, stream>>>(normalized, static_cast<uint8_t*>(codes), count, black, span);
    } else {
        encode_codes<<<blocks, 256, 0, stream>>>(normalized, static_cast<uint16_t*>(codes), count, black, span);
    }
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const size_t row = static_cast<size_t>(width) * bytes;
    return cudaMemcpy2DAsync(host, pitch, codes, row, row, height, cudaMemcpyDeviceToHost, stream);
}
