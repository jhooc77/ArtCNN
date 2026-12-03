#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace {

struct FrameParams {
    int black;
    int span;
    float inv_span;
    int pad;
};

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

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
bool detect_avx2() {
    int info[4] = {};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
}

bool has_avx2() {
    static const bool supported = detect_avx2();
    return supported;
}

template <bool NonTemporal>
void copy_plane_impl(
    unsigned char* dst, size_t dst_stride, const unsigned char* src,
    size_t src_stride, size_t row_bytes, size_t height) {
    if (row_bytes == 0 || height == 0) return;
    if (row_bytes == src_stride && row_bytes == dst_stride) {
        row_bytes *= height;
        height = 1;
    }
    if (!has_avx2()) {
        for (size_t row = 0; row < height; ++row, src += src_stride, dst += dst_stride) {
            std::memcpy(dst, src, row_bytes);
        }
        return;
    }
    for (size_t row = 0; row < height; ++row, src += src_stride, dst += dst_stride) {
        size_t k = 0;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
        const size_t head = (32u - (addr & 31u)) & 31u;
        if (head > 0 && head + 32 <= row_bytes) {
            std::memcpy(dst, src, head);
            k = head;
        }
        if (((addr + k) & 31u) == 0u) {
            for (; k + 128 <= row_bytes; k += 128) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k));
                __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k + 32));
                __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k + 64));
                __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k + 96));
                if constexpr (NonTemporal) {
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k), a);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k + 32), b);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k + 64), c);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k + 96), d);
                } else {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), a);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k + 32), b);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k + 64), c);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k + 96), d);
                }
            }
            for (; k + 32 <= row_bytes; k += 32) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k));
                if constexpr (NonTemporal) {
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k), a);
                } else {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), a);
                }
            }
        }
        if (k < row_bytes) {
            std::memcpy(dst + k, src + k, row_bytes - k);
        }
    }
    if constexpr (NonTemporal) {
        _mm_sfence();
    }
}
#else
template <bool NonTemporal>
void copy_plane_impl(
    unsigned char* dst, size_t dst_stride, const unsigned char* src,
    size_t src_stride, size_t row_bytes, size_t height) {
    if (row_bytes == 0 || height == 0) return;
    if (row_bytes == src_stride && row_bytes == dst_stride) {
        std::memcpy(dst, src, row_bytes * height);
        return;
    }
    for (size_t row = 0; row < height; ++row, src += src_stride, dst += dst_stride) {
        std::memcpy(dst, src, row_bytes);
    }
}
#endif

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

// Allocate mapped pinned host memory (write_combined != 0 for H2D input staging, 0 for D2H output).
extern "C" __declspec(dllexport) int luma_alloc_pinned(
    size_t bytes, int write_combined, void** host_ptr_out, void** dev_ptr_out) {
    if (!host_ptr_out || bytes == 0) return cudaErrorInvalidValue;
    *host_ptr_out = nullptr;
    if (dev_ptr_out) *dev_ptr_out = nullptr;

    const unsigned int flags = cudaHostAllocMapped | (write_combined ? cudaHostAllocWriteCombined : 0u);
    void* hptr = nullptr;
    cudaError_t err = cudaHostAlloc(&hptr, bytes, flags);
    if (err != cudaSuccess) return static_cast<int>(err);

    if (dev_ptr_out) {
        void* dptr = nullptr;
        err = cudaHostGetDevicePointer(&dptr, hptr, 0);
        if (err != cudaSuccess) {
            cudaFreeHost(hptr);
            return static_cast<int>(err);
        }
        *dev_ptr_out = dptr;
    }
    *host_ptr_out = hptr;
    return static_cast<int>(cudaSuccess);
}

extern "C" __declspec(dllexport) int luma_free_pinned(void* host_ptr) {
    if (!host_ptr) return static_cast<int>(cudaSuccess);
    return static_cast<int>(cudaFreeHost(host_ptr));
}

extern "C" __declspec(dllexport) int luma_resolve_host_ptr(void* host_ptr, void** dev_ptr_out) {
    if (!host_ptr || !dev_ptr_out) return cudaErrorInvalidValue;
    return static_cast<int>(cudaHostGetDevicePointer(dev_ptr_out, host_ptr, 0));
}

// Update 16-byte pinned FrameParams struct before CUDA Graph replay (per-frame range safe).
extern "C" __declspec(dllexport) int luma_set_frame_params(void* host_params, int black, int span) {
    if (!host_params || span <= 0) return cudaErrorInvalidValue;
    auto* p = static_cast<FrameParams*>(host_params);
    p->black = black;
    p->span = span;
    p->inv_span = 1.0f / static_cast<float>(span);
    p->pad = 0;
#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
    _mm_sfence();
#endif
    return static_cast<int>(cudaSuccess);
}

// Copy pitched host plane into dense write-combined pinned staging buffer using AVX2 streaming NT stores.
extern "C" __declspec(dllexport) void copy_plane_h2d(
    void* dst_packed_wc, const void* src_pitched, size_t src_stride,
    size_t row_bytes, size_t height) {
    if (!dst_packed_wc || !src_pitched) return;
    copy_plane_impl<true>(
        static_cast<unsigned char*>(dst_packed_wc), row_bytes,
        static_cast<const unsigned char*>(src_pitched), src_stride,
        row_bytes, height);
}

// Copy dense mapped pinned output buffer into pitched host VapourSynth plane using AVX2 temporal stores.
extern "C" __declspec(dllexport) void copy_plane_d2h(
    void* dst_pitched, size_t dst_stride, const void* src_packed_pinned,
    size_t row_bytes, size_t height) {
    if (!dst_pitched || !src_packed_pinned) return;
    copy_plane_impl<false>(
        static_cast<unsigned char*>(dst_pitched), dst_stride,
        static_cast<const unsigned char*>(src_packed_pinned), row_bytes,
        row_bytes, height);
}

extern "C" __declspec(dllexport) void copy_plane_pitched(
    void* dst, size_t dst_stride, const void* src, size_t src_stride,
    size_t row_bytes, size_t height, int non_temporal) {
    if (!dst || !src) return;
    if (non_temporal) {
        copy_plane_impl<true>(
            static_cast<unsigned char*>(dst), dst_stride,
            static_cast<const unsigned char*>(src), src_stride,
            row_bytes, height);
    } else {
        copy_plane_impl<false>(
            static_cast<unsigned char*>(dst), dst_stride,
            static_cast<const unsigned char*>(src), src_stride,
            row_bytes, height);
    }
}
