# ArtCNN R16F96 to QHD on SM89

This Windows VapourSynth filter runs the upstream neutral R16F96 luma doubler on an Ada GPU with compute capability 8.9. It produces 2560×1440 progressive YUV420P8 or YUV420P10 and preserves the input frame rate, frame count and frame properties.

| Input | Luma path |
| --- | --- |
| 1280×720 | R16F96 → 2560×1440 |
| 1920×1080 | R16F96 → 3840×2160 → 2560×1440 using antialiased bicubic resampling with pixel centers aligned as in PyTorch `align_corners=False` |

The model runs on every frame. The chroma planes use Spline36 with the source chroma siting. Limited-range luma is normalized before inference and encoded back to its original range. The filter uses limited range and left chroma siting if the clip omits these tags.

## Build and load

Use Windows x64, Visual Studio 2022 C++ tools, the CUDA Toolkit, CUDA-enabled PyTorch, NumPy, ONNX, and VapourSynth. The local build used CUDA 13.0, PyTorch 2.10.0+cu130, and VapourSynth R73. Keep the upstream `ONNX/ArtCNN_R16F96.onnx` in this checkout.

```powershell
.\Inferencer\qhd\build.ps1
```

Select `Inferencer/qhd/artcnn-qhd.vpy` as the script in PotPlayer's VapourSynth Filter and reopen the video. The external DirectShow bridge supplies `VpsFilterSource`. For a script with a file source, import `artcnn_qhd` from `Inferencer.qhd.vs_filter` and pass the source clip. If you move this checkout and the host omits `__file__`, update the checkout path in the example script.

## Engine

The model has 51 convolutions. Dedicated CUDA kernels implement its first and last layers, including the 2× pixel shuffle. Each of the 49 internal 3×3 convolutions runs as direct spatial convolution, with FP16 weights and feature storage and FP32 Tensor Core accumulation. Bias and SiLU or residual addition are applied before storing the output. A block covers 8×16 pixels and all 96 output channels. Warps sharing a 32-channel weight panel synchronize in pairs. CUDA Graph replay uses four reusable HWC96 feature buffers. PyTorch provides memory, streams, graph management and the final antialiased resize. The native inference path does not require TensorRT, Triton or CuPy.

The `Engine` API returns reusable contiguous CUDA float32 luma planes. Create and call an engine on the same CUDA stream and finish consuming or copy the output before the next call. The VapourSynth adapter handles this when delivering video frames.

## Verification

Run `python -m unittest Inferencer.qhd.test_vs_cpu` from the repository root to exercise the adapter. The independent `verify.py` utility supports preparation, strict FP32 reference generation, candidate capture and comparison. Use `python Inferencer/qhd/verify.py --help` for the commands. `SM89-LICENSE` covers the adapted direct-convolution implementation.


## RTX 4070 Ti measurements

GPU times cover normalized input copy, 51 convolutions, and QHD luma production over 48 warmed frames. The VapourSynth times include BestSource decoding, range conversion, chroma resizing, and frame delivery in two 32-frame measured segments. The 720p inputs for these measurements were derived from 1080p sources. Display and HDR processing are outside this timing.

| Input | Mean GPU ms/frame | Mean VapourSynth ms/frame | Direct convolution arithmetic floor at 153.91 TFLOPS |
| --- | ---: | ---: | ---: |
| 1280×720 | 61.70 | 64.59–65.19 | 48.72 ms |
| 1920×1080 | 137.08 | 141.80–142.38 | 109.63 ms |

The arithmetic estimate counts two operations per multiply-add, with all 51 dense kernels and nominal zero-padded taps. It omits memory transfers, nonlinearities, and resampling. In the separate controlled graph benchmark, custom vs. cuDNN IMPLICIT_PRECOMP_GEMM medians were 60.73 vs. 158.06 ms at 720p and 134.84 vs. 356.82 ms at 1080p. Run `python Inferencer/qhd/bench_cudnn_direct.py` to repeat the direct-convolution comparison with shared head and tail.

Two anime frames, each tested at both input sizes, were scored at every QHD luma pixel against a TF32-disabled FP32 reference. The four PSNRs span 94.64–104.61 dB. All 14,745,600 pixels differed by at most one code after limited-range 10-bit encoding. A synthetic black/white checkerboard reached three codes. These numbers measure agreement with the original model.

[Measurement data](measurements.json) includes clock samples, latency percentiles, memory consumption and per-image fidelity results. For an independent full-frame comparison, run `verify_fullframe.py` after generating inputs, CPU reference crops and candidates using `verify.py`. Pass the matching `--inputs`, `--truth`, `--candidate`, and `--out-dir` directories (see `--help`).
