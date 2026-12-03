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

The model has 51 convolutions. Dedicated CUDA kernels implement its first and last layers, including the 2× pixel shuffle. Each of the 49 internal 3×3 convolutions runs as direct spatial convolution, with FP16 weights and feature storage and FP32 Tensor Core accumulation. Bias and SiLU or residual addition are applied before storing the output. A block covers 8×16 pixels and all 96 output channels. The engine preorders coefficients for 16-byte loads directly into warp registers. Two shared-memory slots overlap the next 32-channel activation slice with the current matrix products. The vertical tap loop stays rolled so each epilogue fits in 96 registers without spills. The 1080p SiLU kernel stores its output channel pairs directly to global memory. The output convolution reads the four subpixel coefficients together and reuses each vector across eight input pixels. CUDA Graph replay uses four reusable HWC96 feature buffers. PyTorch provides memory, streams, graph management and the final antialiased resize. The native inference path does not require TensorRT, Triton or CuPy.

The `Engine` API returns reusable contiguous CUDA float32 luma planes. Create and call an engine on the same CUDA stream and finish consuming or copy the output before the next call. The VapourSynth adapter transfers pitched 8-bit or 10-bit host planes at their source depth. CUDA kernels convert input codes directly into the graph input and round the output back to integer codes. The callback synchronizes its capture stream before returning the frame.

## Verification

Run `python -m unittest Inferencer.qhd.test_vs_cpu Inferencer.qhd.test_luma_io` from the repository root to exercise the adapter. The independent `verify.py` utility supports preparation, strict FP32 reference generation, candidate capture and comparison. Use `python Inferencer/qhd/verify.py --help` for the commands. `SM89-LICENSE` covers the adapted direct-convolution implementation.


## RTX 4070 Ti measurements

The following table compares commits `7d43ab0` and `fbbe22e`. Both builds ran in the same process on the RTX 4070 Ti. The GPU figures are means of 48 warmed frames per build, alternating groups of four, including the normalized input copy and QHD output. The VapourSynth figures include decoding, range conversion, chroma resizing and frame delivery. Each comparison used the same 32-frame clip with 26 frames measured after warmup. The 720p inputs came from the same two 1080p anime clips as the 1080p inputs. Display and HDR processing are outside this measurement.

| Input | GPU before → after (ms/frame) | VapourSynth before → after, 8-bit / 10-bit (ms/frame) | Dense arithmetic floor at 153.91 TFLOPS |
| --- | ---: | ---: | ---: |
| 1280×720 | 60.76 → 58.03 | 63.41 → 59.34 / 64.43 → 59.54 | 48.72 ms |
| 1920×1080 | 135.15 → 128.59 | 139.82 → 129.37 / 140.01 → 130.84 | 109.63 ms |

GPU p95 moved from 61.18 to 58.52 ms at 720p and from 135.59 to 129.12 ms at 1080p. All eight luma dumps were bitwise equal to commit `7d43ab0` (14,760,620 FP32 outputs across QHD, native crops and synthetic cases). Five delivered frames per clip also matched that build on all three YUV planes.

The arithmetic estimate counts two operations per multiply-add, with all 51 dense kernels and nominal zero-padded taps. It omits memory transfers, nonlinearities, and resampling. In the prior build's controlled graph benchmark, custom vs. cuDNN IMPLICIT_PRECOMP_GEMM medians were 60.73 vs. 158.06 ms at 720p and 134.84 vs. 356.82 ms at 1080p. Run `python Inferencer/qhd/bench_cudnn_direct.py` to repeat the direct-convolution comparison with shared head and tail.

Two anime frames, each tested at both input sizes, were scored at every QHD luma pixel against a TF32-disabled FP32 reference. The four PSNRs span 94.64–104.61 dB. All 14,745,600 pixels differed by at most one code after limited-range 10-bit encoding. A synthetic black/white checkerboard reached three codes. These numbers measure agreement with the original model.

[Measurement data](measurements.json) includes the paired results, per-image fidelity and previous clock and memory measurements. For an independent full-frame comparison, run `verify_fullframe.py` after generating inputs, CPU reference crops and candidates using `verify.py`. Pass the matching `--inputs`, `--truth`, `--candidate`, and `--out-dir` directories (see `--help`).

The subsequent output-kernel update preserved all eight reference dumps bit for bit. The 1080p output convolution alone fell from 2.005 to 1.296 ms. The `register_store_and_output_weights` section of the measurement file records both full-graph runs and the end-to-end VapourSynth timings. The video runs showed variable frame times.
