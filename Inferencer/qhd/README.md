# ArtCNN (R16F96 / R8F64 / C4F32 / C4F32_DN / C4F32_DS) to QHD on SM89

This Windows VapourSynth filter runs upstream ArtCNN luma doublers (**`R16F96`** default, **`R8F64`**, **`C4F32`**, **`C4F32_DN`** Denoise, and **`C4F32_DS`** Denoise + Sharpen) on an Ada Lovelace GPU with compute capability 8.9. It produces 2560×1440 progressive `YUV420P8` or `YUV420P10` and preserves the input frame rate, frame count, and frame properties.

| Input | Luma path |
| --- | --- |
| 1280×720 | ArtCNN → 2560×1440 |
| 1920×1080 | ArtCNN → 3840×2160 → 2560×1440 via fused antialiased bicubic resampling matching PyTorch `align_corners=False` |

The model runs on every frame. Chroma planes use `Spline36` with the source chroma siting. Limited-range luma is normalized inside the first kernel and encoded back to its original range inside the output kernel. The filter defaults to limited range and left chroma siting if the clip omits these tags.

## Build and load

Use Windows x64, Visual Studio 2022 C++ tools, the CUDA Toolkit, CUDA-enabled PyTorch, NumPy, ONNX, and VapourSynth. The local build used CUDA 13.0, PyTorch 2.10.0+cu130, and VapourSynth R73. Keep the upstream ONNX weights under `ONNX/`:

- `ONNX/ArtCNN_R16F96.onnx` (default: 51 convs, 16 residual blocks, `C=96`, SiLU, neutral)
- `ONNX/ArtCNN_R8F64.onnx` (27 convs, 8 residual blocks, `C=64`, SiLU, neutral)
- `ONNX/ArtCNN_C4F32.onnx` (7 convs, sequential `C=32`, ReLU + global skip, neutral)
- `ONNX/ArtCNN_C4F32_DN.onnx` (7 convs, `C=32`, Denoise)
- `ONNX/ArtCNN_C4F32_DS.onnx` (7 convs, `C=32`, Denoise + Sharpen)

```powershell
.\Inferencer\qhd\build.ps1
```

Select `Inferencer/qhd/artcnn-qhd.vpy` in PotPlayer's VapourSynth Filter and reopen the video. To switch models, set `MODEL` in `artcnn-qhd.vpy` (or pass `ARTCNN_MODEL` as a script global / environment variable to `"R16F96"`, `"R8F64"`, `"C4F32"`, `"C4F32_DN"`, or `"C4F32_DS"`). In Python scripts, call:

```python
from Inferencer.qhd.vs_filter import artcnn_qhd

out = artcnn_qhd(source, model="R16F96")  # or "R8F64", "C4F32", "C4F32_DN", "C4F32_DS", or model_path=...
```

Passing `model_path` alone automatically identifies any registered model by SHA-256 and fails fast before touching CUDA on unsupported formats, unknown model names, missing files, or mismatched weights.

## Engine architecture

`build.ps1` compiles three CUDA translation units (`conv96.cu`, `endpoints.cu`, `luma_io.cu`) into `Inferencer/qhd/bin/artcnn_sm89.dll` containing **43 SM89 kernels**, all verified at **0 B stack / 0 B spill** (`ptxas -v`, `max_regs=128`) and **`STL=0, LDL=0, FCHK=0`** (`cuobjdump --dump-sass`):

- **Direct Tensor Core body (`conv96.cu`)**: `conv96_register_tile`, `conv64_register_tile`, and `conv32_register_tile` execute direct spatial 3×3 convolutions with FP16 weights/features and FP32 Tensor Core (`HMMA.16816.F32`) accumulation, fusing bias + SiLU/ReLU or race-free in-place residual skip (`out == skip`). By cache policy, ROI footprints above `16 MiB` emit evict-first streaming stores (`STG.E.EF.128`) while compact `<=16 MiB` tiles emit `STG.E.128`.
- **Fused endpoints (`endpoints.cu`)**: Vectorized FP32 `head{96,64,32}_tile` fuses 8-bit/10-bit code decoding directly into the first 3×3 convolution; `tail{96,64,32}_native_tile` and single-kernel `tail{96,64,32}_bicubic_qhd_tile` use 2-term FP16-pair HMMA with on-chip 2× pixel shuffle and fused 4K→QHD antialiased bicubic resampling (deferring the 33 MiB 4K `native` buffer until `Engine.run_native` is called).
- **Single-graph host transfer (`luma_io.cu` / `LumaTransfer`)**: Stages pitched host frames via AVX2 streaming copies into write-combined pinned memory, performs 1× H2D into a compact code buffer, updates dynamic per-frame `FrameParams`, runs the full model + fused encode inside a single CUDA Graph replay, and delivers output via mapped pinned memory (`R16F96`, `R8F64`, and `C4F32` 10-bit) or VRAM + 1× D2H (`C4F32` 8-bit) followed by AVX2 `copy_plane_d2h`. `LumaTransfer` serializes calls and `close()` internally so standalone callers cannot corrupt the shared staging buffer.
- **Per-model tiling schedules (`engine.py`)**:
  - `R16F96`: Full-frame residual body (`swz=0`, 0% halo) + kept `head` buffer → single full-frame `L49` and fused `tail96`.
  - `R8F64`: 2D shrinking-halo tiled body (`G=1` `240×428` @ 720p [`<=16 MiB` ROIs, `STG.E.128`] and `G=2` `360×384` @ 1080p [`>16 MiB` ROIs, `STG.E.EF.128`], `swz=1`).
  - `C4F32` / `C4F32_DN` / `C4F32_DS`: 1-pass L2-targeted `240×1280` @ 720p / `360×960` @ 1080p (`swz=0`) allocating two compact tile buffers and **zero full-frame feature buffers** (`C4F32_DN` and `C4F32_DS` share the identical 7-conv `C=32` topology and SM89 throughput as `C4F32`).

The `Engine` API returns reusable contiguous CUDA float32 luma planes (`Engine.run` for QHD, lazy `Engine.run_native` for arbitrary 2× dimensions including odd frames). Create and call an `Engine` on the same CUDA stream and consume or copy the output before the next call.

## Verification

Run the unit suite from the repository root:

```powershell
python -m unittest Inferencer.qhd.test_vs_cpu Inferencer.qhd.test_luma_io
```

The bundled `verify.py` and `verify_fullframe.py` utilities target the upstream `ArtCNN_R16F96.onnx` 51-conv SiLU graph (`python Inferencer/qhd/verify.py --help`). `R8F64` and `C4F32` were independently verified on the same full-frame fixtures using a standalone TF32-disabled FP32 ONNX evaluator. `SM89-LICENSE` covers the adapted direct-convolution implementation.

## RTX 4070 Ti measurements (commit `4f54d3d`)

Measured on an idle RTX 4070 Ti (AD104, flat `2505 MHz` SM / `11251 MHz` memory, CUDA 13.0, PyTorch 2.10.0+cu130, cuDNN 9.12.0, 48 warmed CUDA Graph iterations; 2×96 repeats on `R16F96`/`R8F64` 1080p). Peak VRAM includes `Engine` + `LumaTransfer` CUDA allocations (excluding lazy 4K `native`).

### Performance (Before vs After, CUDA Graph median ms)

| Model | Input | **SM89 Final (`4f54d3d`)** | `LumaTransfer` 8b / 10b wall | PyTorch FP16 NHWC | PyTorch FP16 NCHW | Prior SM89 (`f692b19`) | Peak VRAM (Engine+LT) | Achieved TF (% dense TC peak) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **R16F96** | 1280×720 | **56.82–57.12** *(min 55.92)* | 57.82 / 57.95 | 160.38 **(2.81×)** | 259.27 **(4.55×)** | 57.94 *(−1.6%)* | 706 MiB | 132 TF *(85.8%)* |
| **R16F96** | 1920×1080 | **125.57–126.78** *(min 125.08)* | 127.23 / 127.93 | 357.04 **(2.84×)** | 582.14 **(4.63×)** | 127.17 *(−1.2%)* | 1562 MiB | 133–134 TF *(86.5–87.2%)* |
| **R8F64** | 1280×720 | **15.18** *(min 15.16)* | 15.75 / 16.12 | 46.81 **(3.08×)** | 75.06 **(4.94×)** | — | 292 MiB | 112 TF *(72.9%)* |
| **R8F64** | 1920×1080 | **34.44–35.36** *(min 34.38)* | 35.12 / 35.81 | 103.88 **(2.9–3.0×)** | 166.46 **(4.7–4.8×)** | — | 600 MiB | 108–111 TF *(70.5–72.4%)* |
| **C4F32** | 1280×720 | **0.977** *(min 0.966)* | 1.386 / 1.609 | 4.69 **(4.80×)** | 7.16 **(7.33×)** | — | 66 MiB | 90 TF *(58.3%)* |
| **C4F32** | 1920×1080 | **2.365** *(min 2.339)* | 2.843 / 3.247 | 10.81 **(4.57×)** | 17.24 **(7.29×)** | — | 80 MiB | 83 TF *(54.1%)* |

**Why Direct SM89 beats Winograd on AD104**: Custom In-SMEM and 3-phase F(4,3) Winograd kernels (`91.7 / 194.4 ms` on `R16F96`, `18.7 / 46.2 ms` on `R8F64`, `1.27 / 2.72 ms` on `C4F32`) and NVIDIA cuDNN 9 `WINOGRAD` F(2,3) (`7.08 / 16.05 ms` per `96→96` layer vs `1.10 / 2.44 ms` direct — `6.4–6.6×` slower) and `WINOGRAD_NONFUSED` F(4,3) (`38–74×` slower on L2-hot tiles) were all empirically outpaced by direct Tensor Core spatial convolution on AD104 (whose desktop FP16-accum rate matches FP32-accum at 1:1).

### Full-frame fidelity vs strict TF32-disabled FP32 oracle (44,236,800 QHD pixels)

Across the 12 full-frame 2560×1440 anime fixture runs (`source0` 8-bit & `source1` 10-bit at both 720p and 1080p across all three models):
- **Oracle code agreement (named anime fixtures)**: **0 pixels > 1 code** in 8-bit and 10-bit (both limited and full range). On adversarial synthetic stress frames (e.g., uniform random 10-bit noise or unit checkerboards), 8-bit still stays within 1 code while 10-bit can reach up to 3 codes.
- **Bitwise tile seam parity**: **`0.000e+00`** max diff between each model's default tiled/kept-head schedule and an alternative full-frame/tiled schedule across all four fixtures.
- **Fused 4K→QHD bicubic parity** (vs resizing the same engine's `run_native` 4K output with PyTorch FP32 antialiased bicubic, `align_corners=False`, clamped to `[0, 1]`):
  - **CPU PyTorch reference**: `source0` **`158.37–158.38 dB`** (`max <= 1.79e-7`), `source1` **`150.51–150.52 dB`** (`max 2.38e-7–2.98e-7`) across all three models.
  - **CUDA PyTorch reference**: `source0` **`152.78–152.80 dB`** (`max <= 2.39e-7`), `source1` **`144.89–144.90 dB`** (`max <= 3.58e-7`).
- **Transfer & VapourSynth interface parity**: **`0 / 3,686,400`** code diffs across all 24 `model × fixture × depth` runs of `LumaTransfer` and `vs_filter.artcnn_qhd` relative to host-quantizing `Engine.run` for identical decoded input codes.

| Model | `source0-1080p` PSNR | `source0-720p` PSNR | `source1-1080p` PSNR | `source1-720p` PSNR | Min SSIM¹ | 8bL / 10bL max err (`>1` px) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **R16F96** | **104.61 dB** | **101.87 dB** | **97.10 dB** | **94.65 dB** | 0.9999997 | 1 / 1 (**0** / **0**) |
| **R8F64** | **103.64 dB** | **101.39 dB** | **96.64 dB** | **94.78 dB** | 0.9999998 | 1 / 1 (**0** / **0**) |
| **C4F32** | **95.47 dB** | **94.46 dB** | **88.08 dB** | **87.54 dB** | 0.9999991 | 1 / 1 (**0** / **0**) |

¹ Mean local SSIM over 7×7 uniform valid windows (unit range, FP64 statistics).

[Measurement data](measurements.json) preserves the historical `7d43ab0` → `fbbe22e` → `f692b19` paired benchmarks and per-image logs.
