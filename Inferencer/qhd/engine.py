"""Fixed-shape SM89 inference for ArtCNN R16F96, R8F64, and C4F32 luma doublers.

Use one Engine per CUDA stream. Returned GPU storage is reused by the next call.
Inputs and outputs of Engine.run / Engine.run_native are 2-D CUDA float32 planes
in normalized full range [0, 1]. LumaTransfer handles pitched 8-bit/10-bit host
luma planes using AVX2 staged pinned memory and single-graph execution.
"""
import ctypes
import hashlib
from pathlib import Path
import threading

import numpy as np
import onnx
from onnx import numpy_helper
import torch


_ONNX_DIR = Path(__file__).resolve().parents[2] / "ONNX"
_PTR = ctypes.c_void_p
_INT = ctypes.c_int
_FLT = ctypes.c_float
_SIZE = ctypes.c_size_t
_MEMCPY_H2D = 1
_MEMCPY_D2H = 2

MODEL_SPECS = {
    "R16F96": {
        "name": "R16F96",
        "filename": "ArtCNN_R16F96.onnx",
        "sha256": "498f1295c43f5799ef5bdea14a8f5b7a68d1f99ae67fee8a8f77ec9b25ca3e8d",
        "channels": 96,
        "num_convs": 51,
        "blocks": 16,
        "act": "silu",
        # Full-frame residual body + kept head buffer -> single full-frame L49 + fused tail.
        "group_blocks_720p": 0,
        "group_blocks_1080p": 0,
        "tile_720p": (360, 320),
        "tile_1080p": (270, 480),
        "swizzle_720p": 0,
        "swizzle_1080p": 0,
        "use_mapped_out_8bit": True,
        "use_mapped_out_10bit": True,
    },
    "R8F64": {
        "name": "R8F64",
        "filename": "ArtCNN_R8F64.onnx",
        "sha256": "e446f67ce1c36e281d4fccf3082956656d605c101450406fbec0ad372f44722c",
        "channels": 64,
        "num_convs": 27,
        "blocks": 8,
        "act": "silu",
        # 2D L2-tiled body: G=1 240x428 @ 720p, G=2 360x384 @ 1080p (swz=1).
        "group_blocks_720p": 1,
        "group_blocks_1080p": 2,
        "tile_720p": (240, 428),
        "tile_1080p": (360, 384),
        "swizzle_720p": 1,
        "swizzle_1080p": 1,
        "use_mapped_out_8bit": True,
        "use_mapped_out_10bit": True,
    },
    "C4F32": {
        "name": "C4F32",
        "filename": "ArtCNN_C4F32.onnx",
        "sha256": "b1a1130469a0538d4484fc3d6ca39854ef3906a3a01df8799997b6ed0408f6ea",
        "channels": 32,
        "num_convs": 7,
        "blocks": 0,
        "act": "relu",
        # 1-pass L2-resident 5-layer ReLU + Skip body (ZERO full-frame DRAM feature buffers).
        "group_blocks_720p": 0,
        "group_blocks_1080p": 0,
        "tile_720p": (240, 1280),
        "tile_1080p": (360, 960),
        "swizzle_720p": 0,
        "swizzle_1080p": 0,
        "use_mapped_out_8bit": False,
        "use_mapped_out_10bit": True,
    },
    "C4F32_DN": {
        "name": "C4F32_DN",
        "filename": "ArtCNN_C4F32_DN.onnx",
        "sha256": "5e11a24929cfec6b5e917e8407b92df180fc3ab813eae576832258c77a1d3ff4",
        "channels": 32,
        "num_convs": 7,
        "blocks": 0,
        "act": "relu",
        "group_blocks_720p": 0,
        "group_blocks_1080p": 0,
        "tile_720p": (240, 1280),
        "tile_1080p": (360, 960),
        "swizzle_720p": 0,
        "swizzle_1080p": 0,
        "use_mapped_out_8bit": False,
        "use_mapped_out_10bit": True,
    },
    "C4F32_DS": {
        "name": "C4F32_DS",
        "filename": "ArtCNN_C4F32_DS.onnx",
        "sha256": "44b9e9bb2e5c3846f52cf354792a20b736554c39837561741fc17aec01046d85",
        "channels": 32,
        "num_convs": 7,
        "blocks": 0,
        "act": "relu",
        "group_blocks_720p": 0,
        "group_blocks_1080p": 0,
        "tile_720p": (240, 1280),
        "tile_1080p": (360, 960),
        "swizzle_720p": 0,
        "swizzle_1080p": 0,
        "use_mapped_out_8bit": False,
        "use_mapped_out_10bit": True,
    },
}
_SHA_TO_MODEL = {spec["sha256"]: name for name, spec in MODEL_SPECS.items()}
_MODEL_SHA = MODEL_SPECS["R16F96"]["sha256"]

_CUDART = None


def _load_cudart():
    global _CUDART
    if _CUDART is not None:
        return _CUDART
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    candidates = sorted(torch_lib.glob("cudart64_*.dll"), reverse=True)
    lib = None
    for path in candidates:
        try:
            lib = ctypes.CDLL(str(path))
            break
        except OSError:
            continue
    if lib is None:
        for fallback in ("cudart64_13.dll", "cudart64_130.dll", "cudart64_12.dll"):
            try:
                lib = ctypes.CDLL(fallback)
                break
            except OSError:
                continue
    if lib is None:
        raise RuntimeError("Failed to load CUDA runtime (cudart64_*.dll)")
    fn = lib.cudaMemcpyAsync
    fn.argtypes = [_PTR, _PTR, _SIZE, _INT, _PTR]
    fn.restype = _INT
    if hasattr(lib, "cudaGetLastError"):
        lib.cudaGetLastError.argtypes = []
        lib.cudaGetLastError.restype = _INT
    _CUDART = lib
    return lib


def _load_library():
    path = Path(__file__).with_name("bin") / "artcnn_sm89.dll"
    if not path.is_file():
        raise RuntimeError(f"Build the ArtCNN kernels with build.ps1 first: {path}")
    lib = ctypes.CDLL(str(path))

    conv_tile_args = (
        [_PTR, _INT, _INT, _INT, _INT]          # in, in_h, in_w, in_oy, in_ox
        + [_PTR, _PTR]                           # weights, bias
        + [_PTR, _INT, _INT, _INT, _INT]         # skip, skip_h, skip_w, skip_oy, skip_ox
        + [_PTR, _INT, _INT, _INT, _INT]         # out, out_h, out_w, out_oy, out_ox
        + [_INT, _INT]                           # frame_h, frame_w
        + [_INT, _INT, _INT, _INT]               # roi_y0, roi_y1, roi_x0, roi_x1
        + [_INT, _INT, _PTR]                     # mode, swizzle, stream
    )
    head_tile_args = (
        [_PTR, _INT, _INT]                       # in, in_stride_elems, input_mode
        + [_PTR, _INT, _FLT]                     # frame_params, black, inv_span
        + [_PTR, _PTR]                           # weights, bias
        + [_PTR, _INT, _INT, _INT, _INT]         # out, out_h, out_w, out_oy, out_ox
        + [_INT, _INT]                           # frame_h, frame_w
        + [_INT, _INT, _INT, _INT, _PTR]         # roi_y0, roi_y1, roi_x0, roi_x1, stream
    )
    tail_tile_args = (
        [_PTR, _INT, _INT, _INT, _INT]           # in, in_h, in_w, in_oy, in_ox
        + [_PTR, _PTR]                           # weights, bias
        + [_PTR, _INT, _INT, _INT]               # out, out_stride_elems, out_oy, out_ox
        + [_INT, _PTR, _INT, _INT]               # output_mode, frame_params, black, span
        + [_INT, _INT]                           # frame_h, frame_w
        + [_INT, _INT, _INT, _INT, _PTR]         # roi/qhd_roi_y0..x1, stream
    )

    int_sigs = {
        # Legacy C ABI (preserved for test_luma_io and existing callers)
        "upload_luma": [_PTR, _SIZE, _PTR, _PTR] + [_INT] * 5 + [_PTR],
        "download_luma": [_PTR, _PTR, _PTR, _SIZE] + [_INT] * 5 + [_PTR],
        "head96": [_PTR] * 4 + [_INT, _INT, _PTR],
        "conv96_register": [_PTR] * 5 + [_INT] * 5 + [_PTR],
        "tail96_packed": [_PTR] * 4 + [_INT, _INT, _PTR],
        # Init
        "conv96_init": [],
        "endpoints_init": [],
        # 2D-tiled Direct Tensor Core convs (C in {96, 64, 32})
        "conv96_register_tile": conv_tile_args,
        "conv64_register_tile": conv_tile_args,
        "conv32_register_tile": conv_tile_args,
        # 2D-tiled Fused Endpoints (C in {96, 64, 32})
        "head96_tile": head_tile_args,
        "head64_tile": head_tile_args,
        "head32_tile": head_tile_args,
        "tail96_native_tile": tail_tile_args,
        "tail64_native_tile": tail_tile_args,
        "tail32_native_tile": tail_tile_args,
        "tail96_bicubic_qhd_tile": tail_tile_args,
        "tail64_bicubic_qhd_tile": tail_tile_args,
        "tail32_bicubic_qhd_tile": tail_tile_args,
        # Mapped pinned host memory + FrameParams
        "luma_alloc_pinned": [_SIZE, _INT, ctypes.POINTER(_PTR), ctypes.POINTER(_PTR)],
        "luma_free_pinned": [_PTR],
        "luma_resolve_host_ptr": [_PTR, ctypes.POINTER(_PTR)],
        "luma_set_frame_params": [_PTR, _INT, _INT],
    }
    for name, args in int_sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = _INT

    void_sigs = {
        "copy_plane_h2d": [_PTR, _PTR, _SIZE, _SIZE, _SIZE],
        "copy_plane_d2h": [_PTR, _SIZE, _PTR, _SIZE, _SIZE],
        "copy_plane_pitched": [_PTR, _SIZE, _PTR, _SIZE, _SIZE, _SIZE, _INT],
    }
    for name, args in void_sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = None

    return lib


def _check(status, layer):
    if status:
        raise RuntimeError(f"ArtCNN CUDA launch failed at layer {layer} (CUDA error {status})")


def _drain_capture_error(device, stream):
    """Drain any sticky per-thread CUDA capture error left by failed capture_end()."""
    if getattr(device, "type", None) == "cuda":
        try:
            # PyTorch's CUDAGraph.capture_end() can raise cudaErrorStreamCaptureInvalidated
            # without draining torch_cuda's per-thread cudaGetLastError(); a 1-byte fill
            # triggers C10_CUDA_KERNEL_LAUNCH_CHECK() so the immediate retry starts clean.
            torch.empty(1, device=device, dtype=torch.uint8).zero_()
        except Exception:
            pass
        if _CUDART is not None and hasattr(_CUDART, "cudaGetLastError"):
            try:
                _CUDART.cudaGetLastError()
            except Exception:
                pass
    try:
        stream.synchronize()
    except Exception:
        pass


def _capture_graph(device, stream, body_fn):
    """Warm up and capture body_fn into a CUDAGraph, always restoring the caller's stream."""
    prev_stream = torch.cuda.current_stream(device)
    graph = torch.cuda.CUDAGraph()
    try:
        body_fn()
        stream.synchronize()
        with torch.cuda.graph(graph):
            body_fn()
    except Exception:
        torch.cuda.set_stream(prev_stream)
        _drain_capture_error(device, stream)
        raise
    finally:
        torch.cuda.set_stream(prev_stream)
    return graph


def resolve_model_spec(model_path=None, model=None):
    """Resolve (Path, spec_dict, raw_onnx_bytes) with SHA-256 auto-detection."""
    model_key = None
    if model is not None:
        model_key = str(model).strip().upper()
        if model_key not in MODEL_SPECS:
            supported = ", ".join(MODEL_SPECS)
            raise ValueError(f"Unsupported ArtCNN model '{model}'. Expected one of: {supported}")

    if model_path is None:
        key = model_key or "R16F96"
        path = (_ONNX_DIR / MODEL_SPECS[key]["filename"]).resolve()
    else:
        path = Path(model_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"ArtCNN model not found: {path}")

    weights_bytes = path.read_bytes()
    sha = hashlib.sha256(weights_bytes).hexdigest()
    detected = _SHA_TO_MODEL.get(sha)
    if detected is None:
        supported = ", ".join(MODEL_SPECS)
        raise ValueError(
            f"Unsupported ArtCNN ONNX weights ({path.name}, sha256={sha[:12]}...); "
            f"expected upstream ArtCNN {supported}"
        )
    if model_key is not None and detected != model_key:
        raise ValueError(
            f"Model mismatch: requested '{model_key}' but {path.name} has weights for '{detected}'"
        )
    return path, MODEL_SPECS[detected], weights_bytes


def _pack_direct(kernel, channels):
    """Pack eight FP16 coefficients for each warp lane's pair of MMA fragments (C in {96, 64, 32})."""
    groups = channels // 32
    kernel = kernel.reshape(groups, 2, 2, 8, groups, 2, 2, 4, 2, 3, 3)
    return kernel.transpose(4, 9, 10, 0, 5, 1, 3, 7, 2, 6, 8).astype(np.float16, order="C")


def _pack_tail(kernel, channels=96):
    """Adjacent FP32 values drive the four subpixel phases for one channel and tap."""
    groups = channels // 32
    return kernel.reshape(4, groups, 32, 3, 3).transpose(1, 3, 4, 2, 0).astype(np.float32, order="C")


def _direct_schedule_1d(y0, y1, n_layers, limit):
    """Exact 1px-per-layer shrinking-halo 1D box schedule for Direct 3x3 convs."""
    boxes = [None] * n_layers
    for k in range(n_layers):
        d = (n_layers - 1) - k
        boxes[k] = (max(0, y0 - d), min(limit, y1 + d))
    return boxes, (max(0, y0 - n_layers), min(limit, y1 + n_layers))


def _plan_schedule(spec, height, width, use_bicubic, group_blocks=None, tile_hw=None):
    """Precompute 2D L2-resident shrinking-halo tile boxes (or full-frame body + tiled tail)."""
    blocks = spec["blocks"]
    if tile_hw is not None:
        th, tw = int(tile_hw[0]), int(tile_hw[1])
    elif (height, width) == (1080, 1920):
        th, tw = spec["tile_1080p"]
    else:
        th, tw = spec["tile_720p"]

    if use_bicubic:
        if (height % 3) != 0 or (width % 3) != 0:
            raise ValueError("Bicubic 4K->QHD mode requires dimensions divisible by 3")
        if (th % 3) != 0 or (tw % 3) != 0:
            raise ValueError(f"Bicubic tile size ({th}, {tw}) must be divisible by 3")
    if th <= 0 or tw <= 0:
        raise ValueError(f"Tile size ({th}, {tw}) must be positive")

    d_tail = 2 if use_bicubic else 1
    y_starts = list(range(0, height, th))
    x_starts = list(range(0, width, tw))

    if blocks > 0:
        default_g = spec["group_blocks_1080p"] if (height, width) == (1080, 1920) else spec["group_blocks_720p"]
        g = default_g if group_blocks is None else int(group_blocks)
        if g < 0 or (g > 0 and (blocks % g) != 0):
            raise ValueError(f"group_blocks={g} must be 0 (full-frame body) or evenly divide blocks={blocks}")
    else:
        g = 0

    # Full-frame residual body + kept head buffer -> single full-frame L_last + fused tail (default for R16F96).
    # If tile_hw is explicitly passed with group_blocks=0, runs L2-tiled final stage instead (saves 1 full-frame buf).
    if blocks > 0 and g == 0:
        if tile_hw is None:
            tail_roi = (0, (height * 4) // 3, 0, (width * 4) // 3) if use_bicubic else (0, height, 0, width)
            return {
                "mode": "full_body_kept_head",
                "n_stages": 0,
                "stages": [],
                "final_tiles": [],
                "tail_roi": tail_roi,
                "max_buf_px": 0,
                "use_bicubic": use_bicubic,
                "tile_hw": (height, width),
                "group_blocks": 0,
            }
        final_tiles = []
        max_buf_px = 0
        for y0 in y_starts:
            y1 = min(height, y0 + th)
            for x0 in x_starts:
                x1 = min(width, x0 + tw)
                last_box = (
                    max(0, y0 - d_tail), min(height, y1 + d_tail),
                    max(0, x0 - d_tail), min(width, x1 + d_tail),
                )
                max_buf_px = max(max_buf_px, (last_box[1] - last_box[0]) * (last_box[3] - last_box[2]))
                tail_roi = (
                    (y0 * 4 // 3, y1 * 4 // 3, x0 * 4 // 3, x1 * 4 // 3)
                    if use_bicubic else (y0, y1, x0, x1)
                )
                final_tiles.append({
                    "core": (y0, y1, x0, x1),
                    "last_box": last_box,
                    "tail_roi": tail_roi,
                })
        return {
            "mode": "full_body",
            "n_stages": 0,
            "stages": [],
            "final_tiles": final_tiles,
            "max_buf_px": max_buf_px,
            "use_bicubic": use_bicubic,
            "tile_hw": (th, tw),
            "group_blocks": 0,
        }

    # Multi-stage 2D L2-tiled residual body (R8F64, or R16F96 with g > 0) or 1-pass C4F32.
    n_stages = (blocks // g) if blocks > 0 else 1
    stages = []
    max_buf_px = 0
    for s_idx in range(n_stages):
        is_first = s_idx == 0
        is_last = s_idx == n_stages - 1
        n_body = (3 * g) if blocks > 0 else 5
        block_start = s_idx * g
        tiles = []

        for y0 in y_starts:
            y1 = min(height, y0 + th)
            for x0 in x_starts:
                x1 = min(width, x0 + tw)
                if is_last:
                    last_box = (
                        max(0, y0 - d_tail), min(height, y1 + d_tail),
                        max(0, x0 - d_tail), min(width, x1 + d_tail),
                    )
                    if blocks > 0:
                        # Residual models have an extra final conv (L49 / L25) after the last block.
                        end_box = (
                            max(0, last_box[0] - 1), min(height, last_box[1] + 1),
                            max(0, last_box[2] - 1), min(width, last_box[3] + 1),
                        )
                    else:
                        # C4F32 L5 writes directly to last_box for tail32.
                        end_box = last_box
                else:
                    last_box = None
                    end_box = (y0, y1, x0, x1)

                by, in_y = _direct_schedule_1d(end_box[0], end_box[1], n_body, height)
                bx, in_x = _direct_schedule_1d(end_box[2], end_box[3], n_body, width)
                in_box = (in_y[0], in_y[1], in_x[0], in_x[1])
                layer_boxes = [(by[k][0], by[k][1], bx[k][0], bx[k][1]) for k in range(n_body)]

                max_buf_px = max(max_buf_px, (in_box[1] - in_box[0]) * (in_box[3] - in_box[2]))
                for b in layer_boxes:
                    max_buf_px = max(max_buf_px, (b[1] - b[0]) * (b[3] - b[2]))
                if last_box is not None:
                    max_buf_px = max(max_buf_px, (last_box[1] - last_box[0]) * (last_box[3] - last_box[2]))

                tail_roi = (
                    (y0 * 4 // 3, y1 * 4 // 3, x0 * 4 // 3, x1 * 4 // 3)
                    if use_bicubic else (y0, y1, x0, x1)
                )
                tiles.append({
                    "core": (y0, y1, x0, x1),
                    "in_box": in_box,
                    "boxes": layer_boxes,
                    "last_box": last_box,
                    "tail_roi": tail_roi,
                })

        stages.append({
            "index": s_idx,
            "is_first": is_first,
            "is_last": is_last,
            "block_start": block_start,
            "num_blocks": g,
            "tiles": tiles,
        })

    return {
        "mode": "tiled",
        "n_stages": n_stages,
        "stages": stages,
        "final_tiles": [],
        "max_buf_px": max_buf_px,
        "use_bicubic": use_bicubic,
        "tile_hw": (th, tw),
        "group_blocks": g,
    }


class Engine:
    def __init__(
        self,
        model_path=None,
        height=None,
        width=None,
        *,
        model=None,
        group_blocks=None,
        tile_hw=None,
        swizzle=None,
        _validated=None,
    ):
        if height is None or width is None:
            raise ValueError("Expected positive height and width")
        self.height = int(height)
        self.width = int(width)
        if not (1 <= self.height <= 1080 and 1 <= self.width <= 1920):
            raise ValueError("Expected a positive luma plane within 1920x1080")

        if _validated is not None:
            self.model_path, self.spec, weights_file = _validated
        else:
            self.model_path, self.spec, weights_file = resolve_model_spec(model_path, model)
        self.model_name = self.spec["name"]
        self.channels = self.spec["channels"]
        self.is_qhd_bicubic = (self.height, self.width) == (1080, 1920)

        if swizzle is not None:
            self.swizzle = int(swizzle)
        elif self.width >= 1920:
            self.swizzle = self.spec["swizzle_1080p"]
        else:
            self.swizzle = self.spec["swizzle_720p"]
        if not (0 <= self.swizzle <= 4):
            raise ValueError(f"swizzle={self.swizzle} must be in [0, 4]")
        self._tile_swizzle = 1

        # Validate tiling schedules on CPU before touching CUDA or uploading weights.
        self._plan_qhd = _plan_schedule(
            self.spec, self.height, self.width,
            use_bicubic=self.is_qhd_bicubic,
            group_blocks=group_blocks,
            tile_hw=tile_hw,
        )
        self._plan_native = (
            _plan_schedule(
                self.spec, self.height, self.width,
                use_bicubic=False,
                group_blocks=group_blocks,
                tile_hw=tile_hw,
            )
            if self.is_qhd_bicubic else self._plan_qhd
        )

        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) != (8, 9):
            raise RuntimeError("This native build targets CUDA compute capability 8.9")

        self.lib = _load_library()
        _check(self.lib.conv96_init(), "conv96_init")
        _check(self.lib.endpoints_init(), "endpoints_init")

        c = self.channels
        self._head_fn = getattr(self.lib, f"head{c}_tile")
        self._conv_fn = getattr(self.lib, f"conv{c}_register_tile")
        self._tail_native_fn = getattr(self.lib, f"tail{c}_native_tile")
        self._tail_bicubic_fn = getattr(self.lib, f"tail{c}_bicubic_qhd_tile")

        onnx_model = onnx.load_model_from_string(weights_file)
        params = {v.name: numpy_helper.to_array(v) for v in onnx_model.graph.initializer}
        num_convs = self.spec["num_convs"]
        self.weights = []
        self.biases = []
        for i in range(num_convs):
            kernel = params[f"kernel_oih_{i}"]
            bias = params[f"const_{i * 2 + 1}"]
            if i == 0:
                packed = np.array(kernel, dtype=np.float32, order="C", copy=True)
            elif i == num_convs - 1:
                packed = _pack_tail(kernel, c)
            else:
                packed = _pack_direct(kernel, c)
            self.weights.append(torch.from_numpy(np.array(packed, order="C", copy=True)).to(self.device))
            self.biases.append(torch.from_numpy(np.array(bias, dtype=np.float32, order="C", copy=True)).to(self.device))

        self.src = torch.zeros((self.height, self.width), device=self.device, dtype=torch.float32)
        if self.is_qhd_bicubic:
            self.qhd = torch.empty((1440, 2560), device=self.device, dtype=torch.float32)
            self.native = None
            self.native_graph = None
        else:
            self.native = torch.empty((self.height * 2, self.width * 2), device=self.device, dtype=torch.float32)
            self.qhd = self.native
            self.native_graph = None

        # Allocate minimal full-frame and L2-resident tile buffers for the chosen schedule.
        if self._plan_qhd["mode"] == "full_body_kept_head":
            # Full-frame residual body with kept head buffer: head, x_cur, h1, h2 (zero tile scratch!).
            self.stage_bufs = [
                torch.empty((self.height, self.width, c), device=self.device, dtype=torch.float16)
                for _ in range(4)
            ]
            n_tile_bufs = 0
        elif self._plan_qhd["mode"] == "full_body":
            # Full-frame residual body + L2-tiled final stage: x_cur, h1, h2 + 1 tile buf for L_last.
            self.stage_bufs = [
                torch.empty((self.height, self.width, c), device=self.device, dtype=torch.float16)
                for _ in range(3)
            ]
            n_tile_bufs = 1
        else:
            n_stages = self._plan_qhd["n_stages"]
            self.stage_bufs = [
                torch.empty((self.height, self.width, c), device=self.device, dtype=torch.float16)
                for _ in range(2 if n_stages > 1 else 0)
            ]
            n_tile_bufs = 2 if self.spec["blocks"] == 0 else 3

        max_px = max(self._plan_qhd["max_buf_px"], self._plan_native["max_buf_px"])
        self.tile_bufs = [
            torch.zeros(max_px * c, device=self.device, dtype=torch.float16)
            for _ in range(n_tile_bufs)
        ]

        self.stream = torch.cuda.current_stream(self.device)
        self.graph = _capture_graph(self.device, self.stream, self._forward_qhd)
        if not self.is_qhd_bicubic:
            self.native_graph = self.graph

    def _call_conv(
        self, layer_idx,
        in_ptr, in_box,
        skip_ptr, skip_box,
        out_ptr, out_box,
        mode, swizzle, stream,
        roi_box=None,
    ):
        roi = out_box if roi_box is None else roi_box
        in_h, in_w = in_box[1] - in_box[0], in_box[3] - in_box[2]
        out_h, out_w = out_box[1] - out_box[0], out_box[3] - out_box[2]
        if skip_ptr is not None:
            skip_h, skip_w = skip_box[1] - skip_box[0], skip_box[3] - skip_box[2]
            skip_oy, skip_ox = skip_box[0], skip_box[2]
        else:
            skip_h = skip_w = skip_oy = skip_ox = 0

        _check(self._conv_fn(
            in_ptr, in_h, in_w, in_box[0], in_box[2],
            self.weights[layer_idx].data_ptr(), self.biases[layer_idx].data_ptr(),
            skip_ptr, skip_h, skip_w, skip_oy, skip_ox,
            out_ptr, out_h, out_w, out_box[0], out_box[2],
            self.height, self.width,
            roi[0], roi[1], roi[2], roi[3],
            mode, swizzle, stream,
        ), layer_idx)

    def _run_pipeline(
        self, plan,
        in_ptr, in_stride, input_mode, frame_params_ptr,
        out_ptr, out_stride, output_mode, stream,
    ):
        h, w = self.height, self.width
        full_box = (0, h, 0, w)
        head_w = self.weights[0].data_ptr()
        head_b = self.biases[0].data_ptr()
        tail_idx = self.spec["num_convs"] - 1
        tail_w = self.weights[tail_idx].data_ptr()
        tail_b = self.biases[tail_idx].data_ptr()
        blocks = self.spec["blocks"]
        tail_fn = self._tail_bicubic_fn if plan["use_bicubic"] else self._tail_native_fn

        def run_head(dst_ptr, box):
            bh, bw = box[1] - box[0], box[3] - box[2]
            _check(self._head_fn(
                in_ptr, in_stride, input_mode,
                frame_params_ptr, 0, 1.0,
                head_w, head_b,
                dst_ptr, bh, bw, box[0], box[2],
                h, w, box[0], box[1], box[2], box[3],
                stream,
            ), 0)

        def run_tail(src_ptr, src_box, roi):
            sh, sw = src_box[1] - src_box[0], src_box[3] - src_box[2]
            _check(tail_fn(
                src_ptr, sh, sw, src_box[0], src_box[2],
                tail_w, tail_b,
                out_ptr, out_stride, 0, 0,
                output_mode, frame_params_ptr, 0, 255,
                h, w, roi[0], roi[1], roi[2], roi[3],
                stream,
            ), tail_idx)

        # Mode A: C4F32 1-pass L2-resident (2 tile bufs, ZERO full-frame DRAM feature buffers).
        if blocks == 0:
            t0, t1 = self.tile_bufs[0].data_ptr(), self.tile_bufs[1].data_ptr()
            act_mode = 3 if self.spec["act"] == "relu" else 0
            swz = self.swizzle
            for tile in plan["stages"][0]["tiles"]:
                boxes = tile["boxes"]
                in_box = tile["in_box"]
                run_head(t0, in_box)
                self._call_conv(1, t0, in_box, None, None, t1, boxes[0], act_mode, swz, stream)
                self._call_conv(2, t1, boxes[0], None, None, t0, boxes[1], act_mode, swz, stream)
                self._call_conv(3, t0, boxes[1], None, None, t1, boxes[2], act_mode, swz, stream)
                self._call_conv(4, t1, boxes[2], None, None, t0, boxes[3], act_mode, swz, stream)
                # Bit-exact head32 recompute -> L5 in-place (out == skip) -> fused tail32.
                run_head(t1, boxes[4])
                self._call_conv(5, t0, boxes[3], t1, boxes[4], t1, boxes[4], 1, swz, stream)
                run_tail(t1, boxes[4], tile["tail_roi"])
            return

        # Mode B0: Full-frame residual body + kept head buffer -> single full-frame L_last + fused tail (R16F96 default).
        if plan["mode"] == "full_body_kept_head":
            head_buf, x_cur, h1, h2 = (b.data_ptr() for b in self.stage_bufs)
            body_swz = self.swizzle
            run_head(head_buf, full_box)
            for bi in range(blocks):
                l1 = 3 * bi + 1
                src_ptr = head_buf if bi == 0 else x_cur
                self._call_conv(l1, src_ptr, full_box, None, None, h1, full_box, 0, body_swz, stream)
                self._call_conv(l1 + 1, h1, full_box, None, None, h2, full_box, 0, body_swz, stream)
                # Block 0 preserves head_buf; blocks 1..N-1 accumulate in-place (out == skip).
                self._call_conv(l1 + 2, h2, full_box, src_ptr, full_box, x_cur, full_box, 1, body_swz, stream)
            last_layer = 3 * blocks + 1
            self._call_conv(last_layer, x_cur, full_box, head_buf, full_box, h1, full_box, 1, body_swz, stream)
            run_tail(h1, full_box, plan["tail_roi"])
            return

        # Mode B1: Full-frame residual body + L2-tiled final stage (explicit tile_hw override with group_blocks=0).
        if plan["mode"] == "full_body":
            x_cur, h1, h2 = (b.data_ptr() for b in self.stage_bufs)
            t0 = self.tile_bufs[0].data_ptr()
            body_swz = self.swizzle
            tile_swz = self._tile_swizzle
            run_head(x_cur, full_box)
            for bi in range(blocks):
                l1 = 3 * bi + 1
                self._call_conv(l1, x_cur, full_box, None, None, h1, full_box, 0, body_swz, stream)
                self._call_conv(l1 + 1, h1, full_box, None, None, h2, full_box, 0, body_swz, stream)
                # In-place residual accumulation (out == skip is race-free in conv{96,64}_register_tile).
                self._call_conv(l1 + 2, h2, full_box, x_cur, full_box, x_cur, full_box, 1, body_swz, stream)
            last_layer = 3 * blocks + 1
            for tile in plan["final_tiles"]:
                last_box = tile["last_box"]
                run_head(t0, last_box)
                self._call_conv(last_layer, x_cur, full_box, t0, last_box, t0, last_box, 1, tile_swz, stream)
                run_tail(t0, last_box, tile["tail_roi"])
            return

        # Mode C: Multi-stage 2D L2-tiled residual body (R8F64 default; optional for R16F96).
        t0, t1, t2 = (b.data_ptr() for b in self.tile_bufs)
        swz = self.swizzle
        for stage in plan["stages"]:
            s_idx = stage["index"]
            is_first = stage["is_first"]
            is_last = stage["is_last"]
            b_start = stage["block_start"]
            n_blks = stage["num_blocks"]
            stage_in_ptr = None if is_first else self.stage_bufs[(s_idx - 1) & 1].data_ptr()
            stage_out_ptr = None if is_last else self.stage_bufs[s_idx & 1].data_ptr()

            for tile in stage["tiles"]:
                boxes = tile["boxes"]
                in_box = tile["in_box"]
                if is_first:
                    run_head(t0, in_box)
                    cur_ptr, cur_box = t0, in_box
                    buf_a, buf_b, buf_c = t0, t1, t2
                else:
                    cur_ptr, cur_box = stage_in_ptr, full_box
                    buf_a, buf_b, buf_c = t0, t1, t2

                for bi in range(n_blks):
                    l1 = 3 * (b_start + bi) + 1
                    k0 = 3 * bi
                    is_stage_exit = (bi == n_blks - 1) and (not is_last)
                    self._call_conv(l1, cur_ptr, cur_box, None, None, buf_b, boxes[k0], 0, swz, stream)
                    self._call_conv(l1 + 1, buf_b, boxes[k0], None, None, buf_c, boxes[k0 + 1], 0, swz, stream)
                    if is_stage_exit:
                        self._call_conv(
                            l1 + 2, buf_c, boxes[k0 + 1], cur_ptr, cur_box,
                            stage_out_ptr, full_box, 1, swz, stream, roi_box=tile["core"],
                        )
                    else:
                        self._call_conv(
                            l1 + 2, buf_c, boxes[k0 + 1], cur_ptr, cur_box,
                            buf_b, boxes[k0 + 2], 1, swz, stream,
                        )
                        cur_ptr, cur_box = buf_b, boxes[k0 + 2]
                        buf_a, buf_b = buf_b, buf_a

                if is_last:
                    last_box = tile["last_box"]
                    last_layer = 3 * blocks + 1
                    run_head(buf_b, last_box)
                    self._call_conv(last_layer, cur_ptr, cur_box, buf_b, last_box, buf_b, last_box, 1, swz, stream)
                    run_tail(buf_b, last_box, tile["tail_roi"])

    def _forward_qhd(self):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        out_stride = self.qhd.shape[1]
        self._run_pipeline(
            self._plan_qhd,
            self.src.data_ptr(), self.width, 0, None,
            self.qhd.data_ptr(), out_stride, 0, stream,
        )

    def _forward_native(self):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self._run_pipeline(
            self._plan_native,
            self.src.data_ptr(), self.width, 0, None,
            self.native.data_ptr(), self.width * 2, 0, stream,
        )

    def _ensure_native_graph(self):
        if self.native_graph is not None:
            return
        native = torch.empty((self.height * 2, self.width * 2), device=self.device, dtype=torch.float32)
        prev_native = self.native
        self.native = native
        try:
            graph = _capture_graph(self.device, self.stream, self._forward_native)
        except Exception:
            self.native = prev_native
            raise
        self.native_graph = graph

    def _validate_input(self, luma):
        if (luma.device != self.device or luma.dtype != torch.float32
                or tuple(luma.shape) != (self.height, self.width) or not luma.is_contiguous()):
            raise ValueError("Expected a contiguous float32 CUDA luma plane with the configured dimensions")
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Run this ArtCNN Engine on the CUDA stream where it was created")

    def run(self, luma):
        if (self.height, self.width) not in ((720, 1280), (1080, 1920)):
            raise ValueError("QHD output requires 1280x720 or 1920x1080 input")
        self._validate_input(luma)
        self.src.copy_(luma)
        self.graph.replay()
        return self.qhd

    def run_native(self, luma):
        self._validate_input(luma)
        self._ensure_native_graph()
        self.src.copy_(luma)
        self.native_graph.replay()
        return self.native


class LumaTransfer:
    """Copy pitched host code planes through the engine on its capture stream.

    Calls and explicit close() are serialized by an internal lock because all
    transfers share one pinned staging slot. Callers must keep source and
    destination buffers valid and unmutated until __call__ returns.
    """

    def __init__(self, engine, bits, *, use_mapped_out=None):
        if bits not in (8, 10):
            raise ValueError(f"Expected 8-bit or 10-bit luma depth, got {bits}")
        self.engine = engine
        self.bits = bits
        self.dtype = {8: np.dtype("uint8"), 10: np.dtype("uint16")}[bits]
        code_dtype = torch.uint8 if bits == 8 else torch.uint16
        self._mode = 1 if bits == 8 else 2
        self._itemsize = self.dtype.itemsize
        self._in_shape = (engine.height, engine.width)
        self._out_shape = tuple(engine.qhd.shape)
        self._in_bytes = engine.height * engine.width * self._itemsize
        self._out_bytes = self._out_shape[0] * self._out_shape[1] * self._itemsize
        mapped_key = "use_mapped_out_10bit" if bits == 10 else "use_mapped_out_8bit"
        self._use_mapped_out = bool(engine.spec[mapped_key] if use_mapped_out is None else use_mapped_out)
        self._cudart = _load_cudart()
        self._lock = threading.Lock()

        self.input = torch.empty(self._in_shape, dtype=code_dtype, device=engine.device)
        self.output = (
            torch.empty(self._out_shape, dtype=code_dtype, device=engine.device)
            if not self._use_mapped_out else None
        )

        self._h_in = None
        self._dp_in = None
        self._h_out = None
        self._dp_out = None
        self._h_params = None
        self._dp_params = None
        self.graph = None

        try:
            self._h_in, self._dp_in = self._alloc_pinned(self._in_bytes, write_combined=1)
            self._h_out, self._dp_out = self._alloc_pinned(self._out_bytes, write_combined=0)
            self._h_params, self._dp_params = self._alloc_pinned(16, write_combined=0)
            _check(engine.lib.luma_set_frame_params(self._h_params, 0, (1 << bits) - 1), "frame params init")

            with torch.cuda.stream(engine.stream):
                self.graph = _capture_graph(engine.device, engine.stream, self._record_transfer)
        except Exception:
            try:
                engine.stream.synchronize()
            except Exception:
                pass
            self._close_locked(raise_on_error=False)
            raise

    def _alloc_pinned(self, nbytes, write_combined):
        h_ptr = _PTR()
        d_ptr = _PTR()
        _check(
            self.engine.lib.luma_alloc_pinned(nbytes, int(write_combined), ctypes.byref(h_ptr), ctypes.byref(d_ptr)),
            "luma_alloc_pinned",
        )
        return h_ptr.value, d_ptr.value

    def _record_transfer(self):
        e = self.engine
        stream = torch.cuda.current_stream(e.device).cuda_stream
        # 1x H2D from WC pinned host buffer -> tiny 1-4 MB VRAM buffer so head_tile reads from L2.
        _check(
            self._cudart.cudaMemcpyAsync(
                self.input.data_ptr(), self._h_in, self._in_bytes, _MEMCPY_H2D, stream,
            ),
            "h2d luma codes",
        )
        tail_out_ptr = self._dp_out if self._use_mapped_out else self.output.data_ptr()
        e._run_pipeline(
            e._plan_qhd,
            self.input.data_ptr(), e.width, self._mode, self._dp_params,
            tail_out_ptr, self._out_shape[1], self._mode, stream,
        )
        if not self._use_mapped_out:
            _check(
                self._cudart.cudaMemcpyAsync(
                    self._h_out, self.output.data_ptr(), self._out_bytes, _MEMCPY_D2H, stream,
                ),
                "d2h luma codes",
            )

    def _close_locked(self, *, raise_on_error):
        lib = getattr(self.engine, "lib", None) if hasattr(self, "engine") else None
        errors = []
        for attr, dev_attr in (("_h_in", "_dp_in"), ("_h_out", "_dp_out"), ("_h_params", "_dp_params")):
            ptr = getattr(self, attr, None)
            if ptr is None:
                continue
            if lib is None:
                setattr(self, attr, None)
                setattr(self, dev_attr, None)
                continue
            try:
                status = lib.luma_free_pinned(ptr)
            except Exception as exc:
                errors.append(exc)
                continue
            if status:
                errors.append(RuntimeError(f"ArtCNN luma_free_pinned failed for {attr} (CUDA error {status})"))
                continue
            setattr(self, attr, None)
            setattr(self, dev_attr, None)
        if errors and raise_on_error:
            raise errors[0]

    def close(self):
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._close_locked(raise_on_error=True)
        else:
            self._close_locked(raise_on_error=True)

    def __del__(self):
        try:
            lock = getattr(self, "_lock", None)
            if lock is not None:
                with lock:
                    self._close_locked(raise_on_error=False)
            else:
                self._close_locked(raise_on_error=False)
        except Exception:
            pass

    def __call__(self, source, destination, black, span):
        e = self.engine
        src, dst = np.asarray(source), np.asarray(destination)
        size = self._itemsize
        for plane, shape in ((src, self._in_shape), (dst, self._out_shape)):
            if (plane.dtype != self.dtype or plane.shape != shape
                    or plane.strides[1] != size or plane.strides[0] < plane.shape[1] * size):
                raise ValueError("Expected a host luma plane matching the configured size and depth")
        if not dst.flags.writeable:
            raise ValueError("Expected a writable output luma plane")

        with self._lock:
            if self._h_in is None or self._h_out is None or self._h_params is None or self.graph is None:
                raise RuntimeError("LumaTransfer has been closed")
            e.lib.copy_plane_h2d(self._h_in, src.ctypes.data, src.strides[0], e.width * size, e.height)
            _check(e.lib.luma_set_frame_params(self._h_params, int(black), int(span)), "frame params")
            with torch.cuda.stream(e.stream):
                try:
                    self.graph.replay()
                finally:
                    # The host owns the source and destination for the duration of this callback.
                    e.stream.synchronize()
            e.lib.copy_plane_d2h(dst.ctypes.data, dst.strides[0], self._h_out, dst.shape[1] * size, dst.shape[0])
