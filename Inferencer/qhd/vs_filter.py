"""VapourSynth adapter for the ArtCNN SM89 QHD engine (R16F96 / R8F64 / C4F32 / C4F32_DN / C4F32_DS)."""

from pathlib import Path
from threading import Lock

import torch
import vapoursynth as vs


_ONNX_DIR = Path(__file__).resolve().parents[2] / "ONNX"
MODEL_PATHS = {
    "R16F96": _ONNX_DIR / "ArtCNN_R16F96.onnx",
    "R8F64": _ONNX_DIR / "ArtCNN_R8F64.onnx",
    "C4F32": _ONNX_DIR / "ArtCNN_C4F32.onnx",
    "C4F32_DN": _ONNX_DIR / "ArtCNN_C4F32_DN.onnx",
    "C4F32_DS": _ONNX_DIR / "ArtCNN_C4F32_DS.onnx",
}
DEFAULT_MODEL = "R16F96"
DEFAULT_MODEL_PATH = MODEL_PATHS[DEFAULT_MODEL]
_WIDTH, _HEIGHT = 2560, 1440
_INPUT_SIZES = {(1280, 720), (1920, 1080)}
_GRAY_FORMATS = {vs.YUV420P8: vs.GRAY8, vs.YUV420P10: vs.GRAY10}
# Units of one quarter of a chroma sample, expressed as source shifts for upscaling.
_CHROMA_SHIFTS = ((1, 0), (0, 0), (1, 1), (0, 1), (1, -1), (0, -1))


def _resolve_model(model_path: str | Path | None, model: str | None) -> tuple[Path, str | None]:
    model_key: str | None = None
    if model is not None:
        model_key = str(model).strip().upper()
        if model_key not in MODEL_PATHS:
            supported = ", ".join(MODEL_PATHS)
            raise vs.Error(f"Unsupported ArtCNN model '{model}'. Expected one of: {supported}.")
    if model_path is None:
        resolved_key = model_key or DEFAULT_MODEL
        path = MODEL_PATHS[resolved_key].resolve()
    else:
        path = Path(model_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ArtCNN model not found: {path}")
    return path, model_key


def artcnn_qhd(
    clip: vs.VideoNode,
    model_path: str | Path | None = None,
    *,
    model: str | None = None,
) -> vs.VideoNode:
    """Upscale progressive 720p or 1080p YUV420P8/YUV420P10 to 2560x1440."""
    if (clip.width, clip.height) not in _INPUT_SIZES:
        raise vs.Error("ArtCNN QHD requires a constant 1280x720 or 1920x1080 input.")
    if clip.format is None or clip.format.id not in _GRAY_FORMATS:
        raise vs.Error("ArtCNN QHD requires a constant YUV420P8 or YUV420P10 input format.")

    resolved_path, model_key = _resolve_model(model_path, model)

    from .engine import Engine, LumaTransfer, resolve_model_spec

    # Validate ONNX weights, SHA-256 identity, and model/file agreement before touching CUDA.
    validated = resolve_model_spec(resolved_path, model_key)

    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        engine = Engine(resolved_path, clip.height, clip.width, model=model_key, _validated=validated)
        write_luma = LumaTransfer(engine, clip.format.bits_per_sample)
    return _build_filter(clip, write_luma)


def _luma_codes(props, bits: int) -> tuple[int, int]:
    # API 4.2's _Range reverses the legacy _ColorRange values. Untagged YUV is limited.
    if "_Range" in props:
        full = props["_Range"] == 1
    else:
        full = props.get("_ColorRange", 1) == 0
    if full:
        return 0, (1 << bits) - 1
    return 16 << (bits - 8), 219 << (bits - 8)


def _build_filter(clip, write_luma):
    core = vs.core
    bits = clip.format.bits_per_sample
    gray = core.std.BlankClip(
        clip, width=_WIDTH, height=_HEIGHT, format=_GRAY_FORMATS[clip.format.id], keep=True
    )
    engine_lock = Lock()

    def render_luma(n, f):
        source, blank = f
        black, span = _luma_codes(source.props, bits)
        out = blank.copy()
        with engine_lock:
            write_luma(source[0], out[0], black, span)
        return out

    luma = core.std.ModifyFrame(gray, clips=[clip, gray], selector=render_luma)
    u = core.std.ShufflePlanes(clip, planes=1, colorfamily=vs.GRAY)
    v = core.std.ShufflePlanes(clip, planes=2, colorfamily=vs.GRAY)
    shift_x = (1.0 - clip.width / _WIDTH) / 4
    shift_y = (1.0 - clip.height / _HEIGHT) / 4
    outputs = []
    for x, y in _CHROMA_SHIFTS:
        resize = dict(
            width=_WIDTH // 2, height=_HEIGHT // 2, src_left=x * shift_x, src_top=y * shift_y,
        )
        outputs.append(
            core.std.ShufflePlanes(
                [luma, u.resize.Spline36(**resize), v.resize.Spline36(**resize)],
                planes=[0, 0, 0], colorfamily=vs.YUV, prop_src=clip,
            )
        )

    def select_siting(n, f):
        if f.props.get("_FieldBased", 0) != 0 or "_Field" in f.props:
            raise vs.Error("ArtCNN QHD requires progressive frames.")
        location = f.props.get("_ChromaLocation", 0)
        if not 0 <= location < len(outputs):
            raise vs.Error(f"ArtCNN QHD received invalid _ChromaLocation {location}.")
        return outputs[location]

    return core.std.FrameEval(outputs[0], eval=select_siting, prop_src=clip, clip_src=outputs)
