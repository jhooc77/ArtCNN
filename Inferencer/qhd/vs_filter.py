"""VapourSynth adapter for the ArtCNN R16F96 QHD engine."""

from contextlib import nullcontext
from functools import partial
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import vapoursynth as vs


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "ONNX" / "ArtCNN_R16F96.onnx"
_WIDTH, _HEIGHT = 2560, 1440
_INPUT_SIZES = {(1280, 720), (1920, 1080)}
_GRAY_FORMATS = {vs.YUV420P8: vs.GRAY8, vs.YUV420P10: vs.GRAY10}
# Units of one quarter of a chroma sample, expressed as source shifts for upscaling.
_CHROMA_SHIFTS = ((1, 0), (0, 0), (1, 1), (0, 1), (1, -1), (0, -1))


def artcnn_qhd(clip: vs.VideoNode, model_path: str | Path = DEFAULT_MODEL_PATH) -> vs.VideoNode:
    """Upscale progressive 720p or 1080p YUV420P8/YUV420P10 to 2560x1440."""
    if (clip.width, clip.height) not in _INPUT_SIZES:
        raise vs.Error("ArtCNN QHD requires a constant 1280x720 or 1920x1080 input.")
    if clip.format is None or clip.format.id not in _GRAY_FORMATS:
        raise vs.Error("ArtCNN QHD requires a constant YUV420P8 or YUV420P10 input format.")

    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"ArtCNN model not found: {model_path}")

    from .engine import Engine

    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        engine = Engine(model_path, clip.height, clip.width)
    return _build_filter(clip, engine.run, device, partial(torch.cuda.stream, stream))


def _luma_codes(props, bits: int) -> tuple[int, int]:
    # API 4.2's _Range reverses the legacy _ColorRange values. Untagged YUV is limited.
    if "_Range" in props:
        full = props["_Range"] == 1
    else:
        full = props.get("_ColorRange", 1) == 0
    if full:
        return 0, (1 << bits) - 1
    return 16 << (bits - 8), 219 << (bits - 8)


def _build_filter(clip, run, device, stream_context=nullcontext):
    core = vs.core
    bits = clip.format.bits_per_sample
    gray = core.std.BlankClip(
        clip, width=_WIDTH, height=_HEIGHT, format=_GRAY_FORMATS[clip.format.id], keep=True
    )
    engine_lock = Lock()

    def render_luma(n, f):
        source, blank = f
        black, span = _luma_codes(source.props, bits)
        normalized = np.subtract(np.asarray(source[0]), black, dtype=np.float32, order="C")
        normalized *= 1.0 / span
        np.clip(normalized, 0.0, 1.0, out=normalized)

        out = blank.copy()
        dst = torch.from_numpy(np.asarray(out[0]))
        # Complete the download before releasing the engine's reusable output buffer.
        with engine_lock, torch.inference_mode(), stream_context():
            pred = run(torch.from_numpy(normalized).to(device))
            pixels = pred.clamp(0.0, 1.0).mul_(span).add_(black).round_().to(dst.dtype)
            dst.copy_(pixels, non_blocking=False)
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
