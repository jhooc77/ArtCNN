"""ArtCNN R16F96 CPU truth and optional Engine timing.

`prepare` writes lossless float32 inputs and source provenance. `compare` reads
2-D float32 <case>.qhd.npy and optionally <case>.native.npy from a dump directory.
`capture` is the only command that uses CUDA. It also writes timing JSON.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "ONNX/ArtCNN_R16F96.onnx"
SOURCE_SIZE = (1080, 1920)
QHD = (1440, 2560)
SOURCES = (("source0", "Tanya S2E9", "00:20:30", 8, "yuv420p"),
           ("source1", "Otori E1", "00:07:20", 10, "yuv420p10le"))
EXTRACTION = ("ffmpeg -ss seconds -i source -frames:v 1 -vf extractplanes=y "
              "-pix_fmt gray16le -f rawvideo")


def file_hash(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resize_luma(luma, size):
    return F.interpolate(luma[None, None], size=size, mode="bicubic",
                         antialias=True, align_corners=False)[0, 0].clamp_(0, 1)


def read_raw(path, bits, code_range):
    raw = np.fromfile(path, dtype="<u2")
    if raw.size != math.prod(SOURCE_SIZE):
        raise ValueError(f"{path} must contain one 1920x1080 gray16le frame")
    shift = 16 - bits
    codes = raw >> shift
    if not np.array_equal(raw, (codes << shift) | (codes >> (bits - shift))):
        raise ValueError(f"{path} does not match {bits}-bit expansion by bit replication")
    black, white = 16 << (bits - 8), 235 << (bits - 8)
    codes = codes.reshape(SOURCE_SIZE)
    if code_range == "limited":
        span = white - black
        luma = np.subtract(codes, black, dtype=np.float32)
        luma *= 1.0 / span
        np.clip(luma, 0, 1, out=luma)
        normalization = f"clip(float32(source_code - {black}) * float32(1 / {span}), 0, 1)"
    else:
        maximum = (1 << bits) - 1
        luma = codes.astype(np.float32) / maximum
        normalization = f"float32(source_code) / {maximum}, no range expansion"
    metadata = {
        "raw_file": str(path.resolve()), "raw_shape_hw": SOURCE_SIZE,
        "raw_pixel_format": "gray16le", "raw_sha256": file_hash(path),
        "raw_u16_minmax": [int(raw.min()), int(raw.max())],
        "source_code_bits": bits, "source_code_minmax": [int(codes.min()), int(codes.max())],
        "packing": f"(code << {shift}) | (code >> {bits - shift})",
        "packing_checked_pixels": raw.size,
        "nominal_limited_code_bounds": [black, white],
        "codes_below_nominal_limited": int(np.count_nonzero(codes < black)),
        "codes_above_nominal_limited": int(np.count_nonzero(codes > white)),
        "input_code_range": code_range,
        "normalization": normalization,
    }
    return luma, metadata


def prepare(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources, cases = {}, {}

    def save(name, luma, **metadata):
        target = args.out_dir / f"{name}.npy"
        np.save(target, np.ascontiguousarray(luma), allow_pickle=False)
        cases[name] = {"shape_hw": luma.shape, "sha256": file_hash(target), **metadata}

    for name, title, seek, bits, pixel_format in SOURCES:
        luma, metadata = read_raw(args.source_dir / f"{name}.raw", bits, args.range)
        sources[name] = {"title": title, "seek": seek, "extraction": EXTRACTION,
                         "source_ffprobe": {"pix_fmt": pixel_format, "color_range": "tv",
                                            "color_space": "bt709"}, **metadata}
        save(f"{name}-1080p", luma, raw_source=name, recipe="entire decoded luma")
        down = resize_luma(torch.from_numpy(luma), (720, 1280)).numpy()
        save(f"{name}-720p", down, raw_source=name, recipe=(
            "entire luma downsampled by PyTorch CPU bicubic, antialias=True, "
            "align_corners=False, then clamped to [0,1]"))
        top, bottom, left, right = 0, 32, 0, 48
        if name == "source1":
            top, bottom, left, right = 1048, 1080, 1872, 1920
        save(f"{name}-corner", luma[top:bottom, left:right], raw_source=name,
             source_box_tlbr=(top, left, bottom, right), recipe="standalone luma crop")

    y, x = np.indices((17, 19))
    checker = ((x + y) % 2).astype(np.float32)
    save("border-checker", checker, recipe="unit checkerboard on an odd sized frame")
    impulse = np.full((18, 20), 0.5, dtype=np.float32)
    impulse[0, 0], impulse[-1, -1] = 1, 0
    impulse[0, -1], impulse[-1, 0] = 0, 1
    impulse[1, -2], impulse[-2, 1] = 1, 0
    save("border-impulses", impulse, recipe="opposite signed corner and near-border impulses")

    write_json(args.out_dir / "manifest.json", {
        "format": "2-D float32 NumPy .npy", "torch": str(torch.__version__),
        "sources": sources, "cases": cases,
    })
    print(f"Prepared {len(cases)} cases in {args.out_dir}")


class DirectReference:
    """Evaluate the stock ONNX graph on CPU without fusion or oneDNN."""

    def __init__(self, model_path, dtype=torch.float32):
        import onnx
        from onnx import helper, numpy_helper

        self.model = onnx.load(model_path)
        onnx.checker.check_model(self.model)
        self.dtype = dtype
        graph = self.model.graph
        if len(graph.input) != 1 or len(graph.output) != 1:
            raise ValueError("Expected the single input and output of R16F96")
        self.input_name, self.output_name = graph.input[0].name, graph.output[0].name
        self.weights = {}
        self.nodes = []
        for initializer in graph.initializer:
            array = numpy_helper.to_array(initializer).copy()
            if array.dtype != np.float32:
                raise ValueError(f"Unexpected initializer dtype for {initializer.name}")
            weight = torch.from_numpy(array).to(dtype)
            if weight.ndim == 4:
                weight = weight.contiguous(memory_format=torch.channels_last)
            self.weights[initializer.name] = weight

        radius = {self.input_name: 0}
        depth_to_space_seen = False
        for node in graph.node:
            operation = node.op_type
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if node.domain or len(node.output) != 1:
                raise ValueError(f"Unsupported node {node.name}")
            inputs, output = tuple(node.input), node.output[0]
            node_radius = max(radius.get(name, 0) for name in inputs)
            if operation == "Conv":
                expected = {"auto_pad": b"SAME_UPPER", "strides": [1, 1], "dilations": [1, 1]}
                if attrs != expected or self.weights[inputs[1]].shape[-2:] != (3, 3):
                    raise ValueError(f"Unexpected convolution geometry for {node.name}")
                node_radius += 1
            elif operation == "DepthToSpace":
                if attrs != {"blocksize": 2, "mode": b"DCR"}:
                    raise ValueError("Expected stock DepthToSpace attributes")
                depth_to_space_seen = True
            elif attrs or operation not in {"Sigmoid", "Mul", "Add", "Clip"}:
                raise ValueError(f"Unsupported operation {operation} in {node.name}")
            if depth_to_space_seen and operation not in {"DepthToSpace", "Clip"}:
                raise ValueError("Unexpected operation after DepthToSpace")
            radius[output] = node_radius
            self.nodes.append((operation, inputs, output))

        self.uses = Counter(name for _, inputs, _ in self.nodes for name in inputs)
        self.halo = radius[self.output_name]
        if not depth_to_space_seen or self.halo != 51 or self.nodes[-1][0] != "Clip":
            raise ValueError("Expected the stock R16F96 receptive field and output path")

    @torch.inference_mode()
    def __call__(self, luma):
        source = torch.from_numpy(np.ascontiguousarray(luma)).to(self.dtype)[None, None]
        values = {**self.weights, self.input_name: source}
        uses = self.uses.copy()
        with torch.backends.mkldnn.flags(enabled=False), torch.autocast("cpu", enabled=False):
            for operation, inputs, output in self.nodes:
                args = [values[name] for name in inputs]
                if operation == "Conv":
                    result = F.conv2d(*args, padding=1)
                elif operation == "Sigmoid":
                    result = args[0].sigmoid()
                elif operation == "Mul":
                    result = args[0] * args[1]
                elif operation == "Add":
                    result = args[0] + args[1]
                elif operation == "DepthToSpace":
                    if args[0].shape[1] != 4:
                        raise ValueError("DCR pixel shuffle requires four channels for this model")
                    result = F.pixel_shuffle(args[0], 2)
                else:
                    result = torch.clamp(*args)
                values[output] = result
                for name in inputs:
                    uses[name] -= 1
                    if uses[name] == 0:
                        del values[name]
        return values[self.output_name][0, 0].contiguous().numpy()


@dataclass(frozen=True)
class Box:
    top: int
    left: int
    bottom: int
    right: int

    @property
    def shape(self):
        return self.bottom - self.top, self.right - self.left

    @property
    def bounds(self):
        return self.top, self.left, self.bottom, self.right

    def within(self, shape):
        return (0 <= self.top < self.bottom <= shape[0]
                and 0 <= self.left < self.right <= shape[1])

    def get(self, array, origin=(0, 0)):
        y, x = origin
        return array[self.top - y:self.bottom - y, self.left - x:self.right - x]

    def grow(self, pad, shape):
        return Box(max(0, self.top - pad), max(0, self.left - pad),
                   min(shape[0], self.bottom + pad), min(shape[1], self.right + pad))


def native_crop(reference, luma, box):
    input_box = Box(box.top // 2, box.left // 2, (box.bottom + 1) // 2, (box.right + 1) // 2)
    expanded = input_box.grow(reference.halo, luma.shape)
    native = reference(expanded.get(luma))
    return box.get(native, (expanded.top * 2, expanded.left * 2)).copy()


def resize_window(box, output_shape):
    # Eight output pixels exceed the bicubic AA support at scale 3/2. Align to
    # groups of four output pixels so the corresponding input groups start at
    # whole luma pixels (three input pixels, six model pixels).
    guarded = box.grow(8, output_shape)
    return Box(guarded.top // 4 * 4, guarded.left // 4 * 4,
               (guarded.bottom + 3) // 4 * 4, (guarded.right + 3) // 4 * 4)


def qhd_crop(reference, luma, box):
    if luma.shape == (720, 1280):
        return native_crop(reference, luma, box)
    if luma.shape != SOURCE_SIZE:
        raise ValueError(f"QHD crop requested for unsupported input shape {luma.shape}")
    return downsample_crop(reference, luma, box, QHD)


def downsample_crop(reference, luma, box, output_shape):
    window = resize_window(box, output_shape)
    native_box = Box(*(coordinate * 3 // 2 for coordinate in window.bounds))
    native = native_crop(reference, luma, native_box)
    resized = resize_luma(torch.from_numpy(native), window.shape).numpy()
    return box.get(resized, (window.top, window.left)).copy()


def checked_array(path, shape, *, mmap=False, normalized=False):
    array = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
    if array.dtype != np.float32 or array.shape != tuple(shape):
        raise ValueError(f"{path} must be 2-D float32 with shape {tuple(shape)}")
    if not np.isfinite(array).all():
        raise ValueError(f"{path} contains nonfinite values")
    if normalized and (array.min() < 0 or array.max() > 1):
        raise ValueError(f"{path} must contain normalized luma")
    return array


def read_cases(args):
    manifest = json.loads((args.inputs / "manifest.json").read_text(encoding="utf-8"))
    for name in dict.fromkeys(args.case or manifest["cases"]):
        metadata = manifest["cases"][name]
        path = args.inputs / f"{name}.npy"
        if file_hash(path) != metadata["sha256"]:
            raise ValueError(f"Input hash mismatch for {path}")
        yield name, metadata, checked_array(path, metadata["shape_hw"], normalized=True)


def representative_boxes(luma, output_shape, side):
    height, width = output_shape
    if side < 1 or side > min(height, width):
        raise ValueError("Representative crop side is outside the output dimensions")
    mid_y, mid_x = (height - side) // 2, (width - side) // 2
    starts = {"top_left": (0, 0), "top_right": (0, width - side),
              "bottom_left": (height - side, 0), "bottom_right": (height - side, width - side),
              "center": (mid_y, mid_x)}
    # Rank non-overlapping aligned blocks by mean absolute adjacent-pixel change.
    block = max(2, round(side * luma.shape[0] / height))
    gradient = np.abs(np.diff(luma, axis=0))[:, :-1] + np.abs(np.diff(luma, axis=1))[:-1, :]
    rows, cols = (d // block for d in gradient.shape)
    if rows and cols:
        tiles = gradient[:rows * block, :cols * block].reshape(rows, block, cols, block)
        order = np.argsort(-tiles.mean(axis=(1, 3)).ravel(), kind="stable")
        for i in order:
            y, x = divmod(int(i), cols)
            start = (min(height - side, round(y * block * height / luma.shape[0])),
                     min(width - side, round(x * block * width / luma.shape[1])))
            if all(abs(start[0] - t) >= side or abs(start[1] - l) >= side for t, l in starts.values()):
                starts["detail"] = start
                break
    return {name: Box(y, x, y + side, x + side) for name, (y, x) in starts.items()}


def parse_boxes(specs, shape):
    boxes = {}
    for index, spec in enumerate(specs):
        try:
            top, left, height, width = map(int, spec.split(","))
        except ValueError as error:
            raise ValueError(f"Expected crop TOP,LEFT,HEIGHT,WIDTH, got {spec!r}") from error
        box = Box(top, left, top + height, left + width)
        if not box.within(shape):
            raise ValueError(f"Crop {spec!r} is outside {shape}")
        boxes[f"crop_{index + 1}"] = box
    return boxes


def tiled_crop(crop, reference, luma, box, tile_size):
    if max(box.shape) <= tile_size:
        return crop(reference, luma, box)
    result = np.empty(box.shape, dtype=np.float32)
    for y in range(box.top, box.bottom, tile_size):
        for x in range(box.left, box.right, tile_size):
            tile = Box(y, x, min(y + tile_size, box.bottom), min(x + tile_size, box.right))
            tile.get(result, (box.top, box.left))[:] = crop(reference, luma, tile)
    return result


def truth(args):
    if args.tile_size < 1:
        raise ValueError("Tile size must be positive")
    reference = DirectReference(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs_manifest = json.loads((args.inputs / "manifest.json").read_text(encoding="utf-8"))
    manifest = {"backend": "Stock ONNX DAG in CPU PyTorch, FP32, oneDNN disabled",
                "model_sha256": file_hash(args.model), "torch": str(torch.__version__),
                "halo_input_pixels": reference.halo, "sources": inputs_manifest["sources"], "cases": {}}
    for name, source, luma in read_cases(args):
        shape = tuple(2 * d for d in luma.shape)
        full_size = luma.shape in (SOURCE_SIZE, (720, 1280))
        stage = "qhd" if full_size else "native"
        output_shape = QHD if full_size else shape
        if full_size:
            boxes = (parse_boxes(args.crop, QHD) if args.crop else
                     representative_boxes(luma, QHD, args.crop_size))
        else:
            boxes = {"full": Box(0, 0, *shape)}
        stages = {stage: {"shape_hw": output_shape, "boxes": boxes}}
        if full_size and (args.also_native or args.native_crop):
            boxes = (parse_boxes(args.native_crop, shape) if args.native_crop else
                     representative_boxes(luma, shape, args.crop_size))
            stages["native"] = {"shape_hw": shape, "boxes": boxes}
        for stage_name, spec in stages.items():
            start = perf_counter()
            crop = qhd_crop if stage_name == "qhd" else native_crop
            references = {key: tiled_crop(crop, reference, luma, box, args.tile_size)
                          for key, box in spec["boxes"].items()}
            path = args.out_dir / f"{name}.{stage_name}.npz"
            np.savez(path, **references)
            spec["sha256"] = file_hash(path)
            spec["boxes"] = {key: box.bounds for key, box in spec["boxes"].items()}
            print(f"{name} {stage_name}: {len(references)} truth regions in {perf_counter() - start:.2f}s",
                  flush=True)
        manifest["cases"][name] = {"input_sha256": source["sha256"], "input": source, "stages": stages}
    write_json(args.out_dir / "manifest.json", manifest)


def quality_metrics(prediction, reference):
    error = prediction.astype(np.float64) - reference
    absolute = np.abs(error)
    rmse = float(np.sqrt(np.mean(np.square(error))))
    metrics = {"pixels": error.size, "max_abs": float(absolute.max()),
               "p99_9_abs": float(np.percentile(absolute, 99.9)), "rmse": rmse,
               "psnr_db": -20 * math.log10(rmse) if rmse else None,
               "exact_match": rmse == 0}
    for key, black, span in (("full_10bit", 0, 1023), ("limited_10bit", 64, 876)):
        # Match the adapter's float32 multiply, add, and ties-to-even rounding.
        pred_codes = np.rint(np.clip(prediction, 0, 1) * span + black).astype(np.int16)
        ref_codes = np.rint(np.clip(reference, 0, 1) * span + black).astype(np.int16)
        delta = np.abs(pred_codes - ref_codes)
        metrics[key] = {"max_abs_codes": int(delta.max()),
                        "p99_9_abs_codes": float(np.percentile(delta, 99.9)),
                        "rmse_codes": float(np.sqrt(np.mean(np.square(delta, dtype=np.float64)))),
                        "different_pixels": int(np.count_nonzero(delta)),
                        "over_one_code_pixels": int(np.count_nonzero(delta > 1)),
                        "over_two_code_pixels": int(np.count_nonzero(delta > 2)),
                        "over_four_code_pixels": int(np.count_nonzero(delta > 4))}
    return metrics


def print_metrics(label, metrics):
    psnr = "inf" if metrics["exact_match"] else f"{metrics['psnr_db']:.3f}"
    quantized = metrics["full_10bit"]
    limited = metrics["limited_10bit"]
    print(f"{label} ({metrics['pixels']:,} px): max {metrics['max_abs']:.6g}, "
          f"p99.9 {metrics['p99_9_abs']:.6g}, RMSE {metrics['rmse']:.6g}, PSNR {psnr} dB, "
          f"10-bit max delta {quantized['max_abs_codes']} full / {limited['max_abs_codes']} limited, "
          f">1 code {quantized['over_one_code_pixels']} full / {limited['over_one_code_pixels']} limited")


def compare(args):
    manifest = json.loads((args.truth / "manifest.json").read_text(encoding="utf-8"))
    capture_path = args.candidate / "capture.json"
    capture = json.loads(capture_path.read_text(encoding="utf-8")) if capture_path.is_file() else None
    if capture and capture["model_sha256"] != manifest["model_sha256"]:
        raise ValueError("Candidate and reference model hashes differ")
    report = {"reference": manifest, "candidate_directory": str(args.candidate.resolve()),
              "capture_manifest_verified": capture is not None, "results": {}, "missing": [],
              "aggregation": "pixel samples pooled within each case and stage, including any crop overlaps",
              "psnr_peak": 1, "psnr_db_null_means_exact_match": True}
    for name in dict.fromkeys(args.case or manifest["cases"]):
        case = manifest["cases"][name]
        for stage, spec in case["stages"].items():
            filename = f"{name}.{stage}"
            candidate_path = args.candidate / f"{filename}.npy"
            if not candidate_path.is_file():
                report["missing"].append(f"{filename}.npy")
                continue
            candidate_hash = file_hash(candidate_path)
            if capture:
                recorded = capture["cases"][name]
                if recorded["input_sha256"] != case["input_sha256"]:
                    raise ValueError(f"Candidate and reference input hashes differ for {name}")
                if candidate_hash != recorded["outputs"][stage]["sha256"]:
                    raise ValueError(f"Candidate output hash mismatch for {candidate_path}")
            path = args.truth / f"{filename}.npz"
            if file_hash(path) != spec["sha256"]:
                raise ValueError(f"Truth hash mismatch for {path}")
            candidate = checked_array(candidate_path, spec["shape_hw"], mmap=True)
            regions = {}
            predictions, references = [], []
            with np.load(path, allow_pickle=False) as data:
                for region, bounds in spec["boxes"].items():
                    box = Box(*bounds)
                    expected, actual = data[region], box.get(candidate)
                    detail = quality_metrics(actual, expected)
                    y, x = np.unravel_index(np.argmax(np.abs(actual.astype(np.float64) - expected)),
                                             box.shape)
                    detail["max_error_at_yx"] = [box.top + int(y), box.left + int(x)]
                    detail["value_at_max_error"] = [float(actual[y, x]), float(expected[y, x])]
                    regions[region] = detail
                    predictions.append(actual.ravel())
                    references.append(expected.ravel())
            metrics = quality_metrics(np.concatenate(predictions), np.concatenate(references))
            report["results"][filename] = {
                "overall": metrics, "regions": regions, "candidate_sha256": candidate_hash,
                "candidate_minmax": [float(candidate.min()), float(candidate.max())],
                "candidate_outside_unit_range": int(np.count_nonzero((candidate < 0) | (candidate > 1))),
            }
            print_metrics(filename, metrics)

    if args.report:
        write_json(args.report, report)
    if report["missing"]:
        print("Missing dumps: " + ", ".join(report["missing"]))
    if not report["results"] or (report["missing"] and not args.allow_missing):
        raise SystemExit(1)


def audit(args):
    from onnx.reference import ReferenceEvaluator

    fp32 = DirectReference(args.model)
    fp64 = DirectReference(args.model, torch.float64)
    # ONNX's optimized CPU Conv uses im2col and NumPy matrix multiplication.
    stock = ReferenceEvaluator(fp32.model, optimized=True)
    results = {}
    for name, _, luma in read_cases(args):
        if luma.shape in (SOURCE_SIZE, (720, 1280)):
            continue
        actual = fp32(luma)
        stock_result = stock.run([fp32.output_name], {fp32.input_name: luma[None, None]})[0][0, 0]
        stock_delta = float(np.max(np.abs(actual - stock_result)))
        fp64_delta = float(np.max(np.abs(actual - fp64(luma))))
        np.testing.assert_allclose(actual, stock_result, rtol=0, atol=2e-5)
        if fp64_delta > 2e-5:
            raise AssertionError(f"{name} FP32 vs FP64 delta {fp64_delta} exceeds the audit tolerance")
        results[name] = {"fp32_vs_stock_onnx_max": stock_delta, "fp32_vs_fp64_max": fp64_delta}
        print(f"{name}: max FP32/stock ONNX {stock_delta:.6g}, FP32/FP64 {fp64_delta:.6g}", flush=True)
    if not results:
        raise ValueError("Audit requires at least one of the small cases")

    rng = np.random.default_rng(16)
    small = rng.random((120, 132), dtype=np.float32)
    native = fp32(small)
    small_down = resize_luma(torch.from_numpy(native), (160, 176)).numpy()
    halo_delta = 0.0
    for box in (Box(0, 1, 17, 23), Box(71, 81, 92, 97), Box(141, 156, 160, 176)):
        actual = downsample_crop(fp32, small, box, small_down.shape)
        expected = box.get(small_down)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
        halo_delta = max(halo_delta, float(np.max(np.abs(actual - expected))))

    # Exercise the exact 4K phase and clamping on all physical frame edges.
    native = rng.random((2160, 3840), dtype=np.float32)
    full = resize_luma(torch.from_numpy(native), QHD).numpy()
    resize_delta = 0.0
    for box in (Box(0, 1, 29, 34), Box(3, 2528, 39, 2560), Box(1408, 0, 1440, 31),
                Box(1411, 2527, 1440, 2560), Box(697, 1223, 772, 1316)):
        window = resize_window(box, QHD)
        native_box = Box(*(coordinate * 3 // 2 for coordinate in window.bounds))
        target = resize_luma(torch.from_numpy(native_box.get(native)), window.shape).numpy()
        actual = box.get(target, (window.top, window.left))
        expected = box.get(full)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)
        resize_delta = max(resize_delta, float(np.max(np.abs(actual - expected))))
    print(f"Cropped vs full path max delta: model + resize {halo_delta:.6g}, 4K resize {resize_delta:.6g}")
    if args.report:
        write_json(args.report, {"cases": results, "model_and_resize_crop_max": halo_delta,
                                 "4k_resize_crop_max": resize_delta})


@torch.inference_mode()
def capture_case(args, engine_type, luma, name):
    height, width = luma.shape
    device = torch.device("cuda", args.device)
    full_size = luma.shape in (SOURCE_SIZE, (720, 1280))
    with torch.cuda.device(device):
        source = torch.from_numpy(luma).to(device)
        torch.cuda.synchronize(device)
        start = perf_counter()
        engine = engine_type(args.model, height, width, **args.engine_kwargs)
        torch.cuda.synchronize(device)
        init_ms = (perf_counter() - start) * 1000
        run = engine.run if full_size else engine.run_native
        for _ in range(args.warmup):
            run(source)
        torch.cuda.synchronize(device)

        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(args.iterations)]
        for before, after in events:
            before.record()
            run(source)
            after.record()
        torch.cuda.synchronize(device)
        elapsed = [before.elapsed_time(after) for before, after in events]

        start = perf_counter()
        for _ in range(args.iterations):
            prediction = run(source)
        torch.cuda.synchronize(device)
        wall_ms = (perf_counter() - start) * 1000 / args.iterations

        def dump(stage, output, shape):
            if output.shape != shape or output.dtype != torch.float32 or output.device != device:
                raise ValueError(f"Engine returned an invalid {name} {stage} output")
            path = args.out_dir / f"{name}.{stage}.npy"
            # Copy before another replay can overwrite the reusable output.
            np.save(path, output.detach().contiguous().cpu().numpy(), allow_pickle=False)
            return {"sha256": file_hash(path), "shape_hw": shape}

        native = (height * 2, width * 2)
        if full_size:
            outputs = {"qhd": dump("qhd", prediction, QHD)}
            if args.also_native:
                outputs["native"] = dump("native", engine.run_native(source), native)
        else:
            outputs = {"native": dump("native", prediction, native)}

    return {"init_ms": init_ms, "wall_ms_per_frame": wall_ms, "wall_fps": 1000 / wall_ms,
            "cuda_ms_mean": float(np.mean(elapsed)), "cuda_ms_p50": float(np.median(elapsed)),
            "cuda_ms_p95": float(np.percentile(elapsed, 95)), "cuda_ms_samples": elapsed,
            "outputs": outputs}


def capture(args):
    if args.iterations < 1 or args.warmup < 0 or not isinstance(args.engine_kwargs, dict):
        raise ValueError("Set positive iterations, nonnegative warmup, and engine kwargs as a JSON object")
    module, _, attribute = args.engine.partition(":")
    if not module or not attribute:
        raise ValueError("Set --engine as module:attribute")
    engine_type = getattr(import_module(module), attribute)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"engine": args.engine, "engine_kwargs": args.engine_kwargs,
                "model_sha256": file_hash(args.model), "gpu": torch.cuda.get_device_name(args.device),
                "torch": str(torch.__version__), "warmup": args.warmup, "iterations": args.iterations,
                "timing_scope": "Engine.run/run_native with resident GPU input; excludes H2D, D2H, and init",
                "timing_runs": "per-frame CUDA events followed by a separate synchronized wall-time burst",
                "cases": {}}
    for name, source, luma in read_cases(args):
        stats = capture_case(args, engine_type, luma, name)
        manifest["cases"][name] = {"input_sha256": source["sha256"], **stats}
        print(f"{name}: CUDA mean {stats['cuda_ms_mean']:.3f} ms, p95 {stats['cuda_ms_p95']:.3f} ms; "
              f"wall {stats['wall_ms_per_frame']:.3f} ms ({stats['wall_fps']:.3f} fps)", flush=True)
    write_json(args.out_dir / "capture.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4, help="CPU PyTorch intra-op threads")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("prepare", help="write lossless CPU inputs and source metadata")
    command.add_argument("--source-dir", type=Path, default=Path.cwd())
    command.add_argument("--out-dir", type=Path, required=True)
    command.add_argument("--range", choices=("full", "limited"), default="full",
                         help="normalize decoded codes using full or studio-range levels")
    command.set_defaults(function=prepare)
    command = commands.add_parser("truth", help="compute CPU-only strict-FP32 reference regions")
    command.add_argument("--inputs", type=Path, required=True)
    command.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    command.add_argument("--out-dir", type=Path, required=True)
    command.add_argument("--case", action="append", help="case name, repeatable; defaults to all cases")
    command.add_argument("--crop-size", type=int, default=64, help="output side for default crops")
    command.add_argument("--crop", action="append", help="QHD TOP,LEFT,HEIGHT,WIDTH; repeatable")
    command.add_argument("--tile-size", type=int, default=256, help="maximum output tile side for large crops")
    command.add_argument("--also-native", action="store_true", help="add native crops for full-size inputs")
    command.add_argument("--native-crop", action="append", help="native TOP,LEFT,HEIGHT,WIDTH; repeatable")
    command.set_defaults(function=truth)
    command = commands.add_parser("compare", help="compare CPU truth with previously dumped candidate arrays")
    command.add_argument("--truth", type=Path, required=True)
    command.add_argument("--candidate", type=Path, required=True)
    command.add_argument("--case", action="append", help="case name, repeatable; defaults to all cases")
    command.add_argument("--allow-missing", action="store_true", help="report unavailable dumps and continue")
    command.add_argument("--report", type=Path, help="write full per-case and per-crop metrics as JSON")
    command.set_defaults(function=compare)
    command = commands.add_parser("audit", help="check CPU truth against stock ONNX, FP64 and uncropped paths")
    command.add_argument("--inputs", type=Path, required=True)
    command.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    command.add_argument("--case", action="append", help="small case name, repeatable; defaults to all small cases")
    command.add_argument("--report", type=Path, help="write the CPU audit deltas as JSON")
    command.set_defaults(function=audit)
    command = commands.add_parser("capture", help="explicitly use CUDA to time and dump a candidate Engine")
    command.add_argument("--inputs", type=Path, required=True)
    command.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    command.add_argument("--out-dir", type=Path, required=True)
    command.add_argument("--case", action="append", help="case name, repeatable; defaults to all cases")
    command.add_argument("--engine", default="engine:Engine", help="importable module:attribute")
    command.add_argument("--engine-kwargs", type=json.loads, default={}, help="constructor options as JSON")
    command.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    command.add_argument("--warmup", type=int, default=5)
    command.add_argument("--iterations", type=int, default=30)
    command.add_argument("--also-native", action="store_true", help="also dump 2x native output on full-size inputs")
    command.set_defaults(function=capture)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    args.function(args)


if __name__ == "__main__":
    main()
