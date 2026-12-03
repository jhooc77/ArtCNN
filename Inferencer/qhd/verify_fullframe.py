"""Offline full-frame FP32 ArtCNN oracle, independent of the candidate engine.

Run with --self-test for CPU-only checks. With no flags, this program initializes
CUDA and verifies the four limited-range QHD candidates in the scratch directory.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

# Set the cuBLAS override before importing PyTorch or creating a CUDA context.
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch

import verify


SCRATCH = Path.cwd()
LIMITED_CASES = ("source0-1080p", "source0-720p", "source1-1080p", "source1-720p")


def conv3x3_hwc(source, kernels, bias, band_rows):
    """Zero-pad the current band and accumulate the nine spatial taps in FP32."""
    height, width, channels = source.shape
    output = source.new_empty((height, width, bias.numel()))
    for top in range(0, height, band_rows):
        bottom = min(top + band_rows, height)
        rows = bottom - top
        padded = source.new_zeros((rows + 2, width + 2, channels))
        lo, hi = max(0, top - 1), min(height, bottom + 1)
        offset = lo - top + 1
        padded[offset:offset + hi - lo, 1:-1].copy_(source[lo:hi])
        dest = output[top:bottom].view(rows * width, -1)
        for tap, kernel in enumerate(kernels):
            ky, kx = divmod(tap, 3)
            matrix = padded[ky:ky + rows, kx:kx + width].contiguous().view(rows * width, channels)
            if tap == 0:
                torch.mm(matrix, kernel, out=dest)
            else:
                dest.addmm_(matrix, kernel)
        dest.add_(bias)
    return output


class BandedReference:
    """Execute the validated stock graph using HWC activations and only GEMMs for Conv."""

    def __init__(self, graph, device, band_rows):
        self.device = torch.device(device)
        self.band_rows = band_rows
        self.nodes, self.input_name, self.output_name = graph.nodes, graph.input_name, graph.output_name
        self.uses = Counter(name for _, inputs, _ in self.nodes for name in inputs)
        self.parameters = {}
        for operation, inputs, _ in self.nodes:
            if operation == "Conv":
                _, kernel_name, bias_name = inputs
                oihw = graph.weights[kernel_name]
                self.parameters[kernel_name] = tuple(
                    oihw[:, :, ky, kx].T.contiguous().to(self.device)
                    for ky in range(3) for kx in range(3)
                )
                self.parameters[bias_name] = graph.weights[bias_name].to(self.device)
            elif operation == "Clip":
                for name in inputs[1:]:
                    self.parameters[name] = graph.weights[name].to(self.device)

    @torch.inference_mode()
    def __call__(self, source):
        if source.ndim != 2 or source.dtype != torch.float32 or source.device != self.device:
            raise ValueError("Expected a 2-D FP32 luma plane on the configured device")
        values = {**self.parameters, self.input_name: source[..., None]}
        uses = self.uses.copy()
        with torch.autocast(self.device.type, enabled=False):
            for operation, inputs, output in self.nodes:
                args = [values[name] for name in inputs]
                if operation == "Conv":
                    result = conv3x3_hwc(*args, self.band_rows)
                elif operation == "Sigmoid":
                    result = args[0].sigmoid()
                elif operation == "Mul":
                    result = args[0] * args[1]
                elif operation == "Add":
                    result = args[0] + args[1]
                elif operation == "DepthToSpace":
                    height, width, channels = args[0].shape
                    if channels != 4:
                        raise ValueError("Expected the four channels of stock luma DepthToSpace")
                    result = args[0].view(height, width, 2, 2).permute(0, 2, 1, 3).reshape(height * 2, width * 2)
                else:
                    result = torch.clamp(*args)
                values[output] = result
                for name in inputs:
                    uses[name] -= 1
                    if uses[name] == 0:
                        del values[name]
                del args, result
        return values[self.output_name]


def check_against_cpu_crops(output, truth_path, spec, atol):
    if verify.file_hash(truth_path) != spec["sha256"]:
        raise ValueError(f"CPU golden hash mismatch for {truth_path}")
    if tuple(output.shape) != tuple(spec["shape_hw"]) or output.dtype != np.float32:
        raise ValueError("Oracle output geometry or dtype differs from the CPU golden manifest")
    deltas = {}
    with np.load(truth_path, allow_pickle=False) as golden:
        for label, bounds in spec["boxes"].items():
            actual = verify.Box(*bounds).get(output)
            reference = golden[label]
            np.testing.assert_allclose(actual, reference, rtol=0, atol=atol, err_msg=f"{truth_path}: {label}")
            deltas[label] = float(np.max(np.abs(actual.astype(np.float64) - reference)))
    if not deltas:
        raise ValueError("CPU golden manifest defines no check regions")
    return deltas


def self_test(args, stock):
    rng = np.random.default_rng(16)
    # Exercise one-row and one-column frames, every edge, interior convolution,
    # and a final band shorter than the configured band height.
    kernel = torch.from_numpy(rng.standard_normal((4, 3, 3, 3), dtype=np.float32))
    bias = torch.from_numpy(rng.standard_normal(4, dtype=np.float32))
    taps = tuple(kernel[:, :, y, x].T.contiguous() for y in range(3) for x in range(3))
    with torch.backends.mkldnn.flags(enabled=False):
        for height, width in ((1, 5), (5, 1), (8, 9)):
            feature = torch.from_numpy(rng.standard_normal((height, width, 3), dtype=np.float32))
            expected = torch.nn.functional.conv2d(feature.permute(2, 0, 1)[None], kernel, bias, padding=1)
            expected = expected[0].permute(1, 2, 0)
            for band_rows in (1, 3, 32):
                actual = conv3x3_hwc(feature, taps, bias, band_rows)
                torch.testing.assert_close(actual, expected, rtol=0, atol=8e-6)

    cases = ("source0-corner", "source1-corner", "border-checker", "border-impulses")
    cpu = BandedReference(stock, "cpu", min(args.band_rows, 7))
    manifest = json.loads((args.truth / "manifest.json").read_text(encoding="utf-8"))
    for name, metadata, luma in verify.read_cases(argparse.Namespace(inputs=args.inputs, case=cases)):
        case = manifest["cases"][name]
        if metadata["sha256"] != case["input_sha256"]:
            raise ValueError(f"Input hash disagrees with CPU golden for {name}")
        actual = cpu(torch.from_numpy(luma)).numpy()
        deltas = check_against_cpu_crops(actual, args.truth / f"{name}.native.npz",
                                         case["stages"]["native"], args.check_atol)
        print(f"{name}: max banded FP32 vs CPU golden {max(deltas.values()):.6g}")


def evaluate_case(args, engine, name, luma, truth_spec):
    device = engine.device
    source = torch.from_numpy(luma).to(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    started = perf_counter()
    before.record()
    native = engine(source)
    after.record()
    after.synchronize()
    native_wall_ms = (perf_counter() - started) * 1000
    native_cuda_ms = before.elapsed_time(after)
    peak_bytes = torch.cuda.max_memory_allocated(device)

    started = perf_counter()
    native_cpu = native.cpu()
    download_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    qhd = verify.resize_luma(native_cpu, verify.QHD) if luma.shape == verify.SOURCE_SIZE else native_cpu
    resize_ms = (perf_counter() - started) * 1000
    qhd = qhd.numpy()
    if qhd.shape != verify.QHD or not np.isfinite(qhd).all() or qhd.min() < 0 or qhd.max() > 1:
        raise ValueError(f"Invalid full-frame oracle output for {name}")

    print(f"{name}: FP32 native {native_cuda_ms:.1f} ms CUDA, {native_wall_ms:.1f} ms wall; "
          f"download {download_ms:.1f} ms, CPU resize {resize_ms:.1f} ms", flush=True)
    deltas = check_against_cpu_crops(qhd, args.truth / f"{name}.qhd.npz", truth_spec, args.check_atol)
    print(f"{name}: max oracle vs CPU golden {max(deltas.values()):.6g}", flush=True)
    oracle_path = args.out_dir / f"{name}.qhd.npy"
    np.save(oracle_path, qhd, allow_pickle=False)

    candidate_path = args.candidate / f"{name}.qhd.npy"
    candidate = verify.checked_array(candidate_path, verify.QHD, mmap=True)
    metrics = verify.quality_metrics(candidate, qhd)
    verify.print_metrics(name, metrics)
    limited = metrics["limited_10bit"]
    print(f"{name}: limited 10-bit abs difference >1 / >2 / >4 codes is "
          f"{limited['over_one_code_pixels']} / {limited['over_two_code_pixels']} / "
          f"{limited['over_four_code_pixels']} pixels", flush=True)
    y, x = np.unravel_index(np.argmax(np.abs(candidate.astype(np.float64) - qhd)), qhd.shape)
    return {"native_cuda_ms": native_cuda_ms, "native_wall_ms": native_wall_ms, "download_ms": download_ms,
            "qhd_cpu_resize_ms": resize_ms, "peak_cuda_allocated_bytes": peak_bytes,
            "cpu_golden_max_abs_by_crop": deltas, "cpu_golden_max_abs": max(deltas.values()),
            "oracle_sha256": verify.file_hash(oracle_path), "candidate_sha256": verify.file_hash(candidate_path),
            "candidate_outside_unit_range": int(np.count_nonzero((candidate < 0) | (candidate > 1))),
            "candidate_vs_oracle": metrics, "candidate_max_abs_at_yx": [int(y), int(x)],
            "candidate_and_oracle_values_at_max_abs": [float(candidate[y, x]), float(qhd[y, x])]}


def evaluate(args, stock):
    golden = json.loads((args.truth / "manifest.json").read_text(encoding="utf-8"))
    model_hash = verify.file_hash(args.model)
    if model_hash != golden["model_sha256"]:
        raise ValueError("CPU golden model hash differs from the full-frame model")
    cases = list(verify.read_cases(args))
    for name, metadata, luma in cases:
        if luma.shape not in (verify.SOURCE_SIZE, (720, 1280)):
            raise ValueError(f"{name} is not a 720p or 1080p input")
        if metadata["sha256"] != golden["cases"][name]["input_sha256"]:
            raise ValueError(f"Input hash disagrees with CPU golden for {name}")
        candidate_path = args.candidate / f"{name}.qhd.npy"
        candidate = verify.checked_array(candidate_path, verify.QHD, mmap=True)
        del candidate

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", args.device)
    torch.backends.cuda.preferred_blas_library("cublas")
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("Could not disable TF32")
    with torch.cuda.device(device):
        engine = BandedReference(stock, device, args.band_rows)
        report = {"complete": False, "requested_cases": [name for name, _, _ in cases],
                  "model_sha256": model_hash, "reference": "direct nine-tap banded FP32 cuBLAS mm/addmm",
                  "reference_resize": "4K to QHD CPU PyTorch bicubic AA, align_corners=False, clamp [0,1]",
                  "psnr_peak": 1, "psnr_db_null_means_exact_match": True,
                  "band_rows": args.band_rows, "cpu_golden_atol": args.check_atol,
                  "tf32": False, "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                  "candidate_directory": str(args.candidate.resolve()), "cases": {}}
        report_path = args.out_dir / "report.json"
        verify.write_json(report_path, report)
        for name, metadata, luma in cases:
            spec = golden["cases"][name]["stages"]["qhd"]
            result = evaluate_case(args, engine, name, luma, spec)
            report["cases"][name] = {"input_sha256": metadata["sha256"], **result}
            verify.write_json(report_path, report)
        report["complete"] = True
        verify.write_json(report_path, report)
        print(f"Saved {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=SCRATCH / "verify-inputs-limited")
    parser.add_argument("--truth", type=Path, default=SCRATCH / "verify-truth-limited")
    parser.add_argument("--candidate", type=Path, default=SCRATCH / "verify-candidate-limited")
    parser.add_argument("--out-dir", type=Path, default=SCRATCH / "verify-fullgpu-output")
    parser.add_argument("--model", type=Path, default=verify.DEFAULT_MODEL)
    parser.add_argument("--case", action="append", help="QHD case to score, repeatable")
    parser.add_argument("--band-rows", type=int, default=64)
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    parser.add_argument("--threads", type=int, default=4, help="CPU PyTorch intra-op threads")
    parser.add_argument("--check-atol", type=float, default=1e-5, help="max error allowed vs CPU golden crops")
    parser.add_argument("--self-test", action="store_true", help="check explicit GEMM math on CPU only")
    args = parser.parse_args()
    if min(args.band_rows, args.threads) < 1 or not math.isfinite(args.check_atol) or args.check_atol <= 0:
        parser.error("band rows, CPU threads, and golden tolerance must be positive")
    args.case = args.case or LIMITED_CASES
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    stock = verify.DirectReference(args.model)
    if args.self_test:
        self_test(args, stock)
    else:
        evaluate(args, stock)


if __name__ == "__main__":
    main()
