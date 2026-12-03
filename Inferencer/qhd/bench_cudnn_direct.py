"""Controlled direct cuDNN R16F96 benchmark with native head/tail and CUDA Graph."""
import argparse
import ctypes as C
from pathlib import Path
import statistics
import engine

import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch.nn import functional as F


REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / "ONNX/ArtCNN_R16F96.onnx"
ALGORITHMS = {"IMPLICIT_PRECOMP_GEMM": 1, "IMPLICIT_GEMM": 0}
P, I, Z = C.c_void_p, C.c_int, C.c_size_t
HALF, FLOAT, NHWC, CROSS_CORRELATION, TENSOR_OP_MATH = 2, 0, 1, 1, 1


class CuDNN:
    def __init__(self):
        self.dll = C.CDLL(str(Path(torch.__file__).parent / "lib/cudnn64_9.dll"))
        self.objects = []
        self.bind("GetErrorString", [I], C.c_char_p)
        self.bind("GetVersion", [], Z)
        for kind in ("", "TensorDescriptor", "FilterDescriptor", "ConvolutionDescriptor"):
            self.bind("Create" + kind, [P])
            self.bind("Destroy" + kind, [P])
        self.bind("SetStream", [P, P])
        self.bind("SetTensor4dDescriptor", [P] + [I] * 6)
        self.bind("SetFilter4dDescriptor", [P] + [I] * 6)
        self.bind("SetConvolution2dDescriptor", [P] + [I] * 8)
        self.bind("SetConvolutionMathType", [P, I])
        self.bind("GetConvolutionForwardWorkspaceSize", [P] * 5 + [I, P])
        self.bind("ConvolutionForward", [P] * 7 + [I, P, Z, P, P, P])
        self.bind("AddTensor", [P] * 7)

    def bind(self, name, args, result=I):
        fn = getattr(self.dll, "cudnn" + name)
        fn.argtypes, fn.restype = args, result
        setattr(self, name, fn)

    def call(self, name, *args):
        status = getattr(self, name)(*args)
        if status:
            raise RuntimeError(f"cudnn{name} returned {status}: {self.GetErrorString(status).decode()}")

    def create(self, kind):
        obj = P()
        self.call("Create" + kind, C.byref(obj))
        self.objects.append((kind, obj))
        return obj

    def close(self):
        while self.objects:
            kind, obj = self.objects.pop()
            self.call("Destroy" + kind, obj)


class Controlled:
    def __init__(self, h, w, algo, lib, params):
        self.api = CuDNN()
        try:
            self.setup(h, w, algo, lib, params)
        except Exception:
            self.api.close()
            raise

    def setup(self, h, w, algo, lib, params):
        self.h, self.w, self.algo, self.lib = h, w, algo, lib
        self.handle = self.api.create("")
        self.feature = self.api.create("TensorDescriptor")
        self.bias_desc = self.api.create("TensorDescriptor")
        self.filter = self.api.create("FilterDescriptor")
        self.conv = self.api.create("ConvolutionDescriptor")
        self.api.call("SetTensor4dDescriptor", self.feature, NHWC, HALF, 1, 96, h, w)
        self.api.call("SetTensor4dDescriptor", self.bias_desc, NHWC, HALF, 1, 96, 1, 1)
        self.api.call("SetFilter4dDescriptor", self.filter, HALF, NHWC, 96, 96, 3, 3)
        self.api.call("SetConvolution2dDescriptor", self.conv, 1, 1, 1, 1, 1, 1, CROSS_CORRELATION, FLOAT)
        self.api.call("SetConvolutionMathType", self.conv, TENSOR_OP_MATH)
        size = Z()
        self.api.call("GetConvolutionForwardWorkspaceSize", self.handle, self.feature, self.filter,
                      self.conv, self.feature, algo, C.byref(size))
        self.workspace_bytes = size.value
        self.workspace = torch.empty(size.value, device="cuda", dtype=torch.uint8) if size.value else None
        self.weights, self.biases = [], []
        for i in range(51):
            w0 = params[f"kernel_oih_{i}"]
            b0 = params[f"const_{i*2+1}"]
            if 1 <= i <= 49:
                w0 = w0.transpose(0, 2, 3, 1)
                wdtype = bdtype = np.float16
            else:
                wdtype = bdtype = np.float32
            if i == 50:
                w0 = engine._pack_tail(w0)
            self.weights.append(torch.from_numpy(w0.astype(wdtype, order="C")).cuda())
            self.biases.append(torch.from_numpy(b0.astype(bdtype)).cuda())

        self.input = torch.empty((h, w), device="cuda", dtype=torch.float32)
        self.native = torch.empty((2*h, 2*w), device="cuda", dtype=torch.float32)
        self.buffers = [torch.empty((h, w, 96), device="cuda", dtype=torch.float16) for _ in range(5)]
        self.one, self.zero = C.c_float(1), C.c_float(0)
        self.graph = torch.cuda.CUDAGraph()

    def layer(self, i, source, dest, *, skip=None, silu=False):
        dst = dest.data_ptr()
        self.api.call("ConvolutionForward", self.handle, C.byref(self.one), self.feature, source.data_ptr(),
                      self.filter, self.weights[i].data_ptr(), self.conv, self.algo,
                      self.workspace.data_ptr() if self.workspace is not None else None, self.workspace_bytes,
                      C.byref(self.zero), self.feature, dst)
        self.api.call("AddTensor", self.handle, C.byref(self.one), self.bias_desc, self.biases[i].data_ptr(),
                      C.byref(self.one), self.feature, dst)
        if silu:
            F.silu(dest, inplace=True)
        if skip is not None:
            dest.add_(skip)

    def forward(self):
        stream = torch.cuda.current_stream().cuda_stream
        self.api.call("SetStream", self.handle, stream)
        head, tmp1, tmp2, res1, res2 = self.buffers
        status = self.lib.head96(self.input.data_ptr(), self.weights[0].data_ptr(), self.biases[0].data_ptr(),
                                 head.data_ptr(), self.h, self.w, stream)
        if status:
            raise RuntimeError(f"head96 returned {status}")
        src = head
        for block in range(16):
            dest = (res1, res2)[block % 2]
            i = 1 + 3*block
            self.layer(i, src, tmp1, silu=True)
            self.layer(i+1, tmp1, tmp2, silu=True)
            self.layer(i+2, tmp2, dest, skip=src)
            src = dest
        self.layer(49, src, tmp1, skip=head)
        status = self.lib.tail96_packed(tmp1.data_ptr(), self.weights[50].data_ptr(), self.biases[50].data_ptr(),
                                 self.native.data_ptr(), self.h, self.w, stream)
        if status:
            raise RuntimeError(f"tail96 returned {status}")
        self.output = self.native
        if (self.h, self.w) == (1080, 1920):
            self.output = F.interpolate(self.native[None, None], size=(1440, 2560), mode="bicubic",
                                        align_corners=False, antialias=True)[0, 0].clamp_(0, 1)

    def capture(self, src):
        self.input.copy_(src)
        self.forward()
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            self.forward()


def times(replay, samples):
    replay()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(samples)]
    for start, end in events:
        start.record()
        replay()
        end.record()
    events[-1][1].synchronize()
    return [round(start.elapsed_time(end), 4) for start, end in events]


def describe(out, ref):
    lo, hi = torch.aminmax(out)
    if not (torch.isfinite(out).all().item() and 0 <= lo.item() < hi.item() <= 1):
        raise RuntimeError(f"failed finite [0,1] nonconstant check: {lo.item()}, {hi.item()}")
    err = out - ref
    mse = err.square().mean().item()
    return (f"range=[{lo.item():.5f},{hi.item():.5f}] MAE={err.abs().mean().item():.6g} "
            f"max={err.abs().max().item():.6g} PSNR={-10*np.log10(mse) if mse else float('inf'):.3f}dB")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", type=int, choices=(720, 1080), default=[720, 1080])
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    lib = engine._load_library()
    params = {v.name: numpy_helper.to_array(v) for v in onnx.load(MODEL).graph.initializer}
    print(f"device={torch.cuda.get_device_name()} cuDNN={CuDNN().GetVersion()} "
          "CUDA Graph forward only; controlled native head/tail; native reference", flush=True)
    for h in args.shapes:
        w = {720: 1280, 1080: 1920}[h]
        torch.manual_seed(1409)
        ys = torch.linspace(0, 1, h, device="cuda")[:, None]
        xs = torch.linspace(0, 1, w, device="cuda")[None, :]
        src = (0.2 + 0.4*xs + 0.15*(ys*30).sin() + 0.15*(xs*15).cos()
               + 0.05*torch.rand((h,w), device="cuda")).clamp_(0,1).contiguous()
        native = engine.Engine(MODEL, h, w)
        ref = native.run(src).clone()
        native_samples = times(native.graph.replay, args.samples)
        print(f"{w}x{h} native median={statistics.median(native_samples):.4f} ms {native_samples}", flush=True)
        del native
        torch.cuda.empty_cache()
        supported = []
        for name, algo in ALGORITHMS.items():
            candidate = None
            try:
                candidate = Controlled(h, w, algo, lib, params)
                candidate.capture(src)
                samples = times(candidate.graph.replay, args.samples)
                metrics = describe(candidate.output, ref)
                median = statistics.median(samples)
                supported.append((median, name))
                print(f"{w}x{h} {name} median={median:.4f} ms {samples} "
                      f"workspace={candidate.workspace_bytes} bytes {metrics}", flush=True)
            except RuntimeError as exc:
                print(f"{w}x{h} {name} unavailable: {exc}", flush=True)
            finally:
                if candidate:
                    candidate.api.close()
                del candidate
                torch.cuda.empty_cache()
        if supported:
            print(f"{w}x{h} fastest successful pin: {min(supported)[1]}", flush=True)
        else:
            raise RuntimeError(f"no requested algorithms succeeded at {w}x{h}")


if __name__ == "__main__":
    main()
