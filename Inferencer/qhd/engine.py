"""Fixed-shape SM89 inference for the upstream neutral R16F96 luma doubler.

Use one Engine per CUDA stream. The returned storage is reused by the next call.
Inputs and outputs are 2-D CUDA float32 planes in normalized full range.
"""
import ctypes
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn.functional as F


_MODEL_SHA = "498f1295c43f5799ef5bdea14a8f5b7a68d1f99ae67fee8a8f77ec9b25ca3e8d"
_PTR = ctypes.c_void_p
_INT = ctypes.c_int


def _load_library():
    path = Path(__file__).with_name("bin") / "artcnn_sm89.dll"
    if not path.is_file():
        raise RuntimeError(f"Build the ArtCNN kernels with build.ps1 first: {path}")
    lib = ctypes.CDLL(str(path))
    for name, args in {
        "head96": [_PTR] * 4 + [_INT, _INT, _PTR],
        "conv96": [_PTR] * 5 + [_INT] * 5 + [_PTR],
        "tail96": [_PTR] * 4 + [_INT, _INT, _PTR],
    }.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = _INT
    return lib


def _check(status, layer):
    if status:
        raise RuntimeError(f"ArtCNN CUDA launch failed at layer {layer} (CUDA error {status})")


class Engine:
    def __init__(self, model_path, height, width):
        self.height = int(height)
        self.width = int(width)
        if not (1 <= self.height <= 1080 and 1 <= self.width <= 1920):
            raise ValueError("Expected a positive luma plane within 1920x1080")
        weights_file = Path(model_path).read_bytes()
        if hashlib.sha256(weights_file).hexdigest() != _MODEL_SHA:
            raise ValueError("Expected upstream ArtCNN_R16F96.onnx (0837e53)")
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) != (8, 9):
            raise RuntimeError("This native build targets CUDA compute capability 8.9")
        self.lib = _load_library()
        self.swizzle = 1 if width <= 1280 else 0
        model = onnx.load_model_from_string(weights_file)
        params = {v.name: numpy_helper.to_array(v) for v in model.graph.initializer}
        self.weights = []
        self.biases = []
        for i in range(51):
            kernel = params[f"kernel_oih_{i}"]
            if 1 <= i <= 49:
                # Input-channel group, 3x3 tap, output channel, inner 32 input channels.
                kernel = kernel.reshape(96, 3, 32, 3, 3).transpose(1, 3, 4, 0, 2).astype(np.float16)
            self.weights.append(torch.from_numpy(np.array(kernel, order="C", copy=True)).to(self.device))
            bias = params[f"const_{i * 2 + 1}"]
            self.biases.append(torch.from_numpy(bias.copy()).to(self.device))

        self.src = torch.zeros((height, width), device=self.device, dtype=torch.float32)
        self.native = torch.empty((height * 2, width * 2), device=self.device, dtype=torch.float32)
        self.features = [torch.empty((height, width, 96), device=self.device, dtype=torch.float16)
                         for _ in range(4)]
        self.stream = torch.cuda.current_stream(self.device)
        self.graph = torch.cuda.CUDAGraph()
        self._forward()
        self.stream.synchronize()
        with torch.cuda.graph(self.graph):
            self._forward()

    def _forward(self):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        head, temp, residual_a, residual_b = self.features
        h, w = self.height, self.width
        _check(self.lib.head96(self.src.data_ptr(), self.weights[0].data_ptr(), self.biases[0].data_ptr(),
                               head.data_ptr(), h, w, stream), 0)

        def conv(i, x, out, skip=None):
            skip_ptr = None if skip is None else skip.data_ptr()
            _check(self.lib.conv96(x.data_ptr(), self.weights[i].data_ptr(), self.biases[i].data_ptr(),
                                   skip_ptr, out.data_ptr(), h, w, 0, h, self.swizzle, stream), i)

        source = head
        for block in range(16):
            dest = residual_a if block % 2 == 0 else residual_b
            i = 3 * block + 1
            # Conv2 consumes conv1's output before conv3 reuses its storage.
            conv(i, source, dest)
            conv(i + 1, dest, temp)
            conv(i + 2, temp, dest, source)
            source = dest

        conv(49, source, temp, head)
        _check(self.lib.tail96(temp.data_ptr(), self.weights[50].data_ptr(), self.biases[50].data_ptr(),
                               self.native.data_ptr(), h, w, stream), 50)
        if (h, w) == (1080, 1920):
            self.qhd = F.interpolate(self.native[None, None], size=(1440, 2560), mode="bicubic",
                                     align_corners=False, antialias=True)[0, 0].clamp_(0, 1)
        else:
            self.qhd = self.native

    def _replay(self, luma):
        if (luma.device != self.device or luma.dtype != torch.float32
                or tuple(luma.shape) != (self.height, self.width) or not luma.is_contiguous()):
            raise ValueError("Expected a contiguous float32 CUDA luma plane with the configured dimensions")
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Run this ArtCNN Engine on the CUDA stream where it was created")
        self.src.copy_(luma)
        self.graph.replay()

    def run(self, luma):
        if (self.height, self.width) not in ((720, 1280), (1080, 1920)):
            raise ValueError("QHD output requires 1280x720 or 1920x1080 input")
        self._replay(luma)
        return self.qhd

    def run_native(self, luma):
        self._replay(luma)
        return self.native
