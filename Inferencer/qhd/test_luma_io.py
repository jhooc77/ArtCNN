"""Check the native transfer against the playback code mapping, including row padding."""
import ctypes
import unittest

import numpy as np
import torch

from .engine import Engine, _check, _load_cudart, _load_library


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9),
                     "requires a CUDA SM89 device")
class LumaTransferTests(unittest.TestCase):
    def test_ranges_and_rounding(self):
        lib = _load_library()
        stream = torch.cuda.current_stream()
        for bits, black, span in ((8, 16, 219), (8, 0, 255), (10, 64, 876), (10, 0, 1023)):
            with self.subTest(bits=bits, black=black):
                dtype = np.uint8 if bits == 8 else np.uint16
                peak = (1 << bits) - 1
                width, height = peak + 1, 3
                src = np.zeros((height, width + 13), dtype=dtype)
                src[:, :width] = np.arange(width)
                dst = np.full((height, width + 7), peak, dtype=dtype)
                size = src.itemsize
                codes = torch.empty((height, width), dtype=torch.uint8 if bits == 8 else torch.uint16, device="cuda")
                normalized = torch.empty_like(codes, dtype=torch.float32)
                _check(lib.upload_luma(src.ctypes.data, src.strides[0], codes.data_ptr(), normalized.data_ptr(),
                                       width, height, size, black, span, stream.cuda_stream), "upload test")
                decoded = (src[:, :width].astype(np.float32) - black) * np.float32(1.0 / span)
                np.testing.assert_array_equal(normalized.cpu().numpy(), np.clip(decoded, 0, 1))
                # Include out-of-range pixels and values either side of rounding boundaries.
                halfway = (np.arange(width, dtype=np.float32) + 0.5 - black) / span
                probes = np.stack((np.nextafter(halfway, -np.inf), halfway, np.nextafter(halfway, np.inf)))
                normalized.copy_(torch.from_numpy(probes))
                _check(lib.download_luma(normalized.data_ptr(), codes.data_ptr(), dst.ctypes.data, dst.strides[0],
                                         width, height, size, black, span, stream.cuda_stream), "download test")
                stream.synchronize()
                expected = np.rint(np.clip(probes, 0, 1) * span + black).astype(dtype)
                np.testing.assert_array_equal(dst[:, :width], expected)
                np.testing.assert_array_equal(dst[:, width:], peak)

    def test_live_capture_invalidation_recovers_on_first_retry(self):
        cudart = _load_cudart()
        cudart.cudaPeekAtLastError.argtypes = []
        cudart.cudaPeekAtLastError.restype = ctypes.c_int

        owner = torch.cuda.Stream()
        with torch.cuda.stream(owner):
            luma = torch.rand((1080, 1920), device="cuda", dtype=torch.float32)
            fresh = Engine(model="C4F32", height=1080, width=1920)
            expected = fresh.run_native(luma).cpu().numpy()
            del fresh

            engine = Engine(model="C4F32", height=1080, width=1920)
            orig_forward = engine._forward_native
            calls = {"n": 0}

            def invalidate_capture():
                calls["n"] += 1
                orig_forward()
                if calls["n"] == 2:
                    torch.cuda.current_stream().synchronize()

            engine._forward_native = invalidate_capture
            with self.assertRaises(Exception):
                engine.run_native(luma)

            self.assertEqual(torch.cuda.current_stream(), owner)
            self.assertIsNone(engine.native_graph)
            self.assertIsNone(engine.native)
            self.assertEqual(cudart.cudaPeekAtLastError(), 0)

            engine._forward_native = orig_forward
            recovered = engine.run_native(luma).cpu().numpy()
            np.testing.assert_array_equal(recovered, expected)
            self.assertEqual(cudart.cudaPeekAtLastError(), 0)


if __name__ == "__main__":
    unittest.main()
