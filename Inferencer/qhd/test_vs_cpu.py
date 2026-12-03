"""CPU checks for VapourSynth frame routing with a mock luma writer."""

from pathlib import Path
import threading
import unittest
from unittest import mock

import numpy as np
import torch
import vapoursynth as vs

from .engine import Engine, LumaTransfer, MODEL_SPECS, resolve_model_spec
from .vs_filter import DEFAULT_MODEL, MODEL_PATHS, _build_filter, _luma_codes, _resolve_model, artcnn_qhd


class AdapterTests(unittest.TestCase):
    def test_formats_range_chroma_and_props(self):
        for width, height in ((1280, 720), (1920, 1080)):
            for fmt, peak, limited in ((vs.YUV420P8, 255, (16, 235)),
                                       (vs.YUV420P10, 1023, (64, 940))):
                with self.subTest(width=width, height=height, format=fmt):
                    self.check_pipeline(width, height, fmt, peak, limited)

    def check_pipeline(self, width, height, fmt, peak, limited):
        core = vs.core
        first = core.std.BlankClip(width=width, height=height, format=fmt, length=4)
        tail = first.std.Trim(length=3).std.AssumeFPS(fpsnum=30)
        base = core.std.Splice([first, tail], mismatch=True)

        def paint(n, f):
            out = f.copy()
            props = out.props
            if n < 6:
                props["_ChromaLocation"] = n
                props["_ColorRange"] = n % 2
            props["_AbsoluteTime"] = n / 30
            props["_Matrix"] = 1
            props["FrameIndex"] = n
            black, white = (0, peak) if n < 6 and n % 2 == 0 else limited
            np.asarray(out[0])[0, :5] = (0, black, white, peak, black + n)
            u, v = np.asarray(out[1]), np.asarray(out[2])
            u[:, :] = peak // 2
            v[:, :] = peak // 2
            u[8:20, 17:29] = peak
            v[27:41, 9:17] = 0
            return out

        source = core.std.ModifyFrame(base, clips=base, selector=paint)
        reference = source.resize.Spline36(2560, 1440)
        def mock_write(src, dst, black, span):
            values = np.asarray(src)
            self.assertEqual(values.shape, (height, width))
            self.assertEqual(values.dtype, np.uint8 if peak == 255 else np.uint16)
            self.assertIn((black, span), [(0, peak), (limited[0], limited[1] - limited[0])])
            out = np.asarray(dst)
            out[0, :5] = np.clip(values[0, :5], black, black + span)
            out[0, 5:7] = black, black + span

        result = _build_filter(source, mock_write)
        self.assertEqual((result.width, result.height), (2560, 1440))
        self.assertEqual(result.format.id, fmt)
        self.assertEqual((result.fps, result.num_frames), (source.fps, source.num_frames))
        requests = {n: result.get_frame_async(n) for n in (6, 2, 0, 4, 1, 5, 3)}
        for n, request in requests.items():
            with request.result() as out, source.get_frame(n) as src, reference.get_frame(n) as ref:
                self.assertEqual(dict(out.props), dict(src.props))
                black, white = (0, peak) if n < 6 and n % 2 == 0 else limited
                np.testing.assert_array_equal(
                    np.asarray(out[0])[0, :7], (black, black, white, white, black + n, black, white)
                )
                for plane in (1, 2):
                    np.testing.assert_array_equal(np.asarray(out[plane]), np.asarray(ref[plane]))

    def test_range_properties(self):
        self.assertEqual(_luma_codes({"_Range": 1}, 10), (0, 1023))
        self.assertEqual(_luma_codes({"_Range": 0}, 10), (64, 876))
        self.assertEqual(_luma_codes({}, 8), (16, 219))

    def test_rejects_unsupported_clip_before_creating_engine(self):
        core = vs.core
        with self.assertRaisesRegex(vs.Error, "1280x720 or 1920x1080"):
            artcnn_qhd(core.std.BlankClip(width=640, height=480, format=vs.YUV420P8))
        with self.assertRaisesRegex(vs.Error, "YUV420P8 or YUV420P10"):
            artcnn_qhd(core.std.BlankClip(width=1280, height=720, format=vs.YUV444P8))

    def test_rejects_interlaced_frames_before_inference(self):
        clip = vs.core.std.BlankClip(width=1280, height=720, format=vs.YUV420P8)
        clip = clip.std.SetFieldBased(2)

        def mock_write(src, dst, black, span):
            self.fail("Interlaced frame reached the engine")

        result = _build_filter(clip, mock_write)
        with self.assertRaisesRegex(vs.Error, "progressive frames"):
            result.get_frame(0)

    def test_multi_model_selection_and_validation(self):
        self.assertEqual(DEFAULT_MODEL, "R16F96")
        expected_models = {"R16F96", "R8F64", "C4F32", "C4F32_DN", "C4F32_DS"}
        self.assertEqual(set(MODEL_PATHS), expected_models)
        self.assertEqual(set(MODEL_SPECS), expected_models)

        default_path, default_key = _resolve_model(None, None)
        self.assertEqual(default_path, MODEL_PATHS["R16F96"].resolve())
        self.assertIsNone(default_key)

        for requested, canonical in (
            ("R16F96", "R16F96"),
            ("R8F64", "R8F64"),
            ("C4F32", "C4F32"),
            ("C4F32_DN", "C4F32_DN"),
            ("C4F32_DS", "C4F32_DS"),
            ("r8f64", "R8F64"),
            (" c4f32_ds ", "C4F32_DS"),
            ("c4f32_dn", "C4F32_DN"),
        ):
            with self.subTest(model=requested):
                path, key = _resolve_model(None, requested)
                self.assertEqual(key, canonical)
                self.assertEqual(path, MODEL_PATHS[canonical].resolve())
                self.assertTrue(path.is_file())
                # SHA-256 auto-detection works both with and without explicit model=
                resolved_path, spec, _ = resolve_model_spec(path, requested)
                self.assertEqual(resolved_path, path)
                self.assertEqual(spec["name"], canonical)
                _, auto_spec, _ = resolve_model_spec(path)
                self.assertEqual(auto_spec["name"], canonical)

        # Fail-fast validation before touching CUDA
        valid_clip = vs.core.std.BlankClip(width=1280, height=720, format=vs.YUV420P8)
        with self.assertRaisesRegex(vs.Error, "Unsupported ArtCNN model"):
            artcnn_qhd(valid_clip, model="INVALID")
        with self.assertRaises(FileNotFoundError):
            artcnn_qhd(valid_clip, model_path="nonexistent_artcnn_model.onnx")
        with self.assertRaisesRegex(ValueError, "Unsupported ArtCNN model"):
            resolve_model_spec(model="INVALID")
        with self.assertRaisesRegex(ValueError, "Model mismatch"):
            resolve_model_spec(MODEL_PATHS["R8F64"], model="R16F96")

    def test_public_filter_and_engine_fail_fast_before_cuda(self):
        valid_clip = vs.core.std.BlankClip(width=1280, height=720, format=vs.YUV420P8)

        def fail_cuda(*args, **kwargs):
            self.fail("CUDA was touched before validating inputs and weights")

        with mock.patch.object(torch.cuda, "current_device", side_effect=fail_cuda), \
                mock.patch.object(torch.cuda, "Stream", side_effect=fail_cuda):
            with self.assertRaisesRegex(vs.Error, "Unsupported ArtCNN model"):
                artcnn_qhd(valid_clip, model="INVALID")
            with self.assertRaises(FileNotFoundError):
                artcnn_qhd(valid_clip, model_path="nonexistent_artcnn_model.onnx")
            with self.assertRaisesRegex(ValueError, "Model mismatch"):
                artcnn_qhd(valid_clip, model_path=MODEL_PATHS["C4F32"], model="R8F64")
            with self.assertRaisesRegex(ValueError, "Model mismatch"):
                artcnn_qhd(valid_clip, model_path=MODEL_PATHS["C4F32_DS"], model="C4F32")
            with self.assertRaisesRegex(ValueError, "Unsupported ArtCNN ONNX weights"):
                artcnn_qhd(valid_clip, model_path=Path(__file__))
            with self.assertRaisesRegex(ValueError, "group_blocks"):
                Engine(MODEL_PATHS["R16F96"], 1080, 1920, group_blocks=3)
            with self.assertRaisesRegex(ValueError, "swizzle"):
                Engine(MODEL_PATHS["R16F96"], 1080, 1920, swizzle=9)

    def test_lazy_native_graph_recovers_after_failed_warmup_and_capture(self):
        e = object.__new__(Engine)
        e.height = 1080
        e.width = 1920
        e.device = torch.device("cpu")
        e.native = None
        e.native_graph = None

        sync_calls = 0

        class FakeStream:
            def __init__(self, name):
                self.name = name

            def synchronize(self):
                nonlocal sync_calls
                sync_calls += 1

        owner_stream = FakeStream("owner")
        capture_stream = FakeStream("capture")
        active = {"stream": owner_stream}
        e.stream = owner_stream

        def fake_current_stream(device=None):
            return active["stream"]

        def fake_set_stream(stream):
            active["stream"] = stream

        stage = {"mode": "fail_warmup"}
        forward_calls = 0

        def flaky_forward():
            nonlocal forward_calls
            forward_calls += 1
            if stage["mode"] == "fail_warmup":
                raise RuntimeError("transient warmup failure")

        e._forward_native = flaky_forward

        class FakeGraph:
            def replay(self):
                pass

        # Mirror PyTorch 2.10's torch.cuda.graph stream-switch ordering: switches to capture_stream
        # before capture_begin() and leaves it switched if capture_begin() or capture_end() raises.
        class StreamSwitchingGraphCtx:
            def __init__(self, cuda_graph):
                self.cuda_graph = cuda_graph

            def __enter__(self):
                active["stream"] = capture_stream
                if stage["mode"] == "fail_capture_begin":
                    raise RuntimeError("injected capture_begin failure")
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                if stage["mode"] == "fail_capture_end":
                    raise RuntimeError("injected capture_end failure")
                active["stream"] = owner_stream
                return False

        drain_calls = 0

        def fake_drain(device, stream):
            nonlocal drain_calls
            drain_calls += 1
            stream.synchronize()

        with mock.patch.object(torch, "empty", return_value=object()), \
                mock.patch.object(torch.cuda, "CUDAGraph", FakeGraph), \
                mock.patch.object(torch.cuda, "graph", StreamSwitchingGraphCtx), \
                mock.patch.object(torch.cuda, "current_stream", side_effect=fake_current_stream), \
                mock.patch.object(torch.cuda, "set_stream", side_effect=fake_set_stream), \
                mock.patch("Inferencer.qhd.engine._drain_capture_error", side_effect=fake_drain):
            for mode, pattern in (
                ("fail_warmup", "transient warmup failure"),
                ("fail_capture_begin", "injected capture_begin failure"),
                ("fail_capture_end", "injected capture_end failure"),
            ):
                stage["mode"] = mode
                with self.assertRaisesRegex(RuntimeError, pattern):
                    e._ensure_native_graph()
                self.assertIsNone(e.native_graph)
                self.assertIsNone(e.native)
                # Owner stream must be restored even when torch.cuda.graph exits early.
                self.assertIs(active["stream"], owner_stream)

            self.assertEqual(drain_calls, 3)

            # Immediate retry succeeds without any caller-side stream reset.
            stage["mode"] = "ok"
            e._ensure_native_graph()
            self.assertIsInstance(e.native_graph, FakeGraph)
            self.assertIsNotNone(e.native)
            self.assertIs(active["stream"], owner_stream)
            self.assertGreaterEqual(sync_calls, 4)

    def test_luma_transfer_close_preserves_failed_handle_and_allows_retry(self):
        lt = object.__new__(LumaTransfer)
        lt._lock = threading.Lock()
        lt._h_in, lt._dp_in = 101, 201
        lt._h_out, lt._dp_out = 102, 202
        lt._h_params, lt._dp_params = 103, 203
        lt.graph = object()

        freed = []
        fail_once = {"102": True}

        class FakeLib:
            def luma_free_pinned(self, ptr):
                freed.append(ptr)
                if ptr == 102 and fail_once["102"]:
                    fail_once["102"] = False
                    return 700
                return 0

        class FakeEngine:
            lib = FakeLib()

        lt.engine = FakeEngine()

        with self.assertRaisesRegex(RuntimeError, "luma_free_pinned failed.*700"):
            lt.close()
        self.assertIsNone(lt._h_in)
        self.assertEqual(lt._h_out, 102)
        self.assertIsNone(lt._h_params)

        # Retry frees the preserved handle cleanly and is idempotent afterward.
        lt.close()
        self.assertIsNone(lt._h_out)
        lt.close()
        self.assertEqual(freed, [101, 102, 103, 102])

        # Calling a closed transfer fails cleanly before staging.
        lt.bits = 8
        lt.dtype = np.dtype("uint8")
        lt._itemsize = 1
        lt._in_shape = (2, 2)
        lt._out_shape = (4, 4)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            lt(np.zeros((2, 2), dtype=np.uint8), np.zeros((4, 4), dtype=np.uint8), 0, 255)


if __name__ == "__main__":
    unittest.main()
