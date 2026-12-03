"""CPU checks for the VapourSynth adapter with a reusable mock engine output."""

import unittest

import numpy as np
import torch
import vapoursynth as vs

from .vs_filter import _build_filter, _luma_codes, artcnn_qhd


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
        static_output = torch.zeros((1440, 2560), dtype=torch.float32)
        static_output[0, 5:7] = torch.tensor([-0.25, 1.25])

        def mock_run(luma):
            self.assertEqual(luma.shape, (height, width))
            self.assertEqual(luma.dtype, torch.float32)
            self.assertEqual(luma.device.type, "cpu")
            self.assertTrue(luma.is_contiguous())
            torch.testing.assert_close(luma[0, :4], torch.tensor([0., 0., 1., 1.]))
            static_output[0, :5].copy_(luma[0, :5])
            return static_output

        result = _build_filter(source, mock_run, torch.device("cpu"))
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

        def mock_run(luma):
            self.fail("Interlaced frame reached the engine")

        result = _build_filter(clip, mock_run, torch.device("cpu"))
        with self.assertRaisesRegex(vs.Error, "progressive frames"):
            result.get_frame(0)


if __name__ == "__main__":
    unittest.main()
