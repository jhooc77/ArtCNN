import os
import sys
from pathlib import Path


# Model selection: "R16F96" (default), "R8F64", "C4F32", "C4F32_DN", or "C4F32_DS".
# Override here, via ARTCNN_MODEL global, or via ARTCNN_MODEL environment variable.
MODEL = globals().get("ARTCNN_MODEL") or os.environ.get("ARTCNN_MODEL") or "R16F96"

# The DirectShow VapourSynth Filter supplies VpsFilterSource.
# PotPlayer's built-in host and standalone callers can supply video_in.
source = globals().get("VpsFilterSource")
if source is None:
    source = globals().get("video_in")
if source is None:
    raise RuntimeError("ArtCNN QHD needs the host's VpsFilterSource or a video_in clip.")

# Script hosts may evaluate the script without a usable __file__.
script = Path(globals().get("__file__") or "artcnn-qhd.vpy").resolve()
repo = next(
    (path for path in script.parents if (path / "Inferencer/qhd/vs_filter.py").is_file()),
    Path("C:/Playground/ArtCNN"),
)
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))

from Inferencer.qhd.vs_filter import artcnn_qhd


artcnn_qhd(source, model=MODEL).set_output()
