#!/usr/bin/env python
"""Build synced source-video + BEV comparison clips for the project page.

    python scripts/make_cmot_web.py
    python scripts/make_cmot_web.py --ids 0001 --height 600 --crf 24

For each CMOT sequence, the left panel is the original camera video and the
right panel is the metric BEV replay GIF produced by ``scripts/cmot_bev.py``.
The source video is frozen on its last frame while the robot finishes its route,
so both panels have the same duration. Outputs go to ``docs/static/videos/``
and poster frames to ``docs/static/images/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_IDS = ("0001", "0059", "0061")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _probe(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate:format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": stream["r_frame_rate"],
        "duration": float(data["format"]["duration"]),
    }


def _build(seq_id: str, out_dir: Path, image_dir: Path, height: int, crf: int) -> Path:
    source = ROOT / "data/raw/cmot/videos/test" / f"{seq_id}.mp4"
    bev_gif = ROOT / "figures" / f"cmot_{seq_id}_bev.gif"
    if not source.is_file():
        raise SystemExit(f"missing source video: {source}")
    if not bev_gif.is_file():
        raise SystemExit(f"missing BEV replay: {bev_gif} (run scripts/cmot_bev.py first)")

    source_info = _probe(source)
    bev_info = _probe(bev_gif)
    source_duration = source_info["duration"]
    bev_duration = bev_info["duration"]
    extra = max(0.0, bev_duration - source_duration)
    total = max(source_duration, bev_duration)

    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"cmot_{seq_id}_compare.mp4"

    label = (
        f"drawtext=fontfile={FONT}:text='Source video':x=14:y=14:"
        "fontsize=24:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"
    )
    frozen = (
        f"drawtext=fontfile={FONT}:text='source frozen':x=14:y=h-44:"
        "fontsize=20:fontcolor=0xffd166:box=1:boxcolor=black@0.55:boxborderw=6:"
        f"enable='gte(t,{source_duration:.3f})'"
    )
    bev_label = (
        f"drawtext=fontfile={FONT}:text='BEV replay':x=14:y=14:"
        "fontsize=24:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"
    )

    filter_complex = (
        f"[0:v]fps=25,tpad=stop_mode=clone:stop_duration={extra:.3f},"
        f"scale=-2:{height},pad=iw+6:ih:0:0:color=0x202020,"
        f"{label},{frozen}[src];"
        f"[1:v]fps=25,scale=-2:{height},"
        f"{bev_label}[bev];"
        "[src][bev]hstack=inputs=2[v]"
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(source),
            "-ignore_loop", "1", "-i", str(bev_gif),
            "-filter_complex", filter_complex,
            "-map", "[v]",
            "-t", f"{total:.3f}",
            "-r", "25",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(output),
        ],
        check=True,
    )

    poster = image_dir / f"cmot_{seq_id}_poster.jpg"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(output), "-frames:v", "1", "-q:v", "3", str(poster),
        ],
        check=True,
    )

    print(
        f"{seq_id}: {total:.1f}s  {output.stat().st_size / 1e6:.1f} MB  "
        f"(source {source_duration:.1f}s + {extra:.1f}s frozen)"
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", default=list(DEFAULT_IDS))
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--crf", type=int, default=26)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "docs/static/videos"
    )
    parser.add_argument(
        "--images", type=Path, default=ROOT / "docs/static/images"
    )
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise SystemExit("ffmpeg and ffprobe are required")

    for seq_id in args.ids:
        _build(seq_id, args.out, args.images, args.height, args.crf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
