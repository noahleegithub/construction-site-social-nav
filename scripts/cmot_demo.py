#!/usr/bin/env python
"""Render a real-world CMOT clip as an annotated social-navigation demo.

    python scripts/cmot_demo.py --sequence 0022
    python scripts/cmot_demo.py --sequence 0096 --max-seconds 12

The CMOT videos and MOT annotations are downloaded by
``scripts/download_cmot.py``. This script draws the tracked workers, materials,
and machines on the video, writes an animated GIF, and plots the image-plane
tracks next to it. It is a real-world analogue of the synthetic worksite demos,
not a BEV conversion: the annotations are bounding boxes, so the paths are
shown in the camera frame.

The 29 fps sequences (e.g. ``0028``) are transcoded to 25 fps by the Aliyun
preview, so annotations are matched by timestamp rather than by frame index.
"""

from __future__ import annotations

import argparse
import configparser
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

CLASS_NAMES = {
    1: "people-helmet",
    2: "people-no-helmet",
    3: "PC",
    4: "PC-truck",
    5: "dump-truck",
    6: "mixer",
    7: "excavator",
    8: "wheel-loader",
    9: "dozer",
    10: "roller",
}
CLASS_COLORS = {
    1: "#e74c3c",
    2: "#e67e22",
    3: "#95a5a6",
    4: "#3498db",
    5: "#2ecc71",
    6: "#f1c40f",
    7: "#9b59b6",
    8: "#1abc9c",
    9: "#34495e",
    10: "#d35400",
}


def read_seqinfo(path: Path) -> dict:
    parser = configparser.ConfigParser()
    parser.read(path)
    seq = parser["Sequence"]
    return {
        "name": seq["name"],
        "fps": float(seq["frameRate"]),
        "frames": int(seq["seqLength"]),
        "width": int(seq["imWidth"]),
        "height": int(seq["imHeight"]),
    }


def read_gt(path: Path) -> dict[int, list[dict]]:
    """Group MOT rows (frame, id, x, y, w, h, conf, class, visibility) by frame."""
    by_frame: dict[int, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = [float(value) for value in line.split(",")]
        frame, track_id, x, y, w, h, conf, class_id, visibility = parts
        by_frame.setdefault(int(frame), []).append(
            {
                "id": int(track_id),
                "box": (x, y, w, h),
                "class": int(class_id),
                "conf": conf,
                "visibility": visibility,
            }
        )
    return by_frame


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_annotation(image: Image.Image, rows: list[dict]) -> Image.Image:
    draw = ImageDraw.Draw(image)
    scale = max(1, image.width // 500)
    font = _font(max(12, image.width // 55))
    for row in rows:
        x, y, w, h = row["box"]
        class_id = row["class"]
        color = CLASS_COLORS.get(class_id, "#ffffff")
        draw.rectangle((x, y, x + w, y + h), outline=color, width=scale * 2)
        label = f"{CLASS_NAMES.get(class_id, class_id)} #{row['id']}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        pad = max(2, scale * 2)
        text_origin = (x + pad, max(0, y - (bottom - top) - pad * 2))
        draw.rectangle(
            (
                text_origin[0] - pad,
                text_origin[1] - pad,
                text_origin[0] + (right - left) + pad,
                text_origin[1] + (bottom - top) + pad,
            ),
            fill=color,
        )
        draw.text(text_origin, label, font=font, fill="black")
    return image


def extract_frames(video: Path, fps: float, out_dir: Path, max_seconds: float) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-t",
            f"{max_seconds:g}",
            "-vf",
            f"fps={fps:g}",
            "-start_number",
            "0",
            str(out_dir / "%05d.png"),
        ],
        check=True,
    )
    return sorted(out_dir.glob("*.png"))


def draw_frames(
    frames: list[Path],
    annotate_dir: Path,
    gt: dict[int, list[dict]],
    source_fps: float,
    sample_fps: float,
    max_width: int,
) -> list[Path]:
    annotate_dir.mkdir(parents=True, exist_ok=True)
    drawn: list[Path] = []
    for index, frame_path in enumerate(frames):
        source = Image.open(frame_path).convert("RGB")
        source_width = source.width
        image = source
        if image.width > max_width:
            height = round(image.height * max_width / image.width)
            image = image.resize((max_width, height), Image.LANCZOS)
        # Annotations are in source pixels; scale them with the resized frame.
        scale = image.width / source_width
        time_s = index / sample_fps
        source_frame = int(round(time_s * source_fps)) + 1
        rows = [
            {
                **row,
                "box": tuple(value * scale for value in row["box"]),
            }
            for row in gt.get(source_frame, [])
        ]
        drawn_path = annotate_dir / frame_path.name
        _draw_annotation(image, rows).save(drawn_path)
        drawn.append(drawn_path)
    return drawn


def make_gif(frames: list[Path], fps: float, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            f"{fps:g}",
            "-i",
            str(frames[0].parent / "%05d.png"),
            "-vf",
            "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
            "-loop",
            "0",
            str(out),
        ],
        check=True,
    )


def plot_tracks(
    video: Path,
    gt: dict[int, list[dict]],
    seq: dict,
    out: Path,
    max_seconds: float,
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = _first_frame(video)
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    ax.imshow(frame)
    colors = plt.get_cmap("tab10")
    ids = sorted({row["id"] for rows in gt.values() for row in rows})
    for i, track_id in enumerate(ids):
        points = []
        class_id = None
        for source_frame in sorted(gt):
            if (source_frame - 1) / seq["fps"] > max_seconds:
                break
            for row in gt[source_frame]:
                if row["id"] == track_id:
                    x, y, w, h = row["box"]
                    points.append((x + w / 2, y + h))
                    class_id = row["class"]
        if not points:
            continue
        xs, ys = zip(*points)
        label = f"{CLASS_NAMES.get(class_id, class_id)} #{track_id}"
        ax.plot(xs, ys, color=colors(i % 10), linewidth=2.0, label=label)
        ax.scatter(xs[0], ys[0], color=colors(i % 10), marker="o", s=18)
        ax.scatter(xs[-1], ys[-1], color=colors(i % 10), marker="x", s=30)
    ax.set_xlim(0, seq["width"])
    ax.set_ylim(seq["height"], 0)
    ax.set_aspect("equal")
    ax.set_xlabel("image x [px]")
    ax.set_ylabel("image y [px]")
    ax.set_title(
        f"CMOT {seq['name']} — real construction-site tracks "
        f"({seq['fps']:g} fps, image plane)"
    )
    if ids:
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _first_frame(video: Path) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        path = Path(handle.name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video),
                "-frames:v",
                "1",
                str(path),
            ],
            check=True,
        )
        return Image.open(path).convert("RGB")
    finally:
        path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--sequence", default="0022", help="CMOT sequence id")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/cmot"),
        help="CMOT root (default: data/raw/cmot)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("figures"),
        help="output directory (default: figures/)",
    )
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=6.0, help="GIF frame rate")
    parser.add_argument("--max-width", type=int, default=960)
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required")

    seq_dir = args.data / "annotations" / f"CMOT-{args.split}" / args.sequence
    video = args.data / "videos" / args.split / f"{args.sequence}.mp4"
    if not video.is_file() or not seq_dir.is_dir():
        raise SystemExit(
            f"missing {video} or {seq_dir}; run scripts/download_cmot.py first"
        )

    seq = read_seqinfo(seq_dir / "seqinfo.ini")
    gt = read_gt(seq_dir / "gt.txt")
    duration = min(args.max_seconds, seq["frames"] / seq["fps"])
    print(
        f"{args.sequence}: {seq['width']}x{seq['height']}, {seq['fps']:g} fps, "
        f"{seq['frames']} frames, using {duration:.1f}s"
    )

    with tempfile.TemporaryDirectory(prefix="cmot_demo_") as tmp:
        tmp_path = Path(tmp)
        frames = extract_frames(video, args.fps, tmp_path / "raw", duration)
        drawn = draw_frames(
            frames, tmp_path / "drawn", gt, seq["fps"], args.fps, args.max_width
        )
        gif = args.out_dir / f"cmot_{args.sequence}.gif"
        make_gif(drawn, args.fps, gif)
        print(f"wrote {gif}")

    png = args.out_dir / f"cmot_{args.sequence}_tracks.png"
    plot_tracks(video, gt, seq, png, duration)
    print(f"wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
