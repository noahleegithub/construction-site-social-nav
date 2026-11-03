#!/usr/bin/env python
"""Download the public CMOT videos and annotations.

    python scripts/download_cmot.py --splits val
    python scripts/download_cmot.py --splits val --out data/raw/cmot
    python scripts/download_cmot.py --list

The CMOT authors share the 100 videos through an Alibaba Cloud Drive
(``alipan.com``) link. The share has no password. Direct file downloads need a
logged-in account, but the *video preview* endpoint is anonymous and, at the
``FHD`` template, is re-encoded at the source resolution. This script uses that
endpoint, stitches the HLS segments, and remuxes them with ``ffmpeg``.

The annotations are public on GitHub:
<https://github.com/XZ-YAN/CMOT-Dataset>. They use MOTChallenge ``gt.txt``
format and a ``seqinfo.ini`` with the source resolution and frame rate.

Raw data is written under ``data/raw/cmot`` (git-ignored). A ``manifest.json``
records the share id, template, source size, output size, SHA-256, and
resolution for each video, so re-runs can skip completed files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

SHARE_ID = "bJnzTju4Ra8"
SHARE_URL = f"https://www.alipan.com/s/{SHARE_ID}"
API = "https://api.alipan.com"
GITHUB_TARBALL = (
    "https://codeload.github.com/XZ-YAN/CMOT-Dataset/tar.gz/refs/heads/main"
)
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TEMPLATES = ("FHD", "HD", "SD")
SPLITS = ("train", "val", "test")


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "Referer": SHARE_URL,
        "Origin": "https://www.alipan.com",
        "x-canary": "client=web,app=share,version=v2.3.1",
    }
    headers.update(extra or {})
    return headers


def _post(
    path: str,
    payload: dict,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> dict:
    """POST JSON to the share API, with retries on transient failures."""
    data = json.dumps(payload).encode()
    last: Exception | None = None
    for attempt in range(4):
        request = urllib.request.Request(API + path, data=data, method="POST")
        for key, value in _headers(headers).items():
            request.add_header(key, value)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            # A missing template is a normal fallback, not a transient error.
            if exc.code in (400, 404):
                raise
            last = RuntimeError(f"HTTP {exc.code}: {body[:200]}")
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"request failed: {path}: {last}")


class Share:
    """Anonymous client for one Aliyun Drive share."""

    def __init__(self, share_id: str = SHARE_ID) -> None:
        self.share_id = share_id
        self.token = ""
        self._refresh_token()

    def _refresh_token(self) -> None:
        data = _post(
            "/v2/share_link/get_share_token",
            {"share_id": self.share_id, "share_pwd": ""},
        )
        self.token = data["share_token"]

    def post(self, path: str, payload: dict) -> dict:
        body = {"share_id": self.share_id, **payload}
        try:
            return _post(path, body, {"x-share-token": self.token})
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", "replace")
            if exc.code == 401 and "ShareLinkToken" in body_text:
                self._refresh_token()
                return _post(path, body, {"x-share-token": self.token})
            raise

    def root(self) -> dict:
        return _post(
            "/adrive/v2/share_link/get_share_by_anonymous",
            {"share_id": self.share_id},
        )

    def list_folder(self, parent_id: str) -> list[dict]:
        items: list[dict] = []
        marker = ""
        while True:
            payload = {
                "parent_file_id": parent_id,
                "limit": 100,
                "order_by": "name",
                "order_direction": "ASC",
            }
            if marker:
                payload["marker"] = marker
            data = self.post("/adrive/v2/file/list", payload)
            items.extend(data.get("items", []))
            marker = data.get("next_marker", "")
            if not marker:
                return items

    def _folder_id(self, parent_id: str, name: str) -> str:
        for item in self.list_folder(parent_id):
            if item["name"] == name and item["type"] == "folder":
                return item["file_id"]
        raise FileNotFoundError(f"share folder not found: {name}")

    def videos(self, split: str) -> list[dict]:
        # The share root *is* the ``videos`` folder; its children are the splits.
        split_id = self._folder_id(self.root()["file_infos"][0]["file_id"], split)
        return sorted(
            (item for item in self.list_folder(split_id) if item["name"].endswith(".mp4")),
            key=lambda item: item["name"],
        )

    def play_info(self, item: dict, template: str) -> dict:
        return self.post(
            "/adrive/v2/file/get_video_preview_play_info_by_share",
            {
                "drive_id": item["drive_id"],
                "file_id": item["file_id"],
                "category": "quick_video",
                "template_id": template,
                "get_preview_url": True,
            },
        )


def _get(url: str, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Referer": "https://www.alipan.com/"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _select_template(share: Share, item: dict) -> tuple[str, dict]:
    """Return the highest-quality finished preview and its play info."""
    last_error: Exception | None = None
    for template in TEMPLATES:
        try:
            info = share.play_info(item, template)
        except urllib.error.HTTPError:
            continue
        tasks = info.get("video_preview_play_info", {}).get(
            "live_transcoding_task_list", []
        )
        for task in tasks:
            if task.get("status") == "finished" and task.get("preview_url"):
                return template, info
        last_error = RuntimeError(f"{template} preview is {tasks and tasks[0].get('status')}")
    raise RuntimeError(f"no finished preview for {item['name']}: {last_error}")


def _download_video(share: Share, item: dict, out_dir: Path, force: bool) -> dict:
    """Download one video via HLS and return its manifest entry."""
    target = out_dir / item["name"]
    if target.is_file() and not force:
        print(f"  skip {item['name']} (exists)")
        return {}

    template, info = _select_template(share, item)
    task = next(
        task
        for task in info["video_preview_play_info"]["live_transcoding_task_list"]
        if task.get("status") == "finished" and task.get("preview_url")
    )
    playlist_url = task["preview_url"]
    playlist = _get(playlist_url).decode("utf-8", "replace")
    segments = [
        line.strip()
        for line in playlist.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not segments:
        raise RuntimeError(f"empty playlist for {item['name']}")

    base = playlist_url.rsplit("/", 1)[0] + "/"
    part = out_dir / (item["name"] + ".ts.part")
    total = 0
    with part.open("wb") as handle:
        for index, segment in enumerate(segments):
            payload = _get(urllib.parse.urljoin(base, segment))
            handle.write(payload)
            total += len(payload)
            print(
                f"  {item['name']} segment {index + 1}/{len(segments)} "
                f"({len(payload) / 1e6:.1f} MB)",
                flush=True,
            )

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to remux the downloaded stream")

    # ffmpeg infers the container from the extension, so the temporary output
    # must end in ``.mp4`` (``.part`` is not a recognised suffix).
    tmp = out_dir / (item["name"] + ".tmp.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(part),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(target)
    part.unlink(missing_ok=True)

    meta = info["video_preview_play_info"]["meta"]
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    entry = {
        "split": out_dir.name,
        "name": item["name"],
        "file_id": item["file_id"],
        "drive_id": item["drive_id"],
        "source_bytes": int(item.get("size") or 0),
        "template": template,
        "duration_s": meta.get("duration"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "segments": len(segments),
        "stream_bytes": total,
        "output_bytes": target.stat().st_size,
        "sha256": digest.hexdigest(),
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(
        f"  wrote {target.name} ({entry['output_bytes'] / 1e6:.1f} MB, "
        f"{entry['width']}x{entry['height']}, {template})"
    )
    return entry


def _download_annotations(out_dir: Path, splits: list[str], force: bool) -> None:
    """Fetch the public MOT annotations from the CMOT GitHub repository."""
    wanted = {f"annotations/CMOT-{split}/" for split in splits}
    wanted.add("annotations/seqmaps/")
    dest = out_dir / "annotations"
    expected = [dest / f"CMOT-{split}" for split in splits] + [dest / "seqmaps"]
    if all(path.is_dir() for path in expected) and not force:
        print(f"annotations: skip (exists: {dest})")
        return

    print("annotations: downloading GitHub tarball")
    payload = _get(GITHUB_TARBALL, timeout=120.0)
    tmp = out_dir / "annotations.tar.gz"
    tmp.write_bytes(payload)
    try:
        with tarfile.open(tmp) as archive:
            for member in archive.getmembers():
                path = member.name.split("/", 1)[-1]
                if not any(path.startswith(prefix) for prefix in wanted):
                    continue
                if not member.isfile():
                    continue
                target = dest / path.split("/", 1)[1]
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is not None:
                    target.write_bytes(source.read())
    finally:
        tmp.unlink(missing_ok=True)
    print(f"annotations: wrote {dest}")


def _write_manifest(path: Path, entries: dict[str, dict]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=["val"],
        help="video splits to download (default: val)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/cmot"),
        help="output root (default: data/raw/cmot)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download files that already exist",
    )
    parser.add_argument(
        "--no-annotations",
        action="store_true",
        help="skip the GitHub annotation download",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the share tree and exit",
    )
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        print("error: ffmpeg is not on PATH", file=sys.stderr)
        return 2

    share = Share()
    if args.list:
        for split in SPLITS:
            videos = share.videos(split)
            total = sum(int(item.get("size") or 0) for item in videos)
            print(f"{split}: {len(videos)} videos, {total / 1e9:.2f} GB")
            for item in videos:
                print(f"  {item['name']}  {int(item.get('size') or 0) / 1e6:6.1f} MB")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest: dict[str, dict] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for split in args.splits:
        videos = share.videos(split)
        print(f"\n{split}: {len(videos)} videos")
        out_dir = args.out / "videos" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in videos:
            key = f"{split}/{item['name']}"
            print(f"- {key}", flush=True)
            try:
                entry = _download_video(share, item, out_dir, args.force)
            except Exception as exc:  # keep going so one bad file does not stop the run
                print(f"  error: {exc}", file=sys.stderr)
                continue
            if entry:
                entry["split"] = split
                manifest[key] = entry
                _write_manifest(manifest_path, manifest)
            time.sleep(0.4)

    if not args.no_annotations:
        _download_annotations(args.out, args.splits, args.force)

    print(f"\nmanifest: {manifest_path}")
    print(f"videos:   {args.out / 'videos'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
