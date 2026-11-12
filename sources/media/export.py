"""Validate captured PNG frames and export a reviewed MP4 with FFmpeg."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from .data import sha256

SCHEMA = "ephys-atlas-capture-v1"
CODEC = "libx264"
PIX_FMT = "yuv420p"
CRF = 18
COLOR = {
    "color_range": "tv",
    "color_space": "bt709",
    "color_transfer": "bt709",
    "color_primaries": "bt709",
}


def _capture(capture_dir: Path):
    manifest_path = capture_dir / "capture.json"
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read capture manifest: {exc}") from exc

    required = {
        "schema_version",
        "fps",
        "width",
        "height",
        "frame_count",
        "frames",
        "status",
    }
    if not isinstance(manifest, dict) or not required <= manifest.keys():
        raise ValueError("capture manifest is missing required fields")
    if manifest["schema_version"] != SCHEMA:
        raise ValueError("unsupported capture manifest schema")
    for field in ("fps", "width", "height", "frame_count"):
        value = manifest[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if manifest["width"] % 2 or manifest["height"] % 2:
        raise ValueError("H.264 yuv420p export requires even frame dimensions")
    if manifest["status"] not in ("preview", "production"):
        raise ValueError("capture status must be preview or production")
    if "plan_sha256" in manifest:
        plan_path = capture_dir / "plan.json"
        if not plan_path.is_file() or sha256(plan_path) != manifest["plan_sha256"]:
            raise ValueError("capture plan is missing or has changed")
    frames = manifest["frames"]
    count = manifest["frame_count"]
    if not isinstance(frames, list) or len(frames) != count:
        raise ValueError("frame manifest count does not match frame_count")

    frame_dir = (capture_dir / "frames").resolve()
    if not frame_dir.is_dir():
        raise ValueError("capture frames directory is missing")
    expected_names = {f"{i:06d}.png" for i in range(count)}
    actual_names = {path.name for path in frame_dir.glob("*.png")}
    if actual_names != expected_names:
        raise ValueError("PNG sequence must contain exactly the numbered frames")

    paths = []
    from PIL import Image

    for index, record in enumerate(frames):
        if not isinstance(record, dict):
            raise ValueError("each frame entry must be an object")
        expected = f"frames/{index:06d}.png"
        if (
            type(record.get("index")) is not int
            or record["index"] != index
            or record.get("path") != expected
        ):
            raise ValueError("frames must have contiguous indexes and numbered paths")
        digest = record.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"frame {index} has an invalid SHA256")
        path = (capture_dir / expected).resolve()
        if not path.is_relative_to(capture_dir.resolve()):
            raise ValueError("frame path escapes capture directory")
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"frame {index} is missing or has changed")
        try:
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise ValueError("frame bytes are not PNG")
                image.verify()
            with Image.open(path) as image:
                size = image.size
        except Exception as exc:
            raise ValueError(f"frame {index} is not a valid PNG: {exc}") from exc
        if size != (manifest["width"], manifest["height"]):
            raise ValueError(f"frame {index} dimensions do not match manifest")
        paths.append(path)
    return manifest, hashlib.sha256(raw).hexdigest(), paths


def _ffmpeg_command(executable, manifest, frame_dir, temporary, crf=CRF):
    return [
        executable,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(manifest["fps"]),
        "-start_number",
        "0",
        "-i",
        str(frame_dir / "%06d.png"),
        "-frames:v",
        str(manifest["frame_count"]),
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-c:v",
        CODEC,
        "-pix_fmt",
        PIX_FMT,
        "-crf",
        str(crf),
        "-preset",
        "slow",
        "-threads",
        "4",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(temporary),
    ]


def _probe(executable, path, manifest):
    command = [
        executable,
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate,duration,nb_read_frames,color_range,color_space,color_transfer,color_primaries",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")
    try:
        streams = json.loads(result.stdout)["streams"]
        stream = streams[0]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("ffprobe returned no readable video stream") from exc

    checks = {
        "codec_name": "h264",
        "pix_fmt": PIX_FMT,
        "width": manifest["width"],
        "height": manifest["height"],
        "avg_frame_rate": f"{manifest['fps']}/1",
        "nb_read_frames": str(manifest["frame_count"]),
        **COLOR,
    }
    for key, expected in checks.items():
        if stream.get(key) != expected:
            raise RuntimeError(
                f"ffprobe {key}={stream.get(key)!r}, expected {expected!r}"
            )
    try:
        duration = float(stream["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("ffprobe did not report stream duration") from exc
    expected_duration = manifest["frame_count"] / manifest["fps"]
    if (
        not math.isfinite(duration)
        or abs(duration - expected_duration) > 1 / manifest["fps"]
    ):
        raise RuntimeError(
            f"ffprobe duration {duration} differs from {expected_duration} seconds"
        )
    return {
        "stream": checks | {"duration": duration},
        "duration_tolerance_s": 1 / manifest["fps"],
    }


def _write_json_exclusive(path, payload):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def export_video(capture_directory, output, *, crf=CRF):
    """Export a verified PNG sequence; write MP4 and adjacent ``.mp4.json`` receipt."""
    if type(crf) is not int or not 0 <= crf <= 51:
        raise ValueError("CRF must be an integer from 0 to 51")
    capture_dir = Path(capture_directory).resolve()
    output = Path(output).resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("output path must end in .mp4")
    receipt_path = output.with_suffix(output.suffix + ".json")
    if output.exists() or receipt_path.exists():
        raise FileExistsError("output video or receipt already exists")
    manifest, manifest_hash, _ = _capture(capture_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise FileNotFoundError("both ffmpeg and ffprobe must be on PATH")

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output.stem}.", suffix=".mp4", dir=output.parent
    )
    os.close(fd)
    temporary = Path(temp_name)
    receipt_published = False
    video_published = False
    try:
        command = _ffmpeg_command(
            ffmpeg, manifest, capture_dir / "frames", temporary, crf
        )
        try:
            result = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
        except OSError as exc:
            raise RuntimeError(f"could not run ffmpeg: {exc}") from exc
        if result.returncode:
            raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("ffmpeg produced no video output")
        validation = _probe(ffprobe, temporary, manifest)
        video_hash = sha256(temporary)
        receipt = {
            "schema_version": "ephys-atlas-video-export-v1",
            "status": manifest["status"],
            "capture_manifest_sha256": manifest_hash,
            "capture_context": {
                key: value for key, value in manifest.items() if key != "frames"
            },
            "output": output.name,
            "output_sha256": video_hash,
            "settings": {
                "fps": manifest["fps"],
                "width": manifest["width"],
                "height": manifest["height"],
                "frame_count": manifest["frame_count"],
                "codec": CODEC,
                "pixel_format": PIX_FMT,
                "crf": crf,
                "preset": "slow",
                **COLOR,
                "rgb_input_range": "full",
                "yuv_output_range": "limited",
            },
            "checks": {
                "capture_manifest": "passed",
                "frame_hashes": "passed",
                "frame_dimensions": "passed",
                "ffprobe": validation,
                "encoded_rgb_values_byte_identical": False,
            },
        }
        # Hard links provide exclusive publication: a concurrent exporter cannot overwrite.
        os.link(temporary, output)
        video_published = True
        _write_json_exclusive(receipt_path, receipt)
        receipt_published = True
    except BaseException:
        if video_published:
            output.unlink(missing_ok=True)
        if receipt_published:
            receipt_path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)
    return receipt_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--crf", type=int, default=CRF)
    args = parser.parse_args(argv)
    try:
        receipt = export_video(args.capture_directory, args.output, crf=args.crf)
    except (ValueError, FileExistsError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    print(receipt)


if __name__ == "__main__":
    main()
