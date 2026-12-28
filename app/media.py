import glob
import os
import platform
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from shutil import which

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
HEIC_EXTS = {".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}

_FFMPEG = None
_HEIF_READY = None
_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_CREATION_RE = re.compile(r"creation_time\s*:\s*([0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9:\.\+\-Z]+)")


def _ensure_heif():
    global _HEIF_READY
    if _HEIF_READY is None:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            _HEIF_READY = True
        except Exception:
            _HEIF_READY = False
    return _HEIF_READY


def ffmpeg_bin():
    global _FFMPEG
    if _FFMPEG is None:
        path = which("ffmpeg")
        if not path:
            try:
                import imageio_ffmpeg
                path = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                path = None
        if not path:
            raise RuntimeError("找不到 ffmpeg：请安装 ffmpeg，或 pip install imageio-ffmpeg")
        _FFMPEG = path
    return _FFMPEG


def _read_via_pil(path):
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _read_heic(path):
    if _ensure_heif():
        try:
            return _read_via_pil(path), None
        except Exception as e:
            return None, "HEIC 解码失败: %s" % e

    if platform.system() == "Darwin" and os.path.exists("/usr/bin/sips"):
        with tempfile.TemporaryDirectory(prefix="heic_") as td:
            out_jpg = os.path.join(td, "conv.jpg")
            res = subprocess.run(
                ["/usr/bin/sips", "-s", "format", "jpeg", path, "--out", out_jpg],
                capture_output=True, text=True, timeout=30,
            )
            if res.returncode == 0 and os.path.exists(out_jpg):
                buf = np.fromfile(out_jpg, dtype=np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is not None:
                    return img, None
    return None, "不支持 HEIC（请安装 pillow-heif）"


def read_image_with_reason(path):
    ext = os.path.splitext(path)[1].lower()
    try:
        st = os.stat(path)
    except OSError as e:
        return None, "无法访问文件: %s" % e
    if st.st_size == 0:
        return None, "空文件(0B)"

    if ext in HEIC_EXTS:
        return _read_heic(path)

    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError as e:
        return None, "读取失败: %s" % e
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is not None:
        return img, None

    try:
        return _read_via_pil(path), None
    except Exception:
        return None, "无法解码图片"


def read_image(path):
    img, _err = read_image_with_reason(path)
    return img


def _valid_year(dt):
    return 2000 <= dt.year <= datetime.now().year + 1


def _parse_exif_date_str(val):
    if not val:
        return None
    s = str(val).strip().strip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s[:len(fmt) + 2].strip(), fmt)
            if _valid_year(dt):
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    m = re.match(r"^(\d{4})[:\-](\d{2})[:\-](\d{2})", s)
    if m:
        try:
            dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if _valid_year(dt):
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def _image_exif_date(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in HEIC_EXTS and not _ensure_heif():
        return None
    try:
        from PIL import Image

        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return None
            try:
                sub = exif.get_ifd(0x8769)
            except Exception:
                sub = {}
            for tag in (36867, 36868):
                d = _parse_exif_date_str(sub.get(tag) or exif.get(tag))
                if d:
                    return d
            return _parse_exif_date_str(exif.get(306))
    except Exception:
        return None


def probe_video_meta(path):
    """返回 (duration_sec, creation_date_yyyy_mm_dd)。"""
    ff = ffmpeg_bin()
    try:
        out = subprocess.run(
            [ff, "-hide_banner", "-i", path],
            capture_output=True, text=True, timeout=60,
        )
        stderr = out.stderr or ""
    except Exception:
        return None, None

    dur = None
    m = _DUR_RE.search(stderr)
    if m:
        h, mnt, s = m.groups()
        dur = int(h) * 3600 + int(mnt) * 60 + float(s)

    cdate = None
    cm = _CREATION_RE.search(stderr)
    if cm:
        raw = cm.group(1).strip()
        try:
            if raw.endswith("Z"):
                raw = raw[:-1] + "+00:00"
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is not None:
                dt = dt.astimezone()
            if _valid_year(dt):
                cdate = dt.strftime("%Y-%m-%d")
        except ValueError:
            pass
    return dur, cdate


def probe_duration(path):
    dur, _ = probe_video_meta(path)
    return dur


def get_media_date(path, fallback_mtime=None):
    """优先提取拍摄时间（图片 EXIF / 视频 creation_time），缺失时回退文件 mtime。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTS:
        d = _image_exif_date(path)
        if d:
            return d
    elif ext in VIDEO_EXTS:
        _, d = probe_video_meta(path)
        if d:
            return d
    ts = fallback_mtime if fallback_mtime is not None else os.path.getmtime(path)
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def _run_ffmpeg_extract(ff, path, pattern, eff_fps, max_frames, quality, max_width,
                        start_sec=None, duration_sec=None):
    cmd = [ff, "-v", "error", "-y"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", "%.3f" % start_sec])
    cmd.extend(["-i", path])
    if duration_sec is not None and duration_sec > 0:
        cmd.extend(["-t", "%.3f" % duration_sec])
    cmd.extend([
        "-vf", "fps=%f,scale=w='min(iw,%d)':h=-2" % (eff_fps, int(max_width)),
        "-frames:v", str(int(max_frames)),
        "-q:v", str(int(quality)),
        pattern,
    ])
    res = subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=1800,
    )
    if res.returncode != 0:
        err = " ".join((res.stderr or "").strip().splitlines()[-3:]).strip()
        raise RuntimeError("ffmpeg 抽帧失败: %s" % (err or ("exit=%d" % res.returncode)))


def extract_frames(path, out_dir, fps, max_frames, quality=3, max_width=1920):
    os.makedirs(out_dir, exist_ok=True)
    ff = ffmpeg_bin()
    dur = probe_duration(path)
    eff = float(fps)
    if dur and dur > 0:
        eff = min(eff, max_frames / dur)
        eff = max(eff, 1.0 / max(dur, 1.0))
    pattern = os.path.join(out_dir, "f_%05d.jpg")
    _run_ffmpeg_extract(ff, path, pattern, eff, max_frames, quality, max_width)
    return sorted(glob.glob(os.path.join(out_dir, "f_*.jpg")))


def iter_video_frame_chunks(path, out_dir, fps, max_frames, quality=3, max_width=1920, chunk_sec=60):
    """按时间分段抽帧产出路径列表，使长视频在前面命中时无需解码后续片段。"""
    os.makedirs(out_dir, exist_ok=True)
    ff = ffmpeg_bin()
    dur = probe_duration(path)
    eff = float(fps)
    if dur and dur > 0:
        eff = min(eff, max_frames / dur)
        eff = max(eff, 1.0 / max(dur, 1.0))

    chunk_sec = float(chunk_sec or 0)
    if not dur or dur <= 0 or chunk_sec <= 0 or dur <= chunk_sec * 1.2:
        pattern = os.path.join(out_dir, "f_%05d.jpg")
        _run_ffmpeg_extract(ff, path, pattern, eff, max_frames, quality, max_width)
        yield sorted(glob.glob(os.path.join(out_dir, "f_*.jpg")))
        return

    remaining = int(max_frames)
    start = 0.0
    idx = 0
    while start < dur and remaining > 0:
        seg_dur = min(chunk_sec, dur - start)
        seg_max = max(1, min(remaining, int(round(eff * seg_dur)) + 1))
        prefix = "c%03d_" % idx
        pattern = os.path.join(out_dir, prefix + "f_%05d.jpg")
        _run_ffmpeg_extract(
            ff, path, pattern, eff, seg_max, quality, max_width,
            start_sec=start, duration_sec=seg_dur,
        )
        batch = sorted(glob.glob(os.path.join(out_dir, prefix + "f_*.jpg")))
        if batch:
            yield batch
            remaining -= len(batch)
        start += seg_dur
        idx += 1
