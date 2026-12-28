#!/usr/bin/env python3
"""Telegram Bot 群媒体采集器（纯 Python 标准库，零外部依赖）。

用法:
  export TELEGRAM_BOT_TOKEN="<your_bot_token>"
  export TELEGRAM_ALLOWED_CHATS="-1001234567890"   # 可选，逗号分隔的群/会话 ID 白名单
  python3 collectors/telegram_bot.py --dst ./incoming --state-file ./data/.tg_offset

说明:
- 将 Bot 拉进家庭群/活动群并关闭 BotFather Privacy Mode，即可自动监听并下载最高清原图与视频。
- 下载文件按消息时间写入 <dst>/<YYYY-MM-DD>/，先写隐藏 .part 临时文件再原子重命名。
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import urlopen

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def _api_json(token, method, params=None, timeout=45):
    url = "https://api.telegram.org/bot%s/%s" % (token, method)
    if params:
        url += "?" + urlencode(params)
    with urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(token, file_path, dst_path):
    url = "https://api.telegram.org/file/bot%s/%s" % (token, file_path.lstrip("/"))
    parent = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, ".%s.part" % os.path.basename(dst_path))
    with urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dst_path)


def extract_media_from_update(upd, allowed_chats=None):
    """从 Telegram update 中提取可下载媒体信息列表: (file_id, unique_id, ext, msg_ts)。"""
    msg = upd.get("message") or upd.get("channel_post")
    if not msg:
        return []
    chat_id = str((msg.get("chat") or {}).get("id", ""))
    if allowed_chats and chat_id not in allowed_chats:
        return []
    msg_ts = int(msg.get("date") or time.time())
    out = []

    photos = msg.get("photo")
    if photos and isinstance(photos, list):
        best = max(photos, key=lambda p: (int(p.get("file_size") or 0), int(p.get("width") or 0)))
        out.append((best["file_id"], best.get("file_unique_id") or best["file_id"][-12:], ".jpg", msg_ts))

    video = msg.get("video")
    if video and video.get("file_id"):
        fname = video.get("file_name") or ""
        ext = os.path.splitext(fname)[1].lower()
        if ext not in VIDEO_EXTS:
            ext = ".mp4"
        out.append((video["file_id"], video.get("file_unique_id") or video["file_id"][-12:], ext, msg_ts))

    doc = msg.get("document")
    if doc and doc.get("file_id"):
        fname = doc.get("file_name") or ""
        ext = os.path.splitext(fname)[1].lower()
        mime = (doc.get("mime_type") or "").lower()
        if ext in IMAGE_EXTS or ext in VIDEO_EXTS:
            out.append((doc["file_id"], doc.get("file_unique_id") or doc["file_id"][-12:], ext, msg_ts))
        elif mime.startswith("image/jpeg"):
            out.append((doc["file_id"], doc.get("file_unique_id") or doc["file_id"][-12:], ".jpg", msg_ts))
        elif mime.startswith("image/png"):
            out.append((doc["file_id"], doc.get("file_unique_id") or doc["file_id"][-12:], ".png", msg_ts))
        elif mime.startswith("video/mp4"):
            out.append((doc["file_id"], doc.get("file_unique_id") or doc["file_id"][-12:], ".mp4", msg_ts))
    return out


def _read_offset(path):
    if not path or not os.path.exists(path):
        return 0
    try:
        return int(open(path, "r", encoding="utf-8").read().strip() or "0")
    except ValueError:
        return 0


def _write_offset(path, offset):
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(int(offset)))
    os.replace(tmp, path)


def run_poll(token, dst, state_file=None, allowed_chats=None, poll_timeout=30):
    dst = os.path.abspath(os.path.expanduser(dst))
    os.makedirs(dst, exist_ok=True)
    offset = _read_offset(state_file)
    print("[telegram] 启动采集监听 -> %s（offset=%d）" % (dst, offset), flush=True)
    while True:
        try:
            params = {"timeout": poll_timeout, "offset": offset}
            resp = _api_json(token, "getUpdates", params, timeout=poll_timeout + 15)
            if not resp.get("ok"):
                time.sleep(5)
                continue
            for upd in resp.get("result") or []:
                uid = int(upd.get("update_id") or 0)
                media_items = extract_media_from_update(upd, allowed_chats=allowed_chats)
                for file_id, uniq, ext, ts in media_items:
                    date = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
                    dest = os.path.join(dst, date, "tg_%s_%s%s" % (date, uniq, ext))
                    if os.path.exists(dest):
                        continue
                    finfo = _api_json(token, "getFile", {"file_id": file_id}, timeout=20)
                    fpath = (finfo.get("result") or {}).get("file_path")
                    if not fpath:
                        continue
                    _download_file(token, fpath, dest)
                    try:
                        os.utime(dest, (ts, ts))
                    except OSError:
                        pass
                    print("[telegram] 已下载 %s" % dest, flush=True)
                if uid >= offset:
                    offset = uid + 1
                    _write_offset(state_file, offset)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print("[telegram] 轮询异常: %s" % e, flush=True)
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description="Telegram Bot 群媒体采集器")
    ap.add_argument("--dst", default="./incoming", help="媒体落盘目录")
    ap.add_argument("--state-file", default="./data/.tg_offset", help="offset 状态文件路径")
    ap.add_argument("--allowed-chats", default=os.environ.get("TELEGRAM_ALLOWED_CHATS", ""),
                    help="允许的群/会话 ID，逗号分隔（留空则不限制）")
    ap.add_argument("--timeout", type=int, default=30, help="long-polling 超时秒数")
    args = ap.parse_args()

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("请先设置环境变量 TELEGRAM_BOT_TOKEN", file=sys.stderr)
        sys.exit(1)
    allowed = {x.strip() for x in args.allowed_chats.split(",") if x.strip()} or None
    run_poll(token, args.dst, state_file=args.state_file, allowed_chats=allowed, poll_timeout=args.timeout)


if __name__ == "__main__":
    main()
