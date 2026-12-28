#!/usr/bin/env python3
"""把某个目录（如钉钉缓存目录）里新增的图片/视频增量复制到 incoming/（支持本地/SMB 与免 SMB SSH 直推）。

用法:
  # 本地或已挂载 SMB
  python3 collectors/sync_dir.py <源目录> [--dst incoming] [--interval 60]
                                 [--stable-sec 5] [--min-size-kb 110] [--limit 0] [--resync]

  # SSH 免 SMB 管道直推到 NAS（支持分批断点续传与防重入锁）
  python3 collectors/sync_dir.py <源目录> --dst /path/to/incoming \
                                 --ssh-host <NAS_IP> --ssh-user "<SSH_USER>" \
                                 --ssh-key ~/.ssh/id_ed25519 --min-size-kb 110 \
                                 --batch-size 100 --lock-file /tmp/face_router_sync.lock

  # HTTP 免 SSH 直推到 Web 审核台（需在服务端配置 ingest.token）
  python3 collectors/sync_dir.py <源目录> --http-url http://<NAS_IP>:8765 \
                                 --http-token-file ~/.facesieve_ingest_token \
                                 --min-size-kb 110 --lock-file /tmp/facesieve_sync.lock

说明:
- 仅依赖 Python 标准库，可直接拷到采集端（Mac / Windows / Linux）独立运行。
- 只复制图片/视频扩展名；复制保留原 mtime，并通过隐藏临时文件/目录原子落盘，避免识别端读到半截文件。
- 子目录文件自动附带相对路径短哈希（原名_8位哈希.ext），避免不同子目录同名文件（如缩略图与原图）互相覆盖死循环。
- SSH 模式默认每 100 个文件分批传输，每批成功后立即写入 state_file，中断后可从断点续传。
- 维护 .sync_state.jsonl 记录已同步文件；后续即使清理 incoming/ 旧文件释放空间，也不会把历史缓存重复拷回（加 --resync 可强制全量重拷）。
"""
import argparse
import hashlib
import http.client
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from urllib.parse import urlencode, urlparse

try:
    import fcntl
except ImportError:
    fcntl = None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
DEFAULT_LOCAL_STATE = ".sync_state.jsonl"
DEFAULT_SSH_STATE = "~/.facesieve_sync_state.jsonl"


def _load_state(state_path):
    synced = set()
    if not os.path.exists(state_path):
        return synced
    with open(state_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                synced.add((r["rel"], r["size"], r["mtime_i"]))
            except (ValueError, KeyError):
                continue
    return synced


def _append_state(state_path, rel, size, mtime_i):
    parent = os.path.dirname(os.path.abspath(state_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    row = {"rel": rel, "size": size, "mtime_i": mtime_i}
    with open(state_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _append_state_batch(state_path, items):
    if not items:
        return
    parent = os.path.dirname(os.path.abspath(state_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(state_path, "a", encoding="utf-8") as f:
        for rel, size, mtime_i in items:
            row = {"rel": rel, "size": size, "mtime_i": mtime_i}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _dest_filename(rel_dir, name):
    if rel_dir in ("", "."):
        return name
    rel_key = rel_dir.replace("\\", "/") + "/" + name
    short_h = hashlib.sha1(rel_key.encode("utf-8")).hexdigest()[:8]
    stem, ext = os.path.splitext(name)
    return "%s_%s%s" % (stem, short_h, ext)


def _collect_candidates(src, synced, stable_sec=5.0, min_size_bytes=0, resync=False, limit=0):
    now = time.time()
    candidates = []
    skipped = 0
    unstable = 0
    for dirpath, dirs, files in os.walk(src):
        dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
        rel_dir = os.path.relpath(dirpath, src)
        for name in sorted(files):
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in IMAGE_EXTS and ext not in VIDEO_EXTS:
                continue
            p = os.path.join(dirpath, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_size == 0 or st.st_size < min_size_bytes:
                continue
            if stable_sec > 0 and (now - st.st_mtime) < stable_sec:
                unstable += 1
                continue

            rel_path = name if rel_dir in ("", ".") else (rel_dir.replace("\\", "/") + "/" + name)
            key = (rel_path, st.st_size, int(st.st_mtime))
            if not resync and key in synced:
                skipped += 1
                continue

            date = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")
            dest_name = _dest_filename(rel_dir, name)
            candidates.append((st.st_mtime, p, rel_path, key, date, dest_name, st.st_size))

    candidates.sort(key=lambda x: x[0], reverse=True)
    if limit and limit > 0:
        candidates = candidates[:int(limit)]
    return candidates, skipped, unstable


def _sync_local(candidates, dst, state_path, synced, resync=False):
    copied = 0
    skipped_existing = 0
    for _mtime, p, rel_path, key, date, dest_name, size in candidates:
        dest_dir = os.path.join(dst, date)
        dest = os.path.join(dest_dir, dest_name)
        if not resync and os.path.exists(dest) and os.path.getsize(dest) == size:
            _append_state(state_path, rel_path, key[1], key[2])
            synced.add(key)
            skipped_existing += 1
            continue

        os.makedirs(dest_dir, exist_ok=True)
        tmp_dest = os.path.join(dest_dir, ".%s.part" % dest_name)
        shutil.copy2(p, tmp_dest)
        os.replace(tmp_dest, dest)
        _append_state(state_path, rel_path, key[1], key[2])
        synced.add(key)
        copied += 1
    return copied, skipped_existing


def _push_ssh_batch(batch, dst, ssh_host, ssh_user=None, ssh_port=22, ssh_key=None):
    stage_name = ".stage_%d_%d" % (os.getpid(), int(time.time() * 1000))
    remote_dst_q = shlex.quote(dst)
    remote_stage_q = shlex.quote(stage_name)
    # 在远端隐藏目录解包后再原子 mv 到目标日期目录，确保 watch 进程绝不会读到半截文件
    remote_script = (
        "set -e; "
        "DST=%s; "
        "STAGE=\"$DST\"/%s; "
        "mkdir -p \"$STAGE\"; "
        "trap 'rm -rf \"$STAGE\"' EXIT; "
        "tar -xf - -C \"$STAGE\"; "
        "cd \"$STAGE\"; "
        "for d in */; do "
        "  [ -d \"$d\" ] || continue; "
        "  date_dir=\"${d%%/}\"; "
        "  mkdir -p \"$DST/$date_dir\"; "
        "  for f in \"$date_dir\"/*; do "
        "    [ -e \"$f\" ] || continue; "
        "    mv -f \"$f\" \"$DST/$f\"; "
        "  done; "
        "done"
    ) % (remote_dst_q, remote_stage_q)

    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-p", str(int(ssh_port))]
    if ssh_key:
        cmd.extend(["-i", os.path.expanduser(ssh_key), "-o", "IdentitiesOnly=yes"])
    if ssh_user:
        cmd.extend(["-l", ssh_user])
    cmd.extend([ssh_host, remote_script])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
            for _mtime, p, _rel_path, _key, date, dest_name, _size in batch:
                arcname = "%s/%s" % (date, dest_name)
                tf.add(p, arcname=arcname, recursive=False)
    except BrokenPipeError:
        pass
    finally:
        if proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError("SSH 同步失败，退出码: %d" % rc)


def _sync_via_ssh(candidates, dst, state_path, synced, ssh_host, ssh_user=None, ssh_port=22,
                  ssh_key=None, batch_size=100):
    total = len(candidates)
    if total == 0:
        return 0
    bs = max(1, int(batch_size)) if batch_size else total
    num_batches = (total + bs - 1) // bs
    done = 0
    for idx in range(num_batches):
        batch = candidates[idx * bs:(idx + 1) * bs]
        _push_ssh_batch(
            batch, dst,
            ssh_host=ssh_host,
            ssh_user=ssh_user,
            ssh_port=ssh_port,
            ssh_key=ssh_key,
        )
        state_items = [(rel_path, key[1], key[2]) for _m, _p, rel_path, key, _d, _dn, _sz in batch]
        _append_state_batch(state_path, state_items)
        for _m, _p, _rel, key, _d, _dn, _sz in batch:
            synced.add(key)
        done += len(batch)
        if num_batches > 1:
            print("[sync] 批次 %d/%d：已推送 %d 张（累计 %d/%d）"
                  % (idx + 1, num_batches, len(batch), done, total), flush=True)
    return done


def _resolve_http_token(token=None, token_file=None):
    if token and str(token).strip():
        return str(token).strip()
    if token_file:
        tp = os.path.abspath(os.path.expanduser(token_file))
        with open(tp, "r", encoding="utf-8") as f:
            val = f.read().strip()
        if val:
            return val
    return os.environ.get("INGEST_TOKEN", "").strip()


def _push_http_file(http_url, token, path, date, dest_name, mtime, timeout=60):
    base = http_url.rstrip("/")
    endpoint = base if base.endswith("/api/ingest") else (base + "/api/ingest")
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("无效的 HTTP 上传地址: %s" % http_url)

    query = urlencode({
        "date": date,
        "filename": dest_name,
        "mtime": "%.3f" % float(mtime),
    })
    target = (parsed.path or "/api/ingest") + "?" + query
    size = os.path.getsize(path)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.netloc, timeout=timeout)
    try:
        conn.putrequest("POST", target)
        conn.putheader("Content-Length", str(size))
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("X-Ingest-Token", token)
        conn.endheaders()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                conn.send(chunk)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError("HTTP 推送失败 (%d): %s" % (resp.status, body[:200]))
    finally:
        conn.close()


def _sync_via_http(candidates, state_path, synced, http_url, http_token, timeout=60):
    total = len(candidates)
    if total == 0:
        return 0
    done = 0
    for idx, (mtime, p, rel_path, key, date, dest_name, _size) in enumerate(candidates, 1):
        _push_http_file(http_url, http_token, p, date, dest_name, mtime, timeout=timeout)
        _append_state(state_path, rel_path, key[1], key[2])
        synced.add(key)
        done += 1
        if total > 50 and (idx % 50 == 0 or idx == total):
            print("[sync] HTTP 已推送 %d/%d 张" % (idx, total), flush=True)
    return done


def sync_once(
    src,
    dst,
    stable_sec=5.0,
    min_size_bytes=0,
    resync=False,
    limit=0,
    batch_size=100,
    state_file=None,
    ssh_host=None,
    ssh_user=None,
    ssh_port=22,
    ssh_key=None,
    http_url=None,
    http_token=None,
    http_timeout=60,
):
    src = os.path.abspath(os.path.expanduser(src))
    if http_url:
        dst_norm = None
        state_path = os.path.abspath(os.path.expanduser(state_file or DEFAULT_SSH_STATE))
    elif ssh_host:
        dst_norm = dst.rstrip("/") or "/"
        state_path = os.path.abspath(os.path.expanduser(state_file or DEFAULT_SSH_STATE))
    else:
        dst_norm = os.path.abspath(os.path.expanduser(dst))
        os.makedirs(dst_norm, exist_ok=True)
        state_path = os.path.abspath(
            os.path.expanduser(state_file or os.path.join(dst_norm, DEFAULT_LOCAL_STATE))
        )

    synced = set() if resync else _load_state(state_path)
    candidates, skipped, unstable = _collect_candidates(
        src,
        synced,
        stable_sec=stable_sec,
        min_size_bytes=min_size_bytes,
        resync=resync,
        limit=limit,
    )

    if http_url:
        copied = _sync_via_http(
            candidates,
            state_path,
            synced,
            http_url=http_url,
            http_token=http_token,
            timeout=http_timeout,
        )
    elif ssh_host:
        copied = _sync_via_ssh(
            candidates,
            dst_norm,
            state_path,
            synced,
            ssh_host=ssh_host,
            ssh_user=ssh_user,
            ssh_port=ssh_port,
            ssh_key=ssh_key,
            batch_size=batch_size,
        )
    else:
        copied, skipped_existing = _sync_local(candidates, dst_norm, state_path, synced, resync=resync)
        skipped += skipped_existing

    extra = ("，写入中暂缓 %d" % unstable) if unstable else ""
    print("[sync] 复制 %d，跳过 %d%s" % (copied, skipped, extra), flush=True)
    return copied


def _acquire_lock(lock_path):
    if not lock_path or fcntl is None:
        return None
    lock_path = os.path.abspath(os.path.expanduser(lock_path))
    parent = os.path.dirname(lock_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd = open(lock_path, "w")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fd.close()
        return False
    fd.write("%d\n" % os.getpid())
    fd.flush()
    return fd


def main():
    ap = argparse.ArgumentParser(description="增量同步媒体目录到 incoming/")
    ap.add_argument("src", help="源目录（如钉钉本地缓存目录）")
    ap.add_argument("--dst", default="incoming", help="目标待处理目录（SSH 模式下为远端绝对路径）")
    ap.add_argument("--interval", type=int, default=0, help="常驻轮询秒数（0 表示只跑一轮退出）")
    ap.add_argument("--stable-sec", type=float, default=5.0, help="忽略最近 N 秒内刚修改的文件")
    ap.add_argument("--min-size-kb", type=int, default=0, help="忽略小于该大小(KB)的图片/视频（可过滤表情图标）")
    ap.add_argument("--limit", type=int, default=0, help="每轮最多同步最新的 N 个未同步文件（0 表示不限）")
    ap.add_argument("--batch-size", type=int, default=100, help="SSH 模式每批传输文件数（默认 100，支持断点续传）")
    ap.add_argument("--lock-file", default=None, help="排他锁文件路径（防 launchd/cron 并发重入）")
    ap.add_argument("--state-file", default=None, help="已同步状态记录文件路径")
    ap.add_argument("--resync", action="store_true", help="忽略历史同步记录，重新同步缺失文件")
    ap.add_argument("--ssh-host", default=None, help="启用免 SMB 的 SSH 流式直推目标主机/IP")
    ap.add_argument("--ssh-user", default=None, help="SSH 用户名（支持含空格）")
    ap.add_argument("--ssh-port", type=int, default=22, help="SSH 端口（默认 22）")
    ap.add_argument("--ssh-key", default=None, help="SSH 私钥路径")
    ap.add_argument("--http-url", default=None, help="启用免 SSH 的 HTTP 推送（审核台地址，如 http://host:8765）")
    ap.add_argument("--http-token", default=None, help="HTTP 上传令牌（也可通过 --http-token-file 或 INGEST_TOKEN 提供）")
    ap.add_argument("--http-token-file", default=None, help="存放 HTTP 上传令牌的文件路径")
    ap.add_argument("--http-timeout", type=int, default=60, help="HTTP 单文件上传超时秒数（默认 60）")
    args = ap.parse_args()
    if not os.path.isdir(args.src):
        print("源目录不存在: %s" % args.src, file=sys.stderr)
        sys.exit(1)
    if args.http_url and args.ssh_host:
        print("不能同时指定 --http-url 和 --ssh-host", file=sys.stderr)
        sys.exit(1)
    resolved_token = None
    if args.http_url:
        try:
            resolved_token = _resolve_http_token(args.http_token, args.http_token_file)
        except OSError as e:
            print("无法读取 --http-token-file: %s" % e, file=sys.stderr)
            sys.exit(1)
        if not resolved_token:
            print("启用 --http-url 时必须提供令牌（--http-token / --http-token-file / INGEST_TOKEN）", file=sys.stderr)
            sys.exit(1)

    lock_fd = _acquire_lock(args.lock_file)
    if lock_fd is False:
        print("[sync] 已有同步任务运行中，跳过本轮", flush=True)
        return

    try:
        min_bytes = max(0, int(args.min_size_kb)) * 1024
        first_resync = args.resync
        while True:
            sync_once(
                args.src,
                args.dst,
                stable_sec=args.stable_sec,
                min_size_bytes=min_bytes,
                resync=first_resync,
                limit=args.limit,
                batch_size=args.batch_size,
                state_file=args.state_file,
                ssh_host=args.ssh_host,
                ssh_user=args.ssh_user,
                ssh_port=args.ssh_port,
                ssh_key=args.ssh_key,
                http_url=args.http_url,
                http_token=resolved_token,
                http_timeout=args.http_timeout,
            )
            first_resync = False
            if not args.interval:
                break
            time.sleep(max(10, args.interval))
    finally:
        if lock_fd:
            lock_fd.close()


if __name__ == "__main__":
    main()
