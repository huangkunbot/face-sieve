#!/usr/bin/env python3
"""微信缓存 .dat 图片自动解密并增量同步到 incoming/（纯 Python 标准库）。

用法:
  python3 collectors/wechat_dat.py <微信 MsgAttach 或 Image 目录> [--dst incoming]
                                   [--min-size-kb 50] [--interval 0] [--stable-sec 5]
                                   [--ssh-host <NAS_IP> --ssh-user "<USER>" --ssh-key ~/.ssh/id_ed25519]

说明:
- 微信 PC/Mac 客户端会将收到的聊天图片以单字节 XOR 异或加密保存为 .dat 文件。
- 本脚本通过常见图片魔数（JPEG/PNG/GIF/BMP/WEBP）自动探测 XOR 密钥，解密还原为真实后缀图片并保留原 mtime。
- 仅解密不修改任何微信源目录文件；支持本地/SMB 原子落盘及免 SMB SSH 管道直推（复用 sync_dir 状态去重）。
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime

try:
    import fcntl
except ImportError:
    fcntl = None

# (magic_bytes, output_extension)
_MAGIC_SIGS = (
    (b"\xff\xd8\xff", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"GIF87a", ".gif"),
    (b"GIF89a", ".gif"),
    (b"BM", ".bmp"),
    (b"RIFF", ".webp"),
)


def detect_xor_key(header):
    """返回 (xor_key, extension) 或 (None, None)。"""
    if len(header) < 12:
        return None, None
    for magic, ext in _MAGIC_SIGS:
        if len(header) < len(magic):
            continue
        k = header[0] ^ magic[0]
        if all((header[i] ^ k) == magic[i] for i in range(len(magic))):
            if ext == ".webp":
                if not all((header[8 + j] ^ k) == b"WEBP"[j] for j in range(4)):
                    continue
            return k, ext
    return None, None


def decrypt_dat_bytes(raw):
    key, ext = detect_xor_key(raw[:16])
    if key is None:
        return None, None
    if key == 0:
        return raw, ext
    table = bytes(b ^ key for b in range(256))
    return raw.translate(table), ext


def decrypt_dat_file(src_path, dst_path):
    with open(src_path, "rb") as f:
        raw = f.read()
    dec, ext = decrypt_dat_bytes(raw)
    if dec is None:
        return None
    st = os.stat(src_path)
    parent = os.path.dirname(os.path.abspath(dst_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, ".%s.part" % os.path.basename(dst_path))
    with open(tmp, "wb") as f:
        f.write(dec)
    os.utime(tmp, (st.st_atime, st.st_mtime))
    os.replace(tmp, dst_path)
    return ext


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


def _append_state_batch(state_path, items):
    if not items:
        return
    parent = os.path.dirname(os.path.abspath(state_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(state_path, "a", encoding="utf-8") as f:
        for rel, size, mtime_i in items:
            f.write(json.dumps({"rel": rel, "size": size, "mtime_i": mtime_i}, ensure_ascii=False) + "\n")


def _push_ssh_files(items, dst, ssh_host, ssh_user=None, ssh_port=22, ssh_key=None):
    stage_name = ".stage_wx_%d_%d" % (os.getpid(), int(time.time() * 1000))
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
        "  dd=\"${d%%/}\"; "
        "  mkdir -p \"$DST/$dd\"; "
        "  for f in \"$dd\"/*; do [ -e \"$f\" ] || continue; mv -f \"$f\" \"$DST/$f\"; done; "
        "done"
    ) % (shlex.quote(dst), shlex.quote(stage_name))

    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-p", str(int(ssh_port))]
    if ssh_key:
        cmd.extend(["-i", os.path.expanduser(ssh_key), "-o", "IdentitiesOnly=yes"])
    if ssh_user:
        cmd.extend(["-l", ssh_user])
    cmd.extend([ssh_host, remote_script])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
            for local_path, arcname in items:
                tf.add(local_path, arcname=arcname, recursive=False)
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
        raise RuntimeError("SSH 推送失败，退出码: %d" % rc)


def sync_once(
    src,
    dst,
    stable_sec=5.0,
    min_size_bytes=50 * 1024,
    batch_size=100,
    state_file=None,
    ssh_host=None,
    ssh_user=None,
    ssh_port=22,
    ssh_key=None,
):
    src = os.path.abspath(os.path.expanduser(src))
    if ssh_host:
        dst_norm = dst.rstrip("/") or "/"
        state_path = os.path.abspath(os.path.expanduser(state_file or "~/.wechat_dat_sync_state.jsonl"))
    else:
        dst_norm = os.path.abspath(os.path.expanduser(dst))
        os.makedirs(dst_norm, exist_ok=True)
        state_path = os.path.abspath(os.path.expanduser(state_file or os.path.join(dst_norm, ".wechat_dat_state.jsonl")))

    synced = _load_state(state_path)
    now = time.time()
    candidates = []
    skipped = 0
    for dirpath, dirs, files in os.walk(src):
        dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
        rel_dir = os.path.relpath(dirpath, src)
        for name in sorted(files):
            if not name.lower().endswith(".dat") or name.startswith("."):
                continue
            p = os.path.join(dirpath, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_size < min_size_bytes or (stable_sec > 0 and now - st.st_mtime < stable_sec):
                continue
            rel = name if rel_dir in ("", ".") else (rel_dir.replace("\\", "/") + "/" + name)
            key = (rel, st.st_size, int(st.st_mtime))
            if key in synced:
                skipped += 1
                continue
            candidates.append((p, rel, key, st.st_mtime))

    done = 0
    unknown = 0
    if not ssh_host:
        new_state = []
        for p, rel, key, mtime in candidates:
            with open(p, "rb") as f:
                _k, ext = detect_xor_key(f.read(16))
            if not ext:
                unknown += 1
                continue
            date = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d")
            stem = os.path.splitext(os.path.basename(p))[0]
            h = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:8]
            out_path = os.path.join(dst_norm, date, "%s_%s%s" % (stem, h, ext))
            if decrypt_dat_file(p, out_path):
                new_state.append(key)
                done += 1
        _append_state_batch(state_path, new_state)
    else:
        bs = max(1, int(batch_size))
        for i in range(0, len(candidates), bs):
            batch = candidates[i:i + bs]
            with tempfile.TemporaryDirectory(prefix="wx_dec_") as td:
                to_push = []
                state_items = []
                for p, rel, key, mtime in batch:
                    with open(p, "rb") as f:
                        _k, ext = detect_xor_key(f.read(16))
                    if not ext:
                        unknown += 1
                        continue
                    date = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d")
                    stem = os.path.splitext(os.path.basename(p))[0]
                    h = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:8]
                    out_name = "%s_%s%s" % (stem, h, ext)
                    local_tmp = os.path.join(td, out_name)
                    if decrypt_dat_file(p, local_tmp):
                        to_push.append((local_tmp, "%s/%s" % (date, out_name)))
                        state_items.append(key)
                if to_push:
                    _push_ssh_files(to_push, dst_norm, ssh_host, ssh_user, ssh_port, ssh_key)
                    _append_state_batch(state_path, state_items)
                    done += len(to_push)

    extra = ("，跳过未知格式 %d" % unknown) if unknown else ""
    print("[wechat_dat] 解密同步 %d，已同步跳过 %d%s" % (done, skipped, extra), flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description="解密微信 .dat 缓存图片并增量同步至 incoming/")
    ap.add_argument("src", help="微信缓存目录")
    ap.add_argument("--dst", default="incoming", help="目标目录")
    ap.add_argument("--interval", type=int, default=0, help="常驻轮询秒数（0 表示只跑一轮）")
    ap.add_argument("--stable-sec", type=float, default=5.0, help="忽略最近 N 秒刚修改的文件")
    ap.add_argument("--min-size-kb", type=int, default=50, help="忽略小于该大小(KB)的 .dat 文件")
    ap.add_argument("--batch-size", type=int, default=100, help="SSH 模式每批传输数量")
    ap.add_argument("--lock-file", default=None, help="排他锁文件路径")
    ap.add_argument("--state-file", default=None, help="状态记录文件路径")
    ap.add_argument("--ssh-host", default=None, help="SSH 目标主机")
    ap.add_argument("--ssh-user", default=None, help="SSH 用户名")
    ap.add_argument("--ssh-port", type=int, default=22, help="SSH 端口")
    ap.add_argument("--ssh-key", default=None, help="SSH 私钥路径")
    args = ap.parse_args()
    if not os.path.isdir(args.src):
        print("源目录不存在: %s" % args.src, file=sys.stderr)
        sys.exit(1)

    lock_fd = None
    if args.lock_file and fcntl is not None:
        lock_fd = open(os.path.abspath(os.path.expanduser(args.lock_file)), "w")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock_fd.close()
            print("[wechat_dat] 已有任务运行中，跳过本轮", flush=True)
            return

    try:
        while True:
            sync_once(
                args.src,
                args.dst,
                stable_sec=args.stable_sec,
                min_size_bytes=max(0, int(args.min_size_kb)) * 1024,
                batch_size=args.batch_size,
                state_file=args.state_file,
                ssh_host=args.ssh_host,
                ssh_user=args.ssh_user,
                ssh_port=args.ssh_port,
                ssh_key=args.ssh_key,
            )
            if not args.interval:
                break
            time.sleep(max(10, args.interval))
    finally:
        if lock_fd:
            lock_fd.close()


if __name__ == "__main__":
    main()
