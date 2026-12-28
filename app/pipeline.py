import csv
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from datetime import datetime

from . import config as cfgmod
from . import face, media, notify

DATA_LOCK = threading.RLock()
MAX_ERROR_ATTEMPTS = 3
INDEX_HEADERS = [
    "processed_at", "status", "score", "date", "saved_path",
    "source_name", "source_path", "sha256", "note",
]


def log(msg):
    print("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_registry(path):
    reg = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if row.get("sha256"):
                        reg[row["sha256"]] = row
                except ValueError:
                    continue
    return reg


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_seen_dups(path, done_shas):
    """加载内容重复（已确认 SHA256 在 done_shas 内）的副本路径记录，避免每轮重复计算哈希。"""
    dup_seen = set()
    if not os.path.exists(path):
        return dup_seen
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("sha256") in done_shas and r.get("source"):
                    dup_seen.add((r["source"], r.get("size"), r.get("mtime_i")))
            except ValueError:
                continue
    return dup_seen


def append_seen_dup(path, source, size, mtime_i, sha):
    append_jsonl(path, {
        "source": source,
        "size": size,
        "mtime_i": mtime_i,
        "sha256": sha,
    })


def _format_index_row(row):
    return [
        row.get("processed_at", ""),
        row.get("status", ""),
        row.get("score", ""),
        row.get("date", ""),
        row.get("saved", ""),
        row.get("source_name", ""),
        row.get("source", ""),
        row.get("sha256", ""),
        row.get("note", ""),
    ]


def write_registry_and_index(registry_path, index_path, reg):
    """原子重写去重库与 CSV 索引，避免 rebuild / retry-errors 产生重复记录。"""
    tmp_reg = registry_path + ".tmp"
    with open(tmp_reg, "w", encoding="utf-8") as f:
        for row in reg.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_reg, registry_path)

    tmp_idx = index_path + ".tmp"
    with open(tmp_idx, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(INDEX_HEADERS)
        for row in reg.values():
            w.writerow(_format_index_row(row))
    os.replace(tmp_idx, index_path)


def append_index(path, row):
    new = not os.path.exists(path)
    if not new:
        try:
            with open(path, "r", encoding="utf-8") as rf:
                first = rf.readline()
            if first and "note" not in first:
                # 自动升级旧版无 note 列的表头
                with open(path, "r", encoding="utf-8", newline="") as rf:
                    rows = list(csv.reader(rf))
                if rows:
                    rows[0] = INDEX_HEADERS
                    for i in range(1, len(rows)):
                        if len(rows[i]) < len(INDEX_HEADERS):
                            rows[i].extend([""] * (len(INDEX_HEADERS) - len(rows[i])))
                    tmp = path + ".tmp"
                    with open(tmp, "w", encoding="utf-8", newline="") as wf:
                        csv.writer(wf).writerows(rows)
                    os.replace(tmp, path)
        except OSError:
            pass

    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(INDEX_HEADERS)
        w.writerow(_format_index_row(row))


def _compact_face_meta(detail):
    if not detail:
        return None
    meta = {
        "bbox_norm": detail.get("bbox_norm"),
        "face_px": detail.get("face_px"),
        "rel_size": detail.get("rel_size"),
        "blur": detail.get("blur"),
        "det_score": detail.get("det_score"),
        "filtered": bool(detail.get("filtered")),
        "reasons": detail.get("reasons") or [],
    }
    if detail.get("raw_score") is not None:
        meta["raw_score"] = detail["raw_score"]
    return meta


def _copy_or_link(src, dst, link_from=None):
    dest_dir = os.path.dirname(os.path.abspath(dst))
    os.makedirs(dest_dir, exist_ok=True)
    if os.path.exists(dst):
        return dst
    if link_from and os.path.exists(link_from):
        try:
            os.link(link_from, dst)
            return dst
        except OSError:
            pass
    tmp_dest = os.path.join(dest_dir, ".%s.part" % os.path.basename(dst))
    shutil.copy2(src, tmp_dest)
    os.replace(tmp_dest, dst)
    return dst


def _score_image(cfg, app, enrolled, path, negative_emb=None):
    img, err = media.read_image_with_reason(path)
    if img is None:
        return None, err or "无法读取图片", None, {}
    faces = face.detect(app, img)
    if isinstance(enrolled, dict):
        per_person, best_person, score, detail = face.best_match_multi(
            faces, enrolled, img, cfg["face"], negative_emb=negative_emb
        )
    else:
        score, detail = face.best_match(faces, enrolled, img, cfg["face"], negative_emb=negative_emb)
        per_person = {"default": (score, detail)}
        best_person = "default"
    note = "faces=%d" % len(faces)
    if detail and detail.get("filtered"):
        raw = float(detail.get("raw_score") or 0.0)
        review_th = float(cfg["face"]["review_threshold"])
        if raw >= review_th:
            reason_s = "/".join(detail.get("reasons") or [])
            note = "faces=%d,背景/负样本过滤(%s,原分%.2f)" % (len(faces), reason_s, raw)
    meta = _compact_face_meta(detail)
    if meta and best_person and best_person != "default":
        meta["person"] = best_person
    return score, note, meta, per_person


def _score_video(cfg, app, enrolled, path, negative_emb=None):
    match_th = float(cfg["face"]["match_threshold"])
    vcfg = cfg["video"]
    is_dict = isinstance(enrolled, dict)
    best = 0.0
    best_detail = None
    best_filtered_detail = None
    best_per_person = {}
    best_person = None
    n = 0
    early = False
    with tempfile.TemporaryDirectory(prefix="frames_") as td:
        chunks = media.iter_video_frame_chunks(
            path,
            td,
            float(vcfg["fps"]),
            int(vcfg["max_frames"]),
            int(vcfg.get("frame_quality", 3)),
            int(vcfg.get("max_width", 1920)),
            float(vcfg.get("chunk_sec", 60)),
        )
        for batch in chunks:
            for fp in batch:
                img = media.read_image(fp)
                if img is None:
                    continue
                n += 1
                faces = face.detect(app, img)
                if is_dict:
                    pp, bp, s, detail = face.best_match_multi(
                        faces, enrolled, img, cfg["face"], negative_emb=negative_emb
                    )
                    for name, (ps, pd) in pp.items():
                        old_s = best_per_person.get(name, (0.0, None))[0]
                        if ps >= old_s:
                            best_per_person[name] = (ps, pd)
                else:
                    s, detail = face.best_match(faces, enrolled, img, cfg["face"], negative_emb=negative_emb)
                    bp = "default"
                    if s >= best_per_person.get("default", (0.0, None))[0]:
                        best_per_person["default"] = (s, detail)
                if s > best:
                    best = s
                    best_detail = detail
                    best_person = bp
                elif detail and detail.get("filtered"):
                    if best_filtered_detail is None or float(detail.get("raw_score") or 0.0) > float(best_filtered_detail.get("raw_score") or 0.0):
                        best_filtered_detail = detail
                if not is_dict and best >= match_th:
                    early = True
                    break
                if is_dict and len(enrolled) == 1 and best >= match_th:
                    early = True
                    break
            if early:
                break
    note = "frames=%d(hit)" % n if early else "frames=%d" % n
    final_detail = best_detail if best_detail is not None else best_filtered_detail
    meta = _compact_face_meta(final_detail)
    if meta and best_person and best_person != "default":
        meta["person"] = best_person
    return best, note, meta, best_per_person


def _cleanup_stale_saved(cfg, sha, old_saved, new_saved):
    """当重跑导致归档状态改变时，清理之前为同一 sha 生成的旧归档/待确认副本。"""
    if not old_saved or old_saved == new_saved or not os.path.exists(old_saved):
        return
    old_abs = os.path.abspath(old_saved)
    out_root = os.path.abspath(cfg["paths"]["out"])
    pending_root = os.path.abspath(os.path.join(cfg["paths"]["data"], "pending"))
    in_managed = (
        old_abs.startswith(out_root + os.sep)
        or old_abs.startswith(pending_root + os.sep)
    )
    if not in_managed or ("_%s" % sha[:8]) not in os.path.basename(old_abs):
        return
    try:
        os.remove(old_abs)
        parent = os.path.dirname(old_abs)
        if parent != out_root and parent != pending_root and not os.listdir(parent):
            os.rmdir(parent)
    except OSError:
        pass


def process_file(cfg, app, enrolled, path, sha, negative_emb=None, is_multi=False):
    ext = os.path.splitext(path)[1].lower()
    st = os.stat(path)
    row = {
        "sha256": sha,
        "source": os.path.abspath(path),
        "source_name": os.path.basename(path),
        "size": st.st_size,
        "mtime_i": int(st.st_mtime),
        "processed_at": datetime.now().isoformat(timespec="seconds"),
    }

    best_face = None
    per_person = {}
    try:
        if ext in media.IMAGE_EXTS:
            score, note, best_face, per_person = _score_image(cfg, app, enrolled, path, negative_emb=negative_emb)
        elif ext in media.VIDEO_EXTS:
            score, note, best_face, per_person = _score_video(cfg, app, enrolled, path, negative_emb=negative_emb)
        else:
            row.update(status="ignored", note="未知类型")
            return row
    except RuntimeError as e:
        row.update(status="error", note=str(e))
        return row
    except Exception as e:
        row.update(status="error", note=repr(e))
        return row

    if score is None:
        row.update(status="error", note=note)
        return row

    match_th = float(cfg["face"]["match_threshold"])
    review_th = float(cfg["face"]["review_threshold"])
    if score >= match_th:
        status = "matched"
    elif score >= review_th:
        status = "review"
    else:
        status = "skipped"
    row.update(score=round(score, 4), status=status, note=note)
    if best_face is not None:
        row["best_face"] = best_face

    date = media.get_media_date(path, fallback_mtime=st.st_mtime)
    row["date"] = date
    if status == "matched":
        if is_multi and isinstance(enrolled, dict):
            matched_persons = [
                name for name, (ps, _pd) in sorted(per_person.items()) if ps >= match_th
            ]
            if not matched_persons and best_face and best_face.get("person"):
                matched_persons = [best_face["person"]]
            row["persons"] = matched_persons
            saved_paths = []
            first_dest = None
            for pname in matched_persons:
                dest_dir = os.path.join(cfg["paths"]["out"], pname, date)
                dest = os.path.join(dest_dir, "%s_%s%s" % (date, sha[:8], ext))
                _copy_or_link(path, dest, link_from=first_dest)
                if first_dest is None:
                    first_dest = dest
                saved_paths.append(dest)
            row["saved"] = first_dest or ""
            if len(saved_paths) > 1:
                row["saved_paths"] = saved_paths
            if matched_persons:
                row["note"] = ("%s [%s]" % (row["note"], ",".join(matched_persons))).strip()
        else:
            dest_dir = os.path.join(cfg["paths"]["out"], date)
            dest = os.path.join(dest_dir, "%s_%s%s" % (date, sha[:8], ext))
            _copy_or_link(path, dest)
            row["saved"] = dest
    elif status == "review":
        dest_dir = os.path.join(cfg["paths"]["data"], "pending")
        dest = os.path.join(dest_dir, "%s_%s%s" % (date, sha[:8], ext))
        _copy_or_link(path, dest)
        row["saved"] = dest
    return row


def _iter_media(root):
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
        for name in sorted(files):
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in media.IMAGE_EXTS or ext in media.VIDEO_EXTS:
                yield os.path.join(dirpath, name)


def _should_skip_record(r, rebuild=False, retry_errors=False):
    if rebuild:
        return False
    if r.get("status") != "error":
        return True
    if retry_errors:
        return False
    return int(r.get("attempts", 1)) >= MAX_ERROR_ATTEMPTS


def scan_once(cfg, incoming=None, rebuild=False, retry_errors=False, quiet_no_profile=False):
    incoming = os.path.abspath(os.path.expanduser(incoming)) if incoming else cfg["paths"]["incoming"]
    data_dir = cfg["paths"]["data"]
    registry_path = os.path.join(data_dir, "registry.jsonl")
    index_path = os.path.join(data_dir, "index.csv")
    dups_path = os.path.join(data_dir, "seen_dups.jsonl")

    with DATA_LOCK:
        profiles, negative_emb, is_multi = face.load_all_profiles(cfg)
    if not profiles:
        if not quiet_no_profile:
            log("未找到人脸档案（%s 或 %s）：请先运行 enroll 注册目标人物照片"
                % (cfgmod.profile_path(cfg), cfgmod.profiles_dir(cfg)))
        return "no_profile"

    with DATA_LOCK:
        reg = load_registry(registry_path)
        seen = set()
        done_shas = set()
        for sha, r in reg.items():
            if _should_skip_record(r, rebuild=rebuild, retry_errors=retry_errors):
                done_shas.add(sha)
                if r.get("source"):
                    seen.add((r["source"], r.get("size"), r.get("mtime_i")))
        if not rebuild:
            seen.update(load_seen_dups(dups_path, done_shas))

    stable_sec = float(cfg["watch"]["stable_sec"])
    now = time.time()
    todo = []
    for p in _iter_media(incoming):
        ap = os.path.abspath(p)
        try:
            st = os.stat(ap)
        except OSError:
            continue
        if now - st.st_mtime < stable_sec:
            continue
        fsize, fmtime_i = st.st_size, int(st.st_mtime)
        if retry_errors and not rebuild:
            # --retry-errors 仅挑出之前处于 error 状态的文件
            prev_match = any(
                r.get("source") == ap and r.get("status") == "error"
                for r in reg.values()
            )
            if not prev_match and (ap, fsize, fmtime_i) in seen:
                continue
        elif (ap, fsize, fmtime_i) in seen:
            continue
        todo.append((ap, fsize, fmtime_i))

    if not todo:
        log("没有待处理的新文件（%s）" % incoming)
        return "idle"

    app = None
    log("发现 %d 个待处理媒体文件，开始识别" % len(todo))

    counts = {"matched": 0, "review": 0, "skipped": 0, "error": 0, "dup": 0}
    need_compact = False
    for i, (p, fsize, fmtime_i) in enumerate(todo, 1):
        name = os.path.basename(p)
        try:
            sha = sha256_file(p)
        except OSError as e:
            log("[%d/%d] 读取失败 %s: %s" % (i, len(todo), name, e))
            counts["error"] += 1
            continue

        prev = reg.get(sha)
        if retry_errors and not rebuild and prev and prev.get("status") != "error":
            done_shas.add(sha)
            continue
        if sha in done_shas and not rebuild:
            dup_key = (p, fsize, fmtime_i)
            if dup_key not in seen:
                with DATA_LOCK:
                    append_seen_dup(dups_path, p, fsize, fmtime_i, sha)
                seen.add(dup_key)
            counts["dup"] += 1
            continue

        if app is None:
            with DATA_LOCK:
                app = face.get_app(cfg)
        row = process_file(
            cfg, app, profiles if is_multi else next(iter(profiles.values())),
            p, sha, negative_emb=negative_emb, is_multi=is_multi,
        )
        status = row.get("status", "error")
        if status == "error":
            prev_attempts = int(prev.get("attempts", 0)) if (prev and not rebuild and not retry_errors) else 0
            row["attempts"] = prev_attempts + 1

        with DATA_LOCK:
            # 重新读取最新状态，防止长时间推理期间 Web 端人工审核记录被旧快照覆盖
            latest_reg = load_registry(registry_path)
            latest_prev = latest_reg.get(sha)
            if latest_prev and not rebuild and latest_prev.get("reviewed"):
                row = latest_prev
                reg[sha] = latest_prev
            else:
                if prev:
                    _cleanup_stale_saved(cfg, sha, prev.get("saved"), row.get("saved"))
                    need_compact = True
                reg[sha] = row
                append_jsonl(registry_path, row)
                if not (prev and prev.get("status") == "error" and status == "error" and not rebuild and not retry_errors):
                    append_index(index_path, row)

        if _should_skip_record(row, rebuild=False, retry_errors=False):
            done_shas.add(sha)

        counts[status] = counts.get(status, 0) + 1
        if status == "matched":
            log("[%d/%d] 命中 %s（相似度 %.2f）-> %s"
                % (i, len(todo), name, row["score"], row["saved"]))
        elif status == "review":
            log("[%d/%d] 待确认 %s（相似度 %.2f）-> %s"
                % (i, len(todo), name, row["score"], row["saved"]))
        elif status == "error":
            log("[%d/%d] 出错 %s（第 %d/%d 次）: %s"
                % (i, len(todo), name, row.get("attempts", 1), MAX_ERROR_ATTEMPTS, row.get("note")))
        else:
            log("[%d/%d] 未命中 %s（最高相似度 %.2f，%s）"
                % (i, len(todo), name, row.get("score", 0.0), row.get("note", "")))

    if need_compact or rebuild or retry_errors:
        with DATA_LOCK:
            latest_reg = load_registry(registry_path)
            if rebuild:
                for sha, r in reg.items():
                    latest_reg[sha] = r
            write_registry_and_index(registry_path, index_path, latest_reg)
    if rebuild and os.path.exists(dups_path):
        with DATA_LOCK:
            try:
                if os.path.exists(dups_path):
                    os.remove(dups_path)
            except OSError:
                pass

    log("本轮完成：" + "，".join("%s=%d" % (k, v) for k, v in counts.items() if v))
    if not rebuild:
        notify.send_summary(cfg, counts, logger=log)
    return "ok"


def _reload_face_cfg_if_changed(cfg, config_path, last_mtime):
    if not config_path or not os.path.exists(config_path):
        return last_mtime
    try:
        mt = os.path.getmtime(config_path)
    except OSError:
        return last_mtime
    if last_mtime is not None and mt == last_mtime:
        return last_mtime
    try:
        fresh = cfgmod.load(config_path)
        with DATA_LOCK:
            for k in (
                "match_threshold", "review_threshold", "top_k",
                "min_face_frac", "min_face_px", "min_rel_size", "min_blur", "min_det_score",
                "negative_margin",
            ):
                if k in fresh["face"]:
                    cfg["face"][k] = fresh["face"][k]
            fresh_notify = fresh.get("notify") or {}
            cfg_notify = cfg.setdefault("notify", {})
            for k in ("bark_url", "webhook_url", "web_url"):
                if k in fresh_notify:
                    cfg_notify[k] = fresh_notify[k]
            fresh_ingest = fresh.get("ingest") or {}
            if "token" in fresh_ingest:
                cfg.setdefault("ingest", {})["token"] = fresh_ingest["token"]
    except Exception:
        pass
    return mt


def watch(cfg, config_path=None):
    interval = max(5, int(cfg["watch"]["interval_sec"]))
    log("监听模式启动，每 %ds 扫描一次: %s" % (interval, cfg["paths"]["incoming"]))
    warned_no_profile = False
    cfg_mtime = None
    while True:
        try:
            cfg_mtime = _reload_face_cfg_if_changed(cfg, config_path, cfg_mtime)
            res = scan_once(cfg, quiet_no_profile=warned_no_profile)
            warned_no_profile = (res == "no_profile")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log("扫描出错: %r" % e)
        time.sleep(interval)
