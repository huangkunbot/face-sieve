import hashlib
import hmac
import io
import json
import mimetypes
import os
import re
import shutil
import threading
import time
from collections import Counter, deque
from copy import deepcopy
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml
from PIL import Image, ImageOps

from . import config as cfgmod
from . import face, media, notify, pipeline

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MAX_INGEST_BYTES = 512 * 1024 * 1024
_THUMB_DIR = "/tmp/facesieve_thumbs"
_UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_ui.html")
FACE_LOCK = threading.Lock()


def _eval_face_rules(meta, face_cfg):
    """基于已缓存的人脸指标（px/rel_size/blur/det_score）按当前规则秒级重评，无需重跑模型。"""
    if not meta or not meta.get("bbox_norm"):
        return meta
    fw = float(meta.get("face_px") or 0)
    w_frac = meta.get("width_frac")
    rel_size = float(meta.get("rel_size") if meta.get("rel_size") is not None else 1.0)
    blur = float(meta.get("blur") if meta.get("blur") is not None else 999.0)
    det_score = float(meta.get("det_score") if meta.get("det_score") is not None else 1.0)

    min_frac = float(face_cfg.get("min_face_frac", 0.02))
    min_px = float(face_cfg.get("min_face_px", 45))
    min_rel = float(face_cfg.get("min_rel_size", 0.35))
    min_blur = float(face_cfg.get("min_blur", 38.0))
    min_det = float(face_cfg.get("min_det_score", 0.50))

    reasons = []
    if w_frac is not None and min_frac > 0 and float(w_frac) < min_frac:
        reasons.append("占比%.3f" % float(w_frac))
    if min_px > 0 and fw < min_px:
        reasons.append("过小%dpx" % int(round(fw)))
    if min_rel > 0 and rel_size < min_rel:
        reasons.append("背景占比%.2f" % rel_size)
    if min_blur > 0 and blur < min_blur:
        reasons.append("模糊%.0f" % blur)
    if min_det > 0 and det_score < min_det:
        reasons.append("置信度%.2f" % det_score)

    out = dict(meta)
    out["filtered"] = bool(reasons)
    out["reasons"] = reasons
    return out


def _undo_label(op):
    if not op:
        return None
    action = op.get("action", "")
    cnt = len(op.get("entries") or [])
    mapping = {
        "refine": "自动筛除背景糊图 %d 张",
        "confirm": "确认归档 %d 张",
        "reject": "排除待确认 %d 张",
        "reject_matched": "从相册移出 %d 张",
        "batch": "批量提交标注 %d 张",
        "restore": "从已排除恢复 %d 张",
        "negative": "加入排除库并移出 %d 张",
    }
    tpl = mapping.get(action, "上一步操作（%d 张）")
    return {"action": action, "count": cnt, "label": tpl % cnt}


def _excluded_kind(r, review_th):
    rev = r.get("reviewed") or ""
    if rev == "auto_filtered":
        return "auto_filtered"
    if rev == "rejected":
        return "rejected"
    if rev == "rejected_matched":
        return "rejected_matched"
    if rev == "negative":
        return "auto_filtered"
    if r.get("status") == "skipped":
        bf = r.get("best_face") or {}
        if bf.get("filtered") and float(bf.get("raw_score") or 0.0) >= review_th:
            return "auto_filtered"
    return None

_VIDEO_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360" viewBox="0 0 480 360">'
    b'<rect width="480" height="360" fill="#1e293b"/>'
    b'<circle cx="240" cy="168" r="46" fill="rgba(255,255,255,0.16)" stroke="#94a3b8" stroke-width="3"/>'
    b'<polygon points="228,148 228,188 264,168" fill="#f8fafc"/>'
    b'<text x="240" y="250" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="22">'
    b'\xe8\xa7\x86\xe9\xa2\x91\xe6\x96\x87\xe4\xbb\xb6</text></svg>'
)


def _safe_copy_replace(src, dst):
    """跨挂载点安全移动/复制：先写入目标同目录隐藏 .part 临时文件再原子 replace。"""
    dest_dir = os.path.dirname(os.path.abspath(dst))
    os.makedirs(dest_dir, exist_ok=True)
    tmp = os.path.join(dest_dir, ".%s.part" % os.path.basename(dst))
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _is_under(path, root):
    if not path or not root:
        return False
    p_abs = os.path.abspath(path)
    r_abs = os.path.abspath(root)
    return p_abs.startswith(r_abs + os.sep)


def _safe_remove_managed(cfg, path, sha):
    if not path or not os.path.exists(path):
        return False
    out_root = cfg["paths"]["out"]
    pending_root = os.path.join(cfg["paths"]["data"], "pending")
    if not (_is_under(path, out_root) or _is_under(path, pending_root)):
        return False
    if ("_%s" % sha[:8]) not in os.path.basename(path):
        return False
    os.remove(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent != os.path.abspath(out_root) and parent != os.path.abspath(pending_root):
        try:
            if not os.listdir(parent):
                os.rmdir(parent)
        except OSError:
            pass
    return True


def _append_note(note, tag):
    note = (note or "").strip()
    if tag in note:
        return note
    return ("%s %s" % (note, tag)).strip()


def _resolve_media_path(cfg, row):
    """优先使用归档/pending 副本路径，不存在时回退 incoming 原路径。"""
    saved = row.get("saved") or ""
    if saved and os.path.exists(saved):
        return saved
    src = row.get("source") or ""
    if src and os.path.exists(src):
        return src
    return None


def _update_yaml_face_params(config_path, updates):
    if not config_path:
        return
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            text = f.read()
        all_ok = True
        new_text = text
        for key, fmt in (
            ("match_threshold", "%.2f"),
            ("review_threshold", "%.2f"),
            ("min_face_px", "%d"),
            ("min_rel_size", "%.2f"),
            ("min_blur", "%.1f"),
        ):
            if key not in updates:
                continue
            val_s = fmt % updates[key]
            new_text, n = re.subn(
                r"(^\s*%s\s*:\s*)[0-9.]+" % re.escape(key),
                r"\g<1>%s" % val_s,
                new_text,
                count=1,
                flags=re.MULTILINE,
            )
            if n != 1:
                all_ok = False
        if all_ok:
            with open(config_path, "w", encoding="utf-8") as f:
                f.write(new_text)
            return
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    else:
        data = {}
    data.setdefault("face", {})
    for key, val in updates.items():
        data["face"][key] = int(val) if key == "min_face_px" else round(float(val), 4)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def _validate_http_url(val, label):
    s = str(val or "").strip()
    if not s:
        return ""
    if any(ch.isspace() for ch in s):
        raise ValueError("%s 不能包含空格或换行" % label)
    low = s.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        raise ValueError("%s 必须以 http:// 或 https:// 开头" % label)
    return s


def _update_yaml_notify_params(config_path, updates):
    if not config_path:
        return
    keys = ("bark_url", "webhook_url", "web_url")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            text = f.read()
        all_ok = True
        new_text = text
        for key in keys:
            if key not in updates:
                continue
            quoted = json.dumps(updates[key], ensure_ascii=False)
            new_text, n = re.subn(
                r"(^\s*%s\s*:\s*)([^\n#]*)(\s*(?:#.*)?$)" % re.escape(key),
                lambda m, q=quoted: "%s%s%s" % (m.group(1), q, (" " + m.group(3).lstrip()) if m.group(3).strip() else ""),
                new_text,
                count=1,
                flags=re.MULTILINE,
            )
            if n != 1:
                all_ok = False
        if all_ok:
            with open(config_path, "w", encoding="utf-8") as f:
                f.write(new_text)
            return
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    else:
        data = {}
    data.setdefault("notify", {})
    for key in keys:
        if key in updates:
            data["notify"][key] = updates[key]
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


class AppState:
    def __init__(self, cfg, config_path=None):
        self.cfg = cfg
        self.config_path = config_path
        self.registry_path = os.path.join(cfg["paths"]["data"], "registry.jsonl")
        self.index_path = os.path.join(cfg["paths"]["data"], "index.csv")
        self.pending_dir = os.path.join(cfg["paths"]["data"], "pending")
        self.face_cache_dir = os.path.join(cfg["paths"]["data"], ".face_cache")
        self._reg_cache = {}
        self._reg_sig = None
        self._undo = deque(maxlen=50)
        self._refine_lock = threading.Lock()
        self._refine_state = {
            "running": False,
            "done": 0,
            "total": 0,
            "filtered": 0,
            "kept": 0,
            "error": "",
        }
        os.makedirs(_THUMB_DIR, exist_ok=True)
        os.makedirs(self.face_cache_dir, exist_ok=True)

    def get_registry(self):
        with pipeline.DATA_LOCK:
            if not os.path.exists(self.registry_path):
                self._reg_cache = {}
                self._reg_sig = None
                return self._reg_cache
            st = os.stat(self.registry_path)
            sig = (st.st_mtime_ns, st.st_size)
            if sig != self._reg_sig:
                self._reg_cache = pipeline.load_registry(self.registry_path)
                self._reg_sig = sig
            return dict(self._reg_cache)

    def _commit_registry(self, reg):
        pipeline.write_registry_and_index(self.registry_path, self.index_path, reg)
        st = os.stat(self.registry_path)
        self._reg_cache = reg
        self._reg_sig = (st.st_mtime_ns, st.st_size)

    def _row_to_item(self, r):
        src_name = r.get("source_name") or os.path.basename(r.get("source") or "")
        ext = os.path.splitext(src_name)[1].lower()
        bf = r.get("best_face")
        if bf is None:
            cp = os.path.join(self.face_cache_dir, "%s.json" % r["sha256"])
            if os.path.exists(cp):
                try:
                    with open(cp, "r", encoding="utf-8") as f:
                        bf = json.load(f)
                except Exception:
                    bf = None
        return {
            "sha256": r["sha256"],
            "score": float(r.get("score") or 0.0),
            "status": r.get("status", ""),
            "date": r.get("date", ""),
            "note": r.get("note", ""),
            "source_name": src_name,
            "reviewed": r.get("reviewed", ""),
            "is_video": ext in media.VIDEO_EXTS,
            "best_face": bf,
        }

    def get_stats(self):
        reg = self.get_registry()
        counts = Counter()
        bins = [0] * 20
        pending_ready = 0
        excluded_count = 0
        review_th = float(self.cfg["face"]["review_threshold"])
        for r in reg.values():
            st = r.get("status", "unknown")
            counts[st] += 1
            if st == "review":
                saved = r.get("saved") or ""
                if saved and os.path.exists(saved):
                    pending_ready += 1
            if _excluded_kind(r, review_th):
                excluded_count += 1
            sc = r.get("score")
            if sc is not None and st in ("matched", "review", "skipped"):
                idx = min(19, max(0, int(float(sc) * 20)))
                bins[idx] += 1

        profile_sources = []
        profiles_info = []
        p_dir = cfgmod.profiles_dir(self.cfg)
        is_multi = False
        if os.path.isdir(p_dir):
            for fn in sorted(os.listdir(p_dir)):
                if not fn.endswith(".npz") or fn.startswith("_"):
                    continue
                is_multi = True
                try:
                    _emb, srcs, _shas = face.load_profile_full(os.path.join(p_dir, fn))
                    profiles_info.append({"name": fn[:-4], "count": len(srcs), "sources": srcs})
                except Exception:
                    pass
        if not is_multi:
            p_path = cfgmod.profile_path(self.cfg)
            if os.path.exists(p_path):
                try:
                    _emb, srcs, _shas = face.load_profile_full(p_path)
                    profile_sources = srcs
                    profiles_info.append({"name": "default", "count": len(srcs), "sources": srcs})
                except Exception:
                    pass
        else:
            for pi in profiles_info:
                profile_sources.extend(["%s:%s" % (pi["name"], s) for s in pi["sources"]])

        negative_count = 0
        neg_p = cfgmod.negative_profile_path(self.cfg)
        if os.path.exists(neg_p):
            try:
                _ne, nsrcs, _nshas = face.load_profile_full(neg_p)
                negative_count = len(nsrcs)
            except Exception:
                pass

        app_cfg = self.cfg.get("app") or {}
        notify_cfg = self.cfg.get("notify") or {}
        return {
            "app_title": app_cfg.get("title") or "人物照片审核台",
            "subject_name": app_cfg.get("subject_name") or "目标人物",
            "notify": {
                "bark_url": (notify_cfg.get("bark_url") or "").strip(),
                "webhook_url": (notify_cfg.get("webhook_url") or "").strip(),
                "web_url": (notify_cfg.get("web_url") or "").strip(),
            },
            "is_multi": is_multi,
            "profiles": [{"name": pi["name"], "count": pi["count"]} for pi in profiles_info],
            "negative_count": negative_count,
            "total": len(reg),
            "matched": counts.get("matched", 0),
            "review": counts.get("review", 0),
            "pending_ready": pending_ready,
            "skipped": counts.get("skipped", 0),
            "error": counts.get("error", 0),
            "match_threshold": float(self.cfg["face"]["match_threshold"]),
            "review_threshold": float(self.cfg["face"]["review_threshold"]),
            "min_face_px": int(self.cfg["face"].get("min_face_px", 45)),
            "min_rel_size": float(self.cfg["face"].get("min_rel_size", 0.35)),
            "min_blur": float(self.cfg["face"].get("min_blur", 38.0)),
            "min_det_score": float(self.cfg["face"].get("min_det_score", 0.50)),
            "top_k": int(self.cfg["face"].get("top_k", 2)),
            "det_size": int(self.cfg["face"].get("det_size", 960)),
            "histogram": bins,
            "profile_count": len(profile_sources),
            "profile_sources": profile_sources,
            "undo_count": len(self._undo),
            "last_undo": _undo_label(self._undo[-1]) if self._undo else None,
            "excluded_count": excluded_count,
            "refine": self.get_refine_status(),
        }

    def list_pending(self, sort="score_desc", min_score=None, max_score=None, page=1, page_size=24):
        reg = self.get_registry()
        items = []
        for r in reg.values():
            if r.get("status") != "review":
                continue
            saved = r.get("saved") or ""
            if not saved or not os.path.exists(saved):
                continue
            sc = float(r.get("score") or 0.0)
            if min_score is not None and sc < min_score:
                continue
            if max_score is not None and sc > max_score:
                continue
            items.append(self._row_to_item(r))

        if sort == "score_asc":
            items.sort(key=lambda x: (x["score"], x["date"]))
        elif sort == "date_desc":
            items.sort(key=lambda x: (x["date"], x["score"]), reverse=True)
        else:
            items.sort(key=lambda x: (x["score"], x["date"]), reverse=True)

        total = len(items)
        page = max(1, int(page))
        page_size = max(1, min(200, int(page_size)))
        start = (page - 1) * page_size
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": items[start:start + page_size],
        }

    def list_matched(self, date_filter="", page=1, page_size=36):
        reg = self.get_registry()
        date_counts = Counter()
        items = []
        for r in reg.values():
            if r.get("status") != "matched":
                continue
            saved = r.get("saved") or ""
            if not saved or not os.path.exists(saved):
                continue
            d = r.get("date") or ""
            date_counts[d] += 1
            if date_filter and d != date_filter:
                continue
            items.append(self._row_to_item(r))

        items.sort(key=lambda x: (x["date"], x["score"]), reverse=True)
        total = len(items)
        page = max(1, int(page))
        page_size = max(1, min(200, int(page_size)))
        start = (page - 1) * page_size
        dates = [{"date": d, "count": c} for d, c in sorted(date_counts.items(), reverse=True)]
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "dates": dates,
            "items": items[start:start + page_size],
        }

    def _enroll_best_match(self, img_path, sha):
        """从已确认照片中提取与现有档案最相似的人脸并追加至 profile.npz。"""
        ext = os.path.splitext(img_path)[1].lower()
        if ext in media.VIDEO_EXTS:
            return False, "视频暂不支持直接加入人脸库"
        img, err = media.read_image_with_reason(img_path)
        if img is None:
            return False, "读取图片失败: %s" % err
        p_path = cfgmod.profile_path(self.cfg)
        with pipeline.DATA_LOCK:
            old_e, old_s, old_shas = face.load_profile_full(p_path)
            if old_e is None or len(old_e) == 0:
                return False, "未找到现有人脸档案"
            if sha in set(old_shas):
                return True, "该照片已在人脸库中"
            app = face.get_app(self.cfg)
            faces = face.detect(app, img)
            min_frac = float(self.cfg["face"].get("min_face_frac", 0.02))
            img_w = img.shape[1]
            valid = [
                f for f in faces
                if getattr(f, "normed_embedding", None) is not None
                and (img_w <= 0 or (f.bbox[2] - f.bbox[0]) / img_w >= min_frac)
                and float(getattr(f, "det_score", 1.0)) >= 0.45
            ]
            if not valid:
                return False, "未检测到足够清晰的正面人脸"
            best_f = None
            best_sim = -1.0
            for f in valid:
                sim = float((old_e @ f.normed_embedding.astype(np.float32)).max())
                if sim > best_sim:
                    best_sim = sim
                    best_f = f
            emb_new = np.vstack([old_e, best_f.normed_embedding.astype(np.float32).reshape(1, -1)])
            src_label = "reviewed_%s%s" % (sha[:8], ext)
            face.save_profile(p_path, emb_new, old_s + [src_label], old_shas + [sha])
            return True, "已加入人脸库（最高匹配 %.2f，共 %d 张）" % (best_sim, len(old_s) + 1)

    def confirm(self, shas, enroll=False):
        shas = [s for s in shas if _SHA_RE.match(str(s))]
        if not shas:
            return {"ok": False, "error": "缺少有效 sha256"}
        undo_entries = []
        done = 0
        enroll_msg = ""
        with pipeline.DATA_LOCK:
            reg = pipeline.load_registry(self.registry_path)
            changed = False
            for sha in shas:
                r = reg.get(sha)
                if not r or r.get("status") != "review":
                    continue
                old_row = deepcopy(r)
                old_saved = r.get("saved") or ""
                src = old_saved if (old_saved and os.path.exists(old_saved)) else (r.get("source") or "")
                if not src or not os.path.exists(src):
                    continue
                date = r.get("date") or media.get_media_date(src)
                ext = os.path.splitext(src)[1].lower()
                dest_dir = os.path.join(self.cfg["paths"]["out"], date)
                dest = os.path.join(dest_dir, "%s_%s%s" % (date, sha[:8], ext))
                if not os.path.exists(dest):
                    _safe_copy_replace(src, dest)
                if old_saved and _is_under(old_saved, self.pending_dir):
                    _safe_remove_managed(self.cfg, old_saved, sha)
                r["status"] = "matched"
                r["date"] = date
                r["saved"] = dest
                r["reviewed"] = "confirmed"
                r["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
                r["note"] = _append_note(r.get("note"), "[人工确认]")
                undo_entries.append({"sha": sha, "old_row": old_row, "new_saved": dest, "action": "confirm"})
                changed = True
                done += 1
            if changed:
                self._commit_registry(reg)
                self._undo.append({"action": "confirm", "entries": undo_entries})

        if enroll and len(shas) == 1 and done == 1:
            sha = shas[0]
            reg = self.get_registry()
            row = reg.get(sha)
            if row:
                img_path = _resolve_media_path(self.cfg, row)
                if img_path:
                    ok_e, enroll_msg = self._enroll_best_match(img_path, sha)
                    if not ok_e:
                        enroll_msg = "确认成功，但加入人脸库失败：" + enroll_msg
        return {"ok": True, "count": done, "enroll_msg": enroll_msg, "undo_count": len(self._undo)}

    def reject(self, shas):
        shas = [s for s in shas if _SHA_RE.match(str(s))]
        if not shas:
            return {"ok": False, "error": "缺少有效 sha256"}
        undo_entries = []
        done = 0
        with pipeline.DATA_LOCK:
            reg = pipeline.load_registry(self.registry_path)
            changed = False
            for sha in shas:
                r = reg.get(sha)
                if not r or r.get("status") != "review":
                    continue
                old_row = deepcopy(r)
                old_saved = r.get("saved") or ""
                if old_saved and _is_under(old_saved, self.pending_dir):
                    _safe_remove_managed(self.cfg, old_saved, sha)
                r["status"] = "skipped"
                r["saved"] = ""
                r["reviewed"] = "rejected"
                r["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
                r["note"] = _append_note(r.get("note"), "[人工排除]")
                undo_entries.append({"sha": sha, "old_row": old_row, "action": "reject"})
                changed = True
                done += 1
            if changed:
                self._commit_registry(reg)
                self._undo.append({"action": "reject", "entries": undo_entries})
        return {"ok": True, "count": done, "undo_count": len(self._undo)}

    def _append_negative_face(self, img_path, sha):
        ext = os.path.splitext(img_path)[1].lower()
        if ext in media.VIDEO_EXTS:
            return False, "视频暂不支持加入排除库"
        img, err = media.read_image_with_reason(img_path)
        if img is None:
            return False, "读取图片失败: %s" % err
        neg_path = cfgmod.negative_profile_path(self.cfg)
        with FACE_LOCK:
            profiles, _neg_emb, _is_multi = face.load_all_profiles(self.cfg)
            app = face.get_app(self.cfg)
            faces = face.detect(app, img)
            valid = [f for f in faces if getattr(f, "normed_embedding", None) is not None]
            if not valid:
                return False, "未检测到人脸"
            # 选择与目标档案最易混淆的那张人脸（无目标档案则取最大脸）
            if profiles:
                all_e = np.vstack(list(profiles.values()))
                best_f = max(valid, key=lambda f: float((all_e @ f.normed_embedding.astype(np.float32)).max()))
            else:
                best_f = face.largest_face(valid)
            vec = best_f.normed_embedding.astype(np.float32).reshape(1, -1)
            if os.path.exists(neg_path):
                old_e, old_s, old_shas = face.load_profile_full(neg_path)
                if sha in set(old_shas):
                    return True, "该照片已在负样本排除库中"
                emb_new = np.vstack([old_e, vec])
                srcs_new = old_s + ["neg_%s%s" % (sha[:8], ext)]
                shas_new = old_shas + [sha]
            else:
                emb_new = vec
                srcs_new = ["neg_%s%s" % (sha[:8], ext)]
                shas_new = [sha]
            face.save_profile(neg_path, emb_new, srcs_new, shas_new)
            return True, "已加入负样本排除库（共 %d 张）" % len(srcs_new)

    def mark_negative(self, sha):
        if not _SHA_RE.match(str(sha or "")):
            return {"ok": False, "error": "缺少有效 sha256"}
        reg = self.get_registry()
        r = reg.get(sha)
        if not r:
            return {"ok": False, "error": "未找到记录"}
        img_path = _resolve_media_path(self.cfg, r)
        if not img_path:
            return {"ok": False, "error": "原文件不存在"}
        ok_n, neg_msg = self._append_negative_face(img_path, sha)
        if not ok_n:
            return {"ok": False, "error": neg_msg}

        undo_entries = []
        with pipeline.DATA_LOCK:
            cur_reg = pipeline.load_registry(self.registry_path)
            cur = cur_reg.get(sha)
            if cur:
                old_row = deepcopy(cur)
                old_saved = cur.get("saved") or ""
                if old_saved:
                    _safe_remove_managed(self.cfg, old_saved, sha)
                cur["status"] = "skipped"
                cur["saved"] = ""
                cur["reviewed"] = "negative"
                cur["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
                cur["note"] = _append_note(cur.get("note"), "[负样本排除]")
                self._commit_registry(cur_reg)
                undo_entries.append({"sha": sha, "old_row": old_row, "action": "reject"})
                self._undo.append({"action": "negative", "entries": undo_entries})
        return {"ok": True, "msg": neg_msg, "undo_count": len(self._undo)}

    def reject_matched(self, shas):
        shas = [s for s in shas if _SHA_RE.match(str(s))]
        if not shas:
            return {"ok": False, "error": "缺少有效 sha256"}
        undo_entries = []
        done = 0
        with pipeline.DATA_LOCK:
            reg = pipeline.load_registry(self.registry_path)
            changed = False
            for sha in shas:
                r = reg.get(sha)
                if not r or r.get("status") != "matched":
                    continue
                old_row = deepcopy(r)
                old_saved = r.get("saved") or ""
                if old_saved and _is_under(old_saved, self.cfg["paths"]["out"]):
                    _safe_remove_managed(self.cfg, old_saved, sha)
                r["status"] = "skipped"
                r["saved"] = ""
                r["reviewed"] = "rejected_matched"
                r["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
                r["note"] = _append_note(r.get("note"), "[人工移出相册]")
                undo_entries.append({"sha": sha, "old_row": old_row, "action": "reject_matched"})
                changed = True
                done += 1
            if changed:
                self._commit_registry(reg)
                self._undo.append({"action": "reject_matched", "entries": undo_entries})
        return {"ok": True, "count": done, "undo_count": len(self._undo)}

    def batch_review(self, confirm_shas, reject_shas):
        """单次锁内原子执行一批确认与排除，合并为单步撤销。"""
        c_shas = list(dict.fromkeys(s for s in (confirm_shas or []) if _SHA_RE.match(str(s))))
        c_set = set(c_shas)
        r_shas = list(dict.fromkeys(
            s for s in (reject_shas or []) if _SHA_RE.match(str(s)) and s not in c_set
        ))
        if not c_shas and not r_shas:
            return {"ok": False, "error": "没有待提交的标注"}

        undo_entries = []
        c_done = 0
        r_done = 0
        now_iso = datetime.now().isoformat(timespec="seconds")
        with pipeline.DATA_LOCK:
            reg = pipeline.load_registry(self.registry_path)
            for sha in c_shas:
                r = reg.get(sha)
                if not r or r.get("status") != "review":
                    continue
                old_row = deepcopy(r)
                old_saved = r.get("saved") or ""
                src = old_saved if (old_saved and os.path.exists(old_saved)) else (r.get("source") or "")
                if not src or not os.path.exists(src):
                    continue
                date = r.get("date") or media.get_media_date(src)
                ext = os.path.splitext(src)[1].lower()
                dest_dir = os.path.join(self.cfg["paths"]["out"], date)
                dest = os.path.join(dest_dir, "%s_%s%s" % (date, sha[:8], ext))
                if not os.path.exists(dest):
                    _safe_copy_replace(src, dest)
                if old_saved and _is_under(old_saved, self.pending_dir):
                    _safe_remove_managed(self.cfg, old_saved, sha)
                r["status"] = "matched"
                r["date"] = date
                r["saved"] = dest
                r["reviewed"] = "confirmed"
                r["reviewed_at"] = now_iso
                r["note"] = _append_note(r.get("note"), "[人工确认]")
                undo_entries.append({"sha": sha, "old_row": old_row, "new_saved": dest, "action": "confirm"})
                c_done += 1

            for sha in r_shas:
                r = reg.get(sha)
                if not r or r.get("status") != "review":
                    continue
                old_row = deepcopy(r)
                old_saved = r.get("saved") or ""
                if old_saved and _is_under(old_saved, self.pending_dir):
                    _safe_remove_managed(self.cfg, old_saved, sha)
                r["status"] = "skipped"
                r["saved"] = ""
                r["reviewed"] = "rejected"
                r["reviewed_at"] = now_iso
                r["note"] = _append_note(r.get("note"), "[人工排除]")
                undo_entries.append({"sha": sha, "old_row": old_row, "action": "reject"})
                r_done += 1

            if undo_entries:
                self._commit_registry(reg)
                self._undo.append({"action": "batch", "entries": undo_entries})
        return {
            "ok": True,
            "confirmed": c_done,
            "rejected": r_done,
            "count": c_done + r_done,
            "undo_count": len(self._undo),
        }

    def undo(self):
        with pipeline.DATA_LOCK:
            if not self._undo:
                return {"ok": False, "error": "没有可撤销的操作"}
            op = self._undo.pop()
            reg = pipeline.load_registry(self.registry_path)
            restored = 0
            for ent in op["entries"]:
                sha = ent["sha"]
                old_row = ent["old_row"]
                old_saved = old_row.get("saved") or ""
                new_saved = ent.get("new_saved") or ""
                src = old_row.get("source") or ""
                if old_saved and not os.path.exists(old_saved):
                    donor = new_saved if (new_saved and os.path.exists(new_saved)) else (src if (src and os.path.exists(src)) else None)
                    if donor:
                        _safe_copy_replace(donor, old_saved)
                if ent["action"] in ("confirm", "restore") and new_saved and new_saved != old_saved:
                    _safe_remove_managed(self.cfg, new_saved, sha)
                reg[sha] = old_row
                restored += 1
            self._commit_registry(reg)
        return {"ok": True, "action": op["action"], "count": restored, "undo_count": len(self._undo)}

    def list_excluded(self, kind="all", page=1, page_size=24):
        reg = self.get_registry()
        review_th = float(self.cfg["face"]["review_threshold"])
        counts = {"all": 0, "auto_filtered": 0, "rejected": 0, "rejected_matched": 0}
        items = []
        for r in reg.values():
            ek = _excluded_kind(r, review_th)
            if not ek:
                continue
            counts["all"] += 1
            counts[ek] += 1
            if kind != "all" and ek != kind:
                continue
            it = self._row_to_item(r)
            it["excluded_kind"] = ek
            if it["score"] <= 0 and it.get("best_face") and it["best_face"].get("raw_score") is not None:
                it["display_score"] = float(it["best_face"]["raw_score"])
            else:
                it["display_score"] = it["score"]
            it["has_source"] = bool(r.get("source") and os.path.exists(r["source"]))
            items.append(it)

        items.sort(key=lambda x: (x.get("date") or "", x.get("display_score") or 0.0), reverse=True)
        total = len(items)
        page = max(1, int(page))
        page_size = max(1, min(200, int(page_size)))
        start = (page - 1) * page_size
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "counts": counts,
            "items": items[start:start + page_size],
        }

    def restore_excluded(self, shas, target="pending"):
        if target not in ("pending", "matched"):
            return {"ok": False, "error": "target 仅支持 pending 或 matched"}
        shas = [s for s in (shas or []) if _SHA_RE.match(str(s))]
        if not shas:
            return {"ok": False, "error": "缺少有效 sha256"}

        undo_entries = []
        done = 0
        now_iso = datetime.now().isoformat(timespec="seconds")
        with pipeline.DATA_LOCK:
            reg = pipeline.load_registry(self.registry_path)
            for sha in shas:
                r = reg.get(sha)
                if not r:
                    continue
                src = r.get("source") or ""
                if not src or not os.path.exists(src):
                    continue
                old_row = deepcopy(r)
                date = r.get("date") or media.get_media_date(src)
                ext = os.path.splitext(src)[1].lower()
                if target == "matched":
                    dest_dir = os.path.join(self.cfg["paths"]["out"], date)
                    new_status = "matched"
                    new_rev = "confirmed"
                    tag = "[人工确认]"
                else:
                    dest_dir = self.pending_dir
                    new_status = "review"
                    new_rev = ""
                    tag = "[已移回待确认]"
                dest = os.path.join(dest_dir, "%s_%s%s" % (date, sha[:8], ext))
                if not os.path.exists(dest):
                    _safe_copy_replace(src, dest)
                if (r.get("score") or 0) <= 0 and r.get("best_face") and r["best_face"].get("raw_score") is not None:
                    r["score"] = round(float(r["best_face"]["raw_score"]), 4)
                r["status"] = new_status
                r["date"] = date
                r["saved"] = dest
                r["reviewed"] = new_rev
                r["reviewed_at"] = now_iso
                r["note"] = _append_note(r.get("note"), tag)
                undo_entries.append({"sha": sha, "old_row": old_row, "new_saved": dest, "action": "restore"})
                done += 1
            if undo_entries:
                self._commit_registry(reg)
                self._undo.append({"action": "restore", "entries": undo_entries})
        return {"ok": True, "count": done, "target": target, "undo_count": len(self._undo)}

    def get_face_detail(self, sha, force_compute=False, reeval_cache=False):
        if not _SHA_RE.match(str(sha)):
            return None, "invalid sha256"
        row = self.get_registry().get(sha)
        if not row:
            return None, "not found"
        src_name = row.get("source_name") or os.path.basename(row.get("source") or "")
        ext = os.path.splitext(src_name)[1].lower()
        if ext in media.VIDEO_EXTS:
            return {"sha256": sha, "is_video": True}, None

        cache_p = os.path.join(self.face_cache_dir, "%s.json" % sha)
        if not force_compute:
            cached = None
            if row.get("best_face") and row["best_face"].get("bbox_norm"):
                cached = dict(row["best_face"])
            elif os.path.exists(cache_p):
                try:
                    with open(cache_p, "r", encoding="utf-8") as f:
                        data_c = json.load(f)
                    if data_c.get("bbox_norm"):
                        cached = data_c
                except Exception:
                    cached = None
            if cached:
                if reeval_cache:
                    cached = _eval_face_rules(cached, self.cfg["face"])
                return {"sha256": sha, "is_video": False, **cached}, None

        fpath = _resolve_media_path(self.cfg, row)
        if not fpath:
            return None, "file missing"
        img, err = media.read_image_with_reason(fpath)
        if img is None:
            return None, err or "无法读取图片"

        with FACE_LOCK:
            profiles, negative_emb, is_multi = face.load_all_profiles(self.cfg)
            if not profiles:
                return None, "未找到人脸档案"
            app = face.get_app(self.cfg)
            faces = face.detect(app, img)
            if is_multi:
                _pp, _bp, _eff_score, detail = face.best_match_multi(
                    faces, profiles, img, self.cfg["face"], negative_emb=negative_emb
                )
            else:
                enrolled = next(iter(profiles.values()))
                _eff_score, detail = face.best_match(
                    faces, enrolled, img, self.cfg["face"], negative_emb=negative_emb
                )

        if not detail:
            return {"sha256": sha, "is_video": False, "bbox_norm": None, "faces": len(faces)}, None

        meta = pipeline._compact_face_meta(detail)
        meta["faces"] = len(faces)
        meta["score"] = detail.get("score")
        meta["width_frac"] = detail.get("width_frac")
        try:
            tmp = cache_p + ".part"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False)
            os.replace(tmp, cache_p)
        except OSError:
            pass
        return {"sha256": sha, "is_video": False, **meta}, None

    def get_face_crop_bytes(self, sha, size=180):
        detail, err = self.get_face_detail(sha)
        if err or not detail:
            return None, None, err or "not found"
        if detail.get("is_video"):
            return _VIDEO_SVG, "image/svg+xml", None
        bbox_norm = detail.get("bbox_norm")
        if not bbox_norm or len(bbox_norm) != 4:
            return None, None, "no face bbox"

        size = 120 if size <= 120 else (180 if size <= 180 else 280)
        cache_file = os.path.join(_THUMB_DIR, "%s_face_%d.jpg" % (sha, size))
        if os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                return f.read(), "image/jpeg", None

        row = self.get_registry().get(sha)
        fpath = _resolve_media_path(self.cfg, row) if row else None
        if not fpath:
            return None, None, "file missing"

        ext = os.path.splitext(fpath)[1].lower()
        if ext in media.HEIC_EXTS:
            media._ensure_heif()
        with Image.open(fpath) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            x1, y1, x2, y2 = bbox_norm
            fx1, fy1, fx2, fy2 = x1 * w, y1 * h, x2 * w, y2 * h
            fw, fh = max(1.0, fx2 - fx1), max(1.0, fy2 - fy1)
            side = max(fw, fh) * 1.8
            cx, cy = (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0
            cx1 = max(0, int(round(cx - side / 2.0)))
            cy1 = max(0, int(round(cy - side / 2.0)))
            cx2 = min(w, int(round(cx + side / 2.0)))
            cy2 = min(h, int(round(cy + side / 2.0)))
            crop = im.crop((cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)))
            crop.thumbnail((size, size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=88, optimize=True)
            data = buf.getvalue()
        try:
            tmp = cache_file + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, cache_file)
        except OSError:
            pass
        return data, "image/jpeg", None

    def get_refine_status(self):
        with self._refine_lock:
            return dict(self._refine_state)

    def _run_refine_pending(self):
        try:
            reg = self.get_registry()
            targets = [
                r["sha256"] for r in reg.values()
                if r.get("status") == "review"
                and r.get("saved") and os.path.exists(r["saved"])
                and os.path.splitext(r.get("source_name") or "")[1].lower() not in media.VIDEO_EXTS
            ]
            with self._refine_lock:
                self._refine_state.update(running=True, done=0, total=len(targets), filtered=0, kept=0, error="")

            undo_entries = []
            updates_meta = {}
            now_iso = datetime.now().isoformat(timespec="seconds")
            filtered_cnt = 0
            kept_cnt = 0

            for idx, sha in enumerate(targets, 1):
                # 优先复用持久化人脸缓存按当前阈值秒级重评，仅无缓存的新图才运行 ONNX 检测
                detail, err = self.get_face_detail(sha, force_compute=False, reeval_cache=True)
                if detail and not err:
                    meta = pipeline._compact_face_meta(detail)
                    if meta and detail.get("filtered"):
                        with pipeline.DATA_LOCK:
                            cur_reg = pipeline.load_registry(self.registry_path)
                            r = cur_reg.get(sha)
                            if r and r.get("status") == "review":
                                old_row = deepcopy(r)
                                old_saved = r.get("saved") or ""
                                if old_saved and _is_under(old_saved, self.pending_dir):
                                    _safe_remove_managed(self.cfg, old_saved, sha)
                                reasons = "/".join(detail.get("reasons") or [])
                                r["status"] = "skipped"
                                r["saved"] = ""
                                r["best_face"] = meta
                                r["reviewed"] = "auto_filtered"
                                r["reviewed_at"] = now_iso
                                r["note"] = _append_note(r.get("note"), "[背景糊图过滤:%s]" % reasons)
                                self._commit_registry(cur_reg)
                                undo_entries.append({"sha": sha, "old_row": old_row, "action": "reject"})
                                filtered_cnt += 1
                    elif meta:
                        updates_meta[sha] = meta
                        kept_cnt += 1
                with self._refine_lock:
                    self._refine_state.update(done=idx, filtered=filtered_cnt, kept=kept_cnt)

                if len(updates_meta) >= 20:
                    with pipeline.DATA_LOCK:
                        cur_reg = pipeline.load_registry(self.registry_path)
                        for s_k, m_v in updates_meta.items():
                            if s_k in cur_reg:
                                cur_reg[s_k]["best_face"] = m_v
                        self._commit_registry(cur_reg)
                    updates_meta.clear()

            if updates_meta:
                with pipeline.DATA_LOCK:
                    cur_reg = pipeline.load_registry(self.registry_path)
                    for s_k, m_v in updates_meta.items():
                        if s_k in cur_reg:
                            cur_reg[s_k]["best_face"] = m_v
                    self._commit_registry(cur_reg)
            if undo_entries:
                with pipeline.DATA_LOCK:
                    self._undo.append({"action": "refine", "entries": undo_entries})
        except Exception as e:
            with self._refine_lock:
                self._refine_state["error"] = str(e)
        finally:
            with self._refine_lock:
                self._refine_state["running"] = False

    def start_refine_pending(self):
        with self._refine_lock:
            if self._refine_state["running"]:
                return {"ok": True, "already_running": True, **self._refine_state}
            self._refine_state.update(running=True, done=0, total=0, filtered=0, kept=0, error="")
        t = threading.Thread(target=self._run_refine_pending, daemon=True, name="refine-pending")
        t.start()
        return {"ok": True, "started": True}

    def update_config(self, payload):
        try:
            m = float(payload.get("match_threshold"))
            rv = float(payload.get("review_threshold"))
        except (TypeError, ValueError):
            return {"ok": False, "error": "阈值必须是数字"}
        if not (0.10 <= rv < m <= 0.99):
            return {"ok": False, "error": "需满足 0.10 <= 待确认阈值 < 命中阈值 <= 0.99"}

        updates = {"match_threshold": round(m, 4), "review_threshold": round(rv, 4)}
        if payload.get("min_face_px") is not None and str(payload.get("min_face_px")) != "":
            px = int(float(payload["min_face_px"]))
            if not (0 <= px <= 400):
                return {"ok": False, "error": "最小人脸像素需在 0 ~ 400 之间"}
            updates["min_face_px"] = px
        if payload.get("min_rel_size") is not None and str(payload.get("min_rel_size")) != "":
            rel = float(payload["min_rel_size"])
            if not (0.0 <= rel <= 1.0):
                return {"ok": False, "error": "相对大小比需在 0 ~ 1 之间"}
            updates["min_rel_size"] = round(rel, 3)
        if payload.get("min_blur") is not None and str(payload.get("min_blur")) != "":
            bl = float(payload["min_blur"])
            if not (0.0 <= bl <= 500.0):
                return {"ok": False, "error": "清晰度下限需在 0 ~ 500 之间"}
            updates["min_blur"] = round(bl, 1)

        with pipeline.DATA_LOCK:
            for k, v in updates.items():
                self.cfg["face"][k] = v
            _update_yaml_face_params(self.config_path, updates)
        return {"ok": True, **updates}

    def update_notify(self, payload):
        payload = payload or {}
        try:
            updates = {
                "bark_url": _validate_http_url(payload.get("bark_url"), "Bark 地址"),
                "webhook_url": _validate_http_url(payload.get("webhook_url"), "Webhook 地址"),
                "web_url": _validate_http_url(payload.get("web_url"), "审核台跳转链接"),
            }
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        with pipeline.DATA_LOCK:
            self.cfg.setdefault("notify", {})
            for k, v in updates.items():
                self.cfg["notify"][k] = v
            _update_yaml_notify_params(self.config_path, updates)
        return {"ok": True, **updates}

    def test_notify(self, payload=None):
        payload = payload or {}
        saved = self.cfg.get("notify") or {}
        try:
            bark_url = _validate_http_url(
                payload["bark_url"] if "bark_url" in payload else saved.get("bark_url"),
                "Bark 地址",
            )
            webhook_url = _validate_http_url(
                payload["webhook_url"] if "webhook_url" in payload else saved.get("webhook_url"),
                "Webhook 地址",
            )
            web_url = _validate_http_url(
                payload["web_url"] if "web_url" in payload else saved.get("web_url"),
                "审核台跳转链接",
            )
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        subject = (self.cfg.get("app") or {}).get("subject_name") or "目标人物"
        return notify.send_test(
            bark_url=bark_url,
            webhook_url=webhook_url,
            web_url=web_url,
            subject=subject,
        )


def _handle_ingest(handler, state, parsed):
    """处理带令牌校验的流式 HTTP 媒体上传（POST /api/ingest）。"""
    expected = str((state.cfg.get("ingest") or {}).get("token") or "").strip()
    if not expected:
        handler._send_json({"ok": False, "error": "未配置 ingest.token，HTTP 上传接口未启用"}, 403)
        return

    provided = (handler.headers.get("X-Ingest-Token") or "").strip()
    if not provided:
        auth = (handler.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        handler._send_json({"ok": False, "error": "无效的上传令牌"}, 401)
        return

    qs = parse_qs(parsed.query)
    raw_name = (qs.get("filename") or [""])[0].strip()
    if not raw_name or "/" in raw_name or "\\" in raw_name or raw_name.startswith("."):
        handler._send_json({"ok": False, "error": "无效的文件名"}, 400)
        return
    filename = os.path.basename(raw_name)
    if filename != raw_name or filename.startswith("."):
        handler._send_json({"ok": False, "error": "无效的文件名"}, 400)
        return
    ext = os.path.splitext(filename)[1].lower()
    if ext not in media.IMAGE_EXTS and ext not in media.VIDEO_EXTS:
        handler._send_json({"ok": False, "error": "不支持的媒体扩展名: %s" % (ext or "无")}, 400)
        return

    date = (qs.get("date") or [""])[0].strip()
    if date:
        if not _DATE_RE.match(date):
            handler._send_json({"ok": False, "error": "无效的日期格式，需为 YYYY-MM-DD"}, 400)
            return
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            handler._send_json({"ok": False, "error": "无效的日期，需为合法 YYYY-MM-DD"}, 400)
            return
    else:
        date = datetime.now().strftime("%Y-%m-%d")

    mtime_val = None
    raw_mtime = (qs.get("mtime") or [""])[0].strip()
    if raw_mtime:
        try:
            mv = float(raw_mtime)
            if mv > 0:
                mtime_val = mv
        except ValueError:
            pass

    try:
        length = int(handler.headers.get("Content-Length") or "0")
    except ValueError:
        handler._send_json({"ok": False, "error": "无效的 Content-Length"}, 400)
        return
    if length <= 0:
        handler._send_json({"ok": False, "error": "上传内容为空"}, 400)
        return
    if length > _MAX_INGEST_BYTES:
        handler._send_json({"ok": False, "error": "文件超过大小上限（512 MB）"}, 413)
        return

    dest_dir = os.path.join(state.cfg["paths"]["incoming"], date)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, filename)
    tmp = os.path.join(dest_dir, ".%s.%d.%d.part" % (filename, os.getpid(), threading.get_ident()))
    try:
        remaining = length
        with open(tmp, "wb") as f:
            while remaining > 0:
                chunk = handler.rfile.read(min(65536, remaining))
                if not chunk:
                    raise EOFError("上传数据不完整")
                f.write(chunk)
                remaining -= len(chunk)
        if mtime_val is not None:
            try:
                os.utime(tmp, (mtime_val, mtime_val))
            except OSError:
                pass
        os.replace(tmp, dest)
    except EOFError:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        handler._send_json({"ok": False, "error": "上传数据不完整"}, 400)
        return
    except Exception as e:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        handler._send_json({"ok": False, "error": str(e)}, 500)
        return

    handler._send_json({"ok": True, "path": "%s/%s" % (date, filename), "size": length})


def _make_thumb_bytes(path, width=480):
    ext = os.path.splitext(path)[1].lower()
    if ext in media.VIDEO_EXTS:
        return _VIDEO_SVG, "image/svg+xml"
    if ext in media.HEIC_EXTS:
        media._ensure_heif()
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        im.thumbnail((width, width), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82, optimize=True)
        return buf.getvalue(), "image/jpeg"


def _build_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # 静音常规缩略图请求日志，保持容器日志清爽
            pass

        def _send_json(self, obj, status=200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_bytes(self, data, content_type, status=200, cache="public, max-age=86400"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if cache:
                self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            if length > 2 * 1024 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _serve_file_range(self, path):
            ext = os.path.splitext(path)[1].lower()
            if ext in media.HEIC_EXTS:
                media._ensure_heif()
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=92)
                self._send_bytes(buf.getvalue(), "image/jpeg", cache="public, max-age=3600")
                return

            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            size = os.path.getsize(path)
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else size - 1
                start = max(0, min(start, size - 1))
                end = max(start, min(end, size - 1))
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                with open(path, "rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(65536, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def do_GET(self):
            parsed = urlparse(self.path)
            p = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if p in ("/", "/index.html"):
                    with open(_UI_PATH, "rb") as f:
                        html = f.read()
                    self._send_bytes(html, "text/html; charset=utf-8", cache="no-store")
                    return
                if p == "/api/stats":
                    self._send_json(state.get_stats())
                    return
                if p == "/api/pending":
                    sort = (qs.get("sort") or ["score_desc"])[0]
                    min_s = float(qs["min_score"][0]) if qs.get("min_score") and qs["min_score"][0] != "" else None
                    max_s = float(qs["max_score"][0]) if qs.get("max_score") and qs["max_score"][0] != "" else None
                    page = int((qs.get("page") or ["1"])[0])
                    page_size = int((qs.get("page_size") or ["24"])[0])
                    self._send_json(state.list_pending(sort, min_s, max_s, page, page_size))
                    return
                if p == "/api/matched":
                    date_f = (qs.get("date") or [""])[0]
                    page = int((qs.get("page") or ["1"])[0])
                    page_size = int((qs.get("page_size") or ["36"])[0])
                    self._send_json(state.list_matched(date_f, page, page_size))
                    return
                if p == "/api/excluded":
                    kind = (qs.get("kind") or ["all"])[0]
                    page = int((qs.get("page") or ["1"])[0])
                    page_size = int((qs.get("page_size") or ["24"])[0])
                    self._send_json(state.list_excluded(kind, page, page_size))
                    return
                if p == "/api/pending/refine":
                    self._send_json(state.get_refine_status())
                    return
                if p.startswith("/api/face/"):
                    sha = p[len("/api/face/"):].strip()
                    detail, err = state.get_face_detail(sha)
                    if err:
                        code = 400 if err == "invalid sha256" else 404
                        self._send_json({"ok": False, "error": err}, code)
                        return
                    self._send_json({"ok": True, **detail})
                    return
                if p.startswith("/api/face_crop/"):
                    sha = p[len("/api/face_crop/"):].strip()
                    size = int((qs.get("size") or ["180"])[0])
                    data, ctype, err = state.get_face_crop_bytes(sha, size=size)
                    if err:
                        code = 400 if err == "invalid sha256" else 404
                        self._send_json({"ok": False, "error": err}, code)
                        return
                    self._send_bytes(data, ctype, cache="public, max-age=86400")
                    return
                if p.startswith("/api/thumb/"):
                    sha = p[len("/api/thumb/"):].strip()
                    if not _SHA_RE.match(sha):
                        self._send_json({"error": "invalid sha256"}, 400)
                        return
                    w = int((qs.get("w") or ["480"])[0])
                    w = 240 if w <= 240 else (480 if w <= 480 else 960)
                    row = state.get_registry().get(sha)
                    if not row:
                        self._send_json({"error": "not found"}, 404)
                        return
                    fpath = _resolve_media_path(state.cfg, row)
                    if not fpath:
                        self._send_json({"error": "file missing"}, 404)
                        return
                    cache_file = os.path.join(_THUMB_DIR, "%s_%d.jpg" % (sha, w))
                    if os.path.splitext(fpath)[1].lower() not in media.VIDEO_EXTS and os.path.exists(cache_file):
                        with open(cache_file, "rb") as f:
                            self._send_bytes(f.read(), "image/jpeg")
                        return
                    data, ctype = _make_thumb_bytes(fpath, width=w)
                    if ctype == "image/jpeg":
                        try:
                            tmp = cache_file + ".part"
                            with open(tmp, "wb") as f:
                                f.write(data)
                            os.replace(tmp, cache_file)
                        except OSError:
                            pass
                    self._send_bytes(data, ctype)
                    return
                if p.startswith("/api/media/"):
                    sha = p[len("/api/media/"):].strip()
                    if not _SHA_RE.match(sha):
                        self._send_json({"error": "invalid sha256"}, 400)
                        return
                    row = state.get_registry().get(sha)
                    if not row:
                        self._send_json({"error": "not found"}, 404)
                        return
                    fpath = _resolve_media_path(state.cfg, row)
                    if not fpath:
                        self._send_json({"error": "file missing"}, 404)
                        return
                    self._serve_file_range(fpath)
                    return
                self._send_json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        def do_POST(self):
            parsed = urlparse(self.path)
            p = parsed.path
            try:
                if p == "/api/ingest":
                    _handle_ingest(self, state, parsed)
                    return
                body = self._read_json()
                if p == "/api/review/confirm":
                    shas = body.get("sha256s") or ([] if not body.get("sha256") else [body["sha256"]])
                    enroll = bool(body.get("enroll", False))
                    res = state.confirm(shas, enroll=enroll)
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/review/reject":
                    shas = body.get("sha256s") or ([] if not body.get("sha256") else [body["sha256"]])
                    res = state.reject(shas)
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/review/batch":
                    res = state.batch_review(body.get("confirm") or [], body.get("reject") or [])
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/matched/reject":
                    shas = body.get("sha256s") or ([] if not body.get("sha256") else [body["sha256"]])
                    res = state.reject_matched(shas)
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/review/negative":
                    res = state.mark_negative(body.get("sha256"))
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/review/undo":
                    res = state.undo()
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/pending/refine":
                    res = state.start_refine_pending()
                    self._send_json(res)
                    return
                if p == "/api/excluded/restore":
                    shas = body.get("sha256s") or ([] if not body.get("sha256") else [body["sha256"]])
                    target = body.get("target") or "pending"
                    res = state.restore_excluded(shas, target=target)
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/config":
                    res = state.update_config(body)
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/notify/config":
                    res = state.update_notify(body)
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                if p == "/api/notify/test":
                    res = state.test_notify(body)
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return
                self._send_json({"error": "not found"}, 404)
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, 500)

    return Handler


def run_web(cfg, host="0.0.0.0", port=8765, config_path=None):
    state = AppState(cfg, config_path=config_path)
    server = ThreadingHTTPServer((host, int(port)), _build_handler(state))
    pipeline.log("Web 审核台已启动: http://%s:%d" % (host, int(port)))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def serve_all(cfg, host="0.0.0.0", port=8765, config_path=None):
    t = threading.Thread(
        target=pipeline.watch,
        args=(cfg, config_path),
        daemon=True,
        name="facesieve-watch",
    )
    t.start()
    run_web(cfg, host=host, port=port, config_path=config_path)
