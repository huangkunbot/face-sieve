import os

import cv2
import numpy as np

from . import config as cfgmod

_app = None


def get_app(cfg):
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name="buffalo_l",
            root=os.path.expanduser(cfg["face"]["model_root"]),
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        det = int(cfg["face"].get("det_size", 960))
        app.prepare(ctx_id=-1, det_size=(det, det))
        _app = app
        print("[face] 模型已加载: buffalo_l（SCRFD 检测 det=%d + ArcFace 识别，CPU）" % det, flush=True)
    return _app


def detect(app, img_bgr):
    return app.get(img_bgr)


def normalize_embeddings(emb):
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return emb / norms


def face_blur_score(img_bgr, bbox):
    """计算归一化至 128x128 灰度人脸区域的拉普拉斯方差（越大越清晰）。"""
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(cv2.resize(crop, (128, 128)), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _sim_score(enrolled, emb, top_k=2):
    top_k = max(1, int(top_k))
    k = 1 if len(enrolled) <= 3 else min(top_k, len(enrolled))
    sims = enrolled @ emb
    if k == 1:
        return float(sims.max())
    return float(np.partition(sims, -k)[-k:].mean())


def _match_single_profile(faces_meta, enrolled, face_cfg, negative_emb=None):
    top_k = max(1, int(face_cfg.get("top_k", 2)))
    review_th = float(face_cfg.get("review_threshold", 0.46))
    match_th = float(face_cfg.get("match_threshold", 0.55))
    neg_margin = float(face_cfg.get("negative_margin", 0.03))
    neg_floor = max(0.35, match_th - 0.05)

    best_pass = None
    best_any = None
    for fm in faces_meta:
        emb = fm["emb"]
        score = _sim_score(enrolled, emb, top_k=top_k)
        reasons = list(fm["base_reasons"])

        neg_sim = None
        if negative_emb is not None and len(negative_emb) > 0:
            neg_sim = float((negative_emb @ emb).max())
            if neg_sim >= max(neg_floor, score - neg_margin):
                reasons.append("负样本排除%.2f" % neg_sim)

        detail = {
            "score": round(score, 4),
            "bbox_norm": fm["bbox_norm"],
            "face_px": fm["face_px"],
            "width_frac": fm["width_frac"],
            "rel_size": fm["rel_size"],
            "det_score": fm["det_score"],
            "blur": fm["blur"],
            "filtered": bool(reasons),
            "reasons": reasons,
        }
        if neg_sim is not None:
            detail["neg_sim"] = round(neg_sim, 4)

        if best_any is None or detail["score"] > best_any["score"]:
            best_any = detail
        if not reasons:
            if best_pass is None or detail["score"] > best_pass["score"]:
                best_pass = detail

    if best_pass is not None and (
        best_any is None or best_any is best_pass or best_pass["score"] >= review_th
    ):
        return best_pass["score"], best_pass
    if best_any is not None and best_any.get("filtered"):
        out = dict(best_any)
        out["raw_score"] = best_any["score"]
        return 0.0, out
    if best_pass is not None:
        return best_pass["score"], best_pass
    return 0.0, None


def _extract_faces_meta(faces, img_bgr, face_cfg):
    h, w = img_bgr.shape[:2]
    min_frac = float(face_cfg.get("min_face_frac", 0.02))
    min_px = float(face_cfg.get("min_face_px", 45))
    min_rel = float(face_cfg.get("min_rel_size", 0.35))
    min_blur = float(face_cfg.get("min_blur", 38.0))
    min_det = float(face_cfg.get("min_det_score", 0.50))

    valid_faces = [f for f in faces if getattr(f, "normed_embedding", None) is not None]
    if not valid_faces:
        return []
    max_fw = max(max(1.0, float(f.bbox[2] - f.bbox[0])) for f in valid_faces)
    out = []
    for f in valid_faces:
        x1, y1, x2, y2 = [float(v) for v in f.bbox]
        fw = max(1.0, x2 - x1)
        w_frac = (fw / w) if w > 0 else 0.0
        rel_size = fw / max_fw
        det_score = float(getattr(f, "det_score", 1.0))
        blur = face_blur_score(img_bgr, f.bbox)
        reasons = []
        if min_frac > 0 and w_frac < min_frac:
            reasons.append("占比%.3f" % w_frac)
        if min_px > 0 and fw < min_px:
            reasons.append("过小%dpx" % int(round(fw)))
        if min_rel > 0 and rel_size < min_rel:
            reasons.append("背景占比%.2f" % rel_size)
        if min_blur > 0 and blur < min_blur:
            reasons.append("模糊%.0f" % blur)
        if min_det > 0 and det_score < min_det:
            reasons.append("置信度%.2f" % det_score)
        bbox_norm = [
            round(max(0.0, min(1.0, x1 / w)) if w > 0 else 0.0, 4),
            round(max(0.0, min(1.0, y1 / h)) if h > 0 else 0.0, 4),
            round(max(0.0, min(1.0, x2 / w)) if w > 0 else 0.0, 4),
            round(max(0.0, min(1.0, y2 / h)) if h > 0 else 0.0, 4),
        ]
        out.append({
            "emb": f.normed_embedding.astype(np.float32),
            "bbox_norm": bbox_norm,
            "face_px": int(round(fw)),
            "width_frac": round(w_frac, 4),
            "rel_size": round(rel_size, 3),
            "det_score": round(det_score, 3),
            "blur": round(blur, 1),
            "base_reasons": reasons,
        })
    return out


def best_match(faces, enrolled, img_bgr, face_cfg, negative_emb=None):
    """评估单个人物档案与画面人脸的相似度，并应用背景/模糊/负样本质量过滤。"""
    if enrolled is None or len(enrolled) == 0 or len(faces) == 0:
        return 0.0, None
    faces_meta = _extract_faces_meta(faces, img_bgr, face_cfg)
    if not faces_meta:
        return 0.0, None
    return _match_single_profile(faces_meta, enrolled, face_cfg, negative_emb=negative_emb)


def best_match_multi(faces, profiles, img_bgr, face_cfg, negative_emb=None):
    """同时评估多个人物档案（{person: embeddings}），返回 (per_person, best_person, best_score, best_detail)。"""
    if not profiles or len(faces) == 0:
        return {}, None, 0.0, None
    faces_meta = _extract_faces_meta(faces, img_bgr, face_cfg)
    if not faces_meta:
        return {}, None, 0.0, None

    per_person = {}
    best_person = None
    best_score_val = 0.0
    best_detail = None
    best_filt_person = None
    best_filt_raw = -1.0
    best_filt_detail = None

    for name, emb in profiles.items():
        if emb is None or len(emb) == 0:
            continue
        sc, det = _match_single_profile(faces_meta, emb, face_cfg, negative_emb=negative_emb)
        per_person[name] = (sc, det)
        if det and not det.get("filtered"):
            if best_detail is None or sc > best_score_val:
                best_person = name
                best_score_val = sc
                best_detail = det
        elif det and det.get("filtered"):
            raw = float(det.get("raw_score") or 0.0)
            if raw > best_filt_raw:
                best_filt_raw = raw
                best_filt_person = name
                best_filt_detail = det

    if best_detail is not None:
        return per_person, best_person, best_score_val, best_detail
    if best_filt_detail is not None:
        return per_person, best_filt_person, 0.0, best_filt_detail
    return per_person, None, 0.0, None


def best_score(faces, enrolled, img_w, min_face_frac, top_k=2):
    """兼容旧接口：返回画面中所有人脸与注册档案的最高相似度（仅按宽度比例过滤）。"""
    if enrolled is None or len(enrolled) == 0 or len(faces) == 0:
        return 0.0
    top_k = max(1, int(top_k))
    k = 1 if len(enrolled) <= 3 else min(top_k, len(enrolled))

    best = 0.0
    for f in faces:
        if getattr(f, "normed_embedding", None) is None:
            continue
        x1, _, x2, _ = f.bbox
        if img_w > 0 and (x2 - x1) / img_w < min_face_frac:
            continue
        sims = enrolled @ f.normed_embedding.astype(np.float32)
        if k == 1:
            s = float(sims.max())
        else:
            s = float(np.partition(sims, -k)[-k:].mean())
        if s > best:
            best = s
    return best


def largest_face(faces):
    return sorted(
        faces,
        key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
        reverse=True,
    )[0]


def load_profile(path):
    if not os.path.exists(path):
        return None
    with np.load(path) as z:
        emb = z["embeddings"].astype(np.float32)
    return normalize_embeddings(emb)


def load_profile_full(path):
    if not os.path.exists(path):
        return None, [], []
    with np.load(path) as z:
        emb = normalize_embeddings(z["embeddings"])
        sources = [str(s) for s in z["sources"].tolist()]
        if "sha256s" in z:
            shas = [str(s) for s in z["sha256s"].tolist()]
        else:
            shas = [""] * len(sources)
    if len(shas) < len(sources):
        shas.extend([""] * (len(sources) - len(shas)))
    return emb, sources, shas


def load_all_profiles(cfg):
    """加载所有目标人物档案及负样本库。

    优先读取 data/profiles/*.npz（跳过 _negative.npz）；
    若不存在多人物档案，则向后兼容回退读取单人 data/profile.npz（名称为 "default"）。
    返回 (profiles_dict, negative_emb_or_none, is_multi_mode)。
    """
    profiles = {}
    pdir = cfgmod.profiles_dir(cfg)
    if os.path.isdir(pdir):
        for fname in sorted(os.listdir(pdir)):
            if not fname.endswith(".npz") or fname.startswith("_"):
                continue
            name = fname[:-4].strip()
            if not name:
                continue
            emb = load_profile(os.path.join(pdir, fname))
            if emb is not None and len(emb) > 0:
                profiles[name] = emb

    is_multi = len(profiles) > 0
    if not is_multi:
        legacy = load_profile(cfgmod.profile_path(cfg))
        if legacy is not None and len(legacy) > 0:
            profiles["default"] = legacy

    neg_path = cfgmod.negative_profile_path(cfg)
    neg_emb = load_profile(neg_path) if os.path.exists(neg_path) else None
    return profiles, neg_emb, is_multi


def save_profile(path, embeddings, sources, sha256s=None):
    emb = normalize_embeddings(embeddings)
    if sha256s is None:
        sha256s = [""] * len(sources)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".tmp.npz"
    np.savez_compressed(
        tmp_path,
        embeddings=emb,
        sources=np.array(sources),
        sha256s=np.array(sha256s),
    )
    os.replace(tmp_path, path)
