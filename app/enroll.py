import hashlib
import os
import re
import sys

import numpy as np

from . import config as cfgmod
from . import face, media

OUTLIER_CENTER_THRESHOLD = 0.45


def _sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sanitize_person_name(name):
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", (name or "").strip()).strip("._")
    if not cleaned:
        raise ValueError("人物名称不能为空或仅含非法字符")
    return cleaned


def _leave_one_out_center_sims(emb):
    """计算每张注册照与其余照片均值中心向量的余弦相似度，识别单张或多张混入的错图。"""
    emb = face.normalize_embeddings(emb)
    total = emb.sum(axis=0)
    sims = np.zeros(len(emb), dtype=np.float32)
    for i in range(len(emb)):
        other = total - emb[i]
        norm = float(np.linalg.norm(other))
        if norm > 1e-8:
            sims[i] = float(emb[i] @ (other / norm))
    return sims


def enroll_folder(cfg, folder, reset=False, person=None, negative=False):
    folder = os.path.abspath(os.path.expanduser(folder))
    if not os.path.isdir(folder):
        print("[enroll] 目录不存在: %s" % folder)
        sys.exit(1)

    if negative:
        profile = cfgmod.negative_profile_path(cfg)
        label = "负样本排除库"
        min_required = 1
    elif person:
        safe_name = _sanitize_person_name(person)
        profile = os.path.join(cfgmod.profiles_dir(cfg), safe_name + ".npz")
        label = "人物[%s]" % safe_name
        min_required = 3
    else:
        profile = cfgmod.profile_path(cfg)
        label = "默认人物"
        min_required = 3

    files = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if os.path.isfile(p) and os.path.splitext(name)[1].lower() in media.IMAGE_EXTS:
            files.append(p)
    if not files:
        print("[enroll] 目录里没有图片: %s" % folder)
        sys.exit(1)

    old_e, old_sources, old_shas = None, [], []
    if not reset and os.path.exists(profile):
        try:
            old_e, old_sources, old_shas = face.load_profile_full(profile)
        except Exception as e:
            print("[enroll] 旧档案读取失败（%s），将覆盖重建" % e)
            old_e, old_sources, old_shas = None, [], []

    known_shas = {s for s in old_shas if s}
    legacy_names = {src for src, sha in zip(old_sources, old_shas) if not sha}

    to_process = []
    skipped_dup = 0
    for p in files:
        bname = os.path.basename(p)
        try:
            sha = _sha256_file(p)
        except OSError as e:
            print("[enroll] 跳过无法读取的文件 %s: %s" % (bname, e))
            continue
        if sha in known_shas or (bname in legacy_names):
            skipped_dup += 1
            continue
        known_shas.add(sha)
        to_process.append((p, sha))

    if skipped_dup:
        print("[enroll] 跳过已注册过的重复照片 %d 张" % skipped_dup)

    embs, sources, shas = [], [], []
    min_frac = float(cfg["face"].get("min_face_frac", 0.02))
    if to_process:
        print("[enroll] 正在为 %s 提取 %d 张新照片..." % (label, len(to_process)))
        app = face.get_app(cfg)
        for p, sha in to_process:
            bname = os.path.basename(p)
            img, err = media.read_image_with_reason(p)
            if img is None:
                print("[enroll] 跳过无法读取的图片 %s: %s" % (bname, err))
                continue
            faces = face.detect(app, img)
            img_w = img.shape[1]
            valid_faces = [
                f for f in faces
                if getattr(f, "normed_embedding", None) is not None
                and (img_w <= 0 or (f.bbox[2] - f.bbox[0]) / img_w >= min_frac)
                and float(getattr(f, "det_score", 1.0)) >= 0.5
            ]
            if not valid_faces:
                print("[enroll] 未检测到有效清晰人脸，跳过: %s" % bname)
                continue
            if len(valid_faces) > 1:
                print("[enroll] 注意 %s 有 %d 张人脸，取最大的一张（注册照建议用目标单人照）"
                      % (bname, len(valid_faces)))
            f = face.largest_face(valid_faces)
            embs.append(f.normed_embedding.astype(np.float32))
            sources.append(bname)
            shas.append(sha)
            print("[enroll] 已提取: %s" % bname)

    if old_e is not None and len(old_sources) > 0:
        if embs:
            all_emb = np.vstack([old_e, np.stack(embs)])
            all_sources = old_sources + sources
            all_shas = old_shas + shas
            print("[enroll] 追加注册 %d 张（%s 共 %d 张）" % (len(sources), label, len(all_sources)))
        else:
            all_emb = old_e
            all_sources = old_sources
            all_shas = old_shas
            print("[enroll] 本次无新增有效照片，保持现有档案（%s 共 %d 张）" % (label, len(all_sources)))
    else:
        if not embs:
            print("[enroll] 未提取到任何有效人脸，注册失败")
            sys.exit(1)
        all_emb = np.stack(embs)
        all_sources = sources
        all_shas = shas

    if len(all_sources) < min_required:
        print("[enroll] 有效照片共 %d 张（不足 %d 张），注册失败。" % (len(all_sources), min_required))
        sys.exit(1)

    if embs or reset or not os.path.exists(profile):
        face.save_profile(profile, all_emb, all_sources, all_shas)
        print("[enroll] %s 共注册 %d 张，已保存: %s" % (label, len(all_sources), profile))

    if not negative and len(all_emb) >= 2:
        center_sims = _leave_one_out_center_sims(all_emb)
        worst = int(np.argmin(center_sims))
        outliers = [
            (all_sources[i], float(center_sims[i]))
            for i in range(len(all_sources))
            if center_sims[i] < OUTLIER_CENTER_THRESHOLD
        ]
        print("[enroll] 一致性检查：最低中心相似度 %.2f（%s）" % (center_sims[worst], all_sources[worst]))
        if outliers:
            bad_str = "，".join("%s(%.2f)" % (name, sc) for name, sc in outliers)
            print("[enroll] ⚠️ 发现疑似非同一人或低质量照片：%s" % bad_str)
            reset_flag = ("--person %s " % person) if person else ""
            print("[enroll]    建议剔除上述照片后执行: python run.py enroll --reset %s%s" % (reset_flag, folder))
