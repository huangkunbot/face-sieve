import os
from copy import deepcopy

import yaml

DEFAULTS = {
    "app": {
        "title": "人物照片审核台",
        "subject_name": "目标人物",
    },
    "paths": {
        "incoming": "./incoming",
        "out": "./library",
        "data": "./data",
    },
    "face": {
        "model_root": "./models",
        "det_size": 960,
        "match_threshold": 0.55,
        "review_threshold": 0.46,
        "min_face_frac": 0.02,
        "min_face_px": 45,
        "min_rel_size": 0.35,
        "min_blur": 38.0,
        "min_det_score": 0.50,
        "negative_margin": 0.03,
        "top_k": 2,
    },
    "video": {
        "fps": 1.0,
        "max_frames": 600,
        "frame_quality": 3,
        "max_width": 1920,
        "chunk_sec": 60,
    },
    "watch": {
        "interval_sec": 30,
        "stable_sec": 5,
    },
    "notify": {
        "bark_url": "",
        "webhook_url": "",
        "web_url": "",
    },
    "ingest": {
        "token": "",
    },
}

_ENV_PATHS = {
    "incoming": "INCOMING_DIR",
    "out": "OUT_DIR",
    "data": "DATA_DIR",
}

_ENV_OVERRIDES = (
    ("app", "title", "ALBUM_TITLE"),
    ("app", "subject_name", "SUBJECT_NAME"),
    ("notify", "bark_url", "NOTIFY_BARK_URL"),
    ("notify", "webhook_url", "NOTIFY_WEBHOOK_URL"),
    ("notify", "web_url", "WEB_PUBLIC_URL"),
    ("ingest", "token", "INGEST_TOKEN"),
)


def _merge(base, over):
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _merge(base[key], val)
        else:
            base[key] = val


def _has_buffalo_l(root):
    return os.path.isdir(os.path.join(root, "models", "buffalo_l"))


def _resolve_model_root(configured_root, explicit_env=False):
    root = os.path.abspath(os.path.expanduser(configured_root))
    if explicit_env or _has_buffalo_l(root):
        return root
    for candidate in ("./models", "~/.insightface"):
        cand = os.path.abspath(os.path.expanduser(candidate))
        if _has_buffalo_l(cand):
            return cand
    return root


def load(path=None):
    cfg = deepcopy(DEFAULTS)
    if path is not None:
        if not os.path.exists(path):
            raise FileNotFoundError("配置文件不存在: %s" % path)
        cfg_path = path
    else:
        cfg_path = "config.yaml" if os.path.exists("config.yaml") else None

    if cfg_path:
        with open(cfg_path, "r", encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})

    for key, env in _ENV_PATHS.items():
        val = os.environ.get(env)
        if val:
            cfg["paths"][key] = val

    for section, key, env in _ENV_OVERRIDES:
        val = os.environ.get(env)
        if val:
            cfg[section][key] = val

    env_root = os.environ.get("INSIGHTFACE_MODEL_ROOT")
    if env_root:
        cfg["face"]["model_root"] = _resolve_model_root(env_root, explicit_env=True)
    else:
        cfg["face"]["model_root"] = _resolve_model_root(cfg["face"]["model_root"], explicit_env=False)

    for key in ("incoming", "out", "data"):
        cfg["paths"][key] = os.path.abspath(os.path.expanduser(cfg["paths"][key]))
        os.makedirs(cfg["paths"][key], exist_ok=True)
    return cfg


def profile_path(cfg):
    return os.path.join(cfg["paths"]["data"], "profile.npz")


def profiles_dir(cfg):
    return os.path.join(cfg["paths"]["data"], "profiles")


def negative_profile_path(cfg):
    return os.path.join(profiles_dir(cfg), "_negative.npz")
