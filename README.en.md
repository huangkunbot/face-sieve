# FaceSieve

[中文文档](README.md) · 100% Local & Offline · Privacy-First Face Pre-Filter for Self-Hosted Photo Libraries

Many self-hosters run Immich, Synology Photos, or UGREEN Photos, but **do not want tens of thousands of noisy group-chat images of strangers flooding their family timeline**.

**FaceSieve** acts as a lightweight, offline pre-filter powered by InsightFace (`buffalo_l`) and `ffmpeg`. It watches any incoming media folder, extracts only the people you care about, filters out blurry background passersby and duplicates, archives originals by real capture date (EXIF / `creation_time`), and includes a mobile-friendly Web Review UI.

```mermaid
flowchart LR
    A["Collectors<br/>DingTalk / WeChat .dat / Telegram / Any Folder"] --> B["incoming/"]
    B --> C["Local Face Engine<br/>InsightFace + Blur/Background Filter + Negative Profile"]
    C -->|"High confidence"| D["library/<date>/ or <person>/<date>/"]
    C -->|"Borderline score"| E["data/pending/"]
    C -->|"Filtered / Low"| F["data/index.csv"]
    E --> G["Built-in Web Review UI (:8765)<br/>Tap-to-mark · Face Box · Active Learning"]
    G --> D
    G -->|"Enroll / Exclude"| C
    C -->|"Optional summary"| H["Bark / Webhook"]
```

## Key Features

- **100% Local & Offline**: All face embeddings and photos stay strictly on your own hardware. Zero cloud APIs.
- **Multi-Person Routing with Hardlinks**: Supports both legacy single-person mode (`data/profile.npz` -> `library/<date>/`) and multi-person mode (`data/profiles/<name>.npz` -> `library/<person>/<date>/`). Group photos matching multiple people use OS hardlinks to avoid duplicate storage.
- **Negative Exclusion Profile**: Add look-alike classmates or frequent false positives to `_negative.npz` with one click in the Web UI (or via CLI) to automatically suppress them in future scans.
- **Background Passerby & Blur Filtering**: Combines **relative face size ratio** (`target_face_width / largest_face_width`, preserving full class group shots while rejecting blurry background passersby in close-ups), minimum pixel width, detection score, and Laplacian sharpness variance.
- **Zero-Dependency Built-in Web Review UI (`:8765`)**:
  - Mobile- and desktop-friendly single-page UI with no external CDN requests.
  - Staged tap-to-mark grid (photos stay in place until you submit) and keyboard-driven Focus review mode.
  - Automatic matched-face bounding box overlay (solid green = clear subject, dashed orange = suspected blurry/background) plus zoomed face crop preview and quality badges.
  - Dedicated **Excluded** tab for inspecting and one-click restoring auto-filtered or rejected items (originals remain untouched in `incoming/`).
  - 50-step undo stack, score distribution histogram, live threshold editing, and an inline notification settings & test panel (Bark / WeCom / Feishu / Webhook).
- **Production-Ready Media Pipeline**: HEIC/HEIF support via `pillow-heif`, chunked video frame extraction with early stop on match, EXIF/`creation_time` capture dating, SHA256 deduplication with `seen_dups.jsonl` caching, and optional Bark/Webhook summary notifications.

## Use Cases

- **School & daycare group chats**: Automatically pull only photos/videos containing your child into your family album.
- **Multi-child households & digital frames**: Route photos into separate folders per family member or feed a grandparent photo frame.
- **Events / weddings / team offsites**: Sort large photo dumps into per-person delivery folders.
- **Telegram family groups**: Pair with `collectors/telegram_bot.py` for hands-off media ingestion.

## Quick Start (Docker Compose)

```bash
cp .env.example .env
# Edit PUID, PGID, LIBRARY_DIR, ALBUM_TITLE, SUBJECT_NAME as needed

docker compose up -d --build
```

For offline environments, place the extracted `buffalo_l` directory (5 `.onnx` files) at `./models/models/buffalo_l/`.

### Enroll Profiles

```bash
# 1) Single-person mode (data/profile.npz)
docker exec -it face-sieve python run.py enroll /data/enroll

# 2) Multi-person mode (routes to library/<name>/<date>/)
docker exec -it face-sieve python run.py enroll /data/enroll/alice --person alice
docker exec -it face-sieve python run.py enroll /data/enroll/bob --person bob

# 3) Negative exclusion profile (look-alikes; minimum 1 photo)
docker exec -it face-sieve python run.py enroll /data/enroll/lookalike --negative
```

Then place media into `incoming/` (or run a collector) and open `http://<NAS_IP>:8765`.

## Collectors (`collectors/`, Pure Stdlib)

| Script | Purpose | Highlights |
|---|---|---|
| `collectors/sync_dir.py` | DingTalk cache, cloud drives, Syncthing, any local folder | Local/SMB, SMB-less SSH batched streaming, and **token-protected HTTP push** (`POST /api/ingest` + `X-Ingest-Token`); collision-safe naming & `.sync_state.jsonl` persistence |
| `collectors/wechat_dat.py` | WeChat PC/Mac `.dat` image cache | Auto-detects single-byte XOR key (JPEG/PNG/GIF/BMP/WEBP) and syncs locally or via SSH |
| `collectors/telegram_bot.py` | Telegram family/event groups | Long-polling downloader for highest-res photos/videos with `TELEGRAM_ALLOWED_CHATS` whitelist |

## Tuning Notes (Children & Group Photos)

- **Higher thresholds for children**: Different children of similar age often score `0.45–0.51` cosine similarity (vs. `< 0.30` for adults). Recommended defaults with `top_k: 2`: `match_threshold: 0.55`, `review_threshold: 0.46`.
- **Keep group shots, drop blurry backgrounds**: Recommended defaults: `min_face_px: 45`, `min_rel_size: 0.35`, `min_blur: 38.0`, `min_det_score: 0.50`.
- **Keep profiles fresh**: Re-enroll new photos every 3–6 months (deduplicated automatically by SHA256), or use the one-click "Confirm & Enroll" action in the Web UI.

## Privacy Note

Face embeddings (`data/profile.npz`, `data/profiles/`) and archived media are sensitive biometric data. The included `.gitignore` excludes `.env`, `data/`, `incoming/`, `library/`, `enroll_photos/`, `models/`, and `HANDOFF.md` by default.

## License

[MIT](LICENSE)
