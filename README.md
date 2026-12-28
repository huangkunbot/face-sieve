# FaceSieve（本地人脸前置滤网与自动归档引擎）

[English](README.en.md) · 100% 本地离线 · 隐私零上云 · 为 NAS 相册挡掉群聊噪声

很多 NAS 用户虽然部署了 Immich / 群晖相册 / 绿联相册，但**不想把学校群、微信群、活动群里成千上万张陌生人刷屏照片全灌进家庭图库污染时间线**。

**FaceSieve** 是一个轻量的「自托管相册前置滤网」：在本地（InsightFace `buffalo_l` + `ffmpeg`）自动从杂乱媒体流中筛出你真正关心的人，过滤虚化背景路人与重复文件，按真实拍摄日期（EXIF / `creation_time`）干净地归档到相册目录，并内置移动端友好的 Web 审核台。

```mermaid
flowchart LR
    A["多源采集<br/>钉钉 / 微信 .dat / Telegram / 任意目录"] --> B["incoming/"]
    B --> C["本地识别引擎<br/>InsightFace + 背景/模糊过滤 + 负样本排除"]
    C -->|"高置信命中"| D["library/<日期>/ 或 <人物>/<日期>/"]
    C -->|"边界分数"| E["data/pending/"]
    C -->|"自动过滤 / 低分"| F["data/index.csv"]
    E --> G["内置 Web 审核台 (:8765)<br/>点图暂存 · 人脸标框 · 一键入库/排除"]
    G --> D
    G -->|"主动学习"| C
    C -->|"可选汇总"| H["Bark / 企微 / 飞书 / Webhook"]
```

## 核心特性

- **100% 本地离线，隐私零外传**：人脸特征（`profile.npz`）和所有照片视频均只在你的 NAS/本机处理。
- **多人物路由 + 硬链接去重**：既兼容单人模式（`data/profile.npz` → `library/<日期>/`），也支持多人物模式（`data/profiles/<人名>.npz` → `library/<人名>/<日期>/`），同一张合影命中多人时优先使用硬链接，不占双倍存储。
- **负样本排除库（Negative Profile）**：针对儿童或易混面孔，一键将高频误报人物加入 `_negative.npz`，后续自动抑制误报。
- **背景路人与糊脸自动过滤**：结合**相对大小比**（`目标脸宽 ÷ 画面最大脸宽`，保住班级大合照、过滤特写背景路人）、最小脸宽像素、检测置信度与拉普拉斯清晰度，自动挡掉无价值的虚化背景脸。
- **内置零依赖 Web 审核台（`:8765`）**：
  - 桌面 / 手机自适应，待确认支持「网格批量（点图暂存不跳页、底部贴底提交栏）」与「大图精审快捷键」。
  - 自动叠加触发人脸定位框（绿实线=清晰主体 / 橙虚线=疑似背景模糊）与局部人脸特写预览。
  - 提供「已排除」分类查看与一键捞回、50 步撤销栈、得分分布直方图、阈值在线热更新，以及「消息推送通知」在线配置与测试面板（Bark / 企微 / 飞书 / Webhook）。
  - 「⭐ 确认并入库」自动挑选合影中最像目标的人脸追加到档案，越用越准。
- **完整媒体与工程能力**：HEIC/HEIF 解码（`pillow-heif`）、长视频按段抽帧命中即停、EXIF/`creation_time` 真实拍摄日期归档、SHA256 全局去重 + `seen_dups.jsonl` 重复路径缓存、Bark/Webhook 每日汇总推送。

## 典型使用场景

1. **家校群自动找娃**：钉钉 / 微信群每天发几十上百张活动照，只把含自家孩子的清晰照片按日期送进家庭相册。
2. **多孩家庭 / 老人相框**：为大宝、二宝分别建档分拣；或同步一份至共享电子相框目录。
3. **婚礼 / 团建 / 演出按人交付**：导入活动全量图库与人员名单照，自动按人拆分成独立目录。
4. **Telegram 家庭群/社团群归档**：配合内置 `collectors/telegram_bot.py` 全自动落盘处理。

## 快速开始（Docker Compose）

```bash
cp .env.example .env
# 按需修改 .env 中的 PUID / PGID / LIBRARY_DIR / ALBUM_TITLE / SUBJECT_NAME

# 启动服务（包含后台监听 + Web 审核台 :8765）
docker compose up -d --build
```

> 国内构建如需加速，可在 `.env` 中取消注释 `APT_MIRROR=mirrors.aliyun.com` 和 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`。
> 若希望免联网下载模型，提前将解压后的 `buffalo_l` 文件夹（5 个 `.onnx`）放到 `./models/models/buffalo_l/`。

### 注册人脸档案

```bash
# 1) 单人模式（最简，兼容旧版 data/profile.npz）
docker exec -it face-sieve python run.py enroll /data/enroll

# 2) 多人物模式（归档到 library/<人名>/<日期>/）
docker exec -it face-sieve python run.py enroll /data/enroll/alice --person alice
docker exec -it face-sieve python run.py enroll /data/enroll/bob --person bob

# 3) 负样本排除库（注册高频误报人物，最少 1 张即可）
docker exec -it face-sieve python run.py enroll /data/enroll/lookalike --negative
```

注册完成后，将媒体放入 `incoming/`（或接入下方采集器），打开 `http://<你的NAS_IP>:8765` 即可使用 Web 审核台。

## 多平台采集器（`collectors/`，均纯标准库）

| 脚本 | 适用场景 | 特点 |
|---|---|---|
| `collectors/sync_dir.py` | 钉钉桌面端缓存 / 网盘 / Syncthing / 任意本地目录 | 支持本地/SMB、免 SMB SSH 分批断点续传，以及 **HTTP 免 SSH 推送**（`POST /api/ingest` + `X-Ingest-Token`）；含子目录防重名覆盖与 `.sync_state.jsonl` 状态记忆 |
| `collectors/wechat_dat.py` | 微信 PC/Mac 缓存目录 | 自动探测单字节 XOR 密钥解密 `.dat` 图片（JPEG/PNG/GIF/BMP/WEBP），支持 SSH 直推 |
| `collectors/telegram_bot.py` | Telegram 家庭群 / 活动群 | 长轮询自动下载最高清原图与视频，支持群白名单 `TELEGRAM_ALLOWED_CHATS` |

## 实测调参经验（儿童 / 活动合影场景）

- **儿童阈值高于成人**：成人不同人余弦相似度通常 `< 0.30`，而同龄儿童实测可达 `0.45 ~ 0.51`。建议配合 `top_k: 2` 均值评分，默认 `match_threshold: 0.55`、`review_threshold: 0.46`。
- **保大合照、滤背景路人**：推荐 `min_face_px: 45`、`min_rel_size: 0.35`、`min_blur: 38.0`、`min_det_score: 0.50`。
- **更新档案**：孩子成长变化快，建议每 3~6 个月往注册目录添几张新照片重新运行 `enroll`（自动按 SHA256 去重增量追加），或在 Web 审核台直接点「⭐ 立即归档并入库」。

## 隐私与安全建议

- `data/profile.npz`、`data/profiles/` 与归档媒体属于个人生物识别敏感数据，请勿提交到代码仓库或公开网盘。
- 本项目 `.gitignore` 已默认排除 `.env`、`data/`、`incoming/`、`library/`、`enroll_photos/`、`models/` 与 `HANDOFF.md`。

## License

[MIT](LICENSE)
