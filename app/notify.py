"""可选消息推送通知（纯标准库，支持 Bark / 企业微信 / 飞书 / 通用 JSON Webhook）。"""
import json
from urllib.parse import quote
from urllib.request import Request, urlopen


def _post_json(url, payload, timeout=10):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        return resp.status


def _send_bark(bark_url, title, body, link=""):
    base = bark_url.rstrip("/")
    payload = {"title": title, "body": body}
    if link:
        payload["url"] = link
    try:
        return _post_json(base, payload)
    except Exception:
        # 兼容仅支持 GET 路径参数的自建 Bark 节点
        url = "%s/%s/%s" % (base, quote(title), quote(body))
        if link:
            url += "?url=" + quote(link)
        with urlopen(url, timeout=10) as resp:
            return resp.status


def _send_webhook(webhook_url, title, body, link=""):
    text = "%s\n%s" % (title, body)
    if link:
        text += "\n" + link
    lower = webhook_url.lower()
    if "qyapi.weixin.qq.com" in lower:
        payload = {"msgtype": "text", "text": {"content": text}}
    elif "feishu.cn" in lower or "larksuite.com" in lower:
        payload = {"msg_type": "text", "content": {"text": text}}
    else:
        payload = {"title": title, "body": body, "text": text, "url": link}
    return _post_json(webhook_url, payload)


def send_summary(cfg, counts, logger=None):
    """仅当本轮有新增 matched 或 review 且配置了推送地址时发送汇总；失败不阻断主流程。"""
    matched = int(counts.get("matched", 0))
    review = int(counts.get("review", 0))
    if matched == 0 and review == 0:
        return False

    ncfg = cfg.get("notify") or {}
    bark_url = (ncfg.get("bark_url") or "").strip()
    webhook_url = (ncfg.get("webhook_url") or "").strip()
    web_url = (ncfg.get("web_url") or "").strip()
    if not bark_url and not webhook_url:
        return False

    subject = (cfg.get("app") or {}).get("subject_name") or "目标人物"
    title = "照片归档汇总"
    parts = []
    if matched:
        parts.append("命中 %s %d 张" % (subject, matched))
    if review:
        parts.append("待确认 %d 张" % review)
    skipped = int(counts.get("skipped", 0))
    if skipped:
        parts.append("跳过 %d 张" % skipped)
    body = "，".join(parts)

    sent = False
    if bark_url:
        try:
            _send_bark(bark_url, title, body, link=web_url)
            sent = True
        except Exception as e:
            if logger:
                logger("Bark 推送失败: %s" % e)
    if webhook_url:
        try:
            _send_webhook(webhook_url, title, body, link=web_url)
            sent = True
        except Exception as e:
            if logger:
                logger("Webhook 推送失败: %s" % e)
    return sent


def send_test(bark_url="", webhook_url="", web_url="", subject="目标人物"):
    """发送测试通知，返回每个渠道的发送结果。"""
    bark_url = (bark_url or "").strip()
    webhook_url = (webhook_url or "").strip()
    web_url = (web_url or "").strip()
    if not bark_url and not webhook_url:
        return {"ok": False, "results": [], "error": "请先填写 Bark 或 Webhook 推送地址"}

    title = "照片归档测试通知"
    body = "推送配置正常！后续有新的%s照片或待确认照片时会自动汇总提醒。" % (subject or "目标人物")
    results = []
    if bark_url:
        try:
            status = _send_bark(bark_url, title, body, link=web_url)
            results.append({"channel": "Bark", "ok": True, "detail": "HTTP %s" % status})
        except Exception as e:
            results.append({"channel": "Bark", "ok": False, "detail": str(e)})
    if webhook_url:
        try:
            status = _send_webhook(webhook_url, title, body, link=web_url)
            results.append({"channel": "Webhook", "ok": True, "detail": "HTTP %s" % status})
        except Exception as e:
            results.append({"channel": "Webhook", "ok": False, "detail": str(e)})

    all_ok = all(r["ok"] for r in results)
    err = "" if all_ok else "; ".join("%s失败: %s" % (r["channel"], r["detail"]) for r in results if not r["ok"])
    return {"ok": all_ok, "results": results, "error": err}
