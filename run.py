#!/usr/bin/env python3
"""FaceSieve - 命令行入口

用法:
  python run.py enroll <照片文件夹> [--person <人名>] [--negative] [--reset]
  python run.py scan [--rebuild] [--retry-errors]
  python run.py watch
  python run.py web [--host 0.0.0.0] [--port 8765]
  python run.py serve [--host 0.0.0.0] [--port 8765]
"""
import argparse
import os
import sys

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from app import config as cfgmod


def main():
    ap = argparse.ArgumentParser(description="本地人脸识别前置滤网与照片/视频自动归档工具")
    ap.add_argument("-c", "--config", default=None, help="配置文件路径（默认读取当前目录 config.yaml）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("enroll", help="注册人脸照片（5~15 张清晰单人照最佳）")
    p.add_argument("folder", help="照片文件夹")
    p.add_argument("--person", default=None, help="多人物模式：指定人物名称（存至 data/profiles/<人名>.npz）")
    p.add_argument("--negative", action="store_true", help="注册至负样本排除库（易混人物，存至 data/profiles/_negative.npz）")
    p.add_argument("--reset", action="store_true", help="清空旧档案重新注册（默认增量追加并去重）")

    p = sub.add_parser("scan", help="扫描一次待处理目录")
    p.add_argument("--incoming", default=None, help="覆盖配置中的 incoming 目录")
    p.add_argument("--rebuild", action="store_true", help="忽略已处理记录，全部重新判定并清理旧状态残留")
    p.add_argument("--retry-errors", action="store_true", help="仅重试之前处理失败（error）的文件")

    sub.add_parser("watch", help="持续监听待处理目录")

    p = sub.add_parser("web", help="仅启动 Web 审核台")
    p.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    p.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")

    p = sub.add_parser("serve", help="同时运行后台监听与 Web 审核台")
    p.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    p.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")

    args = ap.parse_args()
    cfg_path = args.config if args.config is not None else ("config.yaml" if os.path.exists("config.yaml") else None)
    try:
        cfg = cfgmod.load(args.config)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    if args.cmd == "enroll":
        from app.enroll import enroll_folder
        enroll_folder(cfg, args.folder, reset=args.reset, person=args.person, negative=args.negative)
    elif args.cmd == "scan":
        from app.pipeline import scan_once
        scan_once(cfg, args.incoming, rebuild=args.rebuild, retry_errors=args.retry_errors)
    elif args.cmd == "watch":
        from app.pipeline import watch
        watch(cfg, config_path=cfg_path)
    elif args.cmd == "web":
        from app.web import run_web
        run_web(cfg, host=args.host, port=args.port, config_path=cfg_path)
    elif args.cmd == "serve":
        from app.web import serve_all
        serve_all(cfg, host=args.host, port=args.port, config_path=cfg_path)


if __name__ == "__main__":
    main()
