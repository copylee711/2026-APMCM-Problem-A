"""NODA 订单 FTP 下载（断点续传）。账号密码只从 .env 读取，不写进代码、不打印。

在项目根目录的 .env 里加三行（.env 已被 git 忽略）：
    NODA_FTP_HOST=订单页给的 FTP 地址（不带 ftp://）
    NODA_FTP_USER=用户名
    NODA_FTP_PASS=密码
可选：NODA_FTP_PORT（默认 21）
运行：uv run python scripts/data/noda_ftp.py            # 先列出文件清单和大小
      uv run python scripts/data/noda_ftp.py --get      # 下载全部到 data/raw/noda/
      uv run python scripts/data/noda_ftp.py --get GF3C  # 只下文件名含 GF3C 的
"""
import ftplib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DST = ROOT / "data" / "raw" / "noda"


def env():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    return os.environ["NODA_FTP_HOST"], int(os.environ.get("NODA_FTP_PORT", 21)), \
        os.environ["NODA_FTP_USER"], os.environ["NODA_FTP_PASS"]


def connect():
    host, port, user, pw = env()
    f = ftplib.FTP()
    f.connect(host, port, timeout=60)
    f.login(user, pw)
    f.set_pasv(True)
    f.encoding = "utf-8"
    return f


def walk(f, path="."):
    """递归列出 (相对路径, 大小)。"""
    out = []
    try:
        entries = list(f.mlsd(path))
        for name, fact in entries:
            if name in (".", ".."):
                continue
            p = f"{path}/{name}" if path != "." else name
            if fact.get("type") == "dir":
                out += walk(f, p)
            elif fact.get("type") == "file":
                out.append((p, int(fact.get("size", 0))))
    except ftplib.error_perm:          # 服务器不支持 MLSD 时退回 NLST
        for p in f.nlst(path):
            try:
                out.append((p, f.size(p) or 0))
            except ftplib.error_perm:
                out += walk(f, p)
    return out


def get(f, rel, size):
    dst = DST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = dst.stat().st_size if dst.exists() else 0
    if have >= size > 0:
        print(f"已完成  {rel}")
        return
    t0, got = time.time(), [have]
    with open(dst, "ab") as fh:
        def w(b):
            fh.write(b)
            got[0] += len(b)
            if got[0] % (64 << 20) < len(b):
                print(f"  {rel}  {got[0] / 2**30:.2f}/{size / 2**30:.2f} GB  "
                      f"{(got[0] - have) / max(time.time() - t0, 1) / 2**20:.1f} MB/s", flush=True)
        f.retrbinary(f"RETR {rel}", w, blocksize=1 << 20, rest=have or None)
    print(f"完成  {rel}")


def main():
    pat = sys.argv[2] if len(sys.argv) > 2 else ""
    f = connect()
    files = [x for x in walk(f) if pat in x[0]]
    print(f"{len(files)} 个文件，共 {sum(s for _, s in files) / 2**30:.2f} GB")
    for p, s in files:
        print(f"  {s / 2**20:10.1f} MB  {p}")
    if "--get" not in sys.argv:
        return
    for p, s in files:
        for attempt in range(10):      # 断线自动重连续传
            try:
                get(f, p, s)
                break
            except (ftplib.all_errors) as e:
                print(f"  断开（{type(e).__name__}），重连续传…", flush=True)
                time.sleep(10)
                try:
                    f = connect()
                except ftplib.all_errors:
                    pass


if __name__ == "__main__":
    main()
