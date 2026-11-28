"""FTP downloader for NODA orders (with resume). Credentials are read only from .env, never hardcoded or printed.

Add three lines to .env in the project root (.env is git-ignored):
    NODA_FTP_HOST=FTP host from order page (without ftp://)
    NODA_FTP_USER=username
    NODA_FTP_PASS=password
Optional: NODA_FTP_PORT (default 21)
Run: uv run python scripts/data/noda_ftp.py            # list files and sizes
     uv run python scripts/data/noda_ftp.py --get      # download all to data/raw/noda/
     uv run python scripts/data/noda_ftp.py --get GF3C # download only filenames containing GF3C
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
    """Recursively list (relative_path, size)."""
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
    except ftplib.error_perm:          # fall back to NLST if server does not support MLSD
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
        print(f"Already completed  {rel}")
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
    print(f"Completed  {rel}")


def main():
    pat = sys.argv[2] if len(sys.argv) > 2 else ""
    f = connect()
    files = [x for x in walk(f) if pat in x[0]]
    print(f"{len(files)} files, total {sum(s for _, s in files) / 2**30:.2f} GB")
    for p, s in files:
        print(f"  {s / 2**20:10.1f} MB  {p}")
    if "--get" not in sys.argv:
        return
    for p, s in files:
        for attempt in range(10):      # auto-reconnect and resume on disconnect
            try:
                get(f, p, s)
                break
            except (ftplib.all_errors) as e:
                print(f"  Disconnected ({type(e).__name__}), reconnecting and resuming...", flush=True)
                time.sleep(10)
                try:
                    f = connect()
                except ftplib.all_errors:
                    pass


if __name__ == "__main__":
    main()
