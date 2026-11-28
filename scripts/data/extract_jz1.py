"""从 NCDC 的 JZ1_MYC-after.zip（吉林一号 SAR，HH，2026-07-06）中只解压与横州相关的 L2 SGC 条带。
用法：uv run python -I scripts/data/extract_jz1.py <zip 路径> <输出目录>
该压缩包超过 4 GB 后的条目偏移量按 32 位溢出记录，需按"记录偏移 + k×2³²"找到真实的本地文件头。
"""
import struct
import sys
import tarfile
import zipfile
from pathlib import Path

zp, out = Path(sys.argv[1]), Path(sys.argv[2])
WANT = ("016307_E109.9_N22.7", "016310_E109.9_N22.6", "016322_E108.9_N23.7", "016313_E108.9_N23.8")
out.mkdir(parents=True, exist_ok=True)
def fix_offset(fh, info):
    want = info.orig_filename.encode("cp437", "replace")
    for k in range(4):
        off = info.header_offset + k * 2 ** 32
        fh.seek(off)
        h = fh.read(30)
        if len(h) < 30 or h[:4] != b"PK":
            continue
        n = struct.unpack("<H", h[26:28])[0]
        if fh.read(n) == want:
            info.header_offset = off
            return True
    return False


with zipfile.ZipFile(zp) as z:
    for i in z.infolist():
        name = i.filename.encode("cp437", "replace").decode("gbk", "replace").split("/")[-1]
        if "_SGC_" not in name or not any(w in name for w in WANT):
            continue
        dst = out / name.replace(".tar.gz", "")
        if (dst / ".done").exists():
            print("done", name)
            continue
        dst.mkdir(exist_ok=True)
        print("extract", name, flush=True)
        if not fix_offset(z.fp, i):
            print("找不到本地文件头", name)
            continue
        with z.open(i) as f, tarfile.open(fileobj=f, mode="r|gz") as t:
            for m in t:
                if m.isfile() and ".." not in m.name and not m.name.startswith("/"):
                    m.name = Path(m.name).name
                    t.extract(m, dst, filter="data")
        (dst / ".done").touch()
