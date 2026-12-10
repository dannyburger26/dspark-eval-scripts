#!/usr/bin/env python3
"""比较两个（或多个）safetensors 权重是不是同一份。

先比 header（tensor 名/dtype/shape 清单 + 数据区字节数 + __metadata__），
加 --data 再比数据区 md5（慢：5GB 约 1~2 分钟/个，但结论确定）。

用法：
    python3 scripts/tmp/safetensors-compare-20261210.py <模型目录或 .safetensors> [...]
    python3 scripts/tmp/safetensors-compare-20261210.py --data <模型目录或 .safetensors> [...]

输出每个文件的：header 字节数、tensor 数、清单 md5、数据区字节数、__metadata__；
多个文件时给出「清单是否一致」「数据区字节数是否一致」，--data 时再给「数据区 md5 是否一致」。
"""
import hashlib
import json
import os
import struct
import sys


def resolve(path):
    if os.path.isdir(path):
        cands = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
        if not cands:
            raise SystemExit(f"[err] {path} 下没有 .safetensors")
        return [os.path.join(path, c) for c in cands]
    return [path]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    tensors, data_bytes = [], 0
    for k, v in h.items():
        if k == "__metadata__":
            continue
        a, b = v.get("data_offsets", [0, 0])
        data_bytes += b - a
        tensors.append((k, v.get("dtype"), tuple(v.get("shape", ()))))
    return n, h.get("__metadata__") or {}, sorted(tensors), data_bytes


def data_md5(path, skip):
    m = hashlib.md5()
    with open(path, "rb") as f:
        f.seek(skip)
        while True:
            buf = f.read(1 << 24)
            if not buf:
                break
            m.update(buf)
    return m.hexdigest()


def inspect(path, with_data):
    files = resolve(path)
    header_bytes = 0
    meta_all, tensors_all, data_bytes = {}, [], 0
    md5_all = []
    for fp in files:
        n, meta, tensors, db = read_header(fp)
        header_bytes += n
        meta_all[os.path.basename(fp)] = meta
        tensors_all.extend((os.path.basename(fp),) + t for t in tensors)
        data_bytes += db
        if with_data:
            md5_all.append(data_md5(fp, 8 + n))
    inv_md5 = hashlib.md5(repr(sorted(tensors_all)).encode()).hexdigest()
    data_sig = hashlib.md5("".join(md5_all).encode()).hexdigest() if with_data else None
    return {
        "path": path, "files": len(files), "header": header_bytes, "tensors": len(tensors_all),
        "inv_md5": inv_md5, "data_bytes": data_bytes, "meta": meta_all, "data_md5": data_sig,
        "size": sum(os.path.getsize(fp) for fp in files),
    }


def main():
    args = sys.argv[1:]
    with_data = False
    if args and args[0] == "--data":
        with_data = True
        args = args[1:]
    if len(args) < 1:
        print(__doc__)
        return 1

    infos = [inspect(p, with_data) for p in args]
    for i in infos:
        print(f"== {i['path']}")
        print(f"   文件数 {i['files']} | 文件总大小 {i['size']} | header {i['header']} 字节 | tensor {i['tensors']} 个")
        print(f"   数据区字节数 {i['data_bytes']} | 清单 md5 {i['inv_md5']}")
        for name, meta in i["meta"].items():
            print(f"   __metadata__[{name}]: {json.dumps(meta, ensure_ascii=False)[:200]}")
        if with_data:
            print(f"   数据区 md5 {i['data_md5']}")

    if len(infos) > 1:
        print()
        same_inv = len({i["inv_md5"] for i in infos}) == 1
        same_bytes = len({i["data_bytes"] for i in infos}) == 1
        print(f"tensor 清单（名/dtype/shape）一致: {same_inv}")
        print(f"数据区字节数一致: {same_bytes}")
        if with_data:
            print(f"数据区 md5 一致（权重完全相同）: {len({i['data_md5'] for i in infos}) == 1}")
        else:
            print("（加 --data 可进一步比数据区 md5，5GB 约 1~2 分钟/个）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
