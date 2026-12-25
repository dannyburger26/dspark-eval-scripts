#!/usr/bin/env python3
"""localhost:9000 → 4 机 PD 分离服务的入口路由（给 eval-bench-think.sh / evaluate.py 用）。

为什么需要它：PD proxy（load_balance_proxy）只有 /v1/chat/completions、/v1/completions、/healthcheck，
没有 /metrics 和 /v1/models —— 而 evaluate.py 第一步就要抓 <target>/metrics（抓不到直接 sys.exit），
guidellm 要 GET /v1/models 取模型名。本路由把 9000 拼齐：

  GET  /metrics            → 合并两台 D 引擎的 /metrics（evaluate.py 的 AL = 全集群口径）
  GET  /v1/models、/health → P master 引擎(7100)
  其它（chat/completions 等）→ proxy(P master pod 8000)，请求/响应字节级透传（流式 SSE 兼容）

用法（宿主机 pm-1f3f0182；IP 用当前 pod IP，pod 重建后 IP 会变，重启本路由即可）：
  nohup python3 /hpfs/huawei/yfb/dspark-eval-scripts/scripts/tmp/pd_port9000_router.py \
      --proxy http://10.126.16.144:8000 --engine http://10.126.16.144:7100 \
      --metrics http://10.126.16.139:7100,http://10.126.16.123:7100 \
      > /tmp/pd9000_router.log 2>&1 &
停止：kill <pid>（按 PID 精确杀，名字唯一不会误伤）。
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import urllib.request

AP = argparse.ArgumentParser(description="localhost:9000 入口路由（PD 分离评测用）")
AP.add_argument("--listen", default="127.0.0.1", help="监听地址（默认 127.0.0.1；会同时尝试 ::1）")
AP.add_argument("--port", type=int, default=9000)
AP.add_argument("--proxy", required=True, help="PD proxy 入口，如 http://10.126.16.144:8000")
AP.add_argument("--engine", required=True, help="P master 引擎 API（/v1/models 用），如 http://10.126.16.144:7100")
AP.add_argument("--metrics", required=True, help="D 引擎来源，逗号分隔（合并成一份 /metrics）")
AP.add_argument("--metrics-timeout", type=float, default=30.0)
ARGS = AP.parse_args()

PROXY = ARGS.proxy.rstrip("/")
ENGINE = ARGS.engine.rstrip("/")
METRICS = [u.rstrip("/") for u in ARGS.metrics.split(",") if u.strip()]

# 宿主机有 http_proxy 时绝不能让它劫持对 pod IP 的请求：显式空 ProxyHandler
_NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def split_hostport(url: str) -> tuple[str, int]:
    rest = url.split("://", 1)[-1]
    host, _, port = rest.partition(":")
    return host, int(port or 80)


def fetch_metrics_merged() -> bytes:
    out = b""
    errs = []
    for u in METRICS:
        try:
            with _NOPROXY.open(u + "/metrics", timeout=ARGS.metrics_timeout) as r:
                out += r.read() + b"\n"
        except Exception as e:  # noqa: BLE001
            errs.append(f"{u}: {e}")
    if not out:
        raise RuntimeError("所有 metrics 上游都失败: " + "; ".join(errs))
    if errs:
        print(f"[metrics] 部分上游失败: {'; '.join(errs)}", file=sys.stderr, flush=True)
    return out


def upstream_for(path: str) -> str:
    if path == "/v1/models" or path.endswith("/models") or path in ("/health", "/v1/health"):
        return ENGINE
    return PROXY


async def handle(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
    peer = client_writer.get_extra_info("peername")
    try:
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = await client_reader.read(8192)
            if not chunk:
                return
            head += chunk
        raw_head, rest = head.split(b"\r\n\r\n", 1)
        lines = raw_head.split(b"\r\n")
        parts = lines[0].decode("latin-1").split(" ")
        if len(parts) < 3:
            return
        method, path = parts[0], parts[1]
        ppath = path.split("?", 1)[0]

        # 去掉客户端的 Connection 头并强制 Connection: close（一连接一事务，透传时最稳）
        keep = [lines[0]]
        for ln in lines[1:]:
            low = ln.lower()
            if low.startswith(b"connection:") or low.startswith(b"proxy-connection:"):
                continue
            keep.append(ln)
        keep.append(b"Connection: close")
        out_head = b"\r\n".join(keep)

        if ppath == "/metrics":
            print(f"[{peer[0]}] {method} {path} -> metrics(merged {len(METRICS)} D engines)", flush=True)
            try:
                loop = asyncio.get_running_loop()
                body = await loop.run_in_executor(None, fetch_metrics_merged)
                resp = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                    + f"Content-Length: {len(body)}\r\n".encode()
                    + b"Connection: close\r\n\r\n"
                    + body
                )
                client_writer.write(resp)
                await client_writer.drain()
            except Exception as e:  # noqa: BLE001
                msg = str(e).encode()
                client_writer.write(
                    b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nConnection: close\r\n"
                    + f"Content-Length: {len(msg)}\r\n\r\n".encode()
                    + msg
                )
                await client_writer.drain()
            return

        up = upstream_for(ppath)
        host, port = split_hostport(up)
        print(f"[{peer[0]}] {method} {path} -> {up}", flush=True)
        try:
            ur_reader, ur_writer = await asyncio.open_connection(host, port)
        except Exception as e:  # noqa: BLE001
            msg = f"connect {up} failed: {e}".encode()
            client_writer.write(
                b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nConnection: close\r\n"
                + f"Content-Length: {len(msg)}\r\n\r\n".encode()
                + msg
            )
            await client_writer.drain()
            return

        ur_writer.write(out_head + b"\r\n\r\n" + rest)
        await ur_writer.drain()

        async def pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
            try:
                while True:
                    data = await src.read(65536)
                    if not data:
                        break
                    dst.write(data)
                    await dst.drain()
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    dst.close()
                except Exception:  # noqa: BLE001
                    pass

        # 请求体（剩余字节）与响应（含 SSE 流）双向透传，直到上游按 close 关闭
        await asyncio.gather(pump(client_reader, ur_writer), pump(ur_reader, client_writer))
    except Exception as e:  # noqa: BLE001
        print(f"[err] {e}", file=sys.stderr, flush=True)
    finally:
        try:
            client_writer.close()
        except Exception:  # noqa: BLE001
            pass


async def serve_on(host: str):
    try:
        server = await asyncio.start_server(handle, host, ARGS.port)
    except OSError as e:
        print(f"[router] 不监听 {host}:{ARGS.port}（{e}）", file=sys.stderr, flush=True)
        return None
    print(
        f"[router] listening {host}:{ARGS.port}  proxy={PROXY}  engine={ENGINE}  metrics={METRICS}",
        flush=True,
    )
    return server


async def amain() -> None:
    hosts = [ARGS.listen]
    if ARGS.listen in ("127.0.0.1", "localhost") and "::1" not in hosts:
        hosts.append("::1")
    servers = []
    for h in hosts:
        s = await serve_on(h)
        if s:
            servers.append(s)
    if not servers:
        print("[router] 没有任何监听成功（9000 被占？），退出", file=sys.stderr, flush=True)
        sys.exit(1)
    await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        pass
