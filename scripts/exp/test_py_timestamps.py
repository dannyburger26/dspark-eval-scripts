"""
teleagi API 性能测试工具（线上流量回放版）

基于 glm51.py 改造：
- 保留 HMAC 签名认证逻辑（HttpAuth 类）
- 保留 teleagi API 请求格式（traceId/timestamp/model/n/temperature/messages）
- 新增：从线上流量日志加载请求 payload（OpenAI 格式 → teleagi 格式自动转换）
- 新增：异步并发执行
- 新增：性能指标采集（TTFT、吐字率、缓存命中率、OTPS 等）
- 新增：Markdown 测试报告生成

v4_tpm（基于 v4）：
- 每条请求记录相对压测开始的发出/完成时刻（req_start_offset / req_end_offset）
- 新增 TPM（Tokens Per Minute）统计，口径 = (输入 + 输出) Tokens 总量
  - 整体 TPM = Σ(prompt_tokens + completion_tokens) / 总耗时 × 60
  - 分钟级 TPM：按请求完成时刻归入所在分钟，给出每分钟 TPM 与峰值
"""

import re
import threading
from datetime import datetime
_timestamp_prefix = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "

try:
    from tqdm import tqdm
except ImportError:
    sys.exit("缺少依赖，请先执行: pip install tqdm")

# tqdm.write 本身不加锁，并发下多写会交错，这里统一串行化
_PRINT_LOCK = threading.Lock()

def tprint(*args, **kwargs):
    """替代 print：走 tqdm.write，输出不会打乱进度条"""
    msg = " ".join(str(a) for a in args)
    with _PRINT_LOCK:
        tqdm.write(msg, **kwargs)

def extract_error_type(error_msg: str) -> str:
    """从错误信息中提取简洁的错误类型，用于统计分类"""
    if not error_msg:
        return "未知错误"
    # HTTP 状态码类: "HTTP 429: {...}" → "HTTP 429"
    m = re.match(r'^(HTTP \d+)', error_msg)
    if m:
        return m.group(1)
    # 响应格式异常
    if error_msg.startswith('响应格式异常'):
        return '响应格式异常'
    # 超时
    if 'timeout' in error_msg.lower() or '超时' in error_msg:
        return '请求超时'
    # 连接错误
    if 'connect' in error_msg.lower() or 'connection' in error_msg.lower():
        return '连接错误'
    # Python 异常类: "TimeoutError: xxx" → "TimeoutError"
    m = re.match(r'^(\w+Error|\w+Exception):', error_msg)
    if m:
        return m.group(1)
    # 兜底：取前30字符
    return error_msg[:30] + ('...' if len(error_msg) > 30 else '')


# ================= v4 新增：输出token(chunk)间时间差统计 =================
# 说明：流式响应中每个 SSE chunk 通常对应一个(或少量)输出 token。
# 通过记录每个"携带内容"chunk 的到达时刻，计算相邻 chunk 的时间差(秒)，
# 即可统计出"输出 token 之间的时间差"，用于分析超时请求是匀速吐字还是中途卡顿。

# 时间差分布分桶边界(秒)
GAP_BUCKETS = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
GAP_BUCKET_LABELS = ["<0.01", "0.01~0.05", "0.05~0.1", "0.1~0.2",
                     "0.2~0.5", "0.5~1", "1~2", "2~5", ">=5"]
# 打字率统计门槛：输出 token 太少（<=2）时打字率噪声过大，不计入统计
MIN_OUTPUT_TOKENS_FOR_TYPING = 2

def compute_gap_stats(gaps):
    """计算相邻内容chunk时间差(秒)列表的统计量；空列表返回 None。"""
    import statistics as _st
    import numpy as _np
    if not gaps:
        return None
    s = sorted(gaps)
    n = len(s)

    def _pct(p):
        return float(_np.percentile(s, p)) if n > 1 else float(s[0])

    return {
        "count": n,
        "min": float(min(s)),
        "max": float(max(s)),
        "mean": float(_st.mean(s)),
        "median": float(_st.median(s)),
        "p90": _pct(90),
        "p95": _pct(95),
        "p99": _pct(99),
        "sum": float(sum(s)),
    }


def gap_histogram(gaps):
    """把时间差列表分桶计数，返回 (labels, counts)。"""
    counts = [0] * (len(GAP_BUCKETS) + 1)
    for g in gaps:
        placed = False
        for i, b in enumerate(GAP_BUCKETS):
            if g < b:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return GAP_BUCKET_LABELS, counts


import asyncio
import aiohttp
import time
import json
import hashlib
import hmac
import urllib.parse
import statistics
import argparse
import datetime
import sys
import os
import copy
import uuid
import numpy as np
import threading
from typing import List, Dict, Any, Optional


# ================= 签名配置 =================
REGION = 'QG'
EXPIRATION_IN_SECONDS = '43200'  # 12小时
SIGNED_HEADERS = 'x-app-id'  # 签名头仅包含 x-app-id
AUTH_PREFIX = 'teleai-cloud-auth-v1'  # 公网鉴权头部


# ================= 签名工具类（与原始 glm51.py 逻辑一致） =================
class HttpAuth:
    """HMAC签名工具类"""

    def __init__(self, x_app_id: str, x_app_key: str):
        self.x_app_id = x_app_id
        self.x_app_key = x_app_key

    def normalize(self, string, encoding_slash=True):
        quoted_string = urllib.parse.quote(string, safe='~()*!\'/' if encoding_slash else '~()*!\'')
        return quoted_string

    def generate_canonical_uri(self, url):
        parsed_url = urllib.parse.urlparse(url)
        return '/'.join(self.normalize(segment, False) for segment in parsed_url.path.split('/'))

    def generate_canonical_headers(self, input_params):
        signed_headers_list = SIGNED_HEADERS.split(';')
        signed_headers_set = set(signed_headers_list)
        sorted_headers = sorted(
            (k.lower(), urllib.parse.quote(v.strip(), safe=''))
            for k, v in input_params.items() if k.lower() in signed_headers_set
        )
        canonical_headers = ''.join(f"{k}:{v}" for k, v in sorted_headers)
        signed_headers_str = ';'.join(sorted(signed_headers_set))
        return canonical_headers, signed_headers_str

    def generate_signature(self, method, canonical_uri, canonical_headers, signed_headers_str,
                           timestamp: str, canonical_query_string=''):
        # 1. 生成 SigningKey
        signing_key_str = f"{AUTH_PREFIX}/{self.x_app_id}/{REGION}/{timestamp}/{EXPIRATION_IN_SECONDS}"
        signing_key = hmac.new(bytes(self.x_app_key, 'utf-8'), bytes(signing_key_str, 'utf-8'), hashlib.sha256).hexdigest()

        # 2. 生成 CanonicalRequest
        canonical_request = f"{method.upper()}\n{canonical_uri}\n{canonical_query_string}\n{canonical_headers}"

        # 3. 生成 Signature
        signature = hmac.new(bytes(signing_key, 'utf-8'), bytes(canonical_request, 'utf-8'), hashlib.sha256).hexdigest()

        # 4. 拼接最终 Authorization
        authorization = f"{signing_key_str}/{signed_headers_str}/{signature}"
        return authorization

    def build_auth_headers(self, url: str, method: str = 'POST', session_id: str = None) -> Dict[str, str]:
        """构建带HMAC签名的请求头（每次请求重新签名，因为 timestamp 变化）"""
        timestamp = str(int(time.time()))

        headers = {
            'Content-Type': 'application/json',
            'X-APP-ID': self.x_app_id
        }

        canonical_uri = self.generate_canonical_uri(url)
        canonical_headers, signed_headers_str = self.generate_canonical_headers(headers)

        authorization = self.generate_signature(
            method,
            canonical_uri,
            canonical_headers,
            signed_headers_str,
            timestamp
        )
        headers['Authorization'] = self.x_app_id
        headers['session-id'] = session_id

        return headers


class TeleagiBenchmark:
    """teleagi API 性能测试（线上流量回放版）"""

    def __init__(self, url: str, x_app_id: str, x_app_key: str, model: str,
                 concurrent_workers: int, total_requests: int,
                 request_timeout: int = 300, temperature: float = 0.7,
                 test_mode: str = "stream",
                 input_log_file: Optional[str] = None,
                 log_file: Optional[str] = None,
                 tool_stream: bool = False):
        self.url = url
        self.x_app_id = x_app_id
        self.x_app_key = x_app_key
        self.model = model
        self.concurrent_workers = concurrent_workers
        self.total_requests = total_requests
        self.request_timeout = request_timeout
        self.temperature = temperature
        self.test_mode = test_mode
        # 工具调用参数是否流式推送（服务端默认整段生成完才下发，导致打字率/首Token统计失真）
        self.tool_stream = tool_stream
        self.auth_tool = HttpAuth(x_app_id, x_app_key)

        # 线上流量回放
        self.input_log_file = input_log_file
        self.log_payloads = []
        self.log_session_ids = []
        self.log_payload_index = 0
        self.log_payload_lock = threading.Lock()
        if input_log_file:
            self._load_log_payloads(input_log_file)

        # 日志文件
        self.log_file = log_file

        # 结果
        self.results = []
        self.completed_requests = 0
        self.start_time = None
        self.end_time = None
        self.total_time = None

    # ================= 日志加载 =================

    def _load_log_payloads(self, log_file_path: str):
        """从线上流量日志文件加载请求 payloads

        日志格式：每行一个 JSON，包含 payload 字段（字符串化的 OpenAI chat request）
        """
        if not os.path.exists(log_file_path):
            print(f"错误: 线上流量日志文件不存在: {log_file_path}")
            sys.exit(1)

        print(f"正在加载线上流量日志: {log_file_path}")
        loaded_count = 0
        skipped_count = 0

        with open(log_file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    log_entry = json.loads(line)
                    payload_raw = log_entry.get('payload', '')
                    # print(payload_raw)
                    if isinstance(payload_raw, str):
                        payload = json.loads(payload_raw)
                    else:
                        payload = payload_raw

                    if 'messages' in payload:
                        user_id = log_entry.get("user_id")
                        session_id = log_entry.get("session_id")
                        message_id = log_entry.get("message_id")
                        self.log_payloads.append(payload)
                        self.log_session_ids.append(session_id)
                        loaded_count += 1
                    else:
                        skipped_count += 1
                except json.JSONDecodeError:
                    skipped_count += 1
                except Exception as e:
                    if line_num <= 5:
                        print(f"  警告: 第{line_num}行解析失败: {e}")
                    skipped_count += 1

        print(f"流量加载完成: 共加载 {loaded_count} 条请求, 跳过 {skipped_count} 条")

        if loaded_count == 0:
            print("错误: 未从日志文件中加载到任何有效请求")
            sys.exit(1)

        # 如果未指定总请求数，默认使用日志条数
        if self.total_requests <= 0:
            self.total_requests = loaded_count

    def get_next_log_payload(self) -> Dict:
        """从日志 payloads 中轮转获取下一个请求 payload（线程安全）"""
        with self.log_payload_lock:
            payload = self.log_payloads[self.log_payload_index % len(self.log_payloads)]
            session_id = self.log_session_ids[self.log_payload_index % len(self.log_payloads)]
            self.log_payload_index += 1
        payload_copy = copy.deepcopy(payload)
        payload_copy["sessionId"] = session_id
        return payload_copy

    # ================= payload 格式转换 =================

    def _convert_to_teleagi_format(self, log_payload: Dict) -> Dict:
        teleagi_payload = {}
        teleagi_payload["traceId"] = uuid.uuid4().hex.upper()
        teleagi_payload["timestamp"] = int(time.time())
        teleagi_payload["model"] = self.model
        teleagi_payload["n"] = 1
        teleagi_payload["temperature"] = log_payload.get("temperature", self.temperature)

        messages = log_payload.get("messages", [])
        converted_messages = []
        for msg in messages:
            converted_msg = {"role": msg.get("role", "user")}
            content = msg.get("content")

            # # 直接保留 content 为原始类型（API 要求字符串）
            # if content is None:
            #     # 某些角色（如 tool）可能 content 为 None，可设为空字符串
            #     converted_msg["content"] = ""
            # else:
            #     converted_msg["content"] = content
            
            # # 直接保留 content 为原始类型（API 要求字符串）
            # if content is None:
            #     # 某些角色（如 tool）可能 content 为 None，可设为空字符串
            #     converted_msg["content"] = ""
            # else:
            #     converted_msg["content"] = content

            if content is None:
                # tool 角色消息可能 content 为 None
                if msg.get("role") == "tool":
                    converted_msg["content"] = msg.get("content", "") or ""
                else:
                    converted_msg["content"] = []
            elif isinstance(content, str):
                # 字符串 content → 数组格式（teleagi 要求）
                converted_msg["content"] = [{"type": "text", "text": _timestamp_prefix + content}]
            elif isinstance(content, list):
                # 已经是数组格式，在第一个 text 元素前拼接时间戳
                _prepended = False
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                        item["text"] = _timestamp_prefix + item["text"]
                        _prepended = True
                        break
                if not _prepended:
                    # 列表中没有 text 元素，插入一个时间戳 text
                    content.insert(0, {"type": "text", "text": _timestamp_prefix.strip()})
                converted_msg["content"] = content
            else:
                converted_msg["content"] = [{"type": "text", "text": _timestamp_prefix + str(content)}]


            # 透传 tool 相关字段（保持不变）
            if "tool_calls" in msg:
                converted_msg["tool_calls"] = msg["tool_calls"]
            if "tool_call_id" in msg:
                converted_msg["tool_call_id"] = msg["tool_call_id"]
            if "name" in msg:
                converted_msg["name"] = msg["name"]

            converted_messages.append(converted_msg)

        teleagi_payload["messages"] = converted_messages

        # 其余透传字段保持不变
        if "tools" in log_payload:
            teleagi_payload["tools"] = log_payload["tools"]
        if "tool_choice" in log_payload:
            teleagi_payload["tool_choice"] = log_payload["tool_choice"]
        if "max_tokens" in log_payload:
            teleagi_payload["max_tokens"] = log_payload["max_tokens"]

        if self.test_mode == "stream":
            teleagi_payload["stream"] = True
            teleagi_payload["stream_options"] = {"include_usage": True}
            if self.tool_stream:
                teleagi_payload["tool_stream"] = True
        
        teleagi_payload["top_p"] = 0.95
        teleagi_payload["chat_template_kwargs"] = {
            "reasoning_effort": "high",
            "thinking": True
        }

        # teleagi_payload["max_tokens"] = 512
        # teleagi_payload["ignore_eos"] = True
        return teleagi_payload
    # ================= 请求日志 =================

    def log_request_response(self, request_id: int, request_payload: Dict, response_content: str,
                             request_time: float, success: bool, status_code: int = 0, error_msg: str = ""):
        """记录请求和响应到日志文件"""
        if not self.log_file:
            return
        try:
            mode = 'w' if not hasattr(self, '_log_file_initialized') else 'a'
            if not hasattr(self, '_log_file_initialized'):
                self._log_file_initialized = True
            if error_msg:
                with open(self.log_file, mode, encoding='utf-8') as f:
                    f.write("=" * 100 + "\n")
                    f.write(f"请求ID: {request_id}\n")
                    f.write(f"时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"状态: {'成功' if success else '失败'}\n")
                    f.write(f"状态码: {status_code}\n")
                    f.write(f"耗时: {request_time:.2f} 秒\n")
                    if error_msg:
                        f.write(f"错误信息: {error_msg}\n")
                    f.write("\n" + "-" * 50 + " 请求内容 " + "-" * 50 + "\n")
                    f.write(json.dumps(request_payload, indent=2, ensure_ascii=False) + "\n")
                    f.write("\n" + "-" * 50 + " 响应内容 " + "-" * 50 + "\n")
                    f.write(response_content + "\n")
                    f.write("=" * 100 + "\n\n")
        except Exception as e:
            tprint(f"写入日志文件失败: {e}")

    # ================= 单请求测试 =================

    async def test_single_request_stream(self, session: aiohttp.ClientSession,
                                         request_id: int) -> Dict[str, Any]:
        """测试单个请求 - 流式模式（测量首Token延迟，基于第一个chunk到达时间）"""

        first_chunk_latency = None  # 第一个chunk到达的延迟
        # 获取日志 payload 并转换为 teleagi 格式
        log_payload = self.get_next_log_payload()
        payload = self._convert_to_teleagi_format(log_payload)

        # 构建签名请求头
        session_id = log_payload.get("sessionId", uuid.uuid4().hex.upper())
        headers = self._build_request_headers(session_id)
        request_body_json = {}
        request_body_size = -1
        start_time = time.time()
        start_us = time.time_ns() // 1000
        first_token_time = None
        first_chunk_us = None
        # 超时诊断用：提前初始化，保证超时分支也能读到"已经收到了多少"
        full_response = ""
        content_length = 0
        completion_tokens = 0
        # v4: 输出token(chunk)间时间差统计，提前初始化以便超时分支也能读到
        content_chunk_times = []   # 每个"携带内容"chunk 到达的绝对时间戳
        inter_token_gaps = []      # 相邻内容chunk之间的时间差(秒)
        prev_content_time = None   # 上一个内容chunk的到达时刻
        try:
            # 计算请求体大小
            request_body_json = json.dumps(payload, ensure_ascii=False).encode('utf-8', 'ignore')
            request_body_size = len(request_body_json)

            async with session.post(
                self.url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.request_timeout)
            ) as response:

                if response.status != 200:
                    response_text = await response.text()
                    self.log_request_response(request_id, payload, response_text,
                                             time.time() - start_time, False, response.status,
                                             f"HTTP {response.status}")
                    return {
                        "request_id": request_id,
                        "success": False,
                        "error": f"HTTP {response.status}: {response_text[:200]}",
                        "first_token_latency": None,
                        "tokens_per_second": None,
                        "total_time": time.time() - start_time,
                        "token_count": 0,
                        "content_length": 0,
                        "status_code": response.status,
                        "request_body_size": request_body_size,
                        "send_us": start_us,
                        "decode_start_us": None,
                        "decode_end_us": time.time_ns() // 1000,
                    }

                # 处理流式响应
                token_count_from_api = 0
                prompt_tokens = 0
                completion_tokens = 0
                reasoning_tokens = 0
                prompt_cache_hit_tokens = 0
                full_response = ""
                content_length = 0
                raw_response_lines = []

                async for line in response.content:
                    if line:
                        try:
                            line = line.decode('utf-8').strip()
                        except:
                            continue
                        if not line:
                            continue

                        raw_response_lines.append(line)

                        # 处理 SSE 格式
                        data_str = None
                        if line.startswith('data: '):
                            data_str = line[6:]
                            if data_str == '[DONE]':
                                break
                        elif line.startswith('{') or line.startswith('['):
                            data_str = line

                        if data_str:
                            try:
                                data = json.loads(data_str)

                                # 记录第一个 chunk 到达的时间（无论是否有内容）
                                if first_token_time is None:
                                    first_token_time = time.time()
                                    first_chunk_us = time.time_ns() // 1000
                                    first_chunk_latency = first_token_time - start_time

                                # 提取 usage 信息（全面 None 防护）
                                usage = data.get("usage") or {}
                                if usage:
                                    token_count_from_api = usage.get("total_tokens") or token_count_from_api
                                    if usage.get("prompt_tokens") is not None:
                                        prompt_tokens = usage.get("prompt_tokens", 0)
                                    if usage.get("completion_tokens") is not None:
                                        completion_tokens = usage.get("completion_tokens", 0)
                                    details = usage.get("completion_tokens_details") or {}
                                    if details and "reasoning_tokens" in details:
                                        reasoning_tokens = details.get("reasoning_tokens", 0)
                                    # 缓存命中兼容两种字段
                                    if usage.get("prompt_cache_hit_tokens") is not None:
                                        prompt_cache_hit_tokens = usage.get("prompt_cache_hit_tokens", 0)
                                    else:
                                        ptd = usage.get("prompt_tokens_details") or {}
                                        if ptd and "cached_tokens" in ptd:
                                            prompt_cache_hit_tokens = ptd.get("cached_tokens", 0)
                                    if token_count_from_api == 0 and prompt_tokens > 0 and completion_tokens > 0:
                                        token_count_from_api = prompt_tokens + completion_tokens

                                # 提取内容
                                content = ""
                                tool_calls_text = ""  # tool_calls 生成的文本

                                if data.get("choices") and len(data["choices"]) > 0:
                                    choice = data["choices"][0] or {}
                                    delta = choice.get("delta")
                                    if delta is not None:
                                        content = delta.get("content", "") or ""
                                        # 提取 tool_calls 拼接的文本（模型调用工具时无 content，但有 tool_calls arguments）
                                        tc_list = delta.get("tool_calls")
                                        if tc_list:
                                            for tc in tc_list:
                                                if tc and tc.get("function"):
                                                    func = tc["function"] or {}
                                                    tool_calls_text += func.get("arguments", "") or ""
                                                    if func.get("name"):
                                                        tool_calls_text += func.get("name", "")
                                        if not content and delta.get("finish_reason"):
                                            if not usage:
                                                continue
                                    else:
                                        msg_obj = choice.get("message")
                                        if msg_obj is not None:
                                            content = msg_obj.get("content", "") or ""
                                            # 非流式 tool_calls
                                            tc_list = msg_obj.get("tool_calls")
                                            if tc_list:
                                                for tc in tc_list:
                                                    if tc and tc.get("function"):
                                                        func = tc["function"] or {}
                                                        tool_calls_text += func.get("arguments", "") or ""
                                                        if func.get("name"):
                                                            tool_calls_text += func.get("name", "")

                                # v4: 记录每个"携带内容"chunk 的到达时刻，累计相邻chunk时间差
                                if content or tool_calls_text:
                                    _now = time.time()
                                    if prev_content_time is not None:
                                        inter_token_gaps.append(_now - prev_content_time)
                                    prev_content_time = _now
                                    content_chunk_times.append(_now)

                                # 累计内容
                                if not content and tool_calls_text:
                                    full_response += f"[tool_call] {tool_calls_text}"
                                    content_length += len(tool_calls_text)
                                elif content:
                                    full_response += content
                                    content_length += len(content)

                            except json.JSONDecodeError:
                                continue

                token_count = token_count_from_api if token_count_from_api > 0 else 0
                output_only_token_count = completion_tokens if completion_tokens > 0 else 0
                token_source = "api"  # token 统计来源标记

                # 当 API 不返回 usage 时，用字符数粗略估算 token
                # teleagi API 流式模式可能不返回 usage 字段
                if token_count == 0 and content_length > 0:
                    # 粗略估算：约 2 字符 = 1 token（中英混合平均）
                    estimated_tokens = max(1, content_length // 2)
                    token_count = estimated_tokens
                    if output_only_token_count == 0:
                        output_only_token_count = estimated_tokens
                    token_source = "estimated_output"

                # 当 API 不返回 prompt_tokens 时，基于请求体大小粗略估算
                # 公式：请求体大小(字节) / 2（中英混合 1 token ≈ 2 字节）
                if prompt_tokens == 0 and request_body_size > 0:
                    prompt_tokens = max(1, request_body_size // 2)
                    if token_source == "api":
                        token_source = "estimated_prompt"

                # 如果 output tokens 也是估算的，标注为全估算
                if token_source == "estimated_output" and prompt_tokens > 0 and prompt_tokens == request_body_size // 2:
                    token_source = "estimated_all"

                end_time = time.time()
                end_us = time.time_ns() // 1000
                total_time = end_time - start_time

                # 首Token延迟 = 第一个 chunk 到达时间 - 请求发出时间
                # (v2: 第一个chunk，不论是否有内容)
                if first_token_time is not None:
                    first_token_latency = first_token_time - start_time
                else:
                    first_token_latency = total_time

                # 吐字率 = 输出 token / 总响应时间
                tokens_per_second = output_only_token_count / total_time if total_time > 0 else 0
                # 打字率 = 输出token / (总响应时间 - 首Token延迟)
                # 首Token延迟为第一个chunk到达时间，generation_time 即从首chunk到最后的生成耗时
                generation_time = total_time - first_token_latency if first_token_latency is not None else total_time
                # typing_speed = output_only_token_count / generation_time if generation_time > 0 else 0
                # 输出 token <= 2 的请求样本太小，打字率不参与统计
                if generation_time > 0 and output_only_token_count > MIN_OUTPUT_TOKENS_FOR_TYPING:
                    typing_speed = output_only_token_count / generation_time
                else:
                    typing_speed = None
                # 第一个请求调试信息
                if request_id == 1:
                    lines = [f"\n[调试] 请求#{request_id} 完整响应情况:",
                             f"  content_length: {content_length}",
                             f"  full_response长度: {len(full_response)}"]
                    if full_response:
                        preview = full_response[:2000]
                        lines.append("  回复内容前2000字符:")
                        lines.append(f"    \"{preview}{'...' if len(full_response) > 2000 else ''}\"")
                        if len(full_response) > 2000:
                            lines.append(f"    (完整内容共{len(full_response)}字符)")
                    else:
                        lines.append("  回复内容: 空")
                    lines.append(f"  stream_options: {payload.get('stream_options', '未设置')}")
                    lines.append(f"  token_count_from_api: {token_count_from_api}")
                    lines.append(f"  prompt_tokens: {prompt_tokens}, completion_tokens: {completion_tokens}")
                    lines.append(f"  reasoning_tokens: {reasoning_tokens}")
                    lines.append(f"  prompt_cache_hit_tokens: {prompt_cache_hit_tokens}")
                    lines.append(f"  token_source: {token_source}")
                    lines.append(f"  最终token_count: {token_count} (API返回={token_count_from_api})")
                    lines.append(f"  最终output_token_count: {output_only_token_count}")
                    typing_str = f"{typing_speed:.2f}" if typing_speed is not None else "N/A"
                    lines.append(f"  TTFT: {first_token_latency:.3f}s, TPS: {tokens_per_second:.2f} tokens/s, 打字率: {typing_str} tokens/s")
                    tprint("\n".join(lines))

                log_content = '\n'.join(raw_response_lines) if raw_response_lines else full_response
                self.log_request_response(request_id, payload, log_content,
                                         total_time, True, 200)

                return {
                    "request_id": request_id,
                    "success": True,
                    "first_token_latency": first_token_latency,
                    "tokens_per_second": tokens_per_second,
                    "typing_speed": typing_speed,
                    "total_time": total_time,
                    "token_count": token_count,
                    "output_only_token_count": output_only_token_count,
                    "content_length": content_length,
                    "content_preview": full_response[:100] + "..." if len(full_response) > 100 else full_response,
                    "status_code": 200,
                    "prompt_tokens": prompt_tokens if prompt_tokens > 0 else None,
                    "completion_tokens": completion_tokens if completion_tokens > 0 else None,
                    "prompt_cache_hit_tokens": prompt_cache_hit_tokens if prompt_cache_hit_tokens > 0 else None,
                    "cache_hit": prompt_cache_hit_tokens > 0,
                    "reasoning_tokens": reasoning_tokens,
                    "request_body_size": request_body_size,
                    "token_source": token_source,
                    # v4: 输出token(chunk)间时间差（成功请求只存紧凑统计，不存完整列表）
                    "content_chunk_count": len(content_chunk_times),
                    "inter_token_gap_stats": compute_gap_stats(inter_token_gaps),
                    "send_us": start_us,
                    "decode_start_us": first_chunk_us,
                    "decode_end_us": end_us,
                }

        except asyncio.TimeoutError:
            # 超时诊断：区分"服务端从头到尾没回一个字"和"回了一半卡住"
            partial_ftl = (first_token_time - start_time) if first_token_time else None
            timeout_note = (f"请求超时（首chunk未到达，已收到 0 字符）" if partial_ftl is None
                            else f"请求超时（首chunk在 {partial_ftl:.2f} 秒到达，"
                                 f"已收到 {content_length} 字符后中断）")
            self.log_request_response(request_id, payload if 'payload' in locals() else {},
                                     f"{timeout_note}\n\n{full_response[:2000]}",
                                     self.request_timeout, False, 408, "请求超时")
            return {
                "request_id": request_id,
                "success": False,
                "error": "请求超时",
                "first_token_latency": None,
                "tokens_per_second": None,
                "typing_speed": None,
                "total_time": self.request_timeout,
                "token_count": 0,
                "content_length": 0,
                "status_code": 408,
                "request_body_size": request_body_size,
                # 以下为超时诊断字段（不参与任何统计，仅用于定位故障类型）
                "partial_first_token_latency": partial_ftl,
                "partial_content_length": content_length,
                "partial_completion_tokens": completion_tokens,
                "partial_content_preview": full_response[:200],
                "timeout_note": timeout_note,
                "send_us": start_us,
                "decode_start_us": first_chunk_us,
                "decode_end_us": time.time_ns() // 1000,
                # v4: 输出token(chunk)间时间差（超时请求存完整列表，用于逐条分析卡顿位置）
                "content_chunk_count": len(content_chunk_times),
                "inter_token_gaps": [round(g, 4) for g in inter_token_gaps],
                "inter_token_gap_stats": compute_gap_stats(inter_token_gaps),
                "last_chunk_gap": (round(inter_token_gaps[-1], 4) if inter_token_gaps else None)
            }
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[错误] 请求#{request_id} 异常: {e}")
            print(f"[错误] 堆栈:\n{tb}")
            self.log_request_response(request_id, payload if 'payload' in locals() else {},
                                     f"{type(e).__name__}: {str(e)}\n\n{tb}", time.time() - start_time,
                                     False, 500, str(e))
            return {
                "request_id": request_id,
                "success": False,
                "error": f"{type(e).__name__}: {str(e)}",
                "first_token_latency": None,
                "tokens_per_second": None,
                "typing_speed": None,
                "total_time": time.time() - start_time,
                "token_count": 0,
                "content_length": 0,
                "status_code": 500,
                "request_body_size": request_body_size,
                "send_us": start_us,
                "decode_start_us": first_chunk_us,
                "decode_end_us": time.time_ns() // 1000,
            }

    async def test_single_request_normal(self, session: aiohttp.ClientSession,
                                         request_id: int) -> Dict[str, Any]:
        """测试单个请求 - 非流式模式"""
        start_time = time.time()

        log_payload = self.get_next_log_payload()
        payload = self._convert_to_teleagi_format(log_payload)
        session_id = log_payload.get("sessionId", uuid.uuid4().hex.upper())
        headers = self._build_request_headers(session_id)

        request_body_json = json.dumps(payload, ensure_ascii=False)
        request_body_size = len(request_body_json.encode('utf-8'))

        try:
            async with session.post(
                self.url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.request_timeout)
            ) as response:
                response_text = await response.text()

                if response.status == 200:
                    data = json.loads(response_text)
                    content = ""
                    token_count = 0

                    if data.get("choices") and len(data["choices"]) > 0:
                        message = (data["choices"][0] or {}).get("message") or {}
                        content = message.get("content", "") or ""
                        usage = data.get("usage") or {}
                        if usage:
                            token_count = usage.get("total_tokens", 0) or 0

                    if not content:
                        output = data.get("output") or {}
                        if output:
                            content = output.get("text", "") or ""
                            usage = data.get("usage") or {}
                            if usage:
                                token_count = usage.get("total_tokens", 0) or 0

                    if content:
                        total_time = time.time() - start_time
                        token_count = token_count if token_count > 0 else 0
                        output_only_token_count = 0
                        reasoning_tokens = 0
                        prompt_tokens = 0
                        prompt_cache_hit_tokens = 0

                        if usage:
                            if usage.get("completion_tokens"):
                                output_only_token_count = usage.get("completion_tokens", 0)
                            if usage.get("prompt_tokens"):
                                prompt_tokens = usage.get("prompt_tokens", 0)
                            if usage.get("prompt_cache_hit_tokens"):
                                prompt_cache_hit_tokens = usage.get("prompt_cache_hit_tokens", 0)
                            else:
                                ptd = usage.get("prompt_tokens_details") or {}
                                if ptd and "cached_tokens" in ptd:
                                    prompt_cache_hit_tokens = ptd.get("cached_tokens", 0)
                            details = usage.get("completion_tokens_details") or {}
                            if details and "reasoning_tokens" in details:
                                reasoning_tokens = details.get("reasoning_tokens", 0)

                        self.log_request_response(request_id, payload, response_text,
                                                 total_time, True, 200)

                        return {
                            "request_id": request_id,
                            "success": True,
                            "first_token_latency": total_time,
                            "tokens_per_second": output_only_token_count / total_time if total_time > 0 else 0,
                            "typing_speed": 0,  # 非流式模式无首Token延迟概念，打字率为0
                            "total_time": total_time,
                            "token_count": token_count,
                            "output_only_token_count": output_only_token_count,
                            "prompt_tokens": prompt_tokens if prompt_tokens > 0 else None,
                            "prompt_cache_hit_tokens": prompt_cache_hit_tokens if prompt_cache_hit_tokens > 0 else None,
                            "cache_hit": prompt_cache_hit_tokens > 0,
                            "reasoning_tokens": reasoning_tokens,
                            "content_length": len(content),
                            "content_preview": content[:100] + "..." if len(content) > 100 else content,
                            "status_code": 200,
                            "request_body_size": request_body_size
                        }
                    else:
                        self.log_request_response(request_id, payload,
                                                 f"响应格式异常: {response_text}",
                                                 time.time() - start_time, False, 200, "响应格式异常")
                        return {
                            "request_id": request_id,
                            "success": False,
                            "error": f"响应格式异常: {response_text[:200]}",
                            "first_token_latency": None,
                            "tokens_per_second": None,
                            "typing_speed": None,
                            "total_time": time.time() - start_time,
                            "token_count": 0,
                            "content_length": 0,
                            "status_code": 200,
                            "request_body_size": request_body_size
                        }
                else:
                    self.log_request_response(request_id, payload, response_text,
                                             time.time() - start_time, False, response.status,
                                             f"HTTP {response.status}")
                    return {
                        "request_id": request_id,
                        "success": False,
                        "error": f"HTTP {response.status}: {response_text[:200]}",
                        "first_token_latency": None,
                        "tokens_per_second": None,
                        "typing_speed": None,
                        "total_time": time.time() - start_time,
                        "token_count": 0,
                        "content_length": 0,
                        "status_code": response.status,
                        "request_body_size": request_body_size
                    }

        except asyncio.TimeoutError:
            return {
                "request_id": request_id,
                "success": False,
                "error": "请求超时",
                "first_token_latency": None,
                "tokens_per_second": None,
                "typing_speed": None,
                "total_time": self.request_timeout,
                "token_count": 0,
                "content_length": 0,
                "status_code": 408,
                "request_body_size": request_body_size
            }
        except Exception as e:
            return {
                "request_id": request_id,
                "success": False,
                "error": f"{type(e).__name__}: {str(e)}",
                "first_token_latency": None,
                "tokens_per_second": None,
                "typing_speed": None,
                "total_time": time.time() - start_time,
                "token_count": 0,
                "content_length": 0,
                "status_code": 500,
                "request_body_size": request_body_size
            }

    async def test_single_request(self, session: aiohttp.ClientSession, request_id: int) -> Dict[str, Any]:
        """测试单个请求 - 根据模式选择"""
        if self.test_mode == "stream":
            return await self.test_single_request_stream(session, request_id)
        else:
            return await self.test_single_request_normal(session, request_id)

    def _build_request_headers(self, session_id) -> Dict[str, str]:
        """构建带 HMAC 签名的请求头"""
        return self.auth_tool.build_auth_headers(self.url, 'POST', session_id)

    # ================= 连接测试 =================

    async def test_connection(self):
        """测试连接和认证"""
        print("测试API连接...")

        # 使用第一条日志 payload 的简化版本进行连接测试
        if self.log_payloads:
            payload = copy.deepcopy(self.log_payloads[0])
            # 只保留第一条消息减少测试时间
            if payload.get("messages") and len(payload.get("messages", [])) > 1:
                payload["messages"] = [payload["messages"][0]]
            payload["max_tokens"] = 10
        else:
            payload = {
                "messages": [{"role": "user", "content": "Hello"}],
            }

        teleagi_payload = self._convert_to_teleagi_format(payload)
        teleagi_payload["max_tokens"] = 10
        session_id = payload.get("sessionId", uuid.uuid4().hex.upper())
        headers = self._build_request_headers(session_id)

        connector = aiohttp.TCPConnector(ssl=False)
        async with aiohttp.ClientSession(connector=connector) as session:
            try:
                print(f"测试连接URL: {self.url}")
                print(f"测试模式: {self.test_mode}")

                async with session.post(
                    self.url,
                    headers=headers,
                    json=teleagi_payload,
                    timeout=aiohttp.ClientTimeout(total=min(self.request_timeout, 120))
                ) as response:

                    if response.status == 200:
                        if self.test_mode == "stream":
                            async for line in response.content:
                                if line:
                                    line = line.decode('utf-8').strip()
                                    if line.startswith('data: '):
                                        data_str = line[6:]
                                        if data_str != '[DONE]':
                                            try:
                                                data = json.loads(data_str)
                                                if "choices" in data or "output" in data:
                                                    print("连接测试成功! 流式API可用")
                                                    return True
                                            except:
                                                continue
                            print("连接测试成功! (流式结束)")
                            return True
                        else:
                            response_text = await response.text()
                            data = json.loads(response_text)
                            if ("choices" in data and len(data["choices"]) > 0) or "output" in data:
                                print("连接测试成功! API可用")
                                return True
                            else:
                                print(f"连接测试响应格式异常: {response_text[:200]}")
                                return False
                    else:
                        response_text = await response.text()
                        print(f"连接测试失败: HTTP {response.status} - {response_text[:200]}")
                        return False

            except asyncio.TimeoutError:
                print(f"连接测试超时（超过 {min(self.request_timeout, 120)} 秒无响应）。认证配置正常时通常是服务端排队/prefill较慢（回放payload较大），可稍后重试或增大超时")
                return False
            except Exception as e:
                import traceback
                print(f"连接测试异常: {e}")
                print(f"异常堆栈:\n{traceback.format_exc()}")
                return False

    # ================= 压测执行 =================

    async def run_benchmark(self):
        """运行性能测试"""
        print(f"开始 teleagi API 性能测试")
        print(f"目标API: {self.url}")
        print(f"模型: {self.model}")
        print(f"并发数: {self.concurrent_workers}")
        print(f"总请求数: {self.total_requests}")
        print(f"测试模式: {self.test_mode}")
        print(f"tool_stream: {self.tool_stream}")
        print(f"请求超时: {self.request_timeout}秒")
        if self.log_payloads:
            print(f"流量回放: {self.input_log_file}")
            print(f"流量条数: {len(self.log_payloads)}")
        print(f"测试时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 60)

        if not await self.test_connection():
            print("连接测试失败，请检查API配置（X-APP-ID / X-APP-KEY）")
            return

        self.start_time = time.time()

        semaphore = asyncio.Semaphore(self.concurrent_workers)

        pbar = tqdm(
            total=self.total_requests or None,
            desc="压测",
            unit="req",
            dynamic_ncols=True,
            mininterval=0.2,   # 默认 0.1，并发高时调大减少重绘开销
            smoothing=0.05,    # ETA 平滑，避免抖动
            file=sys.stdout,   # 默认走 stderr，想和报告同一流就指定
        )

        async def bounded_request(session, request_id):
            async with semaphore:
                req_start = time.time()
                result = await self.test_single_request(session, request_id)
                # 相对压测开始的发出/完成时刻，用于分钟级 TPM
                result['req_start_offset'] = req_start - self.start_time
                result['req_end_offset'] = time.time() - self.start_time
                self.completed_requests += 1
                pbar.update(1)                      # 替换原来的进度 print
                return result

        connector = aiohttp.TCPConnector(limit=self.concurrent_workers * 2, ssl=False)
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = [bounded_request(session, i + 1) for i in range(self.total_requests)]
            try:
                results = await asyncio.gather(*tasks)
            finally:
                pbar.close()          # Ctrl+C 或异常时也不会留半截
            self.results = results

        self.end_time = time.time()
        self.total_time = self.end_time - self.start_time

        self._print_results()
        self.save_request_timestamps()

    # ================= TPM 统计 =================

    def _calc_tpm(self) -> Optional[Dict[str, Any]]:
        """TPM = (输入 + 输出) Tokens / 分钟。只统计成功请求（失败请求无 usage）。

        分钟级：按请求完成时刻 req_end_offset 归入第 N 分钟；最后一分钟不满 60 秒时按实际秒数折算，
        峰值只在完整分钟里取，避免尾部不满一分钟的桶被放大。
        """
        successful = [r for r in self.results if r.get('success')]
        if not successful or not self.total_time or self.total_time <= 0:
            return None

        def _in(r):
            return r.get('prompt_tokens', 0) or 0

        def _out(r):
            return r.get('output_only_token_count', 0) or 0

        total_in = sum(_in(r) for r in successful)
        total_out = sum(_out(r) for r in successful)
        total = total_in + total_out
        minutes = self.total_time / 60
        estimated_in = sum(1 for r in successful if r.get('token_source') in ('estimated_prompt', 'estimated_all'))
        estimated_out = sum(1 for r in successful if r.get('token_source') in ('estimated_output', 'estimated_all'))

        buckets = []
        n_buckets = int(self.total_time // 60) + (1 if self.total_time % 60 > 0 else 0)
        for i in range(n_buckets):
            lo, hi = i * 60, min((i + 1) * 60, self.total_time)
            rs = [r for r in successful
                  if r.get('req_end_offset') is not None and lo <= r['req_end_offset'] < hi + (1e-6 if i == n_buckets - 1 else 0)]
            b_in = sum(_in(r) for r in rs)
            b_out = sum(_out(r) for r in rs)
            secs = hi - lo
            buckets.append({
                "minute": i + 1,
                "start_s": round(lo, 1),
                "end_s": round(hi, 1),
                "seconds": round(secs, 1),
                "completed": len(rs),
                "input_tokens": b_in,
                "output_tokens": b_out,
                "total_tokens": b_in + b_out,
                "tpm": (b_in + b_out) / secs * 60 if secs > 0 else 0,
                "full_minute": secs >= 60 - 1e-6,
            })
        full = [b for b in buckets if b["full_minute"]] or buckets
        peak = max(full, key=lambda b: b["tpm"]) if full else None

        return {
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total,
            "duration_seconds": self.total_time,
            "tpm": total / minutes,
            "input_tpm": total_in / minutes,
            "output_tpm": total_out / minutes,
            "peak_minute": peak["minute"] if peak else None,
            "peak_tpm": peak["tpm"] if peak else 0,
            "estimated_input_requests": estimated_in,
            "estimated_output_requests": estimated_out,
            "successful_requests": len(successful),
            "per_minute": buckets,
        }

    # ================= 结果输出 =================

    def _print_results(self):
        """打印测试结果"""
        successful = [r for r in self.results if r['success']]
        failed = [r for r in self.results if not r['success']]

        print(f"\n" + "=" * 60)
        print(f"测试完成!")
        print("=" * 60)
        print(f"总耗时: {self.total_time:.2f} 秒")
        print(f"总请求数: {len(self.results)}")
        print(f"成功: {len(successful)}")
        print(f"失败: {len(failed)}")

        if self.results:
            print(f"成功率: {(len(successful) / len(self.results) * 100):.2f}%")

        if successful:
            rps = len(successful) / self.total_time
            print(f"\n吞吐量: RPS={rps:.2f}, RPM={rps * 60:.2f}")

            # TTFT
            ttft_list = [r['first_token_latency'] for r in successful if r['first_token_latency'] is not None]
            if ttft_list:
                print(f"\n首Token延迟:")
                print(f"  平均值: {statistics.mean(ttft_list):.3f} 秒")
                print(f"  中位数: {statistics.median(ttft_list):.3f} 秒")
                print(f"  最小值: {min(ttft_list):.3f} 秒")
                print(f"  最大值: {max(ttft_list):.3f} 秒")
                if len(ttft_list) > 1:
                    sorted_ttft = sorted(ttft_list)
                    print(f"  P95: {sorted_ttft[int(len(sorted_ttft)*0.95)]:.3f} 秒")
                    print(f"  P99: {sorted_ttft[int(len(sorted_ttft)*0.99)]:.3f} 秒")
                    print(f"  标准差: {statistics.stdev(ttft_list):.3f} 秒")

            # 响应时间
            total_times = [r['total_time'] for r in successful]
            print(f"\n响应时间:")
            print(f"  平均值: {statistics.mean(total_times):.2f} 秒")
            print(f"  中位数: {statistics.median(total_times):.2f} 秒")

            # 吐字率
            tps_list = [r['tokens_per_second'] for r in successful if r['tokens_per_second'] > 0]
            if tps_list:
                print(f"\nTPS (tokens/秒):")
                print(f"  平均值: {statistics.mean(tps_list):.2f}")
                print(f"  中位数: {statistics.median(tps_list):.2f}")
                if len(tps_list) > 1:
                    print(f"  P95: {sorted(tps_list)[int(len(tps_list)*0.95)]:.2f}")
                    print(f"  P99: {sorted(tps_list)[int(len(tps_list)*0.99)]:.2f}")

            # 打字率
            typing_speed_list = [r['typing_speed'] for r in successful if r.get('typing_speed') is not None and r['typing_speed'] >= 0]
            if typing_speed_list:
                print(f"\n打字率 (tokens/秒):")
                print(f"  平均值: {statistics.mean(typing_speed_list):.2f}")
                print(f"  中位数: {statistics.median(typing_speed_list):.2f}")
                if len(typing_speed_list) > 1:
                    print(f"  P95: {sorted(typing_speed_list)[int(len(typing_speed_list)*0.95)]:.2f}")
                    print(f"  P99: {sorted(typing_speed_list)[int(len(typing_speed_list)*0.99)]:.2f}")

            # OTPS
            output_tokens = [r['output_only_token_count'] for r in successful if r['output_only_token_count'] > 0]
            total_output = sum(output_tokens) if output_tokens else 0
            otps = total_output / self.total_time if self.total_time > 0 and total_output > 0 else 0
            if otps > 0:
                print(f"\n输出Tokens吞吐量 (OTPS): {otps:.2f} tokens/秒")

            # TPM（输入 + 输出）
            tpm = self._calc_tpm()
            if tpm:
                print(f"\nTPM 吞吐 (输入+输出 Tokens/分钟):")
                print(f"  整体 TPM: {tpm['tpm']:,.0f}  (输入 {tpm['input_tpm']:,.0f} + 输出 {tpm['output_tpm']:,.0f})")
                print(f"  Token 总量: {tpm['total_tokens']:,} = 输入 {tpm['total_input_tokens']:,} + 输出 {tpm['total_output_tokens']:,}"
                      f"，总耗时 {self.total_time:.2f} 秒")
                if tpm['peak_minute']:
                    print(f"  峰值 TPM: {tpm['peak_tpm']:,.0f} (第 {tpm['peak_minute']} 分钟)")
                print(f"  分钟级明细:")
                for b in tpm['per_minute']:
                    mark = "" if b['full_minute'] else f" (不满一分钟, {b['seconds']:.0f}秒折算)"
                    print(f"    第{b['minute']:>3}分钟 [{b['start_s']:>6.0f}s~{b['end_s']:>6.0f}s] 完成 {b['completed']:>4} 条 | "
                          f"TPM {b['tpm']:>14,.0f}{mark}")
                if tpm['estimated_input_requests'] or tpm['estimated_output_requests']:
                    print(f"  注意: 输入 token 估算 {tpm['estimated_input_requests']} 条，输出 token 估算 {tpm['estimated_output_requests']} 条（API 未返回 usage）")

            # 缓存
            total_prompt_tokens = sum(r.get('prompt_tokens', 0) or 0 for r in successful)
            total_cached_tokens = sum(r.get('prompt_cache_hit_tokens', 0) or 0 for r in successful)
            cache_rate = (total_cached_tokens / total_prompt_tokens * 100) if total_prompt_tokens > 0 else 0
            cache_hit_count = sum(1 for r in successful if r.get('cache_hit', False))
            print(f"\n缓存命中统计:")
            print(f"  命中: {cache_hit_count} 次, 未命中: {len(successful) - cache_hit_count} 次")
            print(f"  缓存命中率: {cache_rate:.1f}% (cached {total_cached_tokens} / prompt {total_prompt_tokens})")

        if failed:
            print(f"\n失败请求分析:")
            error_stats = {}
            for f_req in failed:
                err = extract_error_type(f_req.get('error', '未知错误'))
                error_stats[err] = error_stats.get(err, 0) + 1
            for err, count in error_stats.items():
                print(f"  {err}: {count}次 ({(count / len(failed) * 100):.1f}%)")

    # ================= 结果保存 =================

    def save_request_timestamps(self, filename: str = "request_timestamps.jsonl") -> str:
        """写出逐请求绝对时间戳（epoch 微秒）JSONL，供与 /metrics 按秒对齐。"""
        rows = []
        for r in self.results:
            su = r.get("send_us")
            ds = r.get("decode_start_us")
            de = r.get("decode_end_us")
            ttft_us = (ds - su) if (su is not None and ds is not None) else None
            decode_us = (de - ds) if (ds is not None and de is not None) else None
            rows.append({
                "request_id": r.get("request_id"),
                "send_us": su,
                "decode_start_us": ds,
                "decode_end_us": de,
                "ttft_us": ttft_us,
                "decode_us": decode_us,
                "prompt_tokens": r.get("prompt_tokens"),
                "output_tokens": r.get("output_only_token_count", r.get("completion_tokens")),
                "cached_tokens": r.get("prompt_cache_hit_tokens"),
                "typing_tok_s": r.get("typing_speed"),
                "success": r.get("success"),
                "status_code": r.get("status_code"),
                "error": r.get("error"),
                "req_start_offset": r.get("req_start_offset"),
                "req_end_offset": r.get("req_end_offset"),
            })
        with open(filename, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\n逐请求时间戳已保存到: {filename} (n={len(rows)})")
        return filename

    def save_results(self, filename: str = None):
        """保存测试结果到 JSON 文件"""
        if filename is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"teleagi_benchmark_results_{timestamp}.json"

        results_data = {
            "test_config": {
                "url": self.url,
                "model": self.model,
                "concurrent_workers": self.concurrent_workers,
                "total_requests": self.total_requests,
                "request_timeout": self.request_timeout,
                "temperature": self.temperature,
                "test_mode": self.test_mode,
                "tool_stream": self.tool_stream,
                "input_log_file": self.input_log_file,
                "test_time": datetime.datetime.now().isoformat(),
                "total_time": self.total_time
            },
            "tpm_stats": self._calc_tpm(),
            "results": self.results
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)

        print(f"\n详细结果已保存到: {filename}")
        return filename

    # ================= Markdown 报告 =================

    def generate_markdown_report(self, filename: str = None) -> str:
        """生成 Markdown 格式的详细测试报告"""
        if filename is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"teleagi_benchmark_report_{timestamp}.md"

        if not self.results:
            print("警告: 没有测试结果，跳过报告生成")
            return None

        if self.total_time is None:
            self.total_time = 0.0

        successful = [r for r in self.results if r['success']]
        failed = [r for r in self.results if not r['success']]
        success_rate = (len(successful) / len(self.results) * 100) if self.results else 0
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 预处理显示值
        tps_list_for_display = [r['tokens_per_second'] for r in successful if r['tokens_per_second'] > 0]
        typing_list_for_display = [r['typing_speed'] for r in successful if r.get('typing_speed') is not None and r['typing_speed'] >= 0]
        tps_avg = statistics.mean(tps_list_for_display) if tps_list_for_display else None
        typing_avg = statistics.mean(typing_list_for_display) if typing_list_for_display else None
        tps_display = f"{tps_avg:.2f}" if tps_avg is not None else 'N/A'
        typing_display = f"{typing_avg:.2f}" if typing_avg is not None else 'N/A'

        rps = len(successful) / self.total_time if self.total_time > 0 else 0
        tpm = self._calc_tpm()
        tpm_display = f"{tpm['tpm']:,.0f}" if tpm else 'N/A'
        tpm_formula = (f"(输入 {tpm['total_input_tokens']:,} + 输出 {tpm['total_output_tokens']:,}) / {self.total_time:.2f} 秒 × 60"
                       if tpm else '(输入 + 输出) Tokens / 总耗时 × 60')

        md = f"""# teleagi API 性能测试报告

## 测试概览

- **测试时间**: {timestamp}
- **API地址**: `{self.url}`
- **认证方式**: HMAC签名 (X-APP-ID + X-APP-KEY → teleai-cloud-auth-v1)
- **模型名称**: {self.model}
- **测试模式**: {self.test_mode}
- **总请求数**: {len(self.results)}
- **成功请求数**: {len(successful)}
- **失败请求数**: {len(failed)}
- **成功率**: {success_rate:.2f}%
- **总耗时**: {self.total_time:.2f} 秒

## 测试配置

| 配置项 | 值 |
|--------|-----|
| 并发数 | {self.concurrent_workers} |
| 总请求数 | {self.total_requests} |
| 请求超时 | {self.request_timeout} 秒 |
| 温度参数 | {self.temperature} |
| 测试模式 | {self.test_mode} |
| tool_stream | {self.tool_stream} |
| 请求来源 | 线上流量回放: {self.input_log_file} ({len(self.log_payloads)}条) |
| 流量回放文件 | {self.input_log_file} |
| 流量条数 | {len(self.log_payloads)} |

"""

        if successful:
            md += f"""## 性能指标

### 吞吐量指标

| 指标 | 值 | 计算公式 |
|------|-----|----------|
| **RPS (每秒请求数)** | {rps:.2f} | 成功请求数 / 总耗时 = {len(successful)} / {self.total_time:.2f} |
| **RPM (每分钟请求数)** | {rps * 60:.2f} | RPS × 60 = {rps:.2f} × 60 |
| **TPM (每分钟 Tokens，输入+输出)** | {tpm_display} | {tpm_formula} |
| **TPS (Tokens Per Second)** | {tps_display} | 输出Token / 总响应时间 |
| **打字率 (Typing Speed)** | {typing_display} | 输出Token / (总响应时间 - 首Token延迟) |

"""

            # 首Token延迟
            ttft_list = [r['first_token_latency'] for r in successful if r['first_token_latency'] is not None]
            if ttft_list:
                sorted_ttft = sorted(ttft_list)
                ttft_mean = statistics.mean(ttft_list)
                ttft_median = statistics.median(ttft_list)
                ttft_min = min(ttft_list)
                ttft_max = max(ttft_list)
                ttft_p90 = np.percentile(ttft_list, 90) if len(ttft_list) > 1 else ttft_list[0]
                ttft_p95 = np.percentile(ttft_list, 95) if len(ttft_list) > 1 else ttft_list[0]
                ttft_p99 = np.percentile(ttft_list, 99) if len(ttft_list) > 1 else ttft_list[0]
                ttft_stdev = statistics.stdev(ttft_list) if len(ttft_list) > 1 else 0
                md += f"""### 首Token延迟 (Time to First Token, TTFT)

> **v2计算方式**: 首Token延迟 = 第一个SSE chunk到达时间 - 请求发出时间（不论chunk是否携带内容）

| 统计项 | 值 (秒) | 说明 |
|--------|---------|------|
| **平均值** | {ttft_mean:.3f} | 所有请求首Token延迟的算术平均值 |
| **中位数 (P50)** | {ttft_median:.3f} | 50%的请求首Token延迟低于此值 |
| **最小值** | {ttft_min:.3f} | 最快响应时间 |
| **最大值** | {ttft_max:.3f} | 最慢响应时间 |
| **P90** | {ttft_p90:.3f} | 90%的请求首Token延迟低于此值 |
| **P95** | {ttft_p95:.3f} | 95%的请求首Token延迟低于此值 |
| **P99** | {ttft_p99:.3f} | 99%的请求首Token延迟低于此值 |
| **标准差** | {ttft_stdev:.3f} | 延迟分布的离散程度 |

**计算过程**:
- 数据点数量: {len(ttft_list)}
- 数据范围: [{ttft_min:.3f}, {ttft_max:.3f}] 秒
- 中位数计算: 排序后的第 {len(ttft_list)//2} 个值
- P90计算: 排序后的第 {int(len(ttft_list)*0.9)} 个值
- P95计算: 排序后的第 {int(len(ttft_list)*0.95)} 个值
- P99计算: 排序后的第 {int(len(ttft_list)*0.99)} 个值

"""

            # 响应时间
            total_times = [r['total_time'] for r in successful]
            latency_mean = statistics.mean(total_times)
            latency_median = statistics.median(total_times)
            latency_min = min(total_times)
            latency_max = max(total_times)
            latency_p90 = np.percentile(total_times, 90) if len(total_times) > 1 else total_times[0]
            latency_p95 = np.percentile(total_times, 95) if len(total_times) > 1 else total_times[0]
            latency_p99 = np.percentile(total_times, 99) if len(total_times) > 1 else total_times[0]
            latency_stdev = statistics.stdev(total_times) if len(total_times) > 1 else 0
            md += f"""### 响应时间 (Total Latency)

| 统计项 | 值 (秒) | 说明 |
|--------|---------|------|
| **平均值** | {latency_mean:.2f} | 所有请求总响应时间的算术平均值 |
| **中位数 (P50)** | {latency_median:.2f} | 50%的请求响应时间低于此值 |
| **最小值** | {latency_min:.2f} | 最快响应时间 |
| **最大值** | {latency_max:.2f} | 最慢响应时间 |
| **P90** | {latency_p90:.2f} | 90%的请求响应时间低于此值 |
| **P95** | {latency_p95:.2f} | 95%的请求响应时间低于此值 |
| **P99** | {latency_p99:.2f} | 99%的请求响应时间低于此值 |
| **标准差** | {latency_stdev:.2f} | 响应时间分布的离散程度 |

**计算过程**:
- 数据点数量: {len(total_times)}
- 数据范围: [{latency_min:.2f}, {latency_max:.2f}] 秒
- 平均值计算: Σ(响应时间) / 数量 = {sum(total_times):.2f} / {len(total_times)} = {latency_mean:.2f}
- 中位数计算: 排序后的第 {len(total_times)//2} 个值 = {latency_median:.2f}

"""

            # TPS
            tps_list = [r['tokens_per_second'] for r in successful if r['tokens_per_second'] > 0]
            if tps_list:
                tps_mean = statistics.mean(tps_list)
                tps_median = statistics.median(tps_list)
                tps_min_val = min(tps_list)
                tps_max_val = max(tps_list)
                tps_p90 = np.percentile(tps_list, 90) if len(tps_list) > 1 else tps_list[0]
                tps_p95 = np.percentile(tps_list, 95) if len(tps_list) > 1 else tps_list[0]
                tps_p99 = np.percentile(tps_list, 99) if len(tps_list) > 1 else tps_list[0]
                md += f"""### TPS (Tokens Per Second)

| 统计项 | 值 (tokens/秒) | 说明 |
|--------|----------------|------|
| **平均值** | {tps_mean:.2f} | 平均每秒生成的Token数 |
| **中位数 (P50)** | {tps_median:.2f} | 50%的请求TPS高于此值 |
| **最小值** | {tps_min_val:.2f} | 最低TPS |
| **最大值** | {tps_max_val:.2f} | 最高TPS |
| **P90** | {tps_p90:.2f} | 90%的请求TPS高于此值 |
| **P95** | {tps_p95:.2f} | 95%的请求TPS高于此值 |
| **P99** | {tps_p99:.2f} | 99%的请求TPS高于此值 |

**计算公式**: TPS = 输出Token / 总响应时间

"""

            # 打字率
            typing_speed_list = [r['typing_speed'] for r in successful if r.get('typing_speed') is not None and r['typing_speed'] >= 0]
            if typing_speed_list:
                md += f"""### 打字率 (Typing Speed)

| 统计项 | 值 (tokens/秒) | 说明 |
|--------|----------------|------|
| **平均值** | {statistics.mean(typing_speed_list):.2f} | 平均每秒生成的Token数（排除首chunk延迟） |
| **中位数 (P50)** | {statistics.median(typing_speed_list):.2f} | 50%的请求打字率高于此值 |
| **最小值** | {min(typing_speed_list):.2f} | 最低打字率 |
| **最大值** | {max(typing_speed_list):.2f} | 最高打字率 |
"""
                if len(typing_speed_list) > 1:
                    md += f"""| **P90** | {np.percentile(typing_speed_list, 90):.2f} | 90%的请求打字率高于此值 |
| **P95** | {np.percentile(typing_speed_list, 95):.2f} | 95%的请求打字率高于此值 |
| **P99** | {np.percentile(typing_speed_list, 99):.2f} | 99%的请求打字率高于此值 |
"""
                md += """**计算公式**: 打字率 = 输出Token / (总响应时间 - 首Token延迟)，其中首Token延迟为第一个chunk到达时间

"""

            # Token数量统计
            token_counts = [r['token_count'] for r in successful]
            if token_counts:
                md += f"""### Token数量统计

| 统计项 | 值 (tokens) | 说明 |
|--------|-------------|------|
| **总Token数** | {sum(token_counts)} | 所有成功请求生成的Token总数 |
| **平均值** | {statistics.mean(token_counts):.1f} | 平均每次请求生成的Token数 |
| **中位数 (P50)** | {statistics.median(token_counts):.1f} | 50%的请求Token数低于此值 |
| **最小值** | {min(token_counts)} | 最少Token数 |
| **最大值** | {max(token_counts)} | 最多Token数 |
"""
                if len(token_counts) > 1:
                    md += f"""| **P90** | {np.percentile(token_counts, 90):.0f} | 90%的请求Token数低于此值 |
| **P95** | {np.percentile(token_counts, 95):.0f} | 95%的请求Token数低于此值 |
| **P99** | {np.percentile(token_counts, 99):.0f} | 99%的请求Token数低于此值 |
"""
                md += "\n"

            # 输入 Tokens 统计
            prompt_token_list = [r['prompt_tokens'] for r in successful if r.get('prompt_tokens') and r['prompt_tokens'] > 0]
            if prompt_token_list:
                md += f"""### 输入 Tokens 统计 (Prompt)

| 统计项 | 值 (tokens) | 说明 |
|--------|-------------|------|
| **总输入 Tokens 数** | {sum(prompt_token_list)} | 所有成功请求的输入 Tokens 总数 |
| **平均值** | {statistics.mean(prompt_token_list):.1f} | 平均每次请求的输入 Tokens 数 |
| **中位数 (P50)** | {statistics.median(prompt_token_list):.1f} | 50%的请求输入 Tokens 数低于此值 |
| **最小值** | {min(prompt_token_list)} | 最少输入 Tokens 数 |
| **最大值** | {max(prompt_token_list)} | 最多输入 Tokens 数 |
"""
                if len(prompt_token_list) > 1:
                    md += f"""| **P90** | {np.percentile(prompt_token_list, 90):.0f} | 90%的请求输入 Tokens 数低于此值 |
| **P95** | {np.percentile(prompt_token_list, 95):.0f} | 95%的请求输入 Tokens 数低于此值 |
| **P99** | {np.percentile(prompt_token_list, 99):.0f} | 99%的请求输入 Tokens 数低于此值 |
"""
                md += "\n"

            # 请求体大小统计
            request_body_sizes = [r.get('request_body_size', 0) for r in successful if r.get('request_body_size', 0) > 0]
            if request_body_sizes:
                md += f"""### 请求体大小统计

| 请求ID | 请求体大小 (KB) |
|--------|----------------|
"""
                for i, size in enumerate(request_body_sizes, 1):
                    size_kb = size / 1024
                    md += f"| 请求#{i} | {size_kb:.2f} |\n"
                total_kb = sum(request_body_sizes) / 1024
                md += f"| **总计** | **{total_kb:.2f}** |\n\n"""

            # 输出 Tokens 统计
            output_tokens = [r['output_only_token_count'] for r in successful if r['output_only_token_count'] > 0]
            total_output = sum(output_tokens) if output_tokens else 0
            if output_tokens:
                md += f"""### 输出 Tokens 统计

| 统计项 | 值 (tokens) | 说明 |
|--------|-------------|------|
| **总输出 Tokens 数** | {total_output} | 所有成功请求生成的输出 Tokens 总数 |
| **平均值** | {statistics.mean(output_tokens):.1f} | 平均每次请求生成的输出 Tokens 数 |
| **中位数 (P50)** | {statistics.median(output_tokens):.1f} | 50%的请求输出 Tokens 数低于此值 |
| **最小值** | {min(output_tokens)} | 最少输出 Tokens 数 |
| **最大值** | {max(output_tokens)} | 最多输出 Tokens 数 |
"""
                if len(output_tokens) > 1:
                    md += f"""| **P90** | {np.percentile(output_tokens, 90):.0f} | 90%的请求输出 Tokens 数低于此值 |
| **P95** | {np.percentile(output_tokens, 95):.0f} | 95%的请求输出 Tokens 数低于此值 |
| **P99** | {np.percentile(output_tokens, 99):.0f} | 99%的请求输出 Tokens 数低于此值 |
"""
                md += "\n"

                # OTPS
                otps = total_output / self.total_time if self.total_time > 0 and total_output > 0 else 0
                if otps > 0:
                    md += f"""### 输出 Tokens 吞吐量(OTPS)

| 指标 | 值 | 计算公式 |
|------|-----|----------|
| **输出 Tokens 吞吐量(OTPS)** | {otps:.2f} tokens/秒 | 总输出 Tokens 数 / 总耗时 = {total_output} / {self.total_time:.2f} |

"""

            # TPM（输入 + 输出）
            if tpm:
                md += f"""### TPM 吞吐 (Tokens Per Minute，输入 + 输出)

> **计算方式**: TPM = Σ(成功请求的输入 Tokens + 输出 Tokens) / 总耗时(秒) × 60。输入 = usage.prompt_tokens（含缓存命中部分），输出 = usage.completion_tokens（含思考与工具调用）。失败请求无 usage，不计入。

| 指标 | 值 | 计算公式 |
|------|-----|----------|
| **整体 TPM** | {tpm['tpm']:,.0f} | {tpm['total_tokens']:,} / {self.total_time:.2f} × 60 |
| **输入 TPM** | {tpm['input_tpm']:,.0f} | {tpm['total_input_tokens']:,} / {self.total_time:.2f} × 60 |
| **输出 TPM** | {tpm['output_tpm']:,.0f} | {tpm['total_output_tokens']:,} / {self.total_time:.2f} × 60 |
| **峰值 TPM** | {tpm['peak_tpm']:,.0f} | 第 {tpm['peak_minute']} 分钟（只在完整分钟中取） |
| **Token 总量** | {tpm['total_tokens']:,} | 输入 {tpm['total_input_tokens']:,} + 输出 {tpm['total_output_tokens']:,} |

#### 分钟级 TPM

> 每条请求按**完成时刻**归入所在分钟；最后一分钟不满 60 秒时按实际秒数折算为每分钟值。

| 分钟 | 时间段(秒) | 完成请求数 | 输入 Tokens | 输出 Tokens | 合计 Tokens | TPM |
|------|-----------|-----------|-------------|-------------|-------------|-----|
"""
                for b in tpm['per_minute']:
                    note = "" if b['full_minute'] else f" (按{b['seconds']:.0f}秒折算)"
                    md += (f"| {b['minute']} | {b['start_s']:.0f}~{b['end_s']:.0f} | {b['completed']} | {b['input_tokens']:,} | "
                           f"{b['output_tokens']:,} | {b['total_tokens']:,} | {b['tpm']:,.0f}{note} |\n")
                md += "\n"
                if tpm['estimated_input_requests'] or tpm['estimated_output_requests']:
                    md += (f"> **注意**: 有 {tpm['estimated_input_requests']} 条请求的输入 token、{tpm['estimated_output_requests']} 条请求的输出 token "
                           f"为估算值（API 未返回 usage），TPM 仅供参考。\n\n")

            # Token 统计来源标注
            token_sources = [r.get('token_source', 'unknown') for r in successful]
            from collections import Counter
            source_counts = Counter(token_sources)
            source_desc = {
                "api": "API 实际返回（精确值）",
                "estimated_output": "输出 token 估算（API 未返回 usage，按字符数 ÷ 2 估算）",
                "estimated_prompt": "输入 token 估算（API 未返回 prompt_tokens，按请求体大小 ÷ 2 估算）",
                "estimated_all": "全量估算（API 未返回任何 usage，输入输出均按字符/字节估算）"
            }
            md += "### Token统计来源\n\n"
            md += "| 来源类型 | 请求数 | 说明 |\n|----------|--------|------|\n"
            for src, count in sorted(source_counts.items()):
                desc = source_desc.get(src, src)
                md += f"| {src} | {count} | {desc} |\n"
            md += "\n"
            if any(s != "api" for s in token_sources):
                md += "> **注意**: 部分请求的 Token 统计为估算值，已尝试在请求中添加 `stream_options: {include_usage: true}` 以获取精确值。"
                md += "如果 API 不支持该参数，token 数据将基于字符/字节估算，仅供参考。\n\n"

            # 思考 Tokens
            reasoning_list = [r['reasoning_tokens'] for r in successful if r.get('reasoning_tokens') and r['reasoning_tokens'] > 0]
            if reasoning_list:
                md += f"""### 思考 Tokens 统计 (Reasoning)

| 统计项 | 值 (tokens) | 说明 |
|--------|-------------|------|
| **总思考 Tokens 数** | {sum(reasoning_list)} | 所有成功请求的思考 Tokens 总数 |
| **平均值** | {statistics.mean(reasoning_list):.1f} | 平均每次请求的思考 Tokens 数 |
| **中位数 (P50)** | {statistics.median(reasoning_list):.1f} | 50%的请求思考 Tokens 数低于此值 |
| **最小值** | {min(reasoning_list)} | 最少思考 Tokens 数 |
| **最大值** | {max(reasoning_list)} | 最多思考 Tokens 数 |
"""
                if len(reasoning_list) > 1:
                    md += f"""| **P90** | {np.percentile(reasoning_list, 90):.0f} | 90%的请求思考 Tokens 数低于此值 |
| **P95** | {np.percentile(reasoning_list, 95):.0f} | 95%的请求思考 Tokens 数低于此值 |
| **P99** | {np.percentile(reasoning_list, 99):.0f} | 99%的请求思考 Tokens 数低于此值 |
"""
                md += "\n"

            # 缓存命中统计
            cache_hit_count = sum(1 for r in successful if r.get('cache_hit', False))
            cache_miss_count = len(successful) - cache_hit_count
            total_prompt_tokens = sum(r.get('prompt_tokens', 0) or 0 for r in successful)
            total_cached_tokens = sum(r.get('prompt_cache_hit_tokens', 0) or 0 for r in successful)
            cache_hit_rate = (total_cached_tokens / total_prompt_tokens * 100) if total_prompt_tokens > 0 else 0
            cache_hit_tokens = [r.get('prompt_cache_hit_tokens', 0) for r in successful if r.get('prompt_cache_hit_tokens') is not None and r.get('prompt_cache_hit_tokens', 0) > 0]
            total_cache_hit_tokens = sum(cache_hit_tokens) if cache_hit_tokens else 0

            md += f"""### 缓存命中统计

| 统计项 | 值 | 说明 |
|--------|-----|------|
| **命中缓存次数** | {cache_hit_count} | 成功请求中命中缓存的次数 |
| **未命中缓存次数** | {cache_miss_count} | 成功请求中未命中缓存的次数 |
| **缓存命中率** | {cache_hit_rate:.1f}% | cached {total_cached_tokens} tokens / prompt {total_prompt_tokens} tokens |
| **总缓存命中 Tokens** | {total_cached_tokens} | 所有请求中缓存命中的 Token 总数 |
| **总输入 Tokens** | {total_prompt_tokens} | 所有请求的 prompt_tokens 总和 |
| **平均每次缓存命中 Tokens** | {total_cache_hit_tokens / cache_hit_count if cache_hit_count > 0 else 0:.0f} | 命中缓存的请求平均节省的 Tokens 数 |

"""

        # 错误分析
        if failed:
            error_stats = {}
            for f_req in failed:
                err = extract_error_type(f_req.get('error', '未知错误'))
                error_stats[err] = error_stats.get(err, 0) + 1

            md += f"""## 错误分析

| 错误类型 | 次数 | 占比 |
|----------|------|------|
"""
            for error, count in error_stats.items():
                percentage = (count / len(failed)) * 100
                md += f"| {error} | {count} | {percentage:.1f}% |\n"
            md += "\n"

        # 详细数据
        md += f"""## 详细数据

### 成功请求详情

| 请求ID | 首Token延迟(秒) | 总响应时间(秒) | 请求体大小(KB) | 输入 Tokens | 输出 Tokens | 思考 Tokens | 缓存命中 | Total Tokens | TPS(tokens/秒) | 打字率(tokens/秒) | 状态码 |
|--------|-----------------|----------------|----------------|-------------|-------------|-------------|----------|--------------|-------------------|-------------------|--------|
"""
        for i, req in enumerate(successful, 1):
            ttft = req.get('first_token_latency', 0)
            total = req.get('total_time', 0)
            request_body_size = req.get('request_body_size', 0)
            request_body_size_kb = request_body_size / 1024 if request_body_size > 0 else 0
            prompt_tokens = req.get('prompt_tokens', 0) or 0
            output_only_tokens = req.get('output_only_token_count', 0)
            reasoning_tokens = req.get('reasoning_tokens', 0) or 0
            cache_hit = req.get('cache_hit', False)
            cache_hit_tokens = req.get('prompt_cache_hit_tokens', 0) or 0
            tokens = req.get('token_count', 0)
            tps = req.get('tokens_per_second', 0)
            typing_speed = req.get('typing_speed')
            typing_str = f"{typing_speed:.2f}" if typing_speed is not None else "N/A"
            status = req.get('status_code', 200)
            cache_hit_str = f"✓ ({cache_hit_tokens})" if cache_hit else "✗"
            md += f"| {req.get('request_id', i)} | {ttft:.3f} | {total:.2f} | {request_body_size_kb:.2f} | {prompt_tokens} | {output_only_tokens} | {reasoning_tokens} | {cache_hit_str} | {tokens} | {tps:.2f} | {typing_str} | {status} |\n"

        if failed:
            md += f"""
### 失败请求详情

| 请求ID | 错误信息 | 状态码 | 响应时间(秒) |
|--------|----------|--------|--------------|
"""
            for req in failed[:20]:
                error = req.get('error', '未知错误')
                md += f"| {req.get('request_id', 'N/A')} | {error} | {req.get('status_code', 'N/A')} | {req.get('total_time', 0):.2f} |\n"

            if len(failed) > 20:
                md += f"\n*注: 仅显示前20个失败请求，共{len(failed)}个失败请求*\n"

        # v4: 超时请求 Token(chunk) 间时间差分析
        timeouts_gap = [r for r in self.results
                        if r.get('status_code') == 408 and r.get('inter_token_gap_stats')]
        if timeouts_gap:
            md += "\n## 超时请求 Token间时间差分析\n\n"
            md += ("> 流式响应中每个 chunk 通常对应一个(或少量)输出 token。下表统计**相邻内容 chunk 之间的时间差**（秒）。\n"
                   "> 「距上个chunk」只是最后两个 chunk 的间隔，无法代表整个过程；这里给出全过程的分布，\n"
                   "> 用于判断超时属于「持续匀速吐字直到耗尽超时」还是「中途出现长时间卡顿」。\n\n")
            md += ("| 请求ID | 内容chunk数 | 间隔样本数 | 平均间隔(秒) | 中位(秒) | P90(秒) | P95(秒) | P99(秒) | 最大间隔(秒) | 最后间隔(秒) | 首Token延迟(秒) |\n")
            md += ("|--------|------------|-----------|-------------|---------|--------|--------|--------|-------------|-------------|----------------|\n")
            for r in timeouts_gap:
                st = r.get('inter_token_gap_stats') or {}
                gaps = r.get('inter_token_gaps') or []
                last_gap = gaps[-1] if gaps else 0.0
                ttft = r.get('partial_first_token_latency')
                ttft_str = f"{ttft:.3f}" if isinstance(ttft, (int, float)) else "首chunk未到达"
                md += (f"| {r.get('request_id')} | {r.get('content_chunk_count', 0)} | {st.get('count', 0)} | "
                       f"{st.get('mean', 0):.3f} | {st.get('median', 0):.3f} | {st.get('p90', 0):.3f} | "
                       f"{st.get('p95', 0):.3f} | {st.get('p99', 0):.3f} | {st.get('max', 0):.3f} | "
                       f"{last_gap:.3f} | {ttft_str} |\n")
            md += "\n"

            # 每条超时请求的时间差分布直方图
            for r in timeouts_gap:
                gaps = r.get('inter_token_gaps') or []
                if not gaps:
                    continue
                labels, counts = gap_histogram(gaps)
                st = r.get('inter_token_gap_stats') or {}
                gap_sum = st.get('sum', 0)
                pct_of_timeout = (gap_sum / self.request_timeout * 100) if self.request_timeout else 0
                md += f"### 请求 #{r.get('request_id')} 的 token 间隔分布\n\n"
                md += (f"- 内容chunk数: {r.get('content_chunk_count', 0)}，间隔样本数: {len(gaps)}，"
                       f"间隔总和: {gap_sum:.1f} 秒（占超时时长 {self.request_timeout} 秒的 {pct_of_timeout:.1f}%）\n")
                md += f"- 最大单次间隔: {st.get('max', 0):.3f} 秒；平均间隔: {st.get('mean', 0):.3f} 秒\n\n"
                md += "| 间隔区间(秒) | 数量 | 占比 |\n|--------------|------|------|\n"
                for lab, c in zip(labels, counts):
                    pctv = (c / len(gaps) * 100) if gaps else 0
                    md += f"| {lab} | {c} | {pctv:.1f}% |\n"
                md += "\n"

        # 流量回放信息
        md += f"""
## 线上流量回放

- **流量文件**: {self.input_log_file}
- **流量条数**: {len(self.log_payloads)}
- **轮转方式**: 按顺序轮转（用完从头开始）
- **payload转换**: OpenAI格式 → teleagi格式
  - 添加: traceId (UUID)、timestamp (当前时间)、n (1)
  - content转换: 字符串 → [{{type, text}}] 数组格式
  - 覆盖: model (使用配置的目标模型)
  - 透传: tools、tool_choice、max_tokens、temperature
  - 流式: 根据测试模式设置 stream
  - stream_options: `{{include_usage: true}}`（请求 API 返回 token 用量统计）

---

*报告生成时间: {timestamp}*
*测试工具版本: v4（新增超时请求 token 间时间差统计与分布）*
"""

        with open(filename, 'w', encoding='utf-8') as f:
            f.write(md)

        print(f"详细测试报告已保存到: {filename}")
        return filename


# ================= 配置加载 =================

def load_config(config_file: str) -> Dict[str, Any]:
    """从配置文件加载配置"""
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"配置文件不存在: {config_file}")
    with open(config_file, 'r', encoding='utf-8') as f:
        return json.load(f)


# ================= 主入口 =================

def main():
    parser = argparse.ArgumentParser(
        description='teleagi API 性能测试工具（HMAC签名 + 线上流量回放版）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用配置文件
  python glm51_replay.py --config config_teleagi_replay.json

  # 配置文件 + 命令行覆盖并发数
  python glm51_replay.py --config config_teleagi_replay.json --concurrent 20

  # 纯命令行
  python glm51_replay.py --url "https://openapi.teleagi.cn:443/aipaas/mllm/v1/superagentsGlm5/completions" --x-app-id "your-id" --x-app-key "your-key" --model "glm-5.1" --input-log-file "superagent-cowork-input-2000-glm5-only.log" --concurrent 10
        """
    )

    # 配置文件
    parser.add_argument('--config', type=str, help='配置文件路径 (JSON格式)')

    # API 配置
    parser.add_argument('--url', type=str, help='API请求地址')
    parser.add_argument('--x-app-id', type=str, help='X-APP-ID (账号ID)')
    parser.add_argument('--x-app-key', type=str, help='X-APP-KEY (账号KEY)')
    parser.add_argument('--model', type=str, help='模型名称')

    # 测试参数
    parser.add_argument('--concurrent', type=int, help='并发数')
    parser.add_argument('--requests', type=int, help='总请求数 (0=使用日志条数)')
    parser.add_argument('--timeout', type=int, help='请求超时时间(秒)')
    parser.add_argument('--temperature', type=float, help='温度参数')
    parser.add_argument('--mode', choices=['stream', 'normal'], help='测试模式')
    parser.add_argument('--input-log-file', type=str, help='线上流量日志文件路径')
    parser.add_argument('--tool-stream', action='store_true', default=None,
                        help='请求中加 tool_stream=true，让工具调用参数流式推送 (仅 stream 模式生效)')

    # 日志选项
    parser.add_argument('--log-file', type=str, help='请求和响应日志文件路径')

    # 输出选项
    parser.add_argument('--save-results', action='store_true', help='保存详细结果到JSON文件')
    parser.add_argument('--generate-report', action='store_true', default=True,
                        help='生成Markdown测试报告 (默认启用)')
    parser.add_argument('--no-report', action='store_false', dest='generate_report',
                        help='不生成Markdown报告')

    args = parser.parse_args()

    # 加载配置
    config = {}
    if args.config:
        try:
            config = load_config(args.config)
            print(f"配置文件路径: {args.config}")
        except Exception as e:
            print(f"加载配置文件失败: {e}")
            sys.exit(1)

    # 合并配置（命令行优先）
    if args.url:
        config['url'] = args.url
    if args.x_app_id:
        config['x_app_id'] = args.x_app_id
    if args.x_app_key:
        config['x_app_key'] = args.x_app_key
    if args.model:
        config['model'] = args.model
    if args.concurrent:
        config['concurrent'] = args.concurrent
    if args.requests:
        config['requests'] = args.requests
    if args.timeout:
        config['timeout'] = args.timeout
    if args.temperature is not None:
        config['temperature'] = args.temperature
    if args.mode:
        config['mode'] = args.mode
    if args.input_log_file:
        config['input_log_file'] = args.input_log_file
    if args.tool_stream:
        config['tool_stream'] = True

    # 检查必需参数
    required = ['url', 'x_app_id', 'x_app_key', 'model', 'input_log_file']
    missing = [p for p in required if not config.get(p)]
    if missing:
        print(f"错误: 缺少必需参数: {', '.join(missing)}")
        print("请通过 --config 配置文件或命令行参数提供这些参数")
        sys.exit(1)

    # 默认值
    config.setdefault('concurrent', 5)
    config.setdefault('requests', 0)  # 0 表示使用日志条数
    config.setdefault('timeout', 300)
    config.setdefault('temperature', 0.7)
    config.setdefault('mode', 'stream')
    config.setdefault('tool_stream', False)

    try:
        benchmark = TeleagiBenchmark(
            url=config['url'],
            x_app_id=config['x_app_id'],
            x_app_key=config['x_app_key'],
            model=config['model'],
            concurrent_workers=config['concurrent'],
            total_requests=config['requests'],
            request_timeout=config['timeout'],
            temperature=config['temperature'],
            test_mode=config['mode'],
            input_log_file=config.get('input_log_file'),
            log_file=args.log_file,
            tool_stream=bool(config['tool_stream'])
        )

        asyncio.run(benchmark.run_benchmark())

        if benchmark.results:
            if args.save_results:
                benchmark.save_results()
            if args.generate_report:
                benchmark.generate_markdown_report()
        else:
            print("\n警告: 没有测试结果，跳过结果保存和报告生成")

    except KeyboardInterrupt:
        print("\n测试被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"测试执行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

# python glm51_replay.py ^
#   --url "https://openapi.teleagi.cn:443/aipaas/mllm/v1/superagentsGlm5/completions" ^
#   --x-app-id "your-x-app-id" ^
#   --x-app-key "your-x-app-key" ^
#   --model "glm-5.1" ^
#   --concurrent 10 ^
#   --requests 500 ^
#   --mode stream ^
#   --input-log-file "superagent-cowork-input-2000-glm5-only.log"

