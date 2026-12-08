#!/usr/bin/env bash
# 公共小工具：后台运行 + TSV→CSV 汇总。
#
# 实验脚本必须在 source 核心之前定义 SELF（自身绝对路径）：
#   SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# ---------------- 自动加载服务器 env（免手动 set -a） ----------------
# 优先级：$DSH_ENV > env/ 下唯一的 server*.env；两个都在则报错，要求显式指定。
# 这样直接 bash scripts/exp/xxx.sh bg 就能跑对，不会回落到 /path/to/work 占位路径。
_dsh_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_dsh_env="${DSH_ENV:-}"
if [[ -z "$_dsh_env" ]]; then
  _dsh_cands=("$_dsh_repo_root"/env/server*.env)
  if [[ -e "${_dsh_cands[0]}" ]]; then
    if [[ ${#_dsh_cands[@]} -eq 1 ]]; then
      _dsh_env="${_dsh_cands[0]}"
    else
      echo "[ERR] env/ 下有多个 server*.env，请显式指定：" >&2
      echo "      DSH_ENV=env/server1.env bash scripts/exp/xxx.sh bg" >&2
      exit 1
    fi
  fi
fi
if [[ -n "$_dsh_env" ]]; then
  [[ -f "$_dsh_env" ]] || { echo "[ERR] env 文件不存在: $_dsh_env" >&2; exit 1; }
  # 逐行解析：只补「未设置」的变量，命令行/环境里显式给的值优先（不被 env 文件覆盖）。
  _dsh_n=0
  while IFS= read -r _dsh_line || [[ -n "$_dsh_line" ]]; do
    _dsh_line="${_dsh_line%%$'\r'}"
    if [[ -z "$_dsh_line" || "${_dsh_line:0:1}" == "#" || "$_dsh_line" != *=* ]]; then
      continue
    fi
    _dsh_key="${_dsh_line%%=*}"
    _dsh_val="${_dsh_line#*=}"
    _dsh_key="${_dsh_key#"${_dsh_key%%[![:space:]]*}"}"   # 去 key 前导空白
    _dsh_key="${_dsh_key%"${_dsh_key##*[![:space:]]}"}"   # 去 key 尾随空白
    if [[ -z "$_dsh_key" ]]; then
      continue
    fi
    _dsh_val="${_dsh_val%%[[:space:]]#*}"                 # 去行内注释（空白+# 之后）
    _dsh_val="${_dsh_val#"${_dsh_val%%[![:space:]]*}"}"   # 去 value 前导空白
    _dsh_val="${_dsh_val%"${_dsh_val##*[![:space:]]}"}"   # 去 value 尾随空白
    if [[ -n "${!_dsh_key+x}" ]]; then
      continue                                            # 已显式设置，不覆盖
    fi
    export "$_dsh_key=$_dsh_val"
    _dsh_n=$((_dsh_n + 1))
  done < "$_dsh_env"
  echo "[env] 已加载 ${_dsh_env}（新增 ${_dsh_n} 个变量；已显式设置的不覆盖）"
fi
unset _dsh_repo_root _dsh_env _dsh_cands _dsh_line _dsh_key _dsh_val _dsh_n

# ---------------- 统一输出目录：每个脚本 = 一次 run（编号目录） ----------------
# kind 由调用脚本所在目录决定：scripts/exp → exp（任务），scripts/tmp → tmp（实验）。
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.sh"
_dsh_caller="${SELF:-}"
if [[ -z "$_dsh_caller" ]]; then
  for _dsh_src in "${BASH_SOURCE[@]:1}"; do
    if [[ "$_dsh_src" != */lib/* ]]; then _dsh_caller="$_dsh_src"; break; fi
  done
fi
_dsh_kind="$(basename "$(dirname "$_dsh_caller")")"
if [[ "$_dsh_kind" != "exp" && "$_dsh_kind" != "tmp" ]]; then _dsh_kind="misc"; fi
run_init "$_dsh_kind" "$(basename "${_dsh_caller%.sh}")"
unset _dsh_caller _dsh_kind _dsh_src

# core_bg <日志前缀> <"$@">
# 传了 bg 就 nohup 后台重跑自身并退出；否则直接返回（前台运行）。
core_bg() {
  local log_prefix="$1"; shift
  [[ "${1:-}" == "bg" ]] || return 0
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[dry-run] 忽略 bg，改为前台打印口径与任务清单"
    return 0
  fi
  local log_root="${RUN_LOG_DIR:-${WORK_ROOT:-/path/to/work}/logs/treedspark}"
  mkdir -p "$log_root"
  local bg_log="$log_root/${log_prefix}-$(date +%Y%m%d_%H%M%S).log"
  nohup bash "$SELF" > "$bg_log" 2>&1 &
  local bg_pid=$!
  # PID 落盘，方便之后在本地笔记/卡片里查（run_write_meta 重写时会保留这一行）
  if [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR}" ]]; then
    echo "BG_PID=$bg_pid" >> "${RUN_DIR}/meta.env"
  fi
  echo "后台运行: PID=$bg_pid"
  echo "run 目录: ${RUN_DIR:-n/a}"
  echo "日志    : $bg_log"
  echo "进度    : tail -f $bg_log"
  exit 0
}

# tsv_to_csv：读 $ROWS（TSV），写 $OUT（CSV）。
#   $FIXED_COLS  逗号分隔的前置列名（与 TSV 前 N 列一一对应）
#   $POS_IDX     TSV 里 per-position 那一列的列号（0-based），空格分隔的值展开成 pos0..posN
tsv_to_csv() {
  ROWS="${ROWS:?}" OUT="${OUT:?}" FIXED_COLS="${FIXED_COLS:?}" POS_IDX="${POS_IDX:?}" \
    python3 - <<'PY'
import csv, os, sys

rows_file, out = os.environ["ROWS"], os.environ["OUT"]
fixed = [c for c in os.environ["FIXED_COLS"].split(",") if c]
pos_idx = int(os.environ["POS_IDX"])

records = []
for line in open(rows_file, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line:
        continue
    parts = line.split("\t")
    rec = {name: (parts[i] if i < len(parts) else "") for i, name in enumerate(fixed)}
    pos = parts[pos_idx] if pos_idx < len(parts) else ""
    pos_list = pos.split() if pos and pos != "-" else []
    records.append((rec, pos_list))

if not records:
    print("[err] 没有累积到任何评测结果", file=sys.stderr)
    sys.exit(1)

max_pos = max((len(p) for _, p in records), default=0)
columns = fixed + [f"pos{i}" for i in range(max_pos)]

with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=columns)
    w.writeheader()
    for rec, pos_list in records:
        row = dict(rec)
        for i in range(max_pos):
            row[f"pos{i}"] = pos_list[i] if i < len(pos_list) else ""
        w.writerow(row)

print(f"[ok] 汇总 {len(records)} 次评测 -> {out}", file=sys.stderr)
PY
}
