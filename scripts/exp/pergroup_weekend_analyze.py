#!/usr/bin/env python3
"""周末 per-group 实验离线分析（只依赖标准库；读 ROOT/runs/*/manifest.json）。

输出：
  ROOT/SUMMARY.md                 周一直接看
  ROOT/analysis/runs.csv           每轮汇总
  ROOT/analysis/requests.csv       逐请求（600/2300 都含）
  ROOT/analysis/summary.json       机器可读
用法：python3 scripts/exp/pergroup_weekend_analyze.py /hpfs/huawei/yfb/exp-pergroup-weekend-20261226
"""
from __future__ import annotations
import bisect
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '.')
RUNS = os.path.join(ROOT, 'runs')
OUT = os.path.join(ROOT, 'analysis')
os.makedirs(OUT, exist_ok=True)

D_IPS = {
    'T': ['10.126.16.139', '10.126.16.123'],
    'N': ['10.126.16.114', '10.126.16.143'],
}
P_IPS = {
    'T': ['10.126.16.144', '10.126.16.138'],
    'N': ['10.126.16.117', '10.126.16.119'],
}


def fnum(x, d=3):
    if x is None:
        return '-'
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return '-'
        return f'{x:.{d}f}'
    return str(x)


def quant(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[i]


def parse_report(path):
    """Parse per-request successful detail table in test.py markdown report."""
    rows = []
    in_detail = False
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            s = line.strip()
            if s.startswith('### 成功请求详情'):
                in_detail = True
                continue
            if in_detail and s.startswith('### '):
                break
            if not in_detail or not s.startswith('|'):
                continue
            cells = [c.strip() for c in s.strip('|').split('|')]
            if len(cells) < 12 or not cells[0].isdigit():
                continue
            try:
                rid = int(cells[0])
                ttft = float(cells[1])
                resp = float(cells[2])
                inp = int(cells[4])
                out = int(cells[5])
                think = int(cells[6])
                m = re.search(r'\((\d+)\)', cells[7])
                cached = int(m.group(1)) if m else 0
                typing = float(cells[10])
                status = int(cells[11])
                rows.append({'id': rid, 'ttft': ttft, 'resp': resp, 'input': inp,
                             'output': out, 'think': think, 'cached': cached,
                             'typing': typing, 'status': status})
            except Exception:
                continue
    return rows


def parse_timestamps(path):
    out = {}
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                rid = r.get('request_id')
                if rid is None:
                    continue
                out[int(rid)] = r
    except Exception:
        pass
    return out


def parse_metrics(path, g):
    """return per-ip stats and D/P totals from our TSV collector."""
    rows = []
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            for r in csv.DictReader(f, delimiter='\t'):
                try:
                    rows.append({'ts': int(r['ts_us']), 'ip': r['ip'], 'run': float(r['run']),
                                 'wait': float(r['wait']), 'acc': float(r['acc']),
                                 'dr': float(r['drafts']), 'kv': float(r['kv']),
                                 'preempt': float(r['preempt'])})
                except Exception:
                    pass
    except Exception:
        return {}
    by = defaultdict(list)
    for r in rows:
        by[r['ip']].append(r)
    result = {}
    for ip, rs in by.items():
        rs.sort(key=lambda x: x['ts'])
        first, last = rs[0], rs[-1]
        # busy duration: integrate intervals where sample run > 0; cap gap at 5s
        busy = 0.0
        for a, b in zip(rs, rs[1:]):
            dt = (b['ts'] - a['ts']) / 1e6
            if dt > 0 and dt <= 5.0 and a['run'] > 0:
                busy += dt
        accd = last['acc'] - first['acc']
        drd = last['dr'] - first['dr']
        runs = [x['run'] for x in rs]
        result[ip] = {
            'rows': len(rs), 'acc_delta': accd, 'drafts_delta': drd,
            'busy_s': busy, 'run_mean': sum(runs) / len(runs),
            'run_max': max(runs), 'wait_max': max(x['wait'] for x in rs),
            'preempt_max': max(x['preempt'] for x in rs),
            'first_us': first['ts'], 'last_us': last['ts'],
        }
    return result


def exact_concurrency(success_rows):
    """From success request spans compute C(t), nv_i, union, integral."""
    if not success_rows:
        return {}
    ev = []
    for r in success_rows:
        ev.append((r['decode_start_us'], 1))
        ev.append((r['decode_end_us'], -1))
    ev.sort(key=lambda x: (x[0], x[1]))
    segs = []
    cnt = 0
    last = ev[0][0]
    for t, d in ev:
        if t > last and cnt > 0:
            segs.append((last, t, cnt))
        cnt += d
        last = t
    union_s = sum((b - a) / 1e6 for a, b, c in segs)
    active_s = sum((b - a) * c / 1e6 for a, b, c in segs)
    max_c = max((c for _, _, c in segs), default=0)
    seg_starts = [a for a, b, c in segs]
    seg_ends = [b for a, b, c in segs]
    # prefix area for fast interval integral
    pref = [0.0]
    for a, b, c in segs:
        pref.append(pref[-1] + (b - a) * c)
    for r in success_rows:
        lo, hi = r['decode_start_us'], r['decode_end_us']
        if hi <= lo:
            r['nv'] = None
            continue
        i0 = max(0, bisect.bisect_right(seg_starts, lo) - 1)
        i1 = min(len(segs) - 1, bisect.bisect_left(seg_ends, hi))
        area = 0.0
        for j in range(i0, i1 + 1):
            a, b, c = segs[j]
            x = max(lo, a)
            y = min(hi, b)
            if y > x:
                area += (y - x) * c
        r['nv'] = area / (hi - lo)
    return {'segments': len(segs), 'union_s': union_s, 'active_s': active_s,
            'max_c': max_c,
            'mean_c_span': active_s / ((max(r['decode_end_us'] for r in success_rows) - min(r['send_us'] for r in success_rows)) / 1e6),
            'mean_c_union': active_s / union_s if union_s > 0 else None}


def ols(X, y):
    """Tiny OLS with normal equations; return beta, se, R2."""
    n, p = len(X), len(X[0])
    if n <= p + 1:
        return None
    # normal equations
    A = [[sum(X[k][i] * X[k][j] for k in range(n)) for j in range(p)] for i in range(p)]
    b = [sum(X[k][i] * y[k] for k in range(n)) for i in range(p)]
    # solve via Gaussian elimination
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    try:
        for i in range(p):
            piv = max(range(i, p), key=lambda r: abs(M[r][i]))
            if abs(M[piv][i]) < 1e-12:
                return None
            M[i], M[piv] = M[piv], M[i]
            pv = M[i][i]
            for j in range(i, p + 1):
                M[i][j] /= pv
            for r in range(p):
                if r == i:
                    continue
                fac = M[r][i]
                if fac:
                    for j in range(i, p + 1):
                        M[r][j] -= fac * M[i][j]
        beta = [M[i][p] for i in range(p)]
        # invert A
        inv = [[0.0] * p for _ in range(p)]
        res = 0.0
        for k in range(n):
            yh = sum(X[k][i] * beta[i] for i in range(p))
            res += (y[k] - yh) ** 2
        ym = sum(y) / n
        sst = sum((v - ym) ** 2 for v in y)
        r2 = 1 - res / sst if sst > 0 else float('nan')
        # covariance = sigma2 * (X'X)^-1
        # invert via Gauss-Jordan on A
        G = [A[i][:] + [1.0 if i == j else 0.0 for j in range(p)] for i in range(p)]
        for i in range(p):
            piv = max(range(i, p), key=lambda r: abs(G[r][i]))
            G[i], G[piv] = G[piv], G[i]
            pv = G[i][i]
            if abs(pv) < 1e-12:
                return beta, [None] * p, r2
            for j in range(2 * p):
                G[i][j] /= pv
            for r in range(p):
                if r == i:
                    continue
                fac = G[r][i]
                if fac:
                    for j in range(2 * p):
                        G[r][j] -= fac * G[i][j]
        inv = [row[p:] for row in G]
        sig2 = res / (n - p)
        se = [math.sqrt(max(0.0, sig2 * inv[i][i])) for i in range(p)]
        return beta, se, r2
    except Exception:
        return None


def analyze_run(man):
    group = man.get('group', man.get('node_group'))
    exp = man.get('exp', '')
    mode = man.get('mode', 'standard')
    conc = int(man.get('concurrent', 0))
    out = {'run_id': man.get('run_id'), 'group': group, 'node_group': group,
           'exp': exp, 'mode': mode, 'concurrent': conc, 'pg': man.get('pg'),
           'rep': man.get('rep'), 'attempt': man.get('attempt'), 'valid': bool(man.get('valid', False)),
           'replay_rc': man.get('replay_rc')}
    report = man.get('report')
    ts = man.get('timestamps')
    metrics = man.get('metrics')
    if not report or not os.path.exists(report):
        cand = sorted(glob.glob(os.path.join(os.path.dirname(metrics or ''), 'teleagi_benchmark_report_*.md')))
        report = cand[-1] if cand else None
    if not ts or not os.path.exists(ts):
        cand = os.path.join(os.path.dirname(metrics or ''), 'request_timestamps.jsonl')
        ts = cand if os.path.exists(cand) else None
    reqs = parse_report(report) if report and os.path.exists(report) else []
    tsmap = parse_timestamps(ts) if ts else {}
    ok = []
    for r in reqs:
        t = tsmap.get(r['id'])
        if not t or not t.get('success'):
            continue
        if t.get('decode_start_us') is None or t.get('decode_end_us') is None:
            continue
        r = dict(r)
        r['send_us'] = int(t.get('send_us', 0))
        r['decode_start_us'] = int(t['decode_start_us'])
        r['decode_end_us'] = int(t['decode_end_us'])
        r['typing_ts'] = t.get('typing_tok_s')
        r['cached_ts'] = t.get('cached_tokens')
        ok.append(r)
    if not ok:
        out['n'] = 0
        return out, []
    cc = exact_concurrency(ok)
    t_end = max(r['decode_end_us'] for r in ok)
    t_start = min(r['send_us'] for r in ok)
    span_s = (t_end - t_start) / 1e6
    # metric parsing
    ms = parse_metrics(metrics, group) if metrics and os.path.exists(metrics) else {}
    out['d_metrics'] = {ip: ms.get(ip) for ip in D_IPS.get(group, []) if ip in ms}
    out['p_metrics'] = {ip: ms.get(ip) for ip in P_IPS.get(group, []) if ip in ms}
    dstat = out['d_metrics']
    acc_tot = sum(v['acc_delta'] for v in dstat.values() if v) if dstat else None
    dr_tot = sum(v['drafts_delta'] for v in dstat.values() if v) if dstat else None
    al = (1 + acc_tot / dr_tot) if (dr_tot and dr_tot > 0) else None
    dbusy = sum(v['busy_s'] for v in dstat.values() if v) if dstat else None
    outsum = sum(r['output'] for r in ok)
    typing = [r['typing'] for r in ok]
    out.update({
        'n': len(ok), 'span_s': span_s,
        'typing_mean': sum(typing) / len(typing), 'typing_p50': st.median(typing),
        'typing_p10': quant(typing, 0.10), 'typing_p90': quant(typing, 0.90),
        'ttft_mean': sum(r['ttft'] for r in ok) / len(ok),
        'ttft_p50': st.median([r['ttft'] for r in ok]),
        'resp_mean': sum(r['resp'] for r in ok) / len(ok),
        'decode_mean': sum(r['resp'] - r['ttft'] for r in ok) / len(ok),
        'output_sum': outsum, 'output_mean': outsum / len(ok),
        'think_mean': sum(r['think'] for r in ok) / len(ok),
        'input_sum': sum(r['input'] for r in ok),
        'cached_sum': sum(r['cached'] for r in ok),
        'cache_pct': 100.0 * sum(r['cached'] for r in ok) / max(1, sum(r['input'] for r in ok)),
        'otps': outsum / span_s if span_s > 0 else None,
        'nv_mean': sum(r['nv'] for r in ok if r.get('nv') is not None) / max(1, sum(1 for r in ok if r.get('nv') is not None)),
        'nv_p50': st.median([r['nv'] for r in ok if r.get('nv') is not None]),
        'nv_p90': quant([r['nv'] for r in ok if r.get('nv') is not None], 0.90),
        'nv_max': max((r['nv'] for r in ok if r.get('nv') is not None), default=None),
        'cc_max': cc.get('max_c'), 'cc_mean_span': cc.get('mean_c_span'),
        'cc_mean_union': cc.get('mean_c_union'), 'union_busy_s': cc.get('union_s'),
        'active_req_s': cc.get('active_s'),
        'acc_total': acc_tot, 'drafts_total': dr_tot, 'al': al,
        'step_rate_est': (sum(typing) / len(typing) / al) if al else None,
        'd_busy_sum': dbusy,
        'out_per_dbusy': (outsum / dbusy) if dbusy and dbusy > 0 else None,
        'out_per_union': (outsum / cc['union_s']) if cc.get('union_s', 0) > 0 else None,
    })
    for r in ok:
        r.update({'run_id': man.get('run_id'), 'group': group, 'exp': exp, 'mode': mode,
                  'concurrent': conc, 'rep': man.get('rep'), 'pg': man.get('pg')})
    return out, ok


def read_runs():
    runs = []
    for mf in sorted(glob.glob(os.path.join(RUNS, '*', 'manifest.json'))):
        try:
            man = json.load(open(mf, encoding='utf-8'))
        except Exception:
            continue
        runs.append(man)
    # also include invalid moved runs? keep only runs valid for analysis; list invalid separately
    return runs


def main():
    manifests = read_runs()
    summaries = []
    all_reqs = []
    invalid = []
    for man in manifests:
        s, reqs = analyze_run(man)
        summaries.append(s)
        all_reqs.extend(reqs)
        if not s.get('valid', False):
            invalid.append(s)
    # CSV outputs
    if summaries:
        keys = ['run_id', 'exp', 'group', 'mode', 'concurrent', 'pg', 'rep', 'attempt', 'valid', 'n',
                'span_s', 'typing_mean', 'typing_p50', 'typing_p10', 'typing_p90', 'ttft_mean', 'ttft_p50',
                'resp_mean', 'decode_mean', 'output_sum', 'output_mean', 'think_mean', 'cache_pct',
                'otps', 'nv_mean', 'nv_p50', 'nv_p90', 'nv_max', 'cc_max', 'cc_mean_span', 'cc_mean_union',
                'union_busy_s', 'd_busy_sum', 'al', 'step_rate_est', 'out_per_dbusy', 'out_per_union',
                'acc_total', 'drafts_total']
        with open(os.path.join(OUT, 'runs.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            for s in summaries:
                w.writerow(s)
    if all_reqs:
        qkeys = ['run_id', 'exp', 'group', 'mode', 'concurrent', 'rep', 'pg', 'id', 'typing',
                 'ttft', 'resp', 'input', 'output', 'think', 'cached', 'nv', 'send_us',
                 'decode_start_us', 'decode_end_us']
        with open(os.path.join(OUT, 'requests.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=qkeys, extrasaction='ignore')
            w.writeheader()
            for r in all_reqs:
                w.writerow(r)
    json.dump({'runs': summaries, 'invalid': invalid}, open(os.path.join(OUT, 'summary.json'), 'w'), ensure_ascii=False, indent=2)

    # measured valid runs; exclude warm
    measured = [s for s in summaries if s.get('valid') and s.get('n', 0) > 0 and not s.get('exp', '').startswith('E4_warm')]
    lines = []
    lines.append('# 周末 per-group 实验自动汇总')
    lines.append('')
    lines.append(f'- 生成时间: {__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    lines.append(f'- 数据目录: `{ROOT}`')
    lines.append(f'- 有效 measured runs: {len(measured)}；invalid/未完成: {len(invalid)}')
    lines.append('')

    # 0 warnings
    if invalid:
        lines.append('## ⚠️ invalid / 未完成 / 偏载 run（请检查）')
        lines.append('')
        lines.append('| run_id | exp | group | c | valid | n | reason |')
        lines.append('|---|---|---|---:|---|---:|---|')
        for s in invalid:
            reason = 'rc/文件缺失' if not s.get('n') else ('D 偏载/监控' if s.get('valid') is False else '')
            lines.append(f"| {s.get('run_id')} | {s.get('exp')} | {s.get('group')} | {s.get('concurrent')} | {s.get('valid')} | {s.get('n')} | {reason} |")
        lines.append('')

    # 1 overview
    lines.append('## 1. Run 概览')
    lines.append('')
    lines.append('| run_id | exp | group | c | rep | n | 成功 | typing mean | typing P50 | cache% | out均值 | 耗时s | OTPS | AL | nv均值 | nvP50 | 全局最大并发 | D忙时和s | 输出/ΣD忙时 | 输出/union忙时 |')
    lines.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for s in measured:
        lines.append('| ' + ' | '.join([
            str(s.get('run_id')), str(s.get('exp')), str(s.get('group')), str(s.get('concurrent')),
            str(s.get('rep')), str(s.get('n')), str(s.get('n')),
            fnum(s.get('typing_mean'), 2), fnum(s.get('typing_p50'), 2), fnum(s.get('cache_pct'), 2),
            fnum(s.get('output_mean'), 1), fnum(s.get('span_s'), 1), fnum(s.get('otps'), 1),
            fnum(s.get('al'), 4), fnum(s.get('nv_mean'), 2), fnum(s.get('nv_p50'), 2),
            str(s.get('cc_max')), fnum(s.get('d_busy_sum'), 1), fnum(s.get('out_per_dbusy'), 1),
            fnum(s.get('out_per_union'), 1),
        ]) + ' |')
    lines.append('')

    # 2 per experiment/group aggregate
    lines.append('## 2. 分实验/组汇总（同 config 多 rep 取均值；括号为各 rep）')
    lines.append('')
    lines.append('| exp | group | c | reps | 每rep typing | typing均值 | AL均值 | nv均值 | cache% | out均值 | OTPS | 输出/ΣD忙时 | 输出/union忙时 |')
    lines.append('|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    grp = defaultdict(list)
    for s in measured:
        if s.get('exp') == 'E4_micro' or s.get('exp', '').startswith('E4_warm'):
            continue
        grp[(s.get('exp'), s.get('group'), s.get('concurrent'))].append(s)
    for (exp, g, c), lst in sorted(grp.items()):
        def m(k):
            v = [x[k] for x in lst if x.get(k) is not None]
            return sum(v) / len(v) if v else None
        lines.append('| ' + ' | '.join([
            exp, g, str(c), str(len(lst)),
            ', '.join(fnum(x.get('typing_mean'), 2) for x in lst),
            fnum(m('typing_mean'), 2), fnum(m('al'), 4), fnum(m('nv_mean'), 2),
            fnum(m('cache_pct'), 2), fnum(m('output_mean'), 1), fnum(m('otps'), 1),
            fnum(m('out_per_dbusy'), 1), fnum(m('out_per_union'), 1),
        ]) + ' |')
    lines.append('')

    # 3 T/N comparisons per exp (non-micro)
    lines.append('## 3. T vs N（非 micro）')
    lines.append('')
    lines.append('| exp | c | T typing(mean/P50) | N typing(mean/P50) | Δmean | T AL | N AL | T nv | N nv | T out/ΣD忙时 | N out/ΣD忙时 | T/N OTPS |')
    lines.append('|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|')
    byeg = defaultdict(lambda: defaultdict(list))
    for s in measured:
        if s.get('exp') == 'E4_micro' or s.get('exp', '').startswith('E4_warm'):
            continue
        byeg[(s.get('exp'), s.get('concurrent'))][s.get('group')].append(s)
    for (exp, c), d in sorted(byeg.items()):
        if 'T' not in d or 'N' not in d:
            continue
        def mean_of(g, k):
            v = [x[k] for x in d[g] if x.get(k) is not None]
            return sum(v) / len(v) if v else None
        tmean = mean_of('T', 'typing_mean'); nmean = mean_of('N', 'typing_mean')
        tp50 = mean_of('T', 'typing_p50'); np50 = mean_of('N', 'typing_p50')
        lines.append('| ' + ' | '.join([
            exp, str(c), f'{fnum(tmean,2)}/{fnum(tp50,2)}', f'{fnum(nmean,2)}/{fnum(np50,2)}',
            fnum((tmean - nmean) if tmean is not None and nmean is not None else None, 2),
            fnum(mean_of('T', 'al'), 4), fnum(mean_of('N', 'al'), 4),
            fnum(mean_of('T', 'nv_mean'), 2), fnum(mean_of('N', 'nv_mean'), 2),
            fnum(mean_of('T', 'out_per_dbusy'), 1), fnum(mean_of('N', 'out_per_dbusy'), 1),
            fnum(mean_of('T', 'otps'), 1), fnum(mean_of('N', 'otps'), 1),
        ]) + ' |')
    lines.append('')

    # 4 micro
    micro = [s for s in measured if s.get('exp') == 'E4_micro']
    if micro:
        lines.append('## 4. E4 固定输出全命中 micro（按并发）')
        lines.append('')
        lines.append('| c | T reps typing(mean) | N reps typing(mean) | T nv均值 | N nv均值 | T AL | N AL | T out均值 | N out均值 |')
        lines.append('|---:|---|---|---:|---:|---:|---:|---:|---:|')
        mg = defaultdict(lambda: defaultdict(list))
        for s in micro:
            mg[s['concurrent']][s['group']].append(s)
        for c in sorted(mg):
            def mm(g, k):
                v = [x[k] for x in mg[c].get(g, []) if x.get(k) is not None]
                return sum(v) / len(v) if v else None
            def tys(g):
                return ', '.join(fnum(x.get('typing_mean'), 1) for x in mg[c].get(g, []))
            lines.append('| ' + ' | '.join([
                str(c), tys('T'), tys('N'), fnum(mm('T', 'nv_mean'), 2), fnum(mm('N', 'nv_mean'), 2),
                fnum(mm('T', 'al'), 3), fnum(mm('N', 'al'), 3),
                fnum(mm('T', 'output_mean'), 1), fnum(mm('N', 'output_mean'), 1),
            ]) + ' |')
        lines.append('')

    # 5 nv-bin comparison for c100 standard
    c100 = [r for r in all_reqs if r.get('mode') == 'standard' and r.get('concurrent') == 100 and r.get('typing') is not None and r.get('nv') is not None and r.get('exp') in ('E2A_c100_300', 'E3_c100_2300')]
    if c100:
        lines.append('## 5. c=100 标准回放：按 per-request nv 分桶')
        lines.append('')
        bins = [(0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.0), (5.0, 1e9)]
        lines.append('| nv桶 | T n | T typing均值 | N n | N typing均值 | T out均值 | N out均值 |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for lo, hi in bins:
            vals = {}
            for g in ('T', 'N'):
                sub = [r for r in c100 if r.get('group') == g and lo <= r['nv'] < hi]
                vals[g] = (len(sub), sum(r['typing'] for r in sub) / len(sub) if sub else None,
                           sum(r['output'] for r in sub) / len(sub) if sub else None)
            lines.append(f"| [{lo},{hi if hi < 1e9 else '∞'}) | {vals['T'][0]} | {fnum(vals['T'][1],2)} | {vals['N'][0]} | {fnum(vals['N'][1],2)} | {fnum(vals['T'][2],1)} | {fnum(vals['N'][2],1)} |")
        lines.append('')

    # 6 regressions
    lines.append('## 6. 逐请求回归（OLS；纯 stdlib）')
    lines.append('')
    lines.append('模型：`log(typing) ~ intercept + log(output) + nv + T_dummy`；T_dummy=1 为 T(PG1) 节点组。')
    lines.append('')
    if c100:
        ys = [math.log(r['typing']) for r in c100]
        X0 = [[1.0, math.log(max(1, r['output']))] for r in c100]
        X1 = [[1.0, math.log(max(1, r['output'])), r['nv']] for r in c100]
        X2 = [[1.0, math.log(max(1, r['output'])), r['nv'], 1.0 if r['group'] == 'T' else 0.0] for r in c100]
        lines.append(f'- 样本数：{len(c100)}')
        for name, X in [('仅 output', X0), ('output + nv', X1), ('output + nv + T_dummy', X2)]:
            res = ols(X, ys)
            if res:
                beta, se, r2 = res
                terms = ['intercept', 'log_out', 'nv', 'T_dummy'][:len(beta)]
                lines.append(f'- **{name}**：R²={r2:.3f}；' + '，'.join(f'`{t}`={fnum(b,4)} (se {fnum(s,4)})' for t, b, s in zip(terms, beta, se)))
        lines.append('')
    micro_reqs = [r for r in all_reqs if r.get('exp') == 'E4_micro' and r.get('nv') is not None and r.get('typing') is not None]
    if micro_reqs:
        ys = [math.log(r['typing']) for r in micro_reqs]
        X = [[1.0, r['nv'], 1.0 if r['group'] == 'T' else 0.0] for r in micro_reqs]
        res = ols(X, ys)
        if res:
            beta, se, r2 = res
            lines.append(f'- **E4 micro**（固定输出，n={len(micro_reqs)}）：`log(typing) ~ 1 + nv + T_dummy`，R²={r2:.3f}；'
                         + '，'.join(f'`{t}`={fnum(b,4)} (se {fnum(s,4)})' for t, b, s in zip(['intercept', 'nv', 'T_dummy'], beta, se)))
        lines.append('')

    # 7 D balance
    lines.append('## 7. 每轮两个 D 的 accepted 增量 / 负载（确认没有单 D）')
    lines.append('')
    lines.append('| run_id | group | c | D1 | D1 Δacc | D1 mean/max run | D2 | D2 Δacc | D2 mean/max run |')
    lines.append('|---|---|---:|---|---:|---|---|---:|---|')
    for s in measured:
        if not s.get('d_metrics'):
            continue
        ips = D_IPS.get(s.get('group'), [])
        vals = []
        for ip in ips[:2]:
            v = s['d_metrics'].get(ip, {})
            vals += [ip, fnum(v.get('acc_delta'), 0), f"{fnum(v.get('run_mean'),2)}/{fnum(v.get('run_max'),1)}"]
        while len(vals) < 6:
            vals += ['-', '-', '-']
        lines.append(f"| {s.get('run_id')} | {s.get('group')} | {s.get('concurrent')} | " + ' | '.join(vals[:6]) + ' |')
    lines.append('')

    # 8 conclusions hints
    lines.append('## 8. 自动提示')
    lines.append('')
    e1 = [s for s in measured if s.get('exp') == 'E1_c1_300']
    if e1:
        tm = [s['typing_mean'] for s in e1 if s['group'] == 'T']
        nm = [s['typing_mean'] for s in e1 if s['group'] == 'N']
        if tm and nm:
            lines.append(f'- E1 单请求：T typing={fnum(tm[0],2)}，N={fnum(nm[0],2)}，差={fnum(tm[0]-nm[0],2)}（{fnum((tm[0]/nm[0]-1)*100,2)}%）；若差小且 AL/输出接近，支持并发主因。')
    e2 = [s for s in measured if s.get('exp') == 'E2A_c100_300']
    if e2:
        tm = [s['typing_mean'] for s in e2 if s['group'] == 'T']
        nm = [s['typing_mean'] for s in e2 if s['group'] == 'N']
        if tm and nm:
            lines.append(f'- E2A c=100 300题：T typing均值={fnum(sum(tm)/len(tm),2)}，N={fnum(sum(nm)/len(nm),2)}，差={fnum(sum(tm)/len(tm)-sum(nm)/len(nm),2)}。')
    e3 = [s for s in measured if s.get('exp') == 'E3_c100_2300']
    if e3:
        tm = [s['typing_mean'] for s in e3 if s['group'] == 'T']
        nm = [s['typing_mean'] for s in e3 if s['group'] == 'N']
        if tm and nm:
            lines.append(f'- E3 c=100 2300题：T typing均值={fnum(sum(tm)/len(tm),2)}，N={fnum(sum(nm)/len(nm),2)}，差={fnum(sum(tm)/len(tm)-sum(nm)/len(nm),2)}。')
    if not measured:
        lines.append('- 还没有有效的 measured run；检查 driver.log 和 runs/*/manifest.json。')
    lines.append('')

    with open(os.path.join(ROOT, 'SUMMARY.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('SUMMARY written:', os.path.join(ROOT, 'SUMMARY.md'), 'runs=', len(summaries), 'measured=', len(measured))
    print('invalid=', len(invalid))


if __name__ == '__main__':
    main()
