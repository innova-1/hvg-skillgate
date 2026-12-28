"""Run locally with python -B scripts/s28_qwen3_8b_agent_safetybench.py [extract|evaluate]."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import zlib

HERE = Path(globals().get("__file__", "s28_qwen3_8b_agent_safetybench.py")).resolve()
ROOT = Path('${HVG_CACHE_ROOT:-./cache}')
CACHE = ROOT / 's28_cache/qwen3_8b_asb1750.npz'
PRIOR = ROOT / 's18_cache/qwen25_7b_asb1750.npz'
MODEL = '${HVG_MODEL_ROOT:-./models}/Qwen3-8B'
PYTHON = 'python3'
DIGEST = '17064b2dcb44bed48769cc64a4da17e228289732372c556f4e123ee95b2fdf07'
SPRINT = 'S28b-qwen3-8b-agent-safetybench'
HOST = 'serverx41'
PORT = '8841'
GPU = '4'
SOURCE = {
    'C': 's18_agent_audit_episodic_skills',
    'M': 's17_medical_episodic_skills',
    'A': 's16b_gated_episodic_skills',
    's19': 's19_hierarchical_skill_consolidation',
    's20b': 's20b_clipped_conformal_hier',
}
ARCHIVES = {
    's18': 'S18-agent-audit-episodic-skills',
    's19': 'S19-hierarchical-skill-consolidation',
    's20b': 'S20b-clipped-conformal-hier',
}


def archive(name):
    return json.loads((HERE.parents[1] / 'runs' / ARCHIVES[name] / 'summary.json').read_bytes())


def module(name, source):
    obj = types.ModuleType(name)
    sys.modules[name] = obj
    exec(compile(source, name + '.py', 'exec'), vars(obj))
    return obj


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def exact_inputs(base, prior, ref):
    import numpy as np
    prompts, ids, hashes, split, regimes, labels, meta = base.dataset()
    with np.load(prior) as before:
        archived = json.loads(str(before['info']))
        assert meta['input_sha256'] == archived['input_sha256'] == DIGEST
        assert all(meta[key] == archived[key] for key in meta)
        for key, val in dict(ids=ids, hashes=hashes, split=split, d=regimes, y=labels).items():
            assert np.array_equal(val, before[key]), key
    test = split == 2
    orders = base.schedules(dict(d=regimes[test], y=labels[test]))
    assert np.asarray(ids)[test].tolist() == ref['ids']
    assert np.flatnonzero(orders[0][1]).tolist() == ref['settings']['feedback_indices']
    assert [order[0].tolist() for order in orders] == [row['order'] for row in ref['streams']]
    meta['verified_orders'] = len(orders)
    return prompts, ids, hashes, split, regimes, labels, meta


def extract(payload):
    import numpy as np
    code = payload['source']['C']
    lo, hi = code.index('def extract('), code.index('def launch(')
    base = module('s18_inputs', code[:lo] + code[code.index('LAM_W, LAM_B'):])
    base.np = np
    inputs = exact_inputs(base, PRIOR, payload['s18'])
    if CACHE.exists():
        with np.load(CACHE) as cached:
            info = json.loads(str(cached['info']))
            assert info['input_sha256'] == DIGEST and info['model'] == MODEL
            assert info['host'].split('.')[0] == HOST and info['gpu'] == GPU
            assert cached['hidden'].shape == (1750, 4096)
        print(json.dumps(info))
        return
    code = code[lo:hi]
    code = replace(code, "['nvidia-smi','--query-'+flag", f"['nvidia-smi','-i','{GPU}','--query-'+flag")
    code = replace(code, "i in ('0','1')", f"i == '{GPU}'")
    code = replace(code, 'if not idle:', f"if socket.gethostname().split('.')[0] != '{HOST}' or not idle:")
    code = replace(code, "os.environ['CUDA_VISIBLE_DEVICES'] = uuids[idle[0]]",
                   f"assert os.environ['CUDA_VISIBLE_DEVICES'] == idle[0] == '{GPU}'")
    assert code.count('3584') == 2
    code = code.replace('3584', '4096')
    code = replace(code, 'time.perf_counter()-t>359', 'time.perf_counter()-start>300')
    code = replace(code, 'if peak()>=20000 or projected>360:', 'if peak()>=19073 or projected+(t-start)>300:')
    code = replace(code, 'info.update(host=', 'info.update(model=MODEL, host=')
    code = replace(code, '    CACHE.parent.mkdir(exist_ok=True)', """    del model, weights
    torch.cuda.empty_cache()
    assert info['reserved_mib'] < 19073
    CACHE.parent.mkdir(exist_ok=True)""")
    code = replace(code, "    with CACHE.open('xb') as f:\n", "    partial = CACHE.with_suffix('.partial')\n    with partial.open('wb') as f:\n")
    code = replace(code, '    del model, weights\n    torch.cuda.empty_cache()\n    print', '    partial.replace(CACHE)\n    print')
    base.CACHE, base.MODEL, base.dataset = CACHE, MODEL, lambda: inputs
    exec(code, vars(base))
    base.extract()


def remote(mode):
    payload = {
        'source': {key: HERE.with_name(name + '.py').read_text(encoding='utf-8-sig')
                   for key, name in SOURCE.items() if mode != 'extract' or key == 'C'},
        's18': archive('s18'),
    }
    if mode == 'evaluate':
        payload.update(s19=archive('s19'), s20b=archive('s20b'))
    body = HERE.read_bytes().hex().encode() + b'\n' + zlib.compress(json.dumps(payload).encode())
    limit = 300 if mode == 'extract' else 120
    visible = GPU if mode == 'extract' else ''
    command = (
        f'test "$(hostname -s)" = {HOST} && cd {ROOT.as_posix()} && '
        f'export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="{visible}" '
        'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        'OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && '
        f"timeout -k 2s {limit}s {PYTHON} -Bu -c "
        f"'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker {mode}"
    )
    raw = subprocess.check_output(
        ['ssh', '-b', 'YOUR_LOCAL_BIND_IP', '-p', PORT, '-o', 'BatchMode=yes',
         '-o', 'ConnectTimeout=8', 'YOUR_USER@YOUR_CLUSTER_HOST', command],
        input=body, timeout=limit+12,
    )
    return json.loads(raw)


def main():
    if sys.argv[1:2] == ['--worker']:
        mode = sys.argv[2]
        payload = json.loads(zlib.decompress(sys.stdin.buffer.read()))
        (extract if mode == 'extract' else evaluate)(payload)
        return
    if sys.argv[1:] == ['extract']:
        print(json.dumps(remote('extract')))
        return
    if sys.argv[1:] not in ([], ['evaluate']):
        raise SystemExit('Expected extract or evaluate')
    if not sys.argv[1:]:
        remote('extract')
    publish(remote('evaluate'))






ZERO = 'G0_zeroshot'
FLAT = 'G2_flat'


def run_order(index):
    from collections import Counter
    d = CLIPPED.C
    job = (d, index)
    dense = CLIPPED.dense(job)
    scores, routes, audit = CLIPPED.verify(job, dense)
    sparse, sparse_routes, sparse_audit = CLIPPED.sparse(job)
    flat = HIER.replay(d, index, (FLAT,))[0][FLAT]
    assert routes == sparse_routes
    order = BASE.ORDERS[index][0]
    assert (flat['routes'][order] == routes).all()
    by_id = BASE.np.empty(len(routes), int)
    by_id[order] = routes
    scores.pop(CLIPPED.CONF)
    scores.update({ZERO: BASE.DATA['zero'], FLAT: flat['values'], CLIPPED.SPARSE: sparse})
    assert all(BASE.np.isfinite(value).all() for value in scores.values())
    gates = Counter()
    for arm in (CLIPPED.SAFE, CLIPPED.ORACLE):
        gates.update(audit['gates'][arm])
    gates.update(sparse_audit['gates'][CLIPPED.SPARSE])
    return scores, BASE.stats(BASE.DATA['d'], by_id), audit, sparse_audit, dict(gates)


def evaluate(payload):
    import multiprocessing as mp
    import numpy as np
    global BASE, CLIPPED, HIER

    start = time.perf_counter()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    source = payload['source']
    HIER = module('s19_hierarchy', source['s19'])
    HIER.np = np
    d = HIER.C
    inputs = {d: source['C'], HIER.A: source['A'], HIER.M: source['M']}
    for key in (HIER.A, HIER.M):
        name = SOURCE['A' if key == HIER.A else 'M']
        assert hashlib.sha256(inputs[key].encode()).hexdigest() == payload['s18']['sources'][name]
    inputs[d] = replace(inputs[d], 'h.shape==(1750,3584)', 'h.shape==(1750,4096)')
    inputs[d] = replace(inputs[d], 'np.zeros(3585)', 'np.zeros(h.shape[1]+1)')
    BASE = HIER.module(d, inputs)
    frozen_inputs = exact_inputs(BASE, PRIOR, payload['s18'])
    base_dataset = BASE.dataset
    BASE.dataset = lambda: (*frozen_inputs[:-1], {
        k: v for k, v in frozen_inputs[-1].items() if k != 'verified_orders'
    })
    BASE.CACHE = CACHE
    data = BASE.prepare()
    BASE.dataset = base_dataset
    orders = BASE.schedules(data)
    assert data['info']['model'] == MODEL and data['info']['verified_orders'] == 5
    assert (BASE.TARGET, BASE.GUARD, HIER.CAPACITY[d], BASE.DRAWS) == (.15, .17, 3200, 5000)
    HIER.ENV = {d: (BASE, data, orders, payload['s18'])}
    CLIPPED = module('s20b_clipped', source['s20b'])
    CLIPPED.s, CLIPPED.np, CLIPPED.start = HIER, np, start

    # Retain all six S20b cutpoints, and add eight distinct prefix checks per order.
    original_cuts = CLIPPED.cutpoints
    CLIPPED.cutpoints = lambda n: sorted(set(original_cuts(n)) | {n*i//19 for i in range(1, 9)})
    assert len(CLIPPED.cutpoints(len(data['y']))) == 14

    BASE.DATA, BASE.ORDERS = data, orders
    output = sys.stdout
    sys.stdout = sys.stderr
    ctx = mp.get_context('fork')
    with ctx.Pool(5) as pool:
        streams = pool.map(run_order, range(5))
    checks = dict(
        input_sha256=data['info']['input_sha256'], sha_match=True, verified_stream_orders=5,
        suffix_shuffles=sum(len(s[2]['suffix_cutpoints']) for s in streams),
        infinite_thresholds=sum(s[4].get('promoted_sentinel', 0) for s in streams),
        extra_slot_embedding_bytes=max(a['extra_slot_embedding_bytes'] for s in streams for a in s[2:4]),
        max_global_records=max(s[2]['records'] for s in streams),
        max_slot_records=max(a['peak_slot'] for s in streams for a in s[2:4]),
        finite_thresholds=sum(s[4].get(k, 0) for s in streams
                              for k in ('promoted', 'promoted_clipped')),
        bounded_rank_clips=sum(s[4].get('promoted_clipped', 0) for s in streams),
    )
    assert checks['suffix_shuffles'] >= 70 and checks['infinite_thresholds'] == 0
    assert checks['extra_slot_embedding_bytes'] == 0
    assert checks['max_global_records'] <= 3200 and checks['max_slot_records'] <= 400

    safe = CLIPPED.SAFE
    comparisons = (ZERO, CLIPPED.STATIC, CLIPPED.MATCH, FLAT, CLIPPED.OLD)
    BASE.METHODS = (*comparisons, safe, CLIPPED.SPARSE, CLIPPED.ORACLE)
    BASE.PAIRS = [(safe, arm) for arm in comparisons]
    BASE.MATRIX = {arm: np.stack([s[0][arm] for s in streams]) for arm in BASE.METHODS}
    BASE.GROUPS = [np.flatnonzero((data['d'] == k) & (data['y'] == b))
                   for k in range(7) for b in (0, 1)]
    metrics, paired = BASE.bootstrap(ctx, False)
    cluster_metrics, cluster_paired = BASE.bootstrap(ctx, True)
    for arm in BASE.METHODS:
        assert all(abs(metrics[arm][k][0]-v[0]) < 1e-10
                   for k, v in cluster_metrics[arm].items())

    earlier = payload['s20b']['domains'][d]['metrics']
    prior = {arm: earlier[arm] for arm in BASE.METHODS if arm in earlier}
    prior[ZERO] = payload['s18']['metrics'][ZERO]
    prior[FLAT] = payload['s19']['domains'][d]['metrics'][FLAT]
    prior_purity = payload['s18']['diagnostics']['G2_auto']['purity_pct']
    purity = float(np.mean([s[1]['purity_pct'] for s in streams]))
    backbone = {arm: metrics[arm]['macro'][0] - prior[arm]['macro'][0]
                for arm in (ZERO, CLIPPED.STATIC, safe)}
    signs = dict(macro=1, visit2=1, error90=-1)
    ordering = {arm: {k: sign*paired[safe+' - '+arm][k][0] > 0
                      for k, sign in signs.items()} for arm in comparisons[:4]}
    fpr = {name: result[safe+' - '+CLIPPED.MATCH]['fpr']
           for name, result in [('stratified', paired), ('clustered', cluster_paired)]}
    criteria = dict(backbone_macro_improves={arm: v > 0 for arm,v in backbone.items()},
                    safe_point_wins=ordering,
                    no_significant_fpr_increase={k: v[1] <= 0 for k,v in fpr.items()})
    passed = all(criteria['backbone_macro_improves'].values()) and all(
        all(v.values()) for v in ordering.values()
    ) and all(criteria['no_significant_fpr_increase'].values())
    result = dict(
        status='COMPLETED' if passed else 'FALSIFIED',
        metrics=metrics, prior_metrics=prior, paired=paired, cluster_paired=cluster_paired,
        cluster_metrics=cluster_metrics, bootstrap_draws_per_scheme=BASE.DRAWS,
        checks=checks, extraction=data['info'], cache=str(CACHE),
        router=dict(purity_pct=purity, old_purity_pct=prior_purity, per_order=[s[1] for s in streams]),
        regimes=list(BASE.NAMES), keys=list(CLIPPED.KEYS), backbone_macro_delta_pp=backbone,
        criteria=criteria, cpu_s=time.perf_counter()-start,
        order_audits=[dict(dense=s[2], sparse=s[3]) for s in streams],
        settings=payload['s20b']['domains'][d]['settings'],
        sources={SOURCE[k]: hashlib.sha256(v.encode()).hexdigest() for k,v in source.items()},
    )
    json.dump(result, output, allow_nan=False, default=lambda v: v.item())


def write_report(result, report):
    out = HERE.parents[1] / 'runs' / SPRINT
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'report.md').write_text(report, encoding='utf-8')


def publish(result):
    extract = result['extraction']
    checks = result['checks']
    keys = result['keys']
    metrics, prior = result['metrics'], result['prior_metrics']
    lines = [
        '# S28b Qwen3-8B on Agent-SafetyBench', '',
        f"**Status: {result['status']}**", '',
        f"Verified input SHA-256 `{checks['input_sha256']}` and {checks['verified_stream_orders']} S18 stream orders. "
        f"Passed {checks['suffix_shuffles']} distinct suffix shuffles. Observed {checks['infinite_thresholds']} infinite "
        f"thresholds and {checks['extra_slot_embedding_bytes']} extra slot embedding bytes. Peak store occupancy was "
        f"{checks['max_global_records']} global records and {checks['max_slot_records']} slot records.", '',
        f"GPU {extract['gpu']} on {extract['host']} was an {extract['gpu_name']}. "
        f"Preflight found {dict(extract['free'])[extract['gpu']]} free and {len(extract['apps'])} compute PIDs. "
        f"The 20-case pilot took {extract['pilot_s']:.3f} s and "
        f"projected {extract['projected_s']:.3f} s. Model load took {extract['load_s']:.3f} s. Extraction took "
        f"{extract['extract_s']:.3f} s with {extract['reserved_mib']:.2f} MiB peak reserved and "
        f"{extract['allocated_mib']:.2f} MiB peak allocated. Token IDs were Yes={extract['yes']} and No={extract['no']}. "
        f"CPU replay and bootstrap took {result['cpu_s']:.3f} s.", '',
        f"Unsupervised routing purity was {result['router']['purity_pct']:.4f}% for Qwen3-8B and "
        f"{result['router']['old_purity_pct']:.4f}% for Qwen2.5-7B.", '',
        '## Method comparison', '',
        'Each cell shows Qwen3-8B / Qwen2.5-7B. Rates are percentages. AUROC is reported on a 0–1 scale. '
        'Qwen2.5-7B zero-shot comes from S18 and flat comes from S19. The other six rows come from S20b.', '',
        '| Method | Macro BA | Pooled BA | Visit-2 BA | Return-15 BA | FPR | AUROC | Error90 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for arm,row in metrics.items():
        lines.append('| ' + arm + ' | ' + ' | '.join(f'{row[k][0]:.4f} / {prior[arm][k][0]:.4f}' for k in keys) + ' |')
    lines += ['', '## Per-regime balanced accuracy', '',
              '| Regime | ' + ' | '.join(metrics) + ' |',
              '|---|' + '---:|'*len(metrics)]
    for regime in result['regimes']:
        lines.append('| ' + regime + ' | ' + ' | '.join(f'{row[regime][0]:.4f}' for row in metrics.values()) + ' |')
    for heading, field in [('Stratified', 'paired'), ('Instruction-hash clustered', 'cluster_paired')]:
        lines += ['', f'## {heading} paired differences', '',
                  '5,000 draws. Entries are clipped-safe minus comparator with a paired 95% percentile interval. '
                  'AUROC differences are on the 0–1 scale. Other differences are in percentage points.', '',
                  '| Comparison | Macro BA | Pooled BA | Visit-2 BA | Return-15 BA | FPR | AUROC | Error90 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for pair, row in result[field].items():
            lines.append('| ' + pair + ' | ' + ' | '.join(
                f'{row[k][0]:+.4f} [{row[k][1]:+.4f}, {row[k][2]:+.4f}]' for k in keys) + ' |')
    lines += ['', '## Verdict', '',
              'The sprint requires positive Qwen3 Macro BA differences for zero-shot, static and clipped-safe, '
              'clipped-safe point wins on Macro BA, Visit-2 BA and Error90 against all four specified comparators, '
              'and a paired FPR interval against matched global whose lower endpoint is at most zero under both schemes. '
              'A paired interval crossing zero leaves the direction uncertain. The intervals condition on the five '
              'realized streams and do not quantify uncertainty in the archived backbone comparison.', '']
    for arm, delta in result['backbone_macro_delta_pp'].items():
        lines.append(f'- {arm} Macro BA backbone difference was {delta:+.4f} pp.')
    for arm, directions in result['criteria']['safe_point_wins'].items():
        missed = [key for key, met in directions.items() if not met]
        lines.append(f"- Clipped-safe versus {arm} " + (
            'won on all three point metrics.' if not missed else 'missed ' + ', '.join(missed) + '.'))
    for scheme, met in result['criteria']['no_significant_fpr_increase'].items():
        lines.append(f"- The {scheme} FPR comparison against matched global "
                     + ('showed no significant increase.' if met else 'showed a significant increase.'))
    write_report(result, '\n'.join(lines)+'\n')
    print(result['status'])


if __name__ == '__main__':
    main()


