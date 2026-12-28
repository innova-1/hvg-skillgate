"""Run with python -B scripts/s20b_clipped_conformal_hier.py [--pilot].
The worker runs from stdin on serverx52. Only a completed full run writes files.
"""
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import types
import zlib
from collections import Counter, defaultdict, deque
from fractions import Fraction

A, M, C = DOMAINS = ('Audio', 'Medical', 'Agent-7B')
STATIC, MATCH, OLD, CONF, SAFE, SPARSE, ORACLE = METHODS = (
    'G0_static', 'G1_global_matched', 'G2_hier', 'G2_hier_conformal_clipped',
    'G2_hier_safe_clipped', 'G3_hier_safe_sparse25', 'G4_hier_safe_oracle')
BASE = STATIC, MATCH, OLD
PAIRS = tuple((SAFE, b) for b in BASE)
LIMIT = {A: 10.5, M: 14.5, C: 16.5}
N = {A: 9755, M: 6780, C: 6650}
KEYS = ('macro', 'pooled', 'visit2', 'return15', 'fpr', 'auc', 'error90')
TITLES = ('Macro BA', 'Pooled BA', 'Visit-2', 'Return-15', 'FPR', 'AUROC', 'Error90')
SPRINT = 'S20b-clipped-conformal-hier'
S20 = 'S20-fpr-safe-hierarchical-skills'
clock = time.perf_counter


def launch():
    import s19_hierarchical_skill_consolidation as s19
    here = Path(__file__).resolve()
    assert sys.argv[1:] in ([], ['--pilot'])
    p = s19.inputs(here)
    archive = (here.parents[1]/'runs/S19-hierarchical-skill-consolidation/summary.json').read_bytes()
    prior = json.loads(archive)
    assert prior['sources'] == p['hashes']
    src = Path(s19.__file__).read_bytes()
    p['hashes'].update(s19_script=s19.sha(src), s19_summary=s19.sha(archive))
    p.update(pilot='--pilot' in sys.argv, library=src.decode('utf-8-sig'), frozen=prior['domains'])
    s20_archive = (here.parents[1]/'runs'/S20/'summary.json').read_bytes()
    s20 = json.loads(s20_archive)
    s20_source = here.with_name('s20_fpr_safe_hierarchical_skills.py').read_bytes()
    assert s20['sources']['s20_script'] == s19.sha(s20_source)
    source = here.read_bytes()
    p['hashes'].update(s20_script=s19.sha(s20_source), s20_summary=s19.sha(s20_archive),
                       s20b_script=s19.sha(source))
    body = source.hex().encode() + b'\n' + zlib.compress(json.dumps(p).encode(), 2)
    cmd = (f'test "$(hostname -s)" = serverx52 && cd {s19.ROOT.as_posix()} && '
           'export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 '
           'MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 '
           'PYTHONDONTWRITEBYTECODE=1 && '
           f'timeout -k 2s {120 if p["pilot"] else 240}s {s19.PYTHON} -Bu -c '
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    start = clock()
    raw = subprocess.check_output(['ssh', '-b', 'YOUR_LOCAL_BIND_IP', '-p', '8852',
        '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'YOUR_USER@YOUR_CLUSTER_HOST', cmd],
        input=body, timeout=135 if p['pilot'] else 255)
    d = json.loads(raw)
    if p['pilot']:
        print(d)
        return
    d['ssh_wall_s'] = clock()-start
    assert d['checks']['max_abs_err'] == 0 and d['checks']['suffix_checks'] >= 90
    assert d['checks']['memory_steps'] == sum(N.values()) and d['pilot']['elapsed_s'] <= 60
    assert d['checks']['extra_slot_embedding_bytes'] == d['checks']['infinite_thresholds'] == 0
    assert d['elapsed_s'] <= 240
    old_safe = 'G2_hier_safe'
    for domain, result in d['domains'].items():
        previous = s20['domains'][domain]
        old = previous['metrics'][old_safe]
        new = result['metrics'][SAFE]
        old_pairs = {b: previous['paired'][old_safe+' - '+b] for b in BASE}
        new_pairs = {b: result['paired'][SAFE+' - '+b] for b in BASE}
        error = max(max_abs_delta(new, old),
                    *(max_abs_delta(new_pairs[b], old_pairs[b]) for b in BASE))
        prior_inf = sum(a['gates'][old_safe].get('promoted_sentinel', 0)
                        for a in previous['dense_orders'])
        if domain in (M, C):
            assert prior_inf == 0 and error == 0, (domain, prior_inf, error)
        result['s20_safe_comparison'] = dict(
            infinite_thresholds=prior_inf, max_abs_error=error,
            previous_metrics=old, point_deltas={k: new[k][0]-old[k][0] for k in old})
    out = here.parents[1]/'runs'/SPRINT
    out.mkdir(exist_ok=True)
    for name, content in [('summary.json', json.dumps(d, indent=2, allow_nan=False)+'\n'),
                          ('report.md', report(d))]:
        path = out/name
        path.write_bytes(content.encode())
        assert path.read_bytes() == content.encode()
        print(path)
    print(d['status'], d['checks'], d['elapsed_s'], d['cpu_s'])


def max_abs_delta(new, old):
    assert new.keys() == old.keys()
    assert all(len(new[k]) == len(old[k]) for k in old)
    return max(abs(a-b) for k in old for a, b in zip(new[k], old[k]))


def calibrate_final(m, turns, residual, gamma):
    head = gamma*residual
    maxima = []
    for t in turns:
        if not t.label[0]:
            obs, x, base = t.features
            maxima.append(max((base[j] + (x[j] @ head[1:]) for j in np.flatnonzero(obs[1])),
                              default=-np.inf))
    n = len(maxima)
    assert n > 0
    requested_rank = math.ceil((1-Fraction(str(m.TARGET)))*(n+1))
    rank = min(n, requested_rank)
    threshold = sorted(maxima)[rank-1]
    assert math.isfinite(threshold)
    head[0] = min(head[0]*n/(n+m.ANCHOR_NEG), -threshold)
    assert sum(z+head[0] > 0 for z in maxima) <= max(0, n-rank)
    return head, rank < requested_rank


def specialist(m, turns, guard):
    n = len(turns)
    pos = sum(bool(t.label[0]) for t in turns)
    if n < m.N_MIN or min(pos, n-pos) < m.MIN_CLASS:
        return None, 'support'
    cut = 65*n//100
    train, val = turns[:cut], turns[cut:]
    if any(len({bool(t.label[0]) for t in part}) < 2 for part in (train, val)):
        return None, 'single_class_split'
    cand, _ = m.consolidate([t.record for t in train])
    if cand is None:
        return None, 'missing_train_ticks'
    baseline = m.validate(val, None)
    eligible = []
    blocked = False
    for gamma in m.GAMMAS[1:]:
        shadow, _ = m.calibrate(train, cand, gamma)
        score = m.validate(val, shadow)
        if score['risk_ba'] < baseline['risk_ba'] + m.MARGIN:
            continue
        if guard and score['fp'] > max(baseline['fp'], m.TARGET):
            blocked = True
            continue
        eligible.append((gamma, score))
    if not eligible:
        return None, 'fpr_guard' if blocked else 'margin'
    gamma, score = max(eligible, key=lambda item: item[1]['risk_ba'])
    assert not guard or score['fp'] <= max(baseline['fp'], m.TARGET)
    residual, _ = m.consolidate([t.record for t in turns])
    assert residual is not None
    head, clipped = calibrate_final(m, turns, residual, gamma)
    return head, 'promoted_clipped' if clipped else 'promoted'


class Slot:
    __slots__ = ('ids', 'head', 'count')

    def __init__(self):
        self.ids = deque(maxlen=400)
        self.head = None
        self.count = 0


def due(m, n):
    if hasattr(m, 'MILESTONES'):
        return n in m.MILESTONES or (n > m.MILESTONES[-1] and n % m.STEP == 0)
    return n in (24, 39) or (n >= 54 and (n-54) % 25 == 0)


def ticks(turn, samples):
    # Supervision always selects row views. Persist only integer row and class.
    x = turn.features[1]
    result = []
    for v, b, y in samples:
        j = (v.ctypes.data-x.ctypes.data)//x.strides[0]
        assert 0 <= j < len(x) and np.shares_memory(x[j], v) and turn.features[2][j] == b
        result.append((j, int(y)))
    return tuple(result)


def local_turn(t, selected):
    if selected is None:
        return t
    _, x, base = t.features
    return t._replace(record=[(x[j], base[j], y) for j, y in selected])


def fingerprint(head):
    return None if head is None else s.sha(head.tobytes())


def snapshot(history, ticks_safe, live, slots):
    return (tuple(history), tuple(ticks_safe), fingerprint(live),
            {k: (v.count, tuple(v.ids), fingerprint(v.head)) for k, v in slots.items()})


def replay(d, j, codes, labels, cuts, cache, stop=None):
    """One global store per feedback policy, with separate integer routes for each arm."""
    m, data, orders, _ = s.ENV[d]
    order, feedback = orders[j][:2]
    audio = d == A
    sparse = codes == (SPARSE,)
    n = len(order)
    assert n <= s.CAPACITY[d] and m.CAP == 400
    store, history, live = [], [], None
    slot_ticks = {c: [] for c in codes}
    slots = {c: defaultdict(Slot) for c in codes}
    decisions = {c: Counter() for c in codes}
    router = m.s08.Policy('R1') if audio else m.Router()
    routes, predictions, states = [], [], {}
    arms = codes if sparse or stop is not None else (STATIC, MATCH, *codes)
    values = {c: [None]*n for c in arms}
    peak = steps = embedding_bytes = 0
    for pos, i in enumerate(order):
        if audio:
            scene, _, feat, times, _ = orders[j][4][i]
            regime = m.s08.SCENES.index(scene)
            key = router.centered_route(feat[0])
            def predict(head):
                return m.crossing(feat, head)
        else:
            regime = int(data['d'][i])
            x, b = data['x'][i], data['base'][i]
            key = router.route(data['images'][i], data['mu'], data['sd'])
            def predict(head):
                return m.score(x, b, head)
        routes.append(key)
        selected = {c: slots[c][regime if c == ORACLE else key] for c in codes}
        heads = {c: live if slot.head is None else slot.head for c, slot in selected.items()}
        global_pred = predict(live)
        pred = {c: global_pred if h is live else predict(h) for c, h in heads.items()}
        if STATIC in arms:
            pred[STATIC], pred[MATCH] = predict(None), global_pred
        if SAFE in codes:
            predictions.append((global_pred, pred[SAFE]))
            if pos in cuts:
                states[pos] = snapshot(history, slot_ticks[SAFE], live, slots[SAFE])
        if pos == stop:
            return (routes, predictions, states)
        if audio:
            router.finish(feat[0], key, None)
        label = labels[i]
        for c in arms:
            values[c][i] = m.s08.outcome(times, label, pred[c]) if audio else pred[c]
        if not sparse or feedback[i if d == C else pos]:
            idx = len(store)
            if audio:
                def samples(h, tick):
                    event = m.s08.outcome(times, label, tick)
                    return m.supervise(feat, h, tick, times, label, event)
                t = m.Turn(feat, times, label, samples(live, global_pred))
                global_ticks = ticks(t, t.record)
            else:
                t = m.Turn(((None, m.ACTIVE), x[None, :], (b,)), (int(label),), [(x, b, int(label))])
                global_ticks = None
            assert all(np.shares_memory(v, t.features[1]) for v, _, _ in t.record)
            assert t.features[1] is feat[1] if audio else np.shares_memory(t.features[1], data['x'][i])
            store.append(t)
            embedding_bytes += t.features[1].nbytes
            history.append((int(i), t.label, global_ticks))
            for c, h in heads.items():
                chosen = global_ticks if h is live or not audio else ticks(t, samples(h, pred[c]))
                slot_ticks[c].append(chosen)
            # Cache only deterministic fit outputs for suffix tests, keyed by the
            # complete observed inputs within this immutable domain/order.
            if due(m, len(store)):
                sig = ('global', tuple(history))
                if stop is None:
                    live, _ = m.gate_head(store)
                    if not sparse:
                        cache[sig] = live
                else:
                    live = cache[sig]
            for c, slot in selected.items():
                slot.ids.append(idx)
                slot.count += 1
                if due(m, slot.count):
                    sig = ('local', fingerprint(live),
                           tuple((history[q], slot_ticks[c][q]) for q in slot.ids))
                    if stop is not None:
                        slot.head = cache[sig]
                        continue
                    turns = [local_turn(store[q], slot_ticks[c][q]) for q in slot.ids]
                    if live is not None:
                        turns = [s.rebase(t0, live) for t0 in turns]
                    if c == OLD:
                        residual, audit = m.gate_head(turns)
                        reason = audit['reason']
                    else:
                        residual, reason = specialist(m, turns, c != CONF)
                    decisions[c][reason] += 1
                    slot.head = residual if live is None or residual is None else live+residual
                    if c == SAFE:
                        cache[sig] = slot.head
        size = len(store)
        assert size <= s.CAPACITY[d] and size == len(history)
        for bank in slots.values():
            for slot in bank.values():
                assert len(slot.ids) == min(slot.count, m.CAP)
                assert all(type(q) is int and 0 <= q < size for q in slot.ids)
                peak = max(peak, len(slot.ids))
        steps += 1
    assert steps == n and len(store) == (sum(feedback) if sparse else n)
    audit = dict(records=len(store), cap=s.CAPACITY[d], peak_slot=peak, steps=steps,
                 replay_feature_bytes=embedding_bytes, extra_slot_embedding_bytes=0,
                 gates={c: dict(v) for c, v in decisions.items()})
    return values, (routes, predictions, states), audit


def original(d, j):
    _, data, orders, _ = s.ENV[d]
    return [r[4] for r in orders[j][4]] if d == A else list(map(int, data['y']))


def cutpoints(n):
    return [n*i//den for i, den in ((1, 7), (2, 7), (1, 3), (1, 2), (2, 3), (6, 7))]


def dense(job):
    d, j = job
    labels = original(d, j)
    cache = {}
    values, trace, audit = replay(d, j, (OLD, CONF, SAFE, ORACLE), labels, cutpoints(len(labels)), cache)
    assert all(len(v) == len(labels) and None not in v for v in values.values())
    return values, trace, audit, cache


def sparse(job):
    d, j = job
    values, trace, audit = replay(d, j, (SPARSE,), original(d, j), (), {})
    return values[SPARSE], trace[0], audit


def verify(job, result):
    d, j = job
    values, (routes, predictions, states), audit, cache = result
    labels = original(d, j)
    order = s.ENV[d][2][j][0]
    rng = np.random.default_rng(1227+j)
    tests = []
    for cut in cutpoints(len(labels)):
        suffix = order[cut:]
        changed = labels.copy()
        for i, k in zip(suffix, rng.permutation(suffix)):
            changed[i] = labels[k]
        first = suffix[0]
        if changed[first] == labels[first]:
            swap = next(i for i in suffix if changed[i] != labels[first])
            changed[swap], changed[first] = changed[first], changed[swap]
        assert changed[first] != labels[first] and all(changed[i] == labels[i] for i in order[:cut])
        r, p, snapshots = replay(d, j, (SAFE,), changed, (cut,), cache, stop=cut)
        assert r == routes[:cut+1] and p == predictions[:cut+1]
        assert snapshots[cut] == states[cut]
        tests.append(cut)
    audit['suffix_cutpoints'] = tests
    print(d, j+1, 'verified', round(clock()-start, 2), flush=True)
    return values, routes, audit


def full_order(job):
    return verify(job, first_order[job] if job[1] == 0 else dense(job))


def evaluate(d, runs, frozen):
    m, data, orders, ref = s.ENV[d]
    matrix = {c: np.stack([r[0][c] for r in runs]) for c in METHODS}
    assert matrix[SAFE].size == N[d]
    if d == A:
        s.METHODS, s.PAIRS, s.BASE = METHODS, PAIRS, (STATIC,)
        metrics, paired, _ = s.audio_metrics(m, orders, matrix, ref)
    elif d == M:
        m.KEYS, m.PAIRS = KEYS, [a+'-'+b for a, b in PAIRS]
        metrics, pairs, _ = m.bootstrap(data, orders, matrix, dict(reference={}))
        paired = {k.replace('-', ' - '): v for k, v in pairs.items()}
    else:
        m.DATA, m.ORDERS, m.MATRIX, m.METHODS, m.PAIRS, m.KEYS = data, orders, matrix, METHODS, PAIRS, KEYS
        m.GROUPS = [np.flatnonzero((data['d']==k) & (data['y']==b)) for k in range(7) for b in (0, 1)]
        metrics, paired = m.bootstrap(mp.get_context('fork'), False)
    errors = {}
    for c in BASE:
        old = frozen['metrics'][c]
        assert metrics[c].keys() == old.keys()
        errors[c] = max(float(np.max(abs(np.asarray(metrics[c][k])-old[k]))) for k in old)
    assert max(errors.values()) <= 1e-12, (d, errors)
    dense_checks = [r[1] for r in runs]
    sparse_checks = [r[2] for r in runs]
    gates = sum((Counter(a['gates'][c]) for a in dense_checks+sparse_checks
                 for c in (CONF, SAFE, SPARSE, ORACLE) if c in a['gates']), Counter())
    checks = dict(errors=errors, max_abs_err=max(errors.values()), exposures=N[d],
                  suffix_checks=sum(len(a['suffix_cutpoints']) for a in dense_checks),
                  memory_steps=sum(a['steps'] for a in dense_checks),
                  infinite_thresholds=gates['promoted_sentinel'],
                  finite_thresholds=gates['promoted']+gates['promoted_clipped'],
                  clipped_thresholds=gates['promoted_clipped'],
                  peak_records=max(a['records'] for a in dense_checks),
                  peak_slot=max(a['peak_slot'] for a in dense_checks),
                  extra_slot_embedding_bytes=max(a['extra_slot_embedding_bytes'] for a in dense_checks))
    assert checks['memory_steps'] == N[d] and checks['suffix_checks'] == 30
    assert checks['peak_records'] <= s.CAPACITY[d] and checks['peak_slot'] <= m.CAP
    assert m.TARGET == frozen['settings']['target'] and m.GUARD == frozen['settings']['guard']
    fpr = metrics[SAFE]['fpr'][0]
    criteria = {'macro_visit2_vs_'+b: all(paired[SAFE+' - '+b][k][1] > 0 for k in ('macro','visit2'))
                for b in (STATIC, MATCH)}
    criteria['fpr_cap'] = fpr <= LIMIT[d]
    if d == C:
        change = paired[SAFE+' - '+MATCH]['fpr']
        criteria['agent_fpr'] = change[0] <= 0 or change[1] <= 0
    quality = {}
    if d != A:
        for b in BASE:
            delta = paired[SAFE+' - '+b]
            quality[b] = dict(auc=delta['auc'][0] >= 0, error90=delta['error90'][0] <= 0)
        for key, val in quality[MATCH].items():
            criteria[key+'_vs_matched'] = val
    print(d, 'archive', errors, 'elapsed', round(clock()-start, 2), flush=True)
    return dict(settings=frozen['settings'], metrics=metrics, paired=paired, checks=checks,
                criteria=criteria, quality_by_reference=quality, fpr_cap_pct=LIMIT[d],
                dense_orders=dense_checks, sparse_orders=sparse_checks,
                prior_sparse_macro=frozen['metrics']['G3_hier_sparse25']['macro'][0])


def prepare_inputs(p, ctx):
    # Prefetch independent streams with the exact loader and arguments that
    # S08 uses. The parent still verifies all clocks, logits and calibration.
    import signals, fit_heads, gate, other_collect
    lib = types.ModuleType('audio_inputs')
    lib.__file__ = str(s.ROOT/'s08_clean_router_skill.py')
    exec(p['audio']['library'], vars(lib))
    lib.fit, lib.np, lib.sig, lib.gate, lib.other = fit_heads, np, signals, gate, other_collect
    labels = {r['id']: r for r in signals.rows(lib.GATE/'supervision.jsonl')}
    args = {'en': (lib.runpath(lib.EN), 'en', 'clean', labels),
            'av': (lib.runpath(lib.AV), 'av', 'early'),
            'zh': (lib.runpath(lib.ZH), 'zh', 'clean')}
    reader = fit_heads.feats
    with ctx.Pool(3) as pool:
        streams = {k: pool.apply_async(reader, a) for k, a in args.items()}
        def from_stream(*a):
            assert a == args[a[1]]
            return streams.pop(a[1]).get()
        for d in (M, C):
            s.prepare(d, p)
        fit_heads.feats = from_stream
        try:
            s.prepare(A, p)
            assert not streams
        finally:
            fit_heads.feats = reader


def worker():
    global s, np, start, first_order
    start = clock()
    signal.alarm(60)
    sys.stdout = sys.stderr
    import numpy as np
    import scipy
    p = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    s = types.ModuleType('frozen_s19')
    exec(compile(p.pop('library'), 's19_hierarchical_skill_consolidation.py', 'exec'), vars(s))
    assert socket.gethostname().split('.')[0] == 'serverx52' and Path.cwd() == s.ROOT
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and sys.executable == s.PYTHON
    s.ENV, s.START, s.np = {}, start, np
    ctx = mp.get_context('fork')
    prepare_inputs(p, ctx)
    ready = clock()
    signal.alarm(60)
    first_order, sparse_runs = {}, {}
    # Pilot results are retained as order one, so there is no repeated pilot fit.
    with ctx.Pool(6) as pool:
        pending = {(d, 0): (pool.apply_async(dense, ((d, 0),)), pool.apply_async(sparse, ((d, 0),)))
                   for d in DOMAINS}
        for job, (a, b) in pending.items():
            first_order[job], sparse_runs[job] = a.get(), b.get()
            assert first_order[job][1][0] == sparse_runs[job][1]
            print(job[0], 'pilot done', round(clock()-start, 2), flush=True)
    pilot = dict(elapsed_s=clock()-ready, setup_s=ready-start, including_setup_s=clock()-start,
                 orders=1, methods=list(METHODS),
                 records={d: first_order[d, 0][2]['records'] for d in DOMAINS})
    assert pilot['elapsed_s'] < 60 and all(pilot['records'][d]*5 == N[d] for d in DOMAINS)
    signal.alarm(0)
    print('Pilot passed', pilot, flush=True)
    if p['pilot']:
        json.dump(pilot, sys.__stdout__)
        return
    jobs = [(d, j) for d in DOMAINS for j in range(5)]
    with ctx.Pool(15) as pool:
        main = pool.map_async(full_order, jobs, chunksize=1)
        rest = [job for job in jobs if job[1]]
        sparse_runs.update(zip(rest, pool.map(sparse, rest, chunksize=1)))
        results = dict(zip(jobs, main.get()))
    grouped = defaultdict(list)
    for job in jobs:
        values, routes, audit = results[job]
        values[SPARSE], sparse_routes, sparse_audit = sparse_runs[job]
        assert sparse_routes == routes
        grouped[job[0]].append((values, audit, sparse_audit))
    domains = {d: evaluate(d, grouped[d], p['frozen'][d]) for d in DOMAINS}
    checks = {k: sum(v['checks'][k] for v in domains.values())
              for k in ('exposures', 'memory_steps', 'suffix_checks', 'extra_slot_embedding_bytes',
                        'infinite_thresholds', 'finite_thresholds', 'clipped_thresholds')}
    checks['max_abs_err'] = max(v['checks']['max_abs_err'] for v in domains.values())
    passed = all(all(v['criteria'].values()) for v in domains.values())
    tm = os.times()
    out = dict(status='COMPLETED' if passed else 'FALSIFIED', host='serverx52', cpu_only=True,
               pilot=pilot, elapsed_s=clock()-start, cpu_s=sum(tm[:4]), checks=checks, domains=domains,
               sources=p['hashes'], numpy=np.__version__, scipy=scipy.__version__,
               settings=dict(seed=1227, lam_w=10., lam_b=.5, margin=.005, penalty=.5, anchor_neg=10,
                             gammas=[0,.5,1], train_fraction=.65, orders=5, quality_reference=MATCH,
                             rank='min(n_neg, ceil((1-TARGET)*(n_neg+1)))', guard='fp <= max(fp0,TARGET)'))
    json.dump(out, sys.__stdout__, allow_nan=False, default=lambda v: v.item())


def report(d):
    q = d['checks']
    lines = ['# S20b | Clipped conformal rank', '',
             f"**{d['status']}** across {q['exposures']:,} exposures and five orders per domain. "
             f"CPU only on serverx52. Frozen input setup took {d['pilot']['setup_s']:.3f} s and "
             f"the one-order pilot took {d['pilot']['elapsed_s']:.3f} s "
             f"({d['pilot']['including_setup_s']:.3f} s combined). "
             f"Server wall time including pilot and bootstrap was {d['elapsed_s']:.3f} s "
             f"({d['cpu_s']:.2f} aggregate process CPU seconds).", '',
             '## Joint criterion', '',
             'Macro and Visit-2 BA require positive paired lower bounds against both static and matched global. '
             'Agent FPR must meet the absolute cap and either be no higher than matched global or have a '
             'paired difference interval reaching zero or below. An interval crossing zero does not establish equivalence. '
             'For AUROC and Error90, the main comparison uses matched global point estimates. '
             'The tables also show comparisons with static and S19.', '']
    for domain, r in d['domains'].items():
        failed = [k for k, ok in r['criteria'].items() if not ok]
        pairs = r['paired']
        v = pairs[SAFE+' - '+MATCH]
        metrics = r['metrics']
        sparse = metrics[SPARSE]['macro'][0]
        prev = r['prior_sparse_macro']
        lines += [f"**{domain}**. " + ('Failed '+', '.join(failed)+'. ' if failed else 'All criteria passed. ') +
                  f"Safe FPR was {metrics[SAFE]['fpr'][0]:.4f}% against a {r['fpr_cap_pct']:.1f}% cap. "
                  f"The paired FPR change from matched global was {delta(v['fpr'])} pp. "
                  f"Sparse macro BA was {sparse:.4f}% ({sparse-prev:+.4f} pp from S19 sparse, "
                  f"{sparse-metrics[SAFE]['macro'][0]:+.4f} pp from dense safe).", '']
    lines += ['## Verification', '',
              f"Maximum absolute S19 error was {q['max_abs_err']:.3g} across all archived metric values and "
              'interval endpoints for static, matched global and S19 hierarchical. '
              f"All {q['suffix_checks']} suffix shuffles passed. Each changes the label at the cut. "
              'Replays compare routes and both predictions through that exposure, along with record IDs, labels, '
              'selected ticks, global parameters, slot indices, counts and parameters before its feedback. '
              'The checks reuse deterministic fit outputs only on exact prefix input matches within an order. '
              'They test temporal causality of replay, not statistical independence of the shadow holdout.', '',
              f"The dense store and every slot index passed bounds checks at all {q['memory_steps']:,} steps. "
              'Matched and dense hierarchical arms read the same append-only sequence of feature records. '
              'All selected supervision vectors were verified as views. Each slot retains at most 400 integer '
              'references. Audio tick selections are integer metadata. Sparse feedback has its own bounded store. '
              'Bytes below count logical replay feature matrices per order. The extra embedding cost excludes '
              'heads, indices, metadata, transient fit arrays, audit caches and the frozen input cache.', '',
              '|Domain|S19 max error|Shuffles|Steps|Peak records / cap|Peak slot|Matched = safe bytes|Extra embedding bytes|Infinite / finite thresholds|Clipped ranks|',
              '|---|---|---|---|---|---|---|---|---|---|']
    for domain, r in d['domains'].items():
        a = r['checks']
        lines.append(f"|{domain}|{a['max_abs_err']:.3g}|{a['suffix_checks']}|{a['memory_steps']}|"
                     f"{a['peak_records']} / {r['settings']['matched']}|{a['peak_slot']}|"
                     f"{max(v['replay_feature_bytes'] for v in r['dense_orders']):,}|{a['extra_slot_embedding_bytes']}|"
                     f"{a['infinite_thresholds']} / {a['finite_thresholds']}|{a['clipped_thresholds']}|")
    lines += ['', 'All measures are percentages except AUROC, which uses a 0 to 1 scale. '
              'Paired differences show percentage points or raw AUROC units with 95% percentile intervals. '
              'Lower FPR and Error90 are favorable. The frozen Audio evaluator has no AUROC or Error90.', '']
    for domain, r in d['domains'].items():
        cfg = r['settings']
        lines += ['## '+domain, '', f"{N[domain]:,} exposures, {cfg['units']:,} units, {cfg['draws']:,} draws. "
                  f"Target {cfg['target']:.0%}, risk penalty threshold {cfg['guard']:.0%}. "
                  f"Milestones at {cfg['milestones']}.", '',
                  '|Method|'+'|'.join(TITLES)+'|', '|---|'+'---|'*7]
        for c in METHODS:
            row = r['metrics'][c]
            lines.append('|'+c+'|'+'|'.join(f'{row[k][0]:.6f}' if k in row else 'N/A' for k in KEYS)+'|')
        lines += ['', '|Safe minus reference|Static|Matched global|S19 hierarchical|', '|---|---|---|---|']
        for k, title in zip(KEYS, TITLES):
            if k in r['metrics'][SAFE]:
                lines.append('|'+title+'|'+'|'.join(delta(r['paired'][SAFE+' - '+b][k]) for b in BASE)+'|')
        gates = sum((Counter(a['gates'][SAFE]) for a in r['dense_orders']), Counter())
        comparison = r['s20_safe_comparison']
        lines += ['', f"Dense safe clipped {gates['promoted_clipped']} ranks across "
                  f"{gates['promoted']+gates['promoted_clipped']} promotions. "
                  f"S20 dense safe used {comparison['infinite_thresholds']} infinite thresholds. "
                  f"Macro BA changed by {comparison['point_deltas']['macro']:+.6f} pp from S20. "
                  f"The maximum absolute S20 difference across metrics and paired intervals was "
                  f"{comparison['max_abs_error']:.9g}. The FPR guard blocked all "
                  f"margin-qualified candidates at {gates['fpr_guard']} updates. "
                  f"Sparse feedback covered {sum(a['records'] for a in r['sparse_orders']):,} exposures.", '']
    lines += ['## Frozen protocol and interpretation', '',
              'All methods predict before feedback. Global fitting follows S19, including independent Audio '
              'crossings and updates before coincident slot milestones. The 65/35 chronological shadow gate '
              'uses the original training calibration and risk-adjusted BA with margin 0.005. Safe filters '
              'each positive gamma by shadow FPR at most max(global shadow FPR, TARGET) before selection. '
              'Conformal-only skips that filter. Final refits use the one-based rank '
              'min(n, ceil((1 - TARGET)(n + 1))) on the full slot negatives. The rank uses '
              'the largest observed negative score when the original rank exceeds n. '
              'Both keep S19 residual shrinkage n/(n + 10) toward the live global bias. No separate global '
              'negative mixture was specified. The order statistic alone gives no future FPR guarantee '
              'because the refit reuses the negatives and the stream can shift.', '',
              'Resampling follows S19 with seed 1227. Audio resamples source clusters across orders and views. '
              'Medical resamples images within department and label. Agent resamples cases within regime and label. '
              'Intervals condition on realized trajectories, are unadjusted and do not cluster repeated Agent '
              'instruction hashes. Error90 is the error rate among the 90% largest absolute margins per order.', '']
    return '\n'.join(lines)


def delta(v):
    return f'{v[0]:+.6f} [{v[1]:+.6f}, {v[2]:+.6f}]'


if __name__ == '__main__':
    worker() if '--worker' in sys.argv else launch()
