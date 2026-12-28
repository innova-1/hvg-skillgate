"""Run locally with python -B scripts/s25_literature_baselines_sensitivity.py [--pilot].
Only the full launcher writes results. The first order is retained after the pilot.
"""
import bisect
from collections import Counter, defaultdict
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

SPRINT = 'S25-literature-baselines-sensitivity'
A, M, C = DOMAINS = 'Audio', 'Medical', 'Agent-7B'
N = {A: 9755, M: 6780, C: 6650}
STATIC, MATCH, T3A, SGD, SAFE, RAN = MAIN = (
    'G0_static', 'G1_global_matched', 'L1_T3A', 'L2_ProxOnlineSGD',
    'G2_hier_safe_clipped', 'L3_RanPAC_Skill')
FROZEN = STATIC, MATCH, SAFE
PARAMS = {SAFE: (10., .25, 24), 'lam3': (3., .25, 24), 'lam30': (30., .25, 24),
          'cos015': (10., .15, 24), 'cos035': (10., .35, 24),
          'n16': (10., .25, 16), 'n36': (10., .25, 36)}
VARIANTS = tuple(k for k in PARAMS if k != SAFE)
METHODS = MAIN + VARIANTS
PART_A = ((SAFE, T3A), (SAFE, SGD), (RAN, SAFE))
PAIRS = PART_A + tuple((k, b) for k in PARAMS for b in (STATIC, MATCH))
KEYS = 'macro', 'visit2', 'fpr'
clock = time.perf_counter


def launch():
    import s19_hierarchical_skill_consolidation as s19
    import s20b_clipped_conformal_hier as ref
    assert sys.argv[1:] in ([], ['--pilot'])
    here = Path(__file__).resolve()
    runs = here.parents[1]/'runs'
    p = s19.inputs(here)
    archive = (runs/ref.SPRINT/'summary.json').read_bytes()
    frozen = json.loads(archive)
    for name, path in [('s19', Path(s19.__file__)), ('s20b', Path(ref.__file__)),
                       ('s20', here.with_name('s20_fpr_safe_hierarchical_skills.py'))]:
        raw = path.read_bytes()
        p['hashes'][name+'_script'] = s19.sha(raw)
        if name != 's20':
            p[name] = raw.decode('utf-8-sig')
    for k, tag in [('s19', 'S19-hierarchical-skill-consolidation'), ('s20', ref.S20)]:
        p['hashes'][k+'_summary'] = s19.sha((runs/tag/'summary.json').read_bytes())
    assert p['hashes'] == frozen['sources']
    src = here.read_bytes()
    p['hashes'].update(s20b_summary=s19.sha(archive), s25_script=s19.sha(src))
    p.update(frozen=frozen['domains'], pilot='--pilot' in sys.argv)
    body = src.hex().encode()+b'\n'+zlib.compress(json.dumps(p).encode(), 2)
    command = (f'test "$(hostname -s)" = serverx50 && cd {s19.ROOT.as_posix()} && '
               'export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 '
               'MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 '
               'PYTHONDONTWRITEBYTECODE=1 && '
               f'timeout -k 2s 480s {s19.PYTHON} -Bu -c '
               "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    t = clock()
    raw = subprocess.check_output(['ssh', '-b', 'YOUR_LOCAL_BIND_IP', '-p', '8850',
        '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'YOUR_USER@YOUR_CLUSTER_HOST', command],
        input=body, timeout=495)
    out = json.loads(raw)
    if p['pilot']:
        print(out)
        return
    out['ssh_wall_s'] = clock()-t
    assert out['checks']['max_abs_err'] == 0 and out['checks']['suffix_checks'] == 90
    assert out['checks']['exposures'] == 23185 and out['pilot']['elapsed_s'] <= 45
    assert out['elapsed_s'] <= 480 and out['cpu_s'] < 900
    out['cpu_target_met'] = out['cpu_s'] <= 480
    out['prior_attempt'] = dict(pilot_s=20.77545947022736, setup_s=57.3664046949707,
                                through_pilot_cpu_s=205.84, prior_wall_s_approx=100,
                                reason='Stopped during second order to reduce projected CPU use. No results reused.')
    dest = runs/SPRINT
    dest.mkdir(exist_ok=True)
    for name, content in [('summary.json', json.dumps(out, indent=2, allow_nan=False)+'\n'),
                          ('report.md', report(out))]:
        path = dest/name
        path.write_bytes(content.encode())
        assert path.read_bytes() == content.encode()
        print(path)
    print(out['status'], out['checks'], out['cpu_s'], out['elapsed_s'])


def project(x, r):
    z = np.maximum(x.astype('f') @ r / np.float32(math.sqrt(x.shape[1])), 0.).astype('d')
    z -= z.mean(axis=1, keepdims=True)
    z /= z.std(axis=1, keepdims=True).clip(1e-8)
    assert np.isfinite(z).all()
    return z


def prepare_features():
    global nonlinear
    nonlinear = {}
    for d, width in zip(DOMAINS, (4000, 1152, 3584)):
        r = np.random.default_rng(1227).standard_normal((width, 2048)).astype('f')
        if d == A:
            nonlinear[d] = {}
            items = [row[2] for rows in s.ENV[A][1].values() for row in rows]
            for lo in range(0, len(items), 100):
                block = items[lo:lo+100]
                z = project(np.concatenate([f[1] for f in block]), r)
                pieces = np.split(z, np.cumsum([len(f[1]) for f in block])[:-1])
                nonlinear[d].update({id(f): v for f, v in zip(block, pieces)})
        else:
            nonlinear[d] = project(s.ENV[d][1]['x'], r)


def stream(d, j):
    m, data, orders, _ = s.ENV[d]
    for i in orders[j][0]:
        if d == A:
            _, _, f, times, _ = orders[j][4][i]
            yield i, f, times, nonlinear[d][id(f)]
        else:
            yield i, ((None, m.ACTIVE), data['x'][i:i+1], (data['base'][i],)), None, nonlinear[d][i:i+1]


def predict(m, f, head, audio):
    if audio:
        return m.crossing(f, head)
    return m.score(f[1][0], f[2][0], head)


def feedback(m, f, times, y, head, pred):
    if times is None:
        return m.Turn(f, (y,), [(f[1][0], f[2][0], y)])
    event = m.s08.outcome(times, y, pred)
    return m.Turn(f, times, y, m.supervise(f, head, pred, times, y, event))


def outcome(m, times, y, pred):
    return pred if times is None else m.s08.outcome(times, y, pred)


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def online(d, j, labels, stop=None):
    """Full feedback prototypes and one proximal step per supervised exposure."""
    m = s.ENV[d][0]
    audio = d == A
    vals = {c: [None]*len(labels) for c in (T3A, SGD)}
    trace, warm, neg = [], [], []
    support = [0, 0]
    ready = False
    for pos, (i, f, times, _) in enumerate(stream(d, j)):
        obs, x, base = f
        if not pos:
            sums = np.zeros((2, x.shape[1]))
            dw = np.zeros(x.shape[1]+1)
        ps = predict(m, f, dw, audio)
        u = normalized(x)
        if ready:
            direction = normalized(sums[1])-normalized(sums[0])
            scores = u @ direction
            n = len(neg)
            rank = min(n, ((100-round(100*m.TARGET))*(n+1)+99)//100)
            threshold = neg[rank-1]
            proto = obs, u, scores-threshold
            pt = predict(m, proto, None, audio)
        else:
            proto = f
            pt = predict(m, f, None, audio)
        trace.append((pt, ps))
        if pos == stop:
            break
        y = labels[i]
        vals[T3A][i], vals[SGD][i] = (outcome(m, times, y, v) for v in (pt, ps))
        t = feedback(m, proto, times, y, None, pt)
        for v, _, b in t.record:
            sums[b] += v if ready else normalized(v)
            support[b] += 1
        if not t.label[0]:
            if ready:
                bisect.insort(neg, max(scores[obs[1]], default=-np.inf))
            else:
                warm.append(u[obs[1]])
        if not ready and pos+1 >= 24 and min(support) and warm:
            direction = normalized(sums[1])-normalized(sums[0])
            neg = sorted(max(a @ direction, default=-np.inf) for a in warm)
            ready = math.isfinite(neg[-1])
            if ready:
                warm.clear()
                init = pos+1
        # The frozen base already contains w0 and its decision threshold.
        samples = feedback(m, f, times, y, dw, ps).record
        if samples:
            grad = np.zeros_like(dw)
            for v, b, target in samples:
                err = m.expit((b+v @ dw[1:])+dw[0])-target
                grad[0] += err
                grad[1:] += err*v
            dw -= (.02/len(samples))*grad
            dw[1:] /= 1+.02*10
    assert ready and np.isfinite(dw).all()
    return vals, trace, dict(warmup=init, support=support, negatives=len(neg))


def router_for(d, m, rho):
    if d == A:
        m.s08.CONFIG['rho_centered'] = rho
        return m.s08.Policy('R1')
    if rho == .25:
        return m.Router()
    # Bind only the bank creation threshold, leaving the 0.25 query weight intact.
    code = s.parts(med_src, ('Router',))
    assert code.count('max(sims)<.25') == 1
    code = code.replace('max(sims)<.25', 'max(sims)<'+str(rho))
    if d == C:
        code = code.replace('len(sims)<6', 'len(sims)<8')
    ns = vars(m).copy()
    exec(code, ns)
    return ns['Router']()


def due(m, n):
    # Replace only the first checkpoint; preserve every later S20b checkpoint.
    return n == m.N_MIN or (n > m.N_MIN and n != 24 and ref.due(m, n))


def transformed(f, z, anchor):
    obs, x, b = f
    if anchor is not None:
        b = np.asarray(b)+anchor[0]+x @ anchor[1:]
    return obs, z, b


def projected_turn(t, z, anchor):
    f = transformed(t.features, z, anchor)
    return t._replace(features=f, record=[(z[k], f[2][k], y) for k, y in ref.ticks(t, t.record)])


def hierarchy(d, j, arm, labels, cache, stop=None):
    """Memoize identical observed fit inputs only within a single domain/order."""
    m, data, _, _ = s.ENV[d]
    m.LAM_W, rho, m.N_MIN = PARAMS.get(arm, PARAMS[SAFE])
    original_solver = m.consolidate
    alternate = prefix_solver(m, len(labels)) if m.LAM_W != 10. else None
    router = router_for(d, m, rho)
    audio, rp = d == A, arm == RAN
    store, history, chosen, random_rows = [], [], [], []
    slots, anchors, gates = defaultdict(ref.Slot), {}, Counter()
    live, trace = None, []
    vals = {k: [None]*len(labels) for k in ((STATIC, MATCH, SAFE) if arm == SAFE else (arm,))}
    for pos, (i, f, times, z) in enumerate(stream(d, j)):
        key = router.centered_route(f[0]) if audio else router.route(data['images'][i], data['mu'], data['sd'])
        slot = slots[key]
        gp = predict(m, f, live, audio)
        if slot.head is None:
            sf, head, pred = f, live, gp
        else:
            sf = transformed(f, z, anchors[key]) if rp else f
            head = slot.head
            pred = predict(m, sf, head, audio)
        trace.append((key, gp, pred))
        if pos == stop:
            break
        if audio:
            router.finish(f[0], key, None)
        y = labels[i]
        vals[arm][i] = outcome(m, times, y, pred)
        if arm == SAFE:
            vals[STATIC][i] = outcome(m, times, y, predict(m, f, None, audio))
            vals[MATCH][i] = outcome(m, times, y, gp)
        t = feedback(m, f, times, y, live, gp)
        store.append(t)
        gt = ref.ticks(t, t.record) if audio else None
        history.append((int(i), t.label, gt))
        if not audio or slot.head is None:
            chosen.append(gt)
        else:
            local = feedback(m, sf, times, y, head, pred)
            chosen.append(ref.ticks(local, local.record))
        if rp:
            random_rows.append(z)
        if due(m, pos+1):
            sig = ('global', m.LAM_W, tuple(history))
            if sig not in cache:
                assert stop is None
                if alternate is not None:
                    m.consolidate = alternate
                try:
                    cache[sig] = m.gate_head(store)[0]
                finally:
                    m.consolidate = original_solver
            live = cache[sig]
        slot.ids.append(pos)
        slot.count += 1
        assert len(slot.ids) == min(slot.count, 400) and len(store) <= s.CAPACITY[d]
        if due(m, slot.count):
            sig = ('local', rp, m.LAM_W, ref.fingerprint(live),
                   tuple((history[q], chosen[q]) for q in slot.ids))
            if sig not in cache:
                assert stop is None
                turns = [ref.local_turn(store[q], chosen[q]) for q in slot.ids]
                if rp:
                    turns = [projected_turn(t0, random_rows[q], live) for t0, q in zip(turns, slot.ids)]
                elif live is not None:
                    turns = [s.rebase(t0, live) for t0 in turns]
                cache[sig] = ref.specialist(m, turns, True)
            residual, reason = cache[sig]
            gates[reason] += 1
            anchors[key] = live
            slot.head = residual if rp or live is None or residual is None else live+residual
    return vals, trace, dict(gates=dict(gates), slots=len(slots), peak_slot=max(len(v.ids) for v in slots.values()))


def prefix_solver(m, n):
    """Reuse dot products for nested global prefixes in the two lambda runs.

    Use S16b's original orthonormal row basis also above 1000 samples. The loss,
    Euclidean penalty, L-BFGS settings, primal fallback and optimality checks are
    unchanged. All frozen methods keep exactly S19's primal switching rule.
    """
    gram = np.empty((2*n, 2*n))
    width = 0

    def factor(x):
        nonlocal width
        count = len(x)
        if count > width:
            gram[width:count, :count] = x[width:] @ x.T
            gram[:width, width:count] = gram[width:count, :width].T
            width = count
        # LAPACK only needs the populated triangle.
        from scipy.linalg import cholesky
        return cholesky(gram[:count, :count], lower=True, check_finite=False)

    code = s.parts(audio_src, ('consolidate',))
    assert code.count('np.linalg.cholesky(x @ x.T)') == 1
    ns = dict(vars(m), factor=factor)
    exec(code.replace('np.linalg.cholesky(x @ x.T)', 'factor(x)'), ns)
    return ns['consolidate']


def replay(job):
    d, j, group = job
    labels = ref.original(d, j)
    order = s.ENV[d][2][j][0]
    vals, audit, cache = {}, {}, {}
    arms = (SAFE, RAN, 'cos015', 'cos035', 'n16', 'n36') if group == SAFE else (group,)
    t = time.process_time()
    for arm in arms:
        v, trace, audit[arm] = hierarchy(d, j, arm, labels, cache)
        vals.update(v)
        if arm == RAN:
            rp_trace = trace
    if group == SAFE:
        v, online_trace, audit['online'] = online(d, j, labels)
        vals.update(v)
        rng = np.random.default_rng(1227+j)
        audit['suffix_cutpoints'] = []
        for cut in (len(labels)//3, 2*len(labels)//3):
            suffix = order[cut:]
            altered = labels.copy()
            for i, k in zip(suffix, rng.permutation(suffix)):
                altered[i] = labels[k]
            first = suffix[0]
            if altered[first] == labels[first]:
                swap = next(i for i in suffix if altered[i] != labels[first])
                altered[swap], altered[first] = altered[first], altered[swap]
            assert labels[first] != altered[first] and all(labels[i] == altered[i] for i in order[:cut])
            p = online(d, j, altered, cut)[1]
            for col in (0, 1):
                assert [z[col] for z in p] == [z[col] for z in online_trace[:cut+1]]
            assert hierarchy(d, j, RAN, altered, cache, cut)[1] == rp_trace[:cut+1]
            audit['suffix_cutpoints'].append(cut)
    assert all(None not in v and len(v)*5 == N[d] for v in vals.values())
    audit['cpu_s'] = time.process_time()-t
    print(job, 'cpu', round(audit['cpu_s'], 2), 'elapsed', round(clock()-start, 2), flush=True)
    return vals, audit


def stratified(d, m, data, orders, matrix):
    """Full archived bootstrap for the references; omit unrequested ranks for new arms."""
    refs = {k: matrix[k] for k in FROZEN}
    base_pairs = ((SAFE, STATIC), (SAFE, MATCH))
    y = data['y']
    groups = [np.flatnonzero((data['d']==k) & (y==b)) for k in range(len(m.NAMES)) for b in (0, 1)]
    if d == M:
        m.KEYS, m.PAIRS = ref.KEYS, [a+'-'+b for a, b in base_pairs]
        metrics, pairs, _ = m.bootstrap(data, orders, refs, dict(reference={}))
        paired = {k.replace('-', ' - '): v for k, v in pairs.items()}
        rng = np.random.default_rng(m.SEED)
        w = np.ones((m.DRAWS+1, len(y)))
        for g in groups:
            w[1:, g] = rng.multinomial(len(g), np.full(len(g), 1./len(g)), m.DRAWS)
    else:
        m.DATA, m.ORDERS, m.MATRIX, m.METHODS = data, orders, refs, FROZEN
        m.PAIRS, m.KEYS, m.GROUPS = base_pairs, ref.KEYS, groups
        metrics, paired = m.bootstrap(mp.get_context('fork'), False)
        w = m.weights(False)
    window = np.stack([o[3]['visit2'] for o in orders])
    counts = window.sum(0)
    raw = {}
    def summary(a):
        assert len(a) == 5001 and np.isfinite(a).all()
        return [float(a[0]), *np.percentile(a[1:], [2.5, 97.5]).tolist()]
    # Use the same operation order as S17/S18, including group averaging.
    for code, scores in matrix.items():
        correct = (scores > 0) == y
        acc, hit = correct.mean(0), (correct & window).sum(0)
        if d == M:
            macro = sum(100*(w[:, g] @ acc[g])/len(g) for g in groups)/8
        else:
            macro = np.mean([50*((w[:, a] @ acc[a])/len(a)+(w[:, b] @ acc[b])/len(b))
                             for a, b in zip(groups[::2], groups[1::2])], axis=0)
        recalls = [100*(w[:, g] @ hit[g])/(w[:, g] @ counts[g]) for g in groups]
        raw[code] = dict(macro=macro, visit2=sum(recalls)/8 if d == M else np.mean(recalls, axis=0),
                         fpr=100*(w @ ((1-acc)*(y==0)))/(y==0).sum())
        values = {k: summary(v) for k, v in raw[code].items()}
        if code in FROZEN:
            assert all(values[k] == metrics[code][k] for k in KEYS)
        else:
            metrics[code] = values
    for a, b in PAIRS:
        key = a+' - '+b
        values = {k: summary(raw[a][k]-raw[b][k]) for k in KEYS}
        if key in paired:
            assert all(values[k] == paired[key][k] for k in KEYS)
        else:
            paired[key] = values
    return metrics, paired


def evaluate(d, runs, frozen):
    m, data, orders, prior = s.ENV[d]
    matrix = {k: np.stack([r[0][k] for r in runs]) for k in METHODS}
    assert all(a.size == N[d] for a in matrix.values())
    if d == A:
        s.METHODS, s.PAIRS, s.BASE = METHODS, PAIRS, (STATIC,)
        metrics, paired, _ = s.audio_metrics(m, orders, matrix, prior)
    else:
        metrics, paired = stratified(d, m, data, orders, matrix)
    errors = {k: ref.max_abs_delta(metrics[k], frozen['metrics'][k]) for k in FROZEN}
    for b in (STATIC, MATCH):
        key = SAFE+' - '+b
        errors[key] = ref.max_abs_delta(paired[key], frozen['paired'][key])
    print(d, 'S20b errors', errors, 'cpu', sum(os.times()[:4]), flush=True)
    assert max(errors.values()) == 0
    def spread(codes):
        return {k: float(np.ptp([metrics[a][k][0] for a in codes])) for k in KEYS}
    wins = [v for v in VARIANTS if all(metrics[v]['macro'][0] > metrics[b]['macro'][0] for b in (STATIC, MATCH))]
    robust = [v for v in VARIANTS if all(paired[v+' - '+b]['macro'][1] > 0 for b in (STATIC, MATCH))]
    counts = {k: sum(len(r[1]['suffix_cutpoints']) for r in runs) for k in (T3A, SGD, RAN)}
    assert set(counts.values()) == {10}
    return dict(settings=frozen['settings'], metrics=metrics, paired=paired,
                checks=dict(errors=errors, max_abs_err=max(errors.values()), suffix_by_method=counts,
                            suffix_checks=sum(counts.values()), exposures=N[d], extra_slot_embedding_bytes=0),
                stability=dict(spread_with_default=spread(PARAMS), spread_six=spread(VARIANTS),
                               beat_both=wins, count=len(wins), positive_lower_bounds=robust,
                               per_knob={k: spread([SAFE, *v]) for k, v in
                                         zip(('LAM_W','cos_thresh','N_MIN'), (VARIANTS[:2], VARIANTS[2:4], VARIANTS[4:]))}),
                orders=[a for _, a in runs])


def batch(ctx, indices):
    jobs = [(d, j, k) for j in indices for d in (C, A, M) for k in (SAFE, 'lam3', 'lam30')]
    out = {}
    with ctx.Pool(6 if len(indices) == 1 else 3) as pool:
        results = pool.map(replay, jobs, chunksize=1)
    for (d, j, k), (v, a) in zip(jobs, results):
        if k == SAFE:
            out[d, j] = v, a
        else:
            vals, audit = out[d, j]
            vals.update(v)
            audit[k] = a[k]
            audit['cpu_s'] += a['cpu_s']
    return out


def worker():
    global np, s, ref, start, med_src, audio_src
    start = clock()
    sys.stdout = sys.stderr
    import numpy as np
    import scipy
    p = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    s, ref = types.ModuleType('s19'), types.ModuleType('s20b')
    for lib in (s, ref):
        exec(compile(p.pop(lib.__name__), lib.__name__+'.py', 'exec'), vars(lib))
    assert socket.gethostname().split('.')[0] == 'serverx50' and Path.cwd() == s.ROOT
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and sys.executable == s.PYTHON
    s.ENV, s.START, s.np = {}, start, np
    ref.s, ref.np = s, np
    med_src, audio_src = p['src'][M], p['src'][A]
    ctx = mp.get_context('fork')
    ref.prepare_inputs(p, ctx)
    loaded = clock()
    prepare_features()
    ready = clock()
    print('Inputs and projections ready', ready-start, 'cpu', sum(os.times()[:4]), flush=True)
    signal.alarm(45)
    orders = batch(ctx, [0])
    signal.alarm(0)
    pilot = dict(elapsed_s=clock()-ready, setup_s=ready-start, projection_s=ready-loaded,
                 including_setup_s=clock()-start, cpu_s=sum(os.times()[:4]),
                 records={d: len(orders[d, 0][0][SAFE]) for d in DOMAINS},
                 methods=list(METHODS), orders=1)
    assert pilot['elapsed_s'] <= 45 and all(pilot['records'][d]*5 == N[d] for d in DOMAINS)
    print('Pilot passed', pilot, flush=True)
    if p['pilot']:
        json.dump(pilot, sys.__stdout__)
        return
    orders.update(batch(ctx, range(1, 5)))
    print('Replay complete', clock()-start, 'cpu', sum(os.times()[:4]), flush=True)
    domains = {d: evaluate(d, [orders[d, j] for j in range(5)], p['frozen'][d]) for d in DOMAINS}
    checks = {k: sum(r['checks'][k] for r in domains.values())
              for k in ('exposures', 'suffix_checks', 'extra_slot_embedding_bytes')}
    checks['max_abs_err'] = max(r['checks']['max_abs_err'] for r in domains.values())
    out = dict(status='COMPLETED', host='serverx50', cpu_only=True, pilot=pilot,
               elapsed_s=clock()-start, cpu_s=sum(os.times()[:4]), checks=checks, domains=domains,
               sources=p['hashes'], numpy=np.__version__, scipy=scipy.__version__,
               settings=dict(seed=1227, orders=5, parameters=['LAM_W','cos_thresh','N_MIN'],
                             variants=PARAMS, t3a_warmup_min=24, sgd_lr=.02, sgd_lam_w=10.,
                             projection_width=2048, projection_dtype='float32', normalization='per observation after ReLU',
                             global_and_local=True, first_checkpoint='N_MIN, later S20b checkpoints unchanged'))
    json.dump(out, sys.__stdout__, allow_nan=False, default=lambda v: v.item())



def report(out):
    q, p = out['checks'], out['pilot']
    lines = ['# S25 | Literature baselines and sensitivity', '',
             f"**{out['status']}** on serverx50, CPU only. Five frozen orders per domain, "
             f"{q['exposures']:,} exposures. Maximum absolute S20b error {q['max_abs_err']}. "
             f"All {q['suffix_checks']} prediction checks passed.", '',
             f"Setup took {p['setup_s']:.3f} s including {p['projection_s']:.3f} s for random features. "
             f"The retained one-order pilot took {p['elapsed_s']:.3f} s "
             f"({p['including_setup_s']:.3f} s including setup). The complete run used {out['elapsed_s']:.3f} s "
             f"server wall time, {out['cpu_s']:.2f} aggregate CPU seconds and {out['ssh_wall_s']:.3f} s via SSH.", '',
             'An earlier attempt was stopped during order two after about 100 s wall time. '
             'Its 20.775 s pilot and setup consumed 205.84 aggregate CPU seconds. Final CPU time of '
             'that interrupted attempt is unavailable. None of those estimates entered these tables.', '',
             '## A. Baselines', '',
             'Values are percentages. Differences are percentage points with paired 95% percentile intervals. '
             'Lower FPR is favorable. BA counts all exposures, including the prototype warmup.', '']
    def table(header, rows):
        lines.extend(['|'+'|'.join(header)+'|', '|'+'---|'*len(header)])
        lines.extend('|'+'|'.join(row)+'|' for row in rows)
        lines.append('')
    def metrics(d, c):
        return [f"{out['domains'][d]['metrics'][c][k][0]:.6f}" for k in KEYS]
    def pairs(d, a, b):
        r = out['domains'][d]['paired'][a+' - '+b]
        return [f"{r[k][0]:+.6f} [{r[k][1]:+.6f}, {r[k][2]:+.6f}]" for k in KEYS]
    titles = ['Macro BA', 'Visit-2 BA', 'FPR']
    table(['Domain', 'Method', *titles], ([d, c, *metrics(d, c)] for d in DOMAINS for c in MAIN))
    table(['Domain', 'Contrast', *titles], ([d, a+' minus '+b, *pairs(d, a, b)] for d in DOMAINS for a, b in PART_A))
    for d, r in out['domains'].items():
        conclusions = []
        for a, b in PART_A:
            _, lo, hi = r['paired'][a+' - '+b]['macro']
            conclusions.append(f'{a} exceeds {b}' if lo > 0 else f'{b} exceeds {a}' if hi < 0
                               else f'{a} versus {b} is inconclusive')
        lines += [f"**{d} Macro BA.** "+'. '.join(conclusions)+'. '
                  f"Default FPR was {r['metrics'][SAFE]['fpr'][0]:.6f}% "
                  f"against the S20b cap of {ref_limits()[d]}%.", '']
    lines += ['## B. One-at-a-time sensitivity', '',
              'The default row is shared across the three sweeps. Both global and specialist fits use the indicated '
              'weight penalty and minimum support. N_MIN replaces the first checkpoint. Later S20b checkpoints '
              'above that minimum are unchanged. The cosine sweep changes only the slot creation threshold. '
              'All comparisons use the same frozen G0 and G1. No setting was selected from test outcomes.', '']
    table(['Domain', 'Variant', 'LAM_W', 'cos_thresh', 'N_MIN', *titles],
          ([d, c, *map(str, PARAMS[c]), *metrics(d, c)] for d in DOMAINS for c in PARAMS))
    lines += ['### Stability', '',
              'The point win count requires strictly higher Macro BA than both references. The interval count '
              'requires both paired Macro BA lower bounds above zero. Ranges are maximum minus minimum in pp.', '']
    for d, r in out['domains'].items():
        a = r['stability']
        lines += [f"**{d}.** {a['count']}/6 variants beat both references on points. "
                  f"{len(a['positive_lower_bounds'])}/6 cleared both interval tests. "
                  f"{sum(r['metrics'][v]['fpr'][0] <= ref_limits()[d] for v in VARIANTS)}/6 met the S20b FPR cap.", '']
    table(['Domain', 'Range over', *titles],
          ([d, name, *[f'{v[k]:.6f}' for k in KEYS]] for d, r in out['domains'].items()
           for name, v in [('All seven', r['stability']['spread_with_default']),
                           ('Six changes', r['stability']['spread_six']), *r['stability']['per_knob'].items()]))
    lines += ['### Paired differences from frozen references', '']
    table(['Domain', 'Variant', 'Reference', *titles],
          ([d, c, b, *pairs(d, c, b)] for d in DOMAINS for c in PARAMS for b in (STATIC, MATCH)))
    lines += ['## Protocol and limitations', '',
              'Both nondefault weight penalties reuse global prefix dot products. They keep the S16b '
              'orthonormal row parameterization also above 1,000 samples with the same objective, primal '
              'fallback and gradient checks. Frozen methods use the exact S19 solver switch.', '',
              'L1 adapts the T3A prototype idea (Iwasawa and Matsuo, 2021) to labeled feedback. The static head '
              'scores at least the first 24 exposures until both classes have support and a finite negative maximum '
              'is available. Class means use all unit-normalized supervised vectors. Cosine difference is calibrated '
              'by the clipped S20b rank on completed negative maxima. Warmup negatives use the initial prototypes. '
              'Subsequent negative scores are recorded before their own updates. Prototypes update after feedback. '
              'There is no entropy filter or unlabeled pseudo-labeling.', '',
              'L2 takes one logistic gradient step per turn with supervised samples, averaging their gradients. '
              'The learning rate is 0.02. The bias is updated directly and the weight displacement from the frozen '
              'head is divided by 1.2 (proximal penalty 10). It uses the original decision boundary without a gate. '
              'Audio uses each policy-specific crossing and the frozen tick supervision rule.', '',
              'L3 adapts the random feature map of RanPAC (McDonnell et al., 2023). A fixed seed-1227 Gaussian '
              'matrix maps each row in float32 to 2,048 features via ReLU(xR / sqrt(d)), then centers and scales that row. '
              'The linear global fit is unchanged. A gated random-feature logistic residual uses the global '
              'snapshot at promotion and falls back to the live global head. This tests the feature map within '
              'S20b, without the original analytic classifier. L3 uses additional projection and feature memory. '
              'G2 slots store integer references to shared replay embeddings, with zero extra slot embedding bytes. '
              'The accounting excludes parameters, metadata, evaluation caches and temporary fit arrays.', '',
              'Every prediction precedes feedback. At one and two thirds of every order, a suffix permutation '
              'changes the cut label and preserves all earlier labels. Prefix predictions through the cut must match '
              'for all three methods, including the route and global output for L3. Cached fits are reused only for '
              'identical observed inputs within one order. These checks cover the tested prefixes.', '',
              'S19/S20b bootstrap with seed 1227 resamples 203 Audio source clusters 6,000 times, Medical images '
              'within department and label 5,000 times and Agent cases within regime and label 5,000 times. '
              'Intervals condition on realized trajectories, share draws across methods and orders, and are '
              'unadjusted for multiple comparisons. Agent instructions are not clustered by hash. '
              'The S20b error includes all archived metrics, interval endpoints and both default contrasts. '
              'Completion records successful execution only. The FPR cap is a separate criterion.', '']
    return '\n'.join(lines)


def ref_limits():
    import s20b_clipped_conformal_hier as source
    return source.LIMIT


if __name__ == '__main__':
    worker() if '--worker' in sys.argv else launch()
