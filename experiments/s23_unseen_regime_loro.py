"""S23. From the project root run python -B scripts/s23_unseen_regime_loro.py [--pilot].
The default run first verifies and retains fold 0, order 1. Only the launcher writes files.
"""
import hashlib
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
from collections import Counter, defaultdict
from fractions import Fraction

SPRINT = 'S23-unseen-regime-loro'
DEPTS = ('Pneumonia', 'Breast', 'Retina', 'Derma')
STATIC, MATCH, FLAT, SAFE, SPARSE, ORACLE = METHODS = (
    'G0_static', 'G1_global_matched', 'G2_flat', 'G2_hier_safe',
    'G3_hier_safe_sparse25', 'G4_hier_safe_oracle')
PAIRS = ((SAFE, STATIC), (SAFE, MATCH), (SAFE, FLAT), (SPARSE, STATIC))
KEYS = ('unseen_ba', 'unseen_early', 'unseen_v2', 'unseen_auc', 'unseen_fpr',
        'known_macro', 'known_v2', 'known_return15', 'all_macro', 'error90', 'fpr')
CI_KEYS = ('unseen_ba', 'unseen_v2', 'known_macro', 'known_return15', 'all_macro', 'error90', 'fpr')
LABELS = ('New BA', 'New first 24', 'New V2', 'New AUROC', 'New FPR',
          'Known BA', 'Known V2', 'Known R15', 'All BA', 'Error90', 'All FPR')
clock = time.perf_counter


def sha(data):
    return hashlib.sha256(data).hexdigest()


def launch():
    here = Path(__file__).resolve()
    runs = here.parents[1]/'runs'
    assert sys.argv[1:] in ([], ['--pilot'])
    pilot = '--pilot' in sys.argv
    ref = (runs/'S20-fpr-safe-hierarchical-skills/summary.json').read_bytes()
    hashes = json.loads(ref)['sources']
    raw = (runs/'S15-medical-scaleup/summary.json').read_bytes()
    assert sha(raw) == hashes['S15-medical-scaleup']
    archive = json.loads(raw)
    sources = {'S15': sha(raw), 'S20_summary': sha(ref), 'S23': sha(here.read_bytes())}
    p = dict(pilot=pilot, sources=sources, **{k: archive[k] for k in ('ids', 'hashes', 'orders')})
    for name, key in [('s16b_gated_episodic_skills', 'Audio'), ('s17_medical_episodic_skills', 'Medical'),
                      ('s19_hierarchical_skill_consolidation', 's19'), ('s20_fpr_safe_hierarchical_skills', 's20')]:
        blob = here.with_name(name+'.py').read_bytes()
        if key in ('Audio', 'Medical'):
            blob = blob.replace(b'\r\n', b'\n')
        sources[name] = sha(blob)
        assert sources[name] == hashes.get(name, hashes.get(key+'_script'))
        p[key] = blob.decode('utf-8-sig')
    body = here.read_bytes().hex().encode()+b'\n'+zlib.compress(json.dumps(p).encode())
    cmd = ('test "$(hostname -s)" = serverx50 && export CUDA_VISIBLE_DEVICES="" '
           'OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 '
           'NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && '
           f'timeout -k 2s {30 if pilot else 360}s python3 -Bu -c '
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    t = clock()
    out = subprocess.check_output(['ssh', '-b', 'YOUR_LOCAL_BIND_IP', '-p', '8850', '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=8', 'YOUR_USER@YOUR_CLUSTER_HOST', cmd], input=body, timeout=42 if pilot else 372)
    d = json.loads(out)
    d['ssh_wall_s'] = clock()-t
    if pilot:
        print(d)
        return
    assert d['checks']['suffix_checks'] >= 40 and d['checks']['exposures'] == 27120
    folder = runs/SPRINT
    folder.mkdir(exist_ok=True)
    for name, content in [('summary.json', json.dumps(d, indent=2, allow_nan=False)+'\n'),
                          ('report.md', report(d))]:
        path = folder/name
        path.write_bytes(content.encode())
        assert path.read_bytes() == content.encode()
        print(path)
    print(d['status'], d['checks'], d['elapsed_s'])


def load_inputs(p):
    global np, s, h, m, images, dept, y, orders, features, ids
    import numpy as np
    s, h = types.ModuleType('s19'), types.ModuleType('s20')
    for mod in (s, h):
        exec(compile(p[mod.__name__], mod.__name__+'.py', 'exec'), vars(mod))
        mod.np = np
    m = s.module(s.M, p)
    h.s, h.calibrate_final = s, clipped_calibration
    original = m.calibrate

    def checked(turns, residual, gamma):
        head, audit = original(turns, residual, gamma)
        assert np.isfinite(head).all()
        return head, audit

    m.calibrate = checked
    assert (m.TARGET, m.GUARD, m.DRAWS, m.SEED, s.CAPACITY[s.M]) == (.15, .17, 5000, 1227, 2400)
    with np.load(m.CACHE) as data:
        features, ids, hashes = data['med'], data['ids'], data['hashes']
    assert ids.tolist() == p['ids'] and hashes.tolist() == p['hashes']
    assert features.shape == (3454, 1152) and np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5)
    d, split, _, idx, label = ids.T
    assert np.bincount(split).tolist() == [1600, 498, 1356] and len(set(zip(d, split, idx))) == len(ids)
    pixels = [set(hashes[split == j]) for j in range(3)]
    assert all(pixels[j].isdisjoint(pixels[k]) for j in range(3) for k in range(j))
    images, dept, y = features[split == 2], d[split == 2], label[split == 2]
    orders = m.schedules(dict(d=dept, y=y), p)
    p['sources']['med_array'] = sha(features.tobytes())


def warmup(f):
    """S17 balanced C=1 fit on raw unit vectors. Only known rows enter any fit."""
    d, split, _, _, label = ids.T
    train, val = (np.flatnonzero((split == k) & (d != f)) for k in (0, 1))
    scaler = train.copy()
    leakage = {key: int((d[ix] == f).sum()) for key, ix in
               [('train', train), ('val', val), ('scaler', scaler)]}
    assert not any(leakage.values()) and len(train) == 1200 and 348 <= len(val) <= 420
    assert set(d[train]) == set(d[val]) == set(range(4))-{f}
    known = features[scaler]
    mu, sd = known.mean(0), known.std(0).clip(1e-6)
    x, b = features[train].astype('d'), label[train]
    weight = len(b)/(2.*np.bincount(b)[b])
    total = weight.sum()

    def loss(theta):
        w = theta[:-1]
        z = x@w + theta[-1]
        err = (m.expit(z)-b)*weight/total
        val = ((np.logaddexp(0., z)-b*z)*weight).sum()/total + .5*(w@w)/total
        return val, np.r_[x.T@err+w/total, err.sum()]

    opt = m.minimize(loss, np.zeros(x.shape[1]+1), jac=True, method='L-BFGS-B',
                     options=dict(maxiter=500, maxls=50, gtol=1e-8, ftol=64*np.finfo(float).eps))
    assert opt.success

    def logits(a):
        return a@opt.x[:-1]+opt.x[-1]

    neg = np.sort(logits(features[val[label[val] == 0]]))
    threshold = neg[-1-int(m.TARGET*len(neg))]
    scale = max(logits(x).std(), 1e-8)
    fp = int((neg > threshold).sum())
    assert fp/len(neg) <= m.TARGET and np.isfinite([threshold, scale]).all()
    info = dict(held_out=DEPTS[f], train=len(train), val=len(val), scaler=len(scaler),
                leakage=leakage, val_neg=len(neg), val_fp=fp, val_fpr_pct=100*fp/len(neg),
                threshold=threshold, train_logit_sd=scale, scaler_sha=sha(mu.tobytes()+sd.tobytes()),
                train_by_dept=np.bincount(d[train], minlength=4).tolist(),
                val_by_dept=np.bincount(d[val], minlength=4).tolist())
    base = (logits(images)-threshold)/scale
    x = ((images-mu)/sd).astype('d')
    assert np.isfinite(base).all() and np.isfinite(x).all()
    return (mu, sd, x, base), info


def clipped_calibration(lib, turns, residual, gamma):
    # One always-active observation per medical turn. S20 uses this only on final refit.
    head = gamma*residual
    neg = sorted(t.features[2][0]+t.features[1][0]@head[1:] for t in turns if not t.label[0])
    n = len(neg)
    rank = min(n, math.ceil((1-Fraction(str(lib.TARGET)))*(n+1)))
    assert 1 <= rank <= n and np.isfinite(neg).all()
    threshold = neg[rank-1]
    head[0] = min(head[0]*n/(n+lib.ANCHOR_NEG), -threshold)
    assert np.isfinite(head).all() and sum(z+head[0] > 0 for z in neg) <= n-rank
    return head, False


def replay(f, j, labels, sparse=False, stop=None):
    mu, sd, x, base = folds[f][0]
    order, feedback, changes, _ = orders[j]
    router = m.Router()
    codes = (SPARSE,) if sparse else (FLAT, SAFE, ORACLE)
    arms = codes if sparse else (STATIC, MATCH, *codes)
    slots = {c: defaultdict(h.Slot) for c in codes}
    scores = {c: np.empty(len(y)) for c in arms}
    routes = np.empty(len(y), int)
    store, history, live = [], [], None
    gates = {c: Counter() for c in (*codes, MATCH)}
    snapshots, promoted, spawned = {}, {}, {}
    cuts = {cut for cut, _ in changes}
    peak = 0
    for pos, i in enumerate(order):
        key = router.route(images[i], mu, sd)
        routes[i] = key
        spawned.setdefault(key, pos+1)
        selected = {c: slots[c][int(dept[i]) if c == ORACLE else key] for c in codes}
        if not sparse:
            scores[STATIC][i], scores[MATCH][i] = base[i], m.score(x[i], base[i], live)
        for c, slot in selected.items():
            head = slot.head if c == FLAT or slot.head is not None else live
            scores[c][i] = m.score(x[i], base[i], head)
        if pos in cuts:
            snapshots[pos] = ({c: h.snapshot(history, (), live, bank) for c, bank in slots.items()},
                              tuple(h.fingerprint(a) for a in [*router.bank, *router.history]))
        if pos == stop:
            return scores, routes, snapshots, None
        if sparse and not feedback[pos]:
            continue
        label = int(labels[i])
        row, b = x[i], base[i]
        record = m.Turn(((None, m.ACTIVE), row[None, :], (b,)), (label,), [(row, b, label)])
        assert np.shares_memory(record.features[1], row) and np.shares_memory(record.record[0][0], x[i])
        idx = len(store)
        store.append(record)
        history.append((int(i), label))
        assert len(store) <= 2400
        if h.due(m, len(store)):
            live, audit = m.gate_head(store)
            gates[MATCH][audit['reason']] += 1
            assert live is None or np.isfinite(live).all()
        for c, slot in selected.items():
            slot.ids.append(idx)
            slot.count += 1
            assert type(idx) is int and len(slot.ids) == min(slot.count, 400)
            peak = max(peak, len(slot.ids))
            if not h.due(m, slot.count):
                continue
            turns = [store[q] for q in slot.ids]
            if c == FLAT:
                slot.head, audit = m.gate_head(turns)
                reason = audit['reason']
            else:
                if live is not None:
                    turns = [s.rebase(t, live) for t in turns]
                residual, reason = h.specialist(m, turns, True)
                slot.head = residual if live is None or residual is None else live+residual
                if c == SAFE and residual is not None:
                    promoted.setdefault(key, pos+1)
            assert slot.head is None or np.isfinite(slot.head).all()
            gates[c][reason] += 1
    assert len(store) == (339 if sparse else 1356) and len(spawned) <= 6
    assert all(np.isfinite(v).all() for v in scores.values())
    for bank in slots.values():
        assert sum(slot.count for slot in bank.values()) == len(store)
        assert all(type(q) is int and 0 <= q < len(store) for slot in bank.values() for q in slot.ids)
    audit = dict(records=len(store), peak_slot=peak, gates=gates, extra_slot_embedding_bytes=0,
                 replay_embedding_bytes=len(store)*x[0].nbytes, spawned=spawned, promoted=promoted)
    return scores, routes, snapshots, audit


def discovery(f, j, routes, audit):
    order = orders[j][0]
    diag = m.route_stats(dept, routes)
    hist = np.asarray(diag['counts'])
    modes = hist.argmax(1)
    slot = int(modes[f])
    hit, total = int(hist[f, slot]), int(hist[f].sum())
    start = int(np.flatnonzero(dept[order] == f)[0])+1
    born, first = audit['spawned'][slot], audit['promoted'].get(slot)
    creator = int(dept[order[born-1]])
    collisions = [DEPTS[k] for k in range(4) if k != f and modes[k] == slot]
    births = [step for step in audit['spawned'].values() if dept[order[step-1]] == f]
    return dict(**diag, order=j+1, slot=slot, modal_slots=modes.tolist(), held_out_n=total,
                hit=hit, isolation_pct=100*hit/total, slot_precision_pct=100*hit/hist[:, slot].sum(),
                known_in_slot=int(hist[:, slot].sum())-hit, unseen_outside=total-hit,
                mode_collisions=collisions, arrival=start, creator=DEPTS[creator],
                first_new_slot=min(births, default=None), slot_spawn=born, first_promotion=first,
                promoted_after_n_unseen=int((dept[order[:first]] == f).sum()) if first else None,
                spawned_by_unseen=creator == f)


def one_order(job):
    f, j = job
    order, _, changes, _ = orders[j]
    scores, routes, states, audit = replay(f, j, y)
    ss, sr, sparse_states, sparse_audit = replay(f, j, y, sparse=True)
    assert np.array_equal(sr, routes) and np.array_equal(scores[STATIC], folds[f][0][3])
    scores.update(ss)
    tests = []
    for cut, sh in changes:
        sh = sh.copy()
        if sh[order[cut]] == y[order[cut]]:
            other = next(i for i in order[cut:] if sh[i] != y[order[cut]])
            sh[other], sh[order[cut]] = sh[order[cut]], sh[other]
        assert sh[order[cut]] != y[order[cut]] and np.array_equal(sh[order[:cut]], y[order[:cut]])
        assert np.array_equal(np.bincount(sh), np.bincount(y))
        prefix = order[:cut+1]
        for sp, expected in [(False, states), (True, sparse_states)]:
            values, r, st, _ = replay(f, j, sh, sparse=sp, stop=cut)
            assert st[cut] == expected[cut] and np.array_equal(r[prefix], routes[prefix])
            assert all(np.array_equal(v[prefix], scores[c][prefix]) for c, v in values.items())
        tests.append(dict(cut_zero_based=cut, changed_labels=int((sh != y).sum())))
    return scores, dict(discovery=discovery(f, j, routes, audit), dense=audit,
                        sparse=sparse_audit, suffix_tests=tests)


def weights():
    rng = np.random.default_rng(m.SEED)
    w = np.ones((m.DRAWS+1, len(y)))
    for k in range(4):
        for b in (0, 1):
            ix = np.flatnonzero((dept == k) & (y == b))
            w[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1./len(ix)), m.DRAWS)
    return w


def error90(scores):
    # S17 stable ranking. Include exactly the required number of copies at the boundary.
    keep = round(.9*len(y))
    result = np.zeros(len(w))
    for row in scores:
        rank = np.argsort(-abs(row), kind='stable')
        err = ((row[rank] > 0) != y[rank]).astype(float)
        for i in range(0, len(w), 250):
            sl = slice(i, i+250)
            v = w[sl, rank]
            accepted = np.minimum(v, np.maximum(keep-v.cumsum(1)+v, 0))
            assert np.all(accepted.sum(1) == keep)
            result[sl] += 100*(accepted@err)/keep
    return result/len(scores)


def measure(job):
    f, code = job
    scores = np.stack([results[f, j][0][code] for j in range(5)])
    good = (scores > 0) == y
    new = dept == f
    masks = {k: np.stack([o[3][k] for o in orders]) for k in ('early', 'visit2', 'return15')}

    def ba(group, window=None):
        mask = np.broadcast_to(group, good.shape) if window is None else masks[window] & group
        out = np.zeros(len(w))
        for b in (0, 1):
            sel = mask & (y == b)
            den = w @ sel.sum(0)
            assert (den > 0).all()
            out += 50*(w @ (good & sel).sum(0))/den
        return out

    def macro(window=None):
        return np.mean([ba(dept == k, window) for k in range(4) if k != f], axis=0)

    def fp(group):
        neg = group & (y == 0)
        return 100*(w @ ((~good).mean(0)*neg))/(w @ neg.astype(float))

    def auc(row):
        diff = row[new & (y == 1), None]-row[None, new & (y == 0)]
        return ((diff > 0).sum()+.5*(diff == 0).sum())/diff.size

    unseen, known = ba(new), macro()
    raw = dict(unseen_ba=unseen, unseen_early=ba(new, 'early'), unseen_v2=ba(new, 'visit2'),
               unseen_auc=np.asarray([np.mean([auc(row) for row in scores])]), unseen_fpr=fp(new),
               known_macro=known, known_v2=macro('visit2'), known_return15=ba(~new, 'return15'),
               all_macro=(unseen+3*known)/4, error90=error90(scores[:1] if code == STATIC else scores),
               fpr=fp(np.ones_like(new)))
    assert all(np.isfinite(v).all() for v in raw.values())
    assert raw['all_macro'][0] == (unseen[0]+3*known[0])/4
    return raw


def summarize(raw, jobs):
    point = lambda row: {k: float(row[k][0]) for k in KEYS}
    avg = {c: {k: np.mean([raw[f, c][k] for f in range(4)], axis=0) for k in KEYS} for c in METHODS}
    paired = {}
    for a, b in PAIRS:
        pair = paired[a+' - '+b] = {}
        for k in CI_KEYS:
            diff = avg[a][k]-avg[b][k]
            assert len(diff) == 5001
            pair[k] = [float(diff[0]), *np.percentile(diff[1:], [2.5, 97.5]).tolist()]
    folds_out = {}
    for f, name in enumerate(DEPTS):
        streams = [results[f, j][1] for j in range(5)]
        rows = [r['discovery'] for r in streams]
        metrics = {c: point(raw[f, c]) for c in METHODS}
        checks = dict(isolation_90=all(r['isolation_pct'] >= 90 for r in rows),
                      distinct_modes=all(not r['mode_collisions'] for r in rows),
                      slot_created_by_unseen=all(r['spawned_by_unseen'] for r in rows),
                      no_known_in_slot=all(r['known_in_slot'] == 0 for r in rows),
                      head_promoted=all(r['first_promotion'] is not None for r in rows))
        for b in (STATIC, MATCH):
            for k in ('unseen_ba', 'unseen_v2', 'known_macro', 'known_return15'):
                v = metrics[SAFE][k]-metrics[b][k]
                checks[k+'_vs_'+b] = v > 0 if k.startswith('unseen') else v >= 0
        folds_out[name] = dict(warmup=folds[f][1], metrics=metrics, criteria=checks, orders=streams)
    audits = [results[job][1] for job in jobs]
    diag = [a['discovery'] for a in audits]
    stores = [a[k] for a in audits for k in ('dense', 'sparse')]
    verify = dict(exposures=sum(a['dense']['records'] for a in audits),
                  sparse_feedback=sum(a['sparse']['records'] for a in audits),
                  suffix_checks=sum(len(a['suffix_tests']) for a in audits),
                  methods_per_check=len(METHODS), max_records=max(a['records'] for a in stores),
                  max_slot=max(a['peak_slot'] for a in stores),
                  extra_slot_embedding_bytes=max(a['extra_slot_embedding_bytes'] for a in stores),
                  unseen_fit_rows=sum(sum(q['warmup']['leakage'].values()) for q in folds_out.values()),
                  infinite_thresholds=0, ids_hashes_orders_match=True, split_pixel_overlap=0,
                  valid_draws=m.DRAWS)
    assert verify['exposures'] == 27120 and verify['suffix_checks'] >= 40 and verify['sparse_feedback'] == 6780
    assert verify['max_records'] <= 2400 and verify['max_slot'] <= 400
    assert verify['extra_slot_embedding_bytes'] == verify['unseen_fit_rows'] == 0
    discovery_stats = {k: float(np.mean([r[k] for r in diag])) for k in
                       ('isolation_pct', 'slot_precision_pct', 'purity_pct', 'nmi')}
    discovery_stats.update(shared_modes=sum(bool(r['mode_collisions']) for r in diag),
                           created_by_unseen=sum(r['spawned_by_unseen'] for r in diag),
                           foreign_routes=sum(r['known_in_slot'] for r in diag),
                           unseen_misroutes=sum(r['unseen_outside'] for r in diag),
                           promoted=sum(r['first_promotion'] is not None for r in diag))
    passed = all(all(q['criteria'].values()) for q in folds_out.values())
    return dict(status='COMPLETED' if passed else 'FALSIFIED', checks=verify, discovery=discovery_stats,
                folds=folds_out, metrics={c: point(avg[c]) for c in METHODS}, paired=paired)


def worker():
    global folds, w, results
    t = clock()
    assert socket.gethostname().split('.')[0] == 'serverx50' and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    p = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    print('Received payload', clock()-t, file=sys.stderr)
    load_inputs(p)
    print('Loaded frozen data', clock()-t, file=sys.stderr)
    import scipy
    assert sys.executable == m.PYTHON
    ready = clock()
    signal.alarm(30)
    folds = {0: warmup(0)}
    print('Warmup', clock()-t, file=sys.stderr)
    results = {(0, 0): one_order((0, 0))}
    pilot = dict(held_out=DEPTS[0], order=1, elapsed_s=clock()-ready, setup_s=ready-t, exposures=len(y),
                 suffix_checks=len(results[0, 0][1]['suffix_tests']), leakage=folds[0][1]['leakage'])
    assert pilot['elapsed_s'] < 30
    signal.alarm(0)
    print('Pilot passed', pilot, file=sys.stderr, flush=True)
    if p['pilot']:
        json.dump(pilot, sys.stdout)
        return
    folds.update({f: warmup(f) for f in range(1, 4)})
    jobs = [(f, j) for f in range(4) for j in range(5)]
    ctx = mp.get_context('fork')
    with ctx.Pool(10) as pool:
        results.update(zip(jobs[1:], pool.map(one_order, jobs[1:], chunksize=1)))
    replay_s = clock()-t
    print('All orders verified', replay_s, file=sys.stderr, flush=True)
    w = weights()
    tasks = [(f, c) for f in range(4) for c in METHODS]
    with ctx.Pool(6) as pool:
        raw = dict(zip(tasks, pool.map(measure, tasks, chunksize=1)))
    d = summarize(raw, jobs)
    d.update(host='serverx50', cpu_only=True, cache=m.CACHE, pilot=pilot, elapsed_s=clock()-t,
             through_replay_s=replay_s, cpu_s=sum(os.times()[:4]), sources=p['sources'],
             numpy=np.__version__, scipy=scipy.__version__, orders=p['orders'],
             settings=dict(seed=m.SEED, draws=m.DRAWS, lam_w=m.LAM_W, lam_b=m.LAM_B, n_min=m.N_MIN,
                           min_class=m.MIN_CLASS, gammas=m.GAMMAS, margin=m.MARGIN, target=m.TARGET,
                           guard=m.GUARD, anchor_neg=m.ANCHOR_NEG, penalty=m.PENALTY, cap=m.CAP,
                           k_max=6, cap_matched=2400, C=1, cadence='24,39,54,+25',
                           final_rank='min(n,ceil((1-TARGET)*(n+1)))', shadow='fp <= max(fp0,TARGET)',
                           split=.65, error90_keep=1220, bootstrap='department x class, image shared across folds and orders'))
    json.dump(d, sys.stdout, allow_nan=False, default=lambda v: v.item())




def report(d):
    q, r, pilot = d['checks'], d['discovery'], d['pilot']
    lines = ['# S23 | Leave-one-department-out medical replay', '',
             f"**{d['status']}** for the joint claim across four departments. "
             "Each fold requires higher unseen overall and Visit-2 BA, and at least equal known macro "
             "and Return-15 BA, against both static and matched global. No numerical threshold for "
             "a dramatic gain was specified, so even a positive point difference counts as improvement. "
             "Discovery requires at least 90% capture in every order, a distinct slot created during "
             "the unseen stream, no known images in it and a promoted head.", '']

    def table(header, rows):
        lines.extend(['|'+'|'.join(header)+'|', '|'+'---|'*len(header)])
        lines.extend('|'+'|'.join('none' if v is None else str(v) for v in row)+'|' for row in rows)
        lines.append('')

    def metrics(title, data):
        lines.extend(['## '+title, ''])
        table(['Method', *LABELS], [[c, *[f'{data[c][k]:.5f}' for k in KEYS]] for c in METHODS])

    def delta(v):
        return f'{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]'

    lines.extend(['BA, FPR and Error90 are percentages. AUROC and NMI are on a 0 to 1 scale. '
                  'New refers to the held-out department. Known and All BA are department macro averages. '
                  'Return-15 pools the first 15 cases of each known department on Visit 2. '
                  'FPR pools negatives. Each fold has equal weight in the aggregate.', ''])
    metrics('Four-fold mean', d['metrics'])
    lines.extend(['## Paired differences in percentage points', '',
                  'Values show the point estimate and 95% percentile interval. Smaller FPR and Error90 are better.', ''])
    table(['Endpoint', *d['paired']], [[LABELS[KEYS.index(k)], *[delta(v[k]) for v in d['paired'].values()]]
                                       for k in CI_KEYS])
    lines.extend(['## Safe head differences by held-out department', '',
                  'A negative known-department difference contradicts pointwise preservation. '
                  'A pooled interval crossing zero cannot establish non-inferiority.', ''])
    table(['Held out', 'Reference', 'New BA', 'New V2', 'Known BA', 'Known R15'],
          [[name, b, *[f"{v['metrics'][SAFE][k]-v['metrics'][b][k]:+.5f}" for k in CI_KEYS[:4]]]
           for name, v in d['folds'].items() for b in (STATIC, MATCH)])
    for name, v in d['folds'].items():
        metrics('Held out '+name, v['metrics'])
        failed = [k for k, ok in v['criteria'].items() if not ok]
        lines.extend(['Failed checks include '+', '.join(failed)+'.' if failed else 'All fold checks passed.', ''])
    lines.extend(['## Novel slot discovery', '',
                  f"Across 20 runs, mean held-out capture was {r['isolation_pct']:.5f}%, mean slot precision "
                  f"was {r['slot_precision_pct']:.5f}%, router purity was {r['purity_pct']:.5f}% and "
                  f"NMI was {r['nmi']:.6f}. The held-out department created its dominant slot in "
                  f"{r['created_by_unseen']}/20 runs. There were {r['shared_modes']} shared dominant slots, "
                  f"{r['foreign_routes']} known images routed into the held-out slot and "
                  f"{r['unseen_misroutes']} held-out images routed elsewhere. The dominant slot received "
                  f"a safe head in {r['promoted']}/20 runs.", '',
                  'S17 starts with an empty router each order. Known departments also create slots. '
                  'The dominant slot is identified retrospectively by the most held-out routes. Capture is '
                  'the fraction of held-out images sent there. Precision is the held-out fraction of that slot. '
                  'Shared means a known department had the same dominant slot. Incoming counts known images '
                  'assigned to that slot. Steps are one-based within the order. First spawn counts any slot '
                  'created on a held-out image. Birth and promotion refer to the dominant slot. '
                  'A promoted head can be used starting with the next prediction. A birth on the first '
                  'stream image only demonstrates initialization.', ''])
    table(['Held out', 'Order', 'Slot', 'Capture %', 'Precision %', 'Incoming', 'Shared', 'Purity %', 'NMI',
           'Arrival', 'First spawn', 'Birth', 'Creator', 'Promotion', 'New seen at promotion'],
          [[name, a['order'], a['slot'], f"{a['isolation_pct']:.4f}", f"{a['slot_precision_pct']:.4f}",
            a['known_in_slot'], ', '.join(a['mode_collisions']) or '-', f"{a['purity_pct']:.4f}",
            f"{a['nmi']:.5f}", a['arrival'], a['first_new_slot'], a['slot_spawn'], a['creator'],
            a['first_promotion'], a['promoted_after_n_unseen']]
           for name, v in d['folds'].items() for a in [row['discovery'] for row in v['orders']]])
    lines.extend(['## Verification and scope', ''])
    table(['Held out', 'Train', 'Val', 'Scaler', 'Held-out train / val / scaler', 'Val FP / negatives', 'Val FPR %',
           'Threshold', 'Train logit SD'],
          [[name, a['train'], a['val'], a['scaler'], ' / '.join(map(str, a['leakage'].values())),
            f"{a['val_fp']} / {a['val_neg']}", f"{a['val_fpr_pct']:.5f}", f"{a['threshold']:.7f}",
            f"{a['train_logit_sd']:.7f}"] for name, v in d['folds'].items() for a in [v['warmup']]])
    lines.extend([f"CPU only on serverx50 using {d['cache']}. S15 IDs, pixel hashes and all five orders matched. "
                  f"No train, validation or test pixel hashes overlapped across splits. "
                  f"The full run took {d['elapsed_s']:.3f} s on the server ({d['ssh_wall_s']:.3f} s via SSH, "
                  f"{d['cpu_s']:.2f} aggregate process CPU seconds), including {pilot['setup_s']:.3f} s setup, "
                  f"{pilot['elapsed_s']:.3f} s for the retained first fold/order and the bootstrap.", '',
                  f"Verified {q['exposures']:,} exposures, {q['sparse_feedback']:,} sparse feedback labels, "
                  f"{q['suffix_checks']} changed suffixes at one and two thirds of every order. Each replay "
                  "refits from scratch, changing the cut label and comparing predictions for every method "
                  "through the cut, routes, prototypes, FIFO indices, labels and heads before its feedback. "
                  f"The largest single store held {q['max_records']}/2400 records and each slot held at most "
                  f"{q['max_slot']}/400 integer indices. Dense matched and hierarchical paths share records. "
                  f"Extra slot embedding bytes were {q['extra_slot_embedding_bytes']}. This excludes heads, "
                  "router state, transient fit matrices and audit metadata. Sparse feedback has its own store. "
                  f"Infinite thresholds numbered {q['infinite_thresholds']}.", '',
                  'S17 uses raw unit embeddings for the balanced C=1 logistic fit. The training-only '
                  'scaler standardizes routing and residual inputs. Calibration uses a strict decision above '
                  'the known validation threshold and margins use known training logit SD. Only the oracle '
                  'uses department IDs during prediction. At shared milestones the global update comes first. '
                  'The safe gate uses the S20 chronological 65/35 validation split, shadow FPR at most '
                  'max(global shadow FPR, 0.15), and final negative rank min(n, ceil(0.85(n+1))). '
                  'Reusing fit negatives provides no future FPR guarantee.', '',
                  'The five orders use the same 1,356 images. Each order partitions a department into two '
                  'disjoint visits. The first 24 and Visit 2 contain different cases. BA pools each class '
                  'within the relevant window over orders. AUROC averages within-order midrank values. '
                  'Error90 reranks absolute margins and retains exactly 1,220 image copies per order. '
                  'The 5,000 paired draws use seed 1227 and stratify images by department and label. '
                  'Each image has one multiplicity shared across methods, orders and all four fixed folds. '
                  'Intervals condition on observed trajectories, omit patient clustering and have no '
                  'multiplicity correction. Without a known-only deployment control these contrasts '
                  'cannot attribute interference solely to novel-department feedback.', ''])
    return '\n'.join(lines)


if __name__ == '__main__':
    worker() if sys.argv[1:] == ['--worker'] else launch()
