"""S43 Audio. Run python -B scripts/s43_audio_s20b_mechanism_audit.py --pilot,
then run without --pilot. Computation is streamed over stdin to serverx50.
"""
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import types
import zlib

SPRINT = 'S43-audio-s20b-mechanism-audit'
ROOT = '<WORK_DIR>'
PY = 'python3'
O, S, N = CONDITIONS = ('Original', 'Shuffled', 'Shuffled_NoEMA')
STATIC, GLOBAL, FLAT, Z0, ACTIVE, SAFE, NOGATE = METHODS = (
    'G0_static', 'G1_global_matched', 'G2_flat', 'FixedAvg_GF_z0', 'FixedAvg_GF_active',
    'G2_hier_safe_clipped', 'S20b_NoGate_Hier')
LOCAL = (FLAT, SAFE, NOGATE)
REFS = (Z0, ACTIVE, GLOBAL, FLAT, NOGATE)
SCENES = ('av_early', 'sw_clean', 'sw_history', 'zh_clean')
KEYS = ('macro', 'pooled', 'visit2', 'fpr', 'early', *SCENES)
SEED, DRAWS, SHUFFLE = 1227, 5000, 20261228
clock = time.perf_counter


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def payload(here):
    root = here.parents[1]
    hashes = {'s43': sha(here.read_bytes())}
    def read(path, key):
        raw = path.read_bytes()
        hashes[key] = sha(raw)
        return raw
    def archive(name, key=None):
        return json.loads(read(root/'runs'/name/'summary.json', key or name))
    prior = archive('S20b-clipped-conformal-hier')
    pins = prior['sources']
    old = archive('S19-hierarchical-skill-consolidation', 's19_summary')['domains']['Audio']
    ref = archive('S16b-gated-episodic-skills')
    router = archive('S08-clean-skill-router')
    libs = {}
    for key, name in [('s19_script', 's19_hierarchical_skill_consolidation'),
                      ('s20b_script', 's20b_clipped_conformal_hier'),
                      ('Audio', 's16b_gated_episodic_skills'), ('s08', 's08_clean_router_skill')]:
        raw = here.with_name(name+'.py').read_bytes()
        libs[key] = raw.decode('utf-8-sig').replace('\r\n', '\n')
        if key.endswith('_script'):
            hashes[key] = sha(raw)
        else:
            hashes[name] = sha(libs[key].encode())
    assert all(hashes[k] == pins[k] for k in hashes if k not in ('s43', 'S20b-clipped-conformal-hier'))
    for mod in ('fit_heads.py', 'gate.py', 'deploy.json', 'deploy.npz'):
        read(root/mod, mod)
    labels, archived = {}, {}
    def rows(name):
        return map(json.loads, read(root/(name+'.jsonl'), name).splitlines())
    for name in ('targets', 'sw_targets'):
        for r in rows(name):
            if r['lang'] in ('sw', 'zh') or r.get('split') == 'fresh':
                labels[r['id']] = (r['group'], r['positive'], r['br'])
    assert len(labels) == 1840
    for scene in SCENES:
        archived[scene] = {r['id']: (r['joint'], r['acoustic']) for r in rows('english_'+scene)}
    audio = dict(labels=labels, archived=archived, ref=router, library=libs.pop('s08'))
    return dict(src=libs, refs={'Audio': ref}, audio=audio, old=old, prior=prior['domains']['Audio'],
                hashes=hashes)


def module(name, source):
    lib = types.ModuleType(name)
    lib.__file__ = ROOT+'/'+name+'.py'
    exec(compile(source, lib.__file__, 'exec'), vars(lib))
    lib.np = np
    return lib


def read_features(*args):
    # Resolve the original reader in the forked worker, before the parent
    # installs its in-memory cache adapter.
    import fit_heads
    return fit_heads.feats(*args)


def prepare(ctx):
    global s, b, m, data, orders, ref, streams
    import fit_heads, signals, gate
    for mod in (fit_heads, gate):
        path = Path(mod.__file__)
        assert sha(path.read_bytes()) == P['hashes'][path.name]
    s = module('s19', P['src']['s19_script'])
    b = module('s20b', P['src']['s20b_script'])
    s.ENV, s.START, b.s = {}, start, s
    lib = module('s08', P['audio']['library'])
    lib.fit = fit_heads
    # The three S08 readers reconstruct causal feature windows using cached
    # hidden states. No model extraction or encoder is loaded.
    labels = {r['id']: r for r in signals.rows(lib.GATE/'supervision.jsonl')}
    args = [(lib.runpath(lib.EN), 'en', 'clean', labels), (lib.runpath(lib.AV), 'av', 'early'),
            (lib.runpath(lib.ZH), 'zh', 'clean')]
    reader = fit_heads.feats
    with ctx.Pool(3) as pool:
        jobs = {a[1]: pool.apply_async(read_features, a) for a in args}
        def cached(*a):
            assert a in args
            return jobs.pop(a[1]).get()
        fit_heads.feats = cached
        try:
            s.prepare('Audio', P)
            assert not jobs
        finally:
            fit_heads.feats = reader
    m, data, orders, ref = s.ENV['Audio']
    assert m.s08.SCENES == SCENES and m.s08.CONFIG['memory'] == 3
    canonical = [r for scene in SCENES for r in data[scene]]
    assert len(canonical) == 1951 and len({r[1] for r in canonical}) == 203
    indices = {id(r): i for i, r in enumerate(canonical)}
    streams = {}
    rng = np.random.default_rng(SHUFFLE)
    for j, o in enumerate(orders):
        original = [indices[id(r)] for r in o[4]]
        assert sorted(original) == list(range(1951))
        visit = {idx for idx, v in zip(original, o[3]['visit2']) if v}
        shuffled = rng.permutation(1951).tolist()
        for c, ids in ((O, original), (S, shuffled), (N, shuffled)):
            streams[c, j] = ([canonical[i] for i in ids], np.array([i in visit for i in ids]),
                             sha(np.asarray(ids, dtype='<i4').tobytes()))
    return static_heads()


def static_heads():
    a = m.s08
    folder = a.runpath(a.FIT)
    for name in ('deploy.json', 'deploy.npz'):
        assert sha((folder/name).read_bytes()) == P['hashes'][name]
    meta = json.loads((folder/'deploy.json').read_bytes())
    weights = a.gate.load_npz(folder/'deploy.npz')
    heads = ('acoustic', 'shared', 'joint')
    thresholds = {h: meta['thresholds'][h]['10'] for h in heads}
    results = {h: {} for h in heads}
    err = dict.fromkeys(heads, 0.)
    seen, ticks = set(), 0
    for scene, tag in zip(SCENES, a.REFERENCES):
        logs = a.sig.rows(a.runpath(tag)/('deploy_'+scene+'.jsonl'))
        assert len(logs) == len(data[scene])
        events = {h: [] for h in heads}
        for (_, _, (obs, x, base), times, y), log in zip(data[scene], logs):
            seen.add(log['id'])
            ticks += len(times)
            assert x.shape == (len(times), 4000) and tuple(P['audio']['labels'][log['id']][1:]) == y
            f = dict(a=obs[5], h=obs[4], active=obs[1], now=log['now'], energy=log['energy'],
                     duration=log['duration'])
            scores = a.gate.score(f, weights)
            for h in heads:
                z = np.asarray(log[h], dtype=float)
                err[h] = max(err[h], float(np.max(abs(scores[h]-z))))
                fire = np.flatnonzero(obs[1] & (z > thresholds[h]))
                if h == 'joint':
                    assert np.array_equal(z-thresholds[h], base)
                events[h].append(a.outcome(times, y, fire[0] if len(fire) else -1))
        for h in heads:
            q = a.counts(events[h])
            results[h][scene] = dict(**q, timely_pct=100*q['tp']/q['p'])
    assert max(err.values()) == 0 and len(seen) == 1840
    for row in results.values():
        row['macro'] = {k: float(np.mean([v[k] for v in row.values()]))
                        for k in ('ba_pct', 'timely_pct', 'fp_pct')}
        totals = {k: sum(row[v][k] for v in SCENES) for k in ('p','neg','tp','fp')}
        row['pooled'] = dict(timely_pct=100*totals['tp']/totals['p'], fp_pct=100*totals['fp']/totals['neg'])
    return dict(metrics=results, max_logit_error=err, distinct_ids=len(seen), ticks=ticks,
                thresholds=thresholds, layout={h: [int(np.count_nonzero(weights[h][sl]))
                for sl in (slice(1,161), slice(161,None))] for h in heads})


def fit_local(c, turns, live):
    if c == FLAT:
        h, audit = m.gate_head(turns)
        return h, audit['reason']
    if live is not None:
        turns = [s.rebase(t, live) for t in turns]
    if c == SAFE:
        h, reason = b.specialist(m, turns, True)
    else:
        # No validation partition or gamma search. Keep the common support floor.
        pos = sum(t.label[0] for t in turns)
        if len(turns) < m.N_MIN or min(pos, len(turns)-pos) < m.MIN_CLASS:
            return None, 'support'
        residual, _ = m.consolidate([t.record for t in turns])
        if residual is None:
            return None, 'missing_train_ticks'
        h, clipped = b.calibrate_final(m, turns, residual, 1.)
        reason = 'promoted_clipped' if clipped else 'promoted'
    return (h if live is None or h is None else live+h), reason


def average_tick(feat, live, flat):
    obs, x, base = feat
    for j, active in enumerate(obs[1]):
        if active:
            def score(h):
                return base[j] if h is None else (base[j] + x[j] @ h[1:]) + h[0]
            if .5*score(live) + .5*score(flat) > 0:
                return j
    return -1


def replay(job, labels, cache, stop=None):
    condition, j = job
    rows = streams[job][0]
    router = m.s08.Policy('R1')
    slots = {c: defaultdict(b.Slot) for c in LOCAL}
    decisions = {c: Counter() for c in (GLOBAL, *LOCAL)}
    used = Counter()
    store, history, trace, states = [], [], [], {}
    local_ticks = {c: [] for c in LOCAL}
    events = {c: [] for c in METHODS}
    live = None
    cuts = b.cutpoints(len(rows))
    extra = peak = 0

    def fit(sig, fn):
        if stop is None:
            h, reason = fn()
            assert h is None or np.isfinite(h).all()
            cache[sig] = (h, reason)
        return cache[sig]

    for pos, (_, _, feat, times, _) in enumerate(rows):
        if condition == N:
            assert not any(router.memory)
        key = router.centered_route(feat[0])
        selected = {c: slots[c][key] for c in LOCAL}
        heads = {c: slot.head for c, slot in selected.items()}
        for c in LOCAL:
            used[c] += int(heads[c] is not None)
            if c != FLAT and heads[c] is None:
                heads[c] = live
        heads.update({STATIC: None, GLOBAL: live})
        pred = {c: m.crossing(feat, h) for c, h in heads.items()}
        pred[Z0] = average_tick(feat, live, heads[FLAT])
        pred[ACTIVE] = pred[GLOBAL] if heads[FLAT] is None else pred[Z0]
        trace.append((key, *(pred[c] for c in METHODS)))
        if pos in cuts:
            states[pos] = (tuple(b.snapshot(history, local_ticks[c], live, slots[c]) for c in LOCAL),
                           tuple(tuple(map(b.fingerprint, bank)) for bank in router.banks+router.memory))
        if pos == stop:
            return trace, states[pos]
        if condition != N:
            router.finish(feat[0], key, None)
        # All seven crossing decisions precede access to the current feedback.
        label = labels[pos]
        for c in METHODS:
            events[c].append(m.s08.outcome(times, label, pred[c]))
        def samples(c):
            return m.supervise(feat, heads[c], pred[c], times, label, events[c][-1])
        t = m.Turn(feat, times, label, samples(GLOBAL))
        store.append(t)
        assert t.features[1] is feat[1] and len(store) <= s.CAPACITY['Audio']
        history.append((pos, label, b.ticks(t, t.record)))
        for c in LOCAL:
            local_ticks[c].append(b.ticks(t, samples(c)))
        if b.due(m, len(store)):
            def global_update():
                h, audit = m.gate_head(store)
                return h, audit['reason']
            live, reason = fit((GLOBAL, tuple(history)), global_update)
            decisions[GLOBAL][reason] += 1
        for c, slot in selected.items():
            slot.ids.append(pos)
            slot.count += 1
            if b.due(m, slot.count):
                sig = (c, b.fingerprint(live), tuple((history[i], local_ticks[c][i]) for i in slot.ids))
                def update():
                    turns = [b.local_turn(store[i], local_ticks[c][i]) for i in slot.ids]
                    assert all(t.features is store[i].features for t, i in zip(turns, slot.ids))
                    return fit_local(c, turns, live)
                slot.head, reason = fit(sig, update)
                decisions[c][reason] += 1
            assert len(slot.ids) == min(slot.count, m.CAP)
            assert all(type(i) is int and 0 <= i <= pos for i in slot.ids)
            peak = max(peak, len(slot.ids))
            extra += sum(v.nbytes for v in slot.ids if isinstance(v, np.ndarray))
    assert peak <= 400 and extra == 0 and len(store) == 1951
    audit = dict(gates=decisions, specialist_exposures=used, peak_slot=peak, steps=len(store),
                 replay_feature_bytes=sum(t.features[1].nbytes for t in store),
                 extra_slot_embedding_bytes=extra, infinite_thresholds=sum(
                     int(h is not None and not np.isfinite(h[0])) for h, _ in cache.values()))
    return events, trace, states, audit



def run_order(job):
    t0 = clock()
    c, j = job
    rows, visit, digest = streams[job]
    labels = [r[4] for r in rows]
    cache = {}
    events, trace, states, audit = replay(job, labels, cache)
    rng = np.random.default_rng(SEED+j)
    for cut, state in states.items():
        changed = labels[:cut]+[labels[i] for i in rng.permutation(np.arange(cut, len(rows)))]
        if changed[cut] == labels[cut]:
            k = next(i for i in range(cut+1, len(rows)) if changed[i] != labels[cut])
            changed[cut], changed[k] = changed[k], changed[cut]
        assert changed[cut] != labels[cut] and changed[:cut] == labels[:cut]
        prefix, snap = replay(job, changed, cache, stop=cut)
        assert prefix == trace[:cut+1] and snap == state
    counts = defaultdict(Counter)
    for row, tr in zip(rows, trace):
        counts[tr[0]][row[0]] += 1
    purity = 100*sum(max(v.values()) for v in counts.values())/len(rows)
    audit.update(order=j+1, order_sha256=digest, visit2=int(visit.sum()), suffix_cutpoints=list(states),
                 R=1+sum(x[0]!=y[0] for x,y in zip(rows,rows[1:])), purity_pct=purity,
                 active_slots=len(counts), slot_scene_counts=counts, wall_s=clock()-t0)
    if c == O:
        assert audit['gates'][SAFE] == P['prior']['dense_orders'][j]['gates'][SAFE]
        assert purity == P['old']['diagnostics'][FLAT]['orders'][j]['purity_pct']
        assert {p['slot']: p['exposures'] for p in ref['streams'][j]['slots']['gated_skill_auto']} == counts
    print(c, j+1, 'verified', round(audit['wall_s'], 2), flush=True)
    return events, audit


def baseline():
    # The archive has no order-specific BA. Execute the archived programs for
    # order one and compare every outcome, then verify pooled CIs in the full run.
    values, _, audit = b.replay('Audio', 0, (SAFE,), b.original('Audio', 0), (), {})
    assert audit['gates'][SAFE] == P['prior']['dense_orders'][0]['gates'][SAFE]
    values[FLAT] = s.replay('Audio', 0, (FLAT,))[0][FLAT]['values']
    return values


def archive_check(runs):
    codes = (STATIC, GLOBAL, FLAT, SAFE)
    s.METHODS, s.PAIRS, s.BASE = codes, ((SAFE, STATIC), (SAFE, GLOBAL)), (STATIC,)
    matrix = {c: np.array([events[c] for events, _ in runs]) for c in codes}
    metrics, pairs, _ = s.audio_metrics(m, orders, matrix, ref)
    errors = {}
    for c in codes:
        prior = P['old'] if c == FLAT else P['prior']
        errors[c] = b.max_abs_delta(metrics[c], prior['metrics'][c])
    for k, v in pairs.items():
        errors[k] = b.max_abs_delta(v, P['prior']['paired'][k])
    assert max(errors.values()) == 0., errors
    return errors


def bootstrap(c, runs, w):
    rows = [r for j in range(5) for r in streams[c,j][0]]
    visit = np.concatenate([streams[c,j][1] for j in range(5)])
    scene = np.array([r[0] for r in rows])
    pos = np.array([r[4][0] for r in rows], bool)
    groups, idx = np.unique([r[1] for r in rows], return_inverse=True)
    assert len(rows) == 9755 and len(groups) == 203
    events = np.array([[e for v,_ in runs for e in v[h]] for h in METHODS])
    assert events.shape == (7, 9755)
    cols = [pos, ~pos]+[v for e in events for v in (e=='tp', e=='fp', e=='early')]
    point, draws, counts = {}, {}, {}
    for key, mask in [('pooled', np.ones(len(rows),bool)), ('visit2', visit),
                      *((k, scene == k) for k in SCENES)]:
        z = w @ np.array([np.bincount(idx, weights=v & mask, minlength=203) for v in cols]).T
        assert np.all(z[:,:2] > 0)
        raw = [m.s08.counts(e[mask]) for e in events]
        counts[key] = dict(zip(METHODS, raw))
        point[key] = np.array([v['ba_pct'] for v in raw])
        draws[key] = 50*(1 + z[:,2::3]/z[:,:1] - z[:,3::3]/z[:,1:2])
        if key == 'pooled':
            point['fpr'] = np.array([v['fp_pct'] for v in raw])
            point['early'] = np.array([v['early_pct'] for v in raw])
            draws['fpr'] = 100*z[:,3::3]/z[:,1:2]
            draws['early'] = 100*z[:,4::3]/z[:,:1]
    for table in (point, draws):
        table['macro'] = np.mean([table[k] for k in SCENES], axis=0)
    def estimate(i, j=None):
        def difference(x):
            return x[...,i] if j is None else x[...,i]-x[...,j]
        return {k: [float(difference(point[k])), *np.percentile(difference(draws[k]), [2.5,97.5]).tolist()]
                for k in KEYS}
    metrics = {h: estimate(i) for i,h in enumerate(METHODS)}
    paired = {h: estimate(METHODS.index(SAFE), METHODS.index(h)) for h in REFS}
    if c == O:
        for h in (STATIC, GLOBAL, FLAT, SAFE):
            prev = (P['old'] if h == FLAT else P['prior'])['metrics'][h]
            assert all(metrics[h][k][0] == prev[k][0] for k in KEYS if k != 'early')
    audits = [audit for _,audit in runs]
    promotion = {}
    for h in (GLOBAL, *LOCAL):
        reasons = sum((a['gates'][h] for a in audits), Counter())
        eligible = sum(reasons.values())-reasons['support']
        promoted = reasons['promoted']+reasons['promoted_clipped']
        promotion[h] = dict(reasons=reasons, eligible=eligible, promoted=promoted,
                            scheduled=sum(reasons.values()), promotion_pct=100*promoted/eligible,
                            specialist_exposures=sum(a['specialist_exposures'][h] for a in audits))
    return dict(metrics=metrics, paired_safe_minus=paired, orders=audits, counts=counts,
                R=[a['R'] for a in audits], active_slots=[a['active_slots'] for a in audits],
                purity_pct=float(np.mean([a['purity_pct'] for a in audits])), promotion=promotion,
                suffix_checks=sum(len(a['suffix_cutpoints']) for a in audits))


def worker():
    global np, P, start
    start = clock()
    sys.stdout = sys.stderr
    assert socket.gethostname().split('.')[0] == 'serverx50' and str(Path.cwd()) == ROOT
    assert sys.executable == PY and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    import numpy as np
    import scipy
    P = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    ctx = mp.get_context('fork')
    q3 = prepare(ctx)
    ready = clock()
    result = dict(host='serverx50', cpu_only=True, hashes=P['hashes'], setup_s=ready-start,
                  numpy=np.__version__, scipy=scipy.__version__)
    if P['pilot']:
        with ctx.Pool(2) as pool:
            prior = pool.apply_async(baseline)
            actual, audit = pool.apply_async(run_order, ((O,0),)).get()
            expected = prior.get()
        errors = {h: float(np.max(np.asarray(v) != actual[h])) for h,v in expected.items()}
        assert max(errors.values()) == 0. and len(errors) == 4
        result.update(order=1, errors=errors, max_abs_error=max(errors.values()), audit=audit,
                      static_logit_errors=q3['max_logit_error'], replay_s=clock()-ready)
    else:
        jobs = [(c,j) for c in CONDITIONS for j in range(5)]
        with ctx.Pool(8) as pool:
            runs = dict(zip(jobs, pool.map(run_order, jobs, chunksize=1)))
        errors = archive_check([runs[O,j] for j in range(5)])
        w = np.random.default_rng(SEED).multinomial(203, [1/203]*203, size=DRAWS).astype(float)
        conditions = {c: bootstrap(c, [runs[c,j] for j in range(5)], w) for c in CONDITIONS}
        for j in range(5):
            assert streams[S,j][2] == streams[N,j][2]
            for h in (STATIC, GLOBAL):
                assert runs[S,j][0][h] == runs[N,j][0][h]
        assert all(conditions[c]['metrics'][STATIC] == conditions[O]['metrics'][STATIC] for c in CONDITIONS)
        assert q3['metrics']['joint']['macro']['ba_pct'] == conditions[O]['metrics'][STATIC]['macro'][0]
        checks = {k: sum(a[k] for _,a in runs.values()) for k in
                  ('steps', 'extra_slot_embedding_bytes', 'infinite_thresholds')}
        checks.update(errors=errors, max_abs_error=max(errors.values()),
                      suffix_checks=sum(v['suffix_checks'] for v in conditions.values()),
                      peak_slot=max(a['peak_slot'] for _,a in runs.values()))
        assert checks['suffix_checks'] == 90 and checks['steps'] == 29265
        assert checks['extra_slot_embedding_bytes'] == checks['infinite_thresholds'] == 0
        result.update(status='COMPLETED', conditions=conditions, static=q3, checks=checks,
                      settings=dict(seed=SEED, draws=DRAWS, archive_draws=6000, shuffle_seed=SHUFFLE,
                                    clusters=203, canonical_order=SCENES, orders=5, exposures_per_condition=9755,
                                    visit2='archived membership by scene and row, per order', no_gate_gamma=1.,
                                    router=m.s08.CONFIG, target=m.TARGET, guard=m.GUARD,
                                    archive_flat='S19-hierarchical-skill-consolidation'))
    result.update(cpu_s=sum(os.times()[:4]), elapsed_s=clock()-start)
    json.dump(result, sys.__stdout__, allow_nan=False, default=lambda x: x.item())


def launch():
    assert sys.argv[1:] in ([], ['--pilot'])
    here = Path(__file__).resolve()
    out = here.parents[1]/'runs'/SPRINT
    path = out/'summary.json'
    p = payload(here)
    pilot = p['pilot'] = '--pilot' in sys.argv
    if not pilot:
        gate = json.loads(path.read_bytes())['pilot']
        assert gate['passed'] and gate['hashes'] == p['hashes'] and gate['projection_s'] <= 300
    source = here.read_bytes()
    body = source.hex().encode()+b'\n'+zlib.compress(json.dumps(p).encode(), 2)
    cmd = (f'test "$(hostname -s)" = serverx50 && cd {ROOT} && export CUDA_VISIBLE_DEVICES="" '
           'HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 '
           'BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && '
           f'timeout -k 2s {150 if pilot else 300}s {PY} -Bu -c '
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    t0 = clock()
    proc = subprocess.run(['ssh', '-b','<CLUSTER_HOST>','-p','8850','-o','BatchMode=yes',
                           '-o','ConnectTimeout=8','<USER>@<CLUSTER_HOST>',cmd], input=body,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=165 if pilot else 315)
    wall = clock()-t0
    print(proc.stderr.decode(errors='replace'), flush=True)
    out.mkdir(exist_ok=True)
    if proc.returncode:
        d = dict(status='BLOCKED', exit_code=proc.returncode, wall_s=wall,
                 evidence=proc.stderr.decode(errors='replace'), hashes=p['hashes'])
        if not pilot:
            d['pilot'] = gate
    else:
        d = json.loads(proc.stdout)
        d['wall_s'] = wall
        if pilot:
            # Two waves of eight workers, allowing 2x slowdown plus bootstrap/setup slack.
            d['projection_s'] = wall-d['replay_s']+4*d['replay_s']+25
            d['passed'] = d['projection_s'] <= 300 and d['max_abs_error'] == 0.
            print('projection', d['projection_s'], 'errors', d['errors'])
            d = dict(status='PILOT' if d['passed'] else 'BLOCKED', pilot=d)
        else:
            d['pilot'] = gate
    def save(dest, content):
        dest.write_bytes(content.encode())
        assert dest.read_bytes() == content.encode()
        print(dest)
    save(path, json.dumps(d, indent=2, allow_nan=False)+'\n')
    print(d['status'], wall, d.get('checks'))
    if d['status'] == 'BLOCKED':
        raise SystemExit(1)
    if not pilot:
        save(out/'report.md', report(d))



def report(d):
    conditions, q, pilot = d['conditions'], d['checks'], d['pilot']
    lines = ['# S43 | Full-duplex Audio mechanism audit', '',
             'Seven scored policies include both fixed-average fallbacks. Each condition has five fresh '
             'replays of 1,951 scene entries, for 9,755 exposures. The 1,840 distinct utterance IDs include '
             '111 evaluated in both Switchboard views. Source linkage yields 203 bootstrap clusters.', '']
    def table(header, rows):
        lines.extend(['|'+'|'.join(header)+'|', '|'+'---|'*len(header)])
        lines.extend('|'+'|'.join(map(str, row))+'|' for row in rows)
        lines.append('')
    def fmt(v):
        return f'{v:.6f}'
    def ci(v):
        return f'{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]'
    def decision(v, k):
        lo, hi = v[k][1:]
        if lo <= 0 <= hi:
            return 'inconclusive'
        return 'better' if (hi < 0 if k == 'fpr' else lo > 0) else 'worse'
    def promotion(r, h):
        a = r['promotion'][h]
        return f"{a['promoted']}/{a['eligible']} ({a['promotion_pct']:.3f}%)"
    lines += ['## Q1 and Q2 | Does the hierarchy improve both outcomes?', '',
              'All differences are Safe minus the named reference in percentage points. Positive Macro BA '
              'and negative FPR favor Safe. Better or worse requires a paired 95% interval excluding zero. '
              'An inconclusive result cannot establish equivalence or the necessity of the extra mechanism.', '']
    table(['Condition','Reference','Macro BA difference','Macro verdict','FPR difference','FPR verdict'],
          ([c,h,ci(v['macro']),decision(v,'macro'),ci(v['fpr']),decision(v,'fpr')]
           for c,r in conditions.items() for h,v in r['paired_safe_minus'].items()))
    lines += ['## Routing', '',
              'R counts contiguous scene runs. Purity is the sum of within-slot majority counts divided by '
              'exposures, averaged over orders. Always guessing zh_clean gives 79.754%. Predicting only '
              'the majority in each of the two built-in prior-turn namespaces gives 88.621%. '
              'Slots count occupied centroids. Promotion divides accepted updates by scheduled updates '
              'meeting the support floor, following S19. Usage counts actual predictions with a promoted Safe head.', '']
    table(['Condition','R by order','Purity %','Slots by order','Safe promotions','Flat promotions',
           'NoGate promotions','Safe usage %'],
          ([c,', '.join(map(str,r['R'])),fmt(r['purity_pct']),', '.join(map(str,r['active_slots'])),
            *(promotion(r,h) for h in (SAFE,FLAT,NOGATE)),
            fmt(100*r['promotion'][SAFE]['specialist_exposures']/9755)] for c,r in conditions.items()))
    table(['Condition','Order','R','Purity %','Slots','Visit-2 entries'],
          ([c,a['order'],a['R'],fmt(a['purity_pct']),a['active_slots'],a['visit2']]
           for c,r in conditions.items() for a in r['orders']))
    lines += ['Shuffles use five sequential default_rng(20261228) permutations of rows in S08 scene order '
              'and archived within-scene order. Both shuffled conditions share exact permutations. Visit-2 '
              'membership follows each row from the corresponding archived order, so it has no chronological '
              'return interpretation under shuffling. NoEMA bypasses the three-utterance history. It keeps '
              'the first-active-tick centered hidden vector, prior-turn namespace and online centroids. '
              'Input context and learned centroids can still carry history.', '',
              '## Replay metrics', '',
              'All levels are percentages. BA averages timely positive detection and negative rejection. '
              'Macro BA weights scenes equally. Early counts pre-onset triggers among positives. '
              'FPR counts triggers among negatives. Paired intervals use the same 5,000 multinomial '
              'resamples of 203 linked sources, seed 1227, across orders, views, methods and metrics. '
              'Intervals condition on realized trajectories and have no multiplicity adjustment.', '']
    titles = ['Macro BA','Pooled BA','Visit-2 BA','FPR','Early',*SCENES]
    for c,r in conditions.items():
        lines += ['### '+c, '']
        table(['Method',*titles], ([h,*(fmt(row[k][0]) for k in KEYS)] for h,row in r['metrics'].items()))
        table(['Safe minus',*REFS], ([title,*(ci(r['paired_safe_minus'][h][k]) for h in REFS)]
                                      for k,title in zip(KEYS,titles)))
    lines += ['## Q3 | Frozen deploy channels', '',
              'fit_heads.py and gate.py use 160 acoustic channels followed by 3,840 hidden channels '
              '(current, previous and averaged earlier speech states, each 1,280). All three frozen scores '
              'were recomputed from S08 features and compared tick by tick with deploy logs. The shared '
              'head uses hidden features with the same acoustic activity mask as the other heads. '
              'Each head uses its own archived 10% operating threshold. No fitting or tuning was performed '
              'for this comparison. Timely Hit is the fraction of positives first triggered from onset '
              'through two seconds. Macro rates weight scenes equally.', '']
    static = d['static']
    table(['Head','Scene','BA %','Timely Hit %','FPR %'],
          ([h,k,*(fmt(row[k][a]) for a in ('ba_pct','timely_pct','fp_pct'))]
           for h,row in static['metrics'].items() for k in ('macro',*SCENES)))
    table(['Head','Threshold','Nonzero acoustic / hidden weights','Max absolute logit error'],
          ([h,t,' / '.join(map(str,static['layout'][h])),static['max_logit_error'][h]]
           for h,t in static['thresholds'].items()))
    lines += ['## Feedback and controls', '',
              'All predictions precede feedback. Dense adaptation receives the true class and positive '
              'onset timestamp after the utterance. Global, Flat and the hierarchical policies each use '
              'their own crossings to select supervision ticks. Static ignores feedback. Fixed averages '
              'read the independent Global and Flat margins at each active tick, with no additional fit '
              'or arbitration. An unpromoted Flat slot supplies the frozen joint margin for z0 and '
              'Global alone for active. Safe uses the archived 65/35 validation and FPR guard. '
              'NoGate keeps the support floor and clipped final calibration, fits on the entire slot '
              'and uses gamma 1 because validation-based shrinkage selection has been removed. '
              'It retains the shared Global gate. This comparison cannot separate shrinkage selection '
              'from rejection of proposed updates.', '', '## Verification', '',
              'The one-order pilot compared every outcome to direct S20b and S19 replays and checked '
              'archived Safe gate counts. Five-order verification used the original evaluator and 6,000 '
              'draws to reproduce every available point and interval endpoint. S20b omits Flat, so its '
              'pinned S19 summary supplies Flat. Early was computed from S08 events. S20b does not '
              'publish an Early interval. S43 inference above uses 5,000 draws.', '']
    table(['Archive comparison','Maximum absolute error'],q['errors'].items())
    table(['Check','Value'],[
        ('Pilot maximum outcome error',pilot['max_abs_error']),('Pilot wall seconds',pilot['wall_s']),
        ('Pilot projected full wall seconds',pilot['projection_s']),('Full SSH wall seconds',d['wall_s']),
        ('Full server wall seconds',d['elapsed_s']),('Aggregate process CPU seconds',d['cpu_s']),
        ('Host / compute','serverx50 / CPU'),('Full maximum archive error',q['max_abs_error']),
        ('Suffix checks by condition',', '.join(c+' '+str(r['suffix_checks']) for c,r in conditions.items())),
        ('Verified replay steps',q['steps']),('Peak slot records',q['peak_slot']),
        ('Extra slot embedding bytes',q['extra_slot_embedding_bytes']),
        ('Infinite fitted thresholds',q['infinite_thresholds']),('Frozen ticks per head',static['ticks'])])
    lines += ['Suffix tests permute feedback including the cut label and compare all routes and crossing '
              'ticks through that decision, plus pre-feedback states. Deterministic fits are reused only '
              'for matching observed inputs in that replay. Slot storage counts incremental retained '
              'feature vectors beyond the shared Global records. Integer references, selected tick indices, '
              'heads, audit caches and temporary fit arrays are excluded. Finite calibration does not '
              'guarantee a future FPR ceiling.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    worker() if '--worker' in sys.argv else launch()

