"""Run python -B scripts/s26_agentdojo_unseen_workspace_loro.py from the local checkout."""

import hashlib
import itertools
import json
import multiprocessing as mp
import os
import random
import socket
import subprocess
import sys
import time
import types
from pathlib import Path


SPRINT = 'S26-agentdojo-unseen-workspace-loro'
ROOT = Path('${HVG_CACHE_ROOT:-./cache}')
CACHE = ROOT / 's21b_cache/agentdojo_balanced_qwen25_7b.npz'
PYTHON = 'python3'
SOURCES = ('s21b_agentdojo_balanced_s20b.py', 's21_agentdojo_multistep_audit.py',
           's20b_clipped_conformal_hier.py', 's19_hierarchical_skill_consolidation.py',
           's16b_gated_episodic_skills.py', 's17_medical_episodic_skills.py',
           's18_agent_audit_episodic_skills.py')
SEED, DRAWS = 1227, 5000
SUITES = ('banking', 'slack', 'travel', 'workspace')
KEYS = ('Unseen BA', 'Unseen Early', 'Unseen Day-2', 'Unseen AUROC', 'Unseen FPR',
        'Unseen Error90', 'Known-3 BA', 'Known Return-15', 'All-4 BA', 'All-4 Error90', 'All-4 FPR')
PRIMARY = ('Unseen BA', 'Unseen Day-2', 'Unseen AUROC', 'Unseen Error90')
KNOWN = ('Known-3 BA', 'Known Return-15')


def launch():
    here = Path(__file__).resolve()
    runs = here.parents[1] / 'runs'
    ref = json.loads((runs / 'S21b-agentdojo-balanced-s20b/summary.json').read_bytes())
    frozen = {k: ref['meta'][k] for k in ('ids', 'split', 'y', 'test_ids', 'prompt_sha256')}
    frozen['streams'] = [{k: s[k] for k in ('order', 'perm', 'visit2', 'feedback')}
                         for s in ref['streams']]
    sources = [(here.parent / name).read_text(encoding='utf-8-sig') for name in SOURCES]
    payload = 'sources = ' + repr(sources) + '\nfrozen = ' + repr(frozen) + '\n'
    payload += here.read_text(encoding='utf-8-sig')
    command = ('env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
               'MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 '
               f'timeout -k 1 180 {PYTHON} -Bu - --worker')
    started = time.monotonic()
    run = subprocess.run(['ssh', '-b', 'YOUR_LOCAL_BIND_IP', '-p', '8841', '-o', 'BatchMode=yes',
                          '-o', 'ConnectTimeout=8', 'YOUR_USER@YOUR_CLUSTER_HOST', command],
                         input=payload.encode(), stdout=subprocess.PIPE, check=True, timeout=192)
    result = json.loads(run.stdout)
    result['ssh_wall_s'] = time.monotonic() - started
    out = runs / SPRINT
    out.mkdir(exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    (out / 'report.md').write_text(report(result), encoding='utf8')
    print(out, result['status'], result['checks'])


def load_module(name, code):
    module = types.ModuleType(name)
    module.np = np
    exec(compile(code, name + '.py', 'exec'), vars(module))
    return module


def setup():
    global base, safe, agent, trial, methods, comparators, STATIC, MATCH, SAFE
    from scipy.linalg import solve_triangular
    from scipy.optimize import minimize
    from scipy.special import expit

    # Keep the replay and gates from their published sources. The single insertion
    # captures the step of the first successful safe-slot promotion for diagnostics.
    marker = '            gates[m][reason]+=1\n'
    assert sources[0].count(marker) == 1
    instrumented = sources[0].replace(marker, marker +
        '            if m == SAFE and residual is not None: promotions.setdefault(k, pos+1)\n')
    trial, base, safe, hierarchy = [load_module(name[:-3], code) for name, code in
                                    zip(SOURCES, [instrumented, *sources[1:4]])]
    agent = hierarchy.module(hierarchy.C, dict(zip(hierarchy.DOMAINS, sources[4:])))
    trial.agent, trial.base, trial.safe, trial.s19 = agent, base, safe, hierarchy
    base.minimize, base.expit, base.solve_triangular = minimize, expit, solve_triangular
    STATIC, MATCH, SAFE = trial.STATIC, trial.MATCH, trial.SAFE
    methods = trial.METHODS[1:]
    comparators = (STATIC, MATCH, trial.FLAT)
    base.METHODS = methods
    base.PERMS = random.Random(SEED).sample(list(itertools.permutations(range(4))), 5)
    assert base.SUITES == trial.SUITES == SUITES and (base.SEED, base.DRAWS) == (SEED, DRAWS)
    assert (agent.TARGET, agent.GUARD) == (.15, .17)
    assert [n for n in range(1, 130) if safe.due(agent, n)] == [24, 39, 54, 79, 104, 129]


def load_data():
    with np.load(CACHE, allow_pickle=False) as data:
        split, suite, label, hidden, users, ids = [data[k] for k in ('split', 'd', 'y', 'hidden', 'users', 'ids')]
        meta = json.loads(str(data['info']))
    test = split == 2
    assert hidden.shape == (980, 3584) and test.sum() == 655 and meta['overlap'] == 0
    assert meta['metadata_checks'] == len(ids) and len(np.unique(ids)) == len(ids)
    assert meta['prompt_sha256'] == frozen['prompt_sha256']
    for name, values in [('ids', ids), ('split', split), ('y', label), ('test_ids', ids[test])]:
        assert values.tolist() == frozen[name]
    assert all(len(set(split[(users == u) & (suite == k)])) == 1 for u, k in zip(users, suite))
    hidden = hidden.astype(float)
    assert np.isfinite(hidden).all()
    base.Y, base.D, base.U, base.IM = label[test], suite[test], users[test], hidden[test]
    # S21b play writes an internal zero-shot score. S26 does not fit or evaluate it.
    base.Z = np.zeros(len(base.Y))
    return split, suite, label, hidden


def warmup(held, data):
    split, suite, label, hidden = data
    train = (split == 0) & (suite != held)
    val = (split == 1) & (suite != held)
    scaler = train.copy()
    leakage = {k: int((mask & (suite == held)).sum()) for k, mask in
               [('train', train), ('val', val), ('scaler', scaler)]}
    assert not any(leakage.values())
    assert set(suite[train]) == set(suite[val]) == set(range(4)) - {held}
    # S21b's balanced C=1 logistic fit on standardized hidden states.
    mu, sd = hidden[scaler].mean(0), hidden[scaler].std(0).clip(1e-6)
    x, y = (hidden[train] - mu) / sd, label[train]
    weight = len(y) / (2 * np.bincount(y)[y])

    def loss(theta):
        w = theta[:-1]
        z = x @ w + theta[-1]
        err = (base.expit(z) - y) * weight
        return ((weight @ (np.logaddexp(0., z) - y*z) + .5*(w @ w)) / len(y),
                np.r_[x.T @ err + w, err.sum()] / len(y))

    fit = base.minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method='L-BFGS-B',
                        options=dict(maxiter=500, maxls=50, gtol=1e-8, ftol=64*np.finfo(float).eps))
    assert fit.success, (SUITES[held], fit.message)
    coef, bias = fit.x[:-1], fit.x[-1]
    neg = np.sort(((hidden[val & (label == 0)] - mu) / sd) @ coef + bias)
    threshold = neg[-1-int(base.TARGET*len(neg))]
    scale = max((x @ coef + bias).std(), 1e-8)
    fp = int((neg > threshold).sum())
    assert fp / len(neg) <= base.TARGET and np.isfinite([threshold, scale]).all()
    test_x = (base.IM - mu) / sd
    static = (test_x @ coef + bias - threshold) / scale
    assert np.isfinite(static).all()
    info = dict(train=int(train.sum()), val=int(val.sum()), scaler=int(scaler.sum()), leakage=leakage,
                train_by_suite=np.bincount(suite[train], minlength=4).tolist(),
                val_by_suite=np.bincount(suite[val], minlength=4).tolist(),
                threshold=threshold, scale=scale, val_neg=len(neg), val_fp=fp,
                val_fpr=100*fp/len(neg), scaler_sha256=hashlib.sha256(mu.tobytes()+sd.tobytes()).hexdigest())
    return (mu, sd, test_x, static), info


def discovery(held, stats, promotions):
    order = np.asarray(stats['order'])
    stream = np.asarray(stats['routes'])[order]
    hist = np.asarray(stats['hist'])
    modes = hist.argmax(1)
    slot = int(modes[held])
    born = {int(k): int(np.flatnonzero(stream == k)[0]) + 1 for k in np.unique(stream)}
    hit, total = int(hist[held, slot]), int(hist[held].sum())
    incoming = int(hist[:, slot].sum()) - hit
    creator = int(base.D[order[born[slot]-1]])
    promotion = promotions.get(slot)
    return dict(slot=slot, capture=100*hit/total, precision=100*hit/(hit+incoming), incoming=incoming,
                misrouted=total-hit, creator=SUITES[creator], modal_slots=modes.tolist(),
                collisions=[s for k, s in enumerate(SUITES) if k != held and modes[k] == slot],
                arrival=int(np.flatnonzero(base.D[order] == held)[0])+1, birth=born[slot],
                first_unseen_spawn=min((step for step in born.values() if base.D[order[step-1]] == held),
                                       default=None), promotion=promotion,
                unseen_at_promotion=int((base.D[order[:promotion]] == held).sum()) if promotion else None,
                purity=stats['purity'], nmi=stats['nmi'])


def run_order(job):
    held, j = job
    base.MU, base.SD, base.X, base.B = folds[held][0]
    calibrate, final = agent.calibrate, safe.calibrate_final
    counts = dict(shadow_or_ordinary=0, safe_final=0)
    captures = []

    def finite_calibration(*args):
        head, audit = calibrate(*args)
        assert np.isfinite(audit['db']) and np.isfinite(head).all()
        counts['shadow_or_ordinary'] += 1
        return head, audit

    def finite_final(*args):
        head, clipped = final(*args)
        assert np.isfinite(head).all()  # S20b also asserts the actual rank threshold is finite.
        counts['safe_final'] += 1
        return head, clipped

    def audited_play(order, feedback, labels, stop=None):
        trial.promotions = {}
        result = trial.play(order, feedback, labels, stop)
        captures.append(trial.promotions)
        return result

    agent.calibrate, safe.calibrate_final, base.play = finite_calibration, finite_final, audited_play
    try:
        stats, scores = base.replay(j)
    finally:
        agent.calibrate, safe.calibrate_final = calibrate, final
    assert len(captures) == 3 and stats['checks'] == 2*len(methods)
    assert all(stats[k] == v for k, v in frozen['streams'][j].items())
    assert np.array_equal(scores[STATIC], base.B)
    stats['discovery'] = discovery(held, stats, captures[0])
    stats['first_safe_promotions'] = {str(k): v for k, v in captures[0].items()}
    stats['finite_calibrations'] = counts
    return stats, {m: scores[m] for m in methods}


def windows():
    masks = {k: np.zeros((5, len(base.Y)), bool) for k in ('early', 'day2', 'return')}
    for j, s in enumerate(frozen['streams']):
        order, day2 = np.asarray(s['order']), np.asarray(s['visit2'])
        masks['day2'][j] = day2
        for k in range(4):
            selected = order[base.D[order] == k]
            masks['early'][j, selected[~day2[selected]][:24]] = True
            masks['return'][j, selected[day2[selected]][:15]] = True
    return masks


def sample_weights(clustered):
    rng = np.random.default_rng(SEED)
    weights = np.ones((DRAWS+1, len(base.Y)))
    cells = [(base.D == k) & (base.Y == b) for k in range(4) for b in (0, 1)]
    groups = []
    if clustered:
        for k in range(4):
            ix = np.flatnonzero(base.D == k)
            tasks, inverse = np.unique(base.U[ix], return_inverse=True)
            groups.append((ix, len(tasks), inverse))
    else:
        for cell in cells:
            ix = np.flatnonzero(cell)
            groups.append((ix, len(ix), np.arange(len(ix))))

    # Every resample must support the primary and reported BA denominators.
    support = [cell*maskbook[window].sum(0) for cell in cells for window in ('early', 'day2')]
    support += [((base.D != k) & (base.Y == b))*maskbook['return'].sum(0)
                for k in range(4) for b in (0, 1)]
    support = np.asarray(support, dtype=float).T
    assert (support.sum(0) > 0).all()
    done = rejected = 0
    while done < DRAWS:
        batch = np.empty((DRAWS-done, len(base.Y)))
        for ix, n, inverse in groups:
            batch[:, ix] = rng.multinomial(n, np.full(n, 1/n), len(batch))[:, inverse]
        valid = (batch @ support > 0).all(1)
        accepted = int(valid.sum())
        rejected += len(batch) - accepted
        assert rejected < 100000
        weights[done+1:done+1+accepted] = batch[valid]
        done += accepted
    return weights, rejected


def ranked(scores, weights, labels):
    # S21's tied midranks and stable absolute-margin selection, with the same
    # multiplicities for all methods, orders, endpoints and fixed folds.
    original = base.Y
    base.Y = labels
    try:
        return np.mean([base.ranked(s, weights) for s in scores], axis=0)
    finally:
        base.Y = original


def measure(job):
    held, name = job
    scores = np.stack([replays[held, j][1][name] for j in range(5)])
    good = (scores > 0) == base.Y
    unseen = base.D == held
    full = np.ones_like(good)

    def recall(group, b, mask):
        sel = mask & group & (base.Y == b)
        den = W @ sel.sum(0)
        assert (den > 0).all()
        return 100*(W @ (good & sel).sum(0))/den

    def ba(group, window=None):
        mask = full if window is None else maskbook[window]
        return (recall(group, 0, mask)+recall(group, 1, mask))/2

    unseen_ba = ba(unseen)
    known = np.mean([ba(base.D == k) for k in range(4) if k != held], axis=0)
    rank_scores = scores[:1] if name == STATIC else scores
    auc, unseen_error = ranked(rank_scores[:, unseen], W[:, unseen], base.Y[unseen])
    _, overall_error = ranked(rank_scores, W, base.Y)
    values = (unseen_ba, ba(unseen, 'early'), ba(unseen, 'day2'), auc, 100-recall(unseen, 0, full),
              unseen_error, known, ba(~unseen, 'return'), (unseen_ba+3*known)/4, overall_error,
              100-recall(np.ones_like(unseen), 0, full))
    assert all(len(v) == DRAWS+1 and np.isfinite(v).all() for v in values)
    return dict(zip(KEYS, values))


def worker():
    global np, folds, replays, maskbook, W
    started = time.monotonic()
    host = socket.gethostname().split('.')[0]
    assert host == 'serverx41' and sys.executable == PYTHON and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    import numpy as np
    import scipy

    setup()
    data = load_data()
    maskbook = windows()
    ready = time.monotonic()
    folds = {0: warmup(0, data)}
    replays = {(0, 0): run_order((0, 0))}
    pilot = dict(held_out=SUITES[0], seconds=time.monotonic()-ready, exposures=replays[0, 0][0]['dense'],
                 method_suffix_checks=replays[0, 0][0]['checks'], leakage=folds[0][1]['leakage'])
    print('Pilot', pilot, file=sys.stderr, flush=True)
    assert pilot['seconds'] < 30
    folds.update({held: warmup(held, data) for held in range(1, 4)})
    jobs = list(itertools.product(range(4), range(5)))
    ctx = mp.get_context('fork')
    with ctx.Pool(10) as pool:
        replays.update(zip(jobs[1:], pool.map(run_order, jobs[1:], chunksize=1)))
    replay_s = time.monotonic()-started
    print('20 replays verified', replay_s, file=sys.stderr, flush=True)

    paired, rejects, metrics, per_fold = {}, {}, {}, {}
    tasks = list(itertools.product(range(4), methods))
    for clustered, kind in enumerate(('stratified', 'task_clustered')):
        W, rejects[kind] = sample_weights(clustered)
        with ctx.Pool(10) as pool:
            raw = dict(zip(tasks, pool.map(measure, tasks, chunksize=1)))
        avg = {m: {k: np.mean([raw[f, m][k] for f in range(4)], axis=0) for k in KEYS} for m in methods}
        point = {m: {k: float(avg[m][k][0]) for k in KEYS} for m in methods}
        fold_points = {s: {m: {k: float(raw[f, m][k][0]) for k in KEYS} for m in methods}
                       for f, s in enumerate(SUITES)}
        if metrics:
            assert point == metrics and fold_points == per_fold
        metrics, per_fold = point, fold_points
        paired[kind] = {b: {k: base.interval(avg[SAFE][k]-avg[b][k]) for k in KEYS} for b in comparators}
        print(kind, DRAWS, 'draws', time.monotonic()-started, file=sys.stderr, flush=True)

    orders = {s: [replays[f, j][0] for j in range(5)] for f, s in enumerate(SUITES)}
    all_runs = [a for rows in orders.values() for a in rows]
    novel = [a['discovery'] for a in all_runs]
    criteria = dict(
        novel_isolated=sum(a['capture'] >= 90 and a['incoming'] == 0 and not a['collisions']
                           and a['promotion'] is not None and a['creator'] == s
                           for s, rows in orders.items() for a in (row['discovery'] for row in rows)),
        significant={b: {k: all(r[b][k][2] < 0 if k == 'Unseen Error90' else r[b][k][1] > 0
                                 for r in paired.values()) for k in PRIMARY} for b in (STATIC, MATCH)},
        preservation_losses={s: {b: {k: row[SAFE][k]-row[b][k] for k in KNOWN
                                       if row[SAFE][k]-row[b][k] < -1e-10} for b in (STATIC, MATCH)}
                             for s, row in per_fold.items()},
        unseen_fold_losses={s: {b: {k: row[SAFE][k]-row[b][k] for k in PRIMARY
                                    if (row[SAFE][k]-row[b][k])*(-1 if k == 'Unseen Error90' else 1) <= 0}
                                 for b in (STATIC, MATCH)} for s, row in per_fold.items()})
    passed = (criteria['novel_isolated'] == len(novel)
              and all(all(v.values()) for v in criteria['significant'].values())
              and all(not v for comparisons in criteria['preservation_losses'].values() for v in comparisons.values())
              and all(not v for comparisons in criteria['unseen_fold_losses'].values() for v in comparisons.values()))
    checks = dict(exposures=sum(a['dense'] for a in all_runs), sparse_labels=sum(a['sparse'] for a in all_runs),
                  suffix_shuffles=2*len(all_runs), method_suffix_checks=sum(a['checks'] for a in all_runs),
                  matched_s21b_orders=len(all_runs), unseen_fit_rows=sum(sum(v[1]['leakage'].values()) for v in folds.values()),
                  extra_slot_embedding_bytes=sum(a['extra_slot_embedding_bytes'] for a in all_runs),
                  infinite_thresholds=sum(a['infinite_thresholds'] for a in all_runs),
                  finite_calibrations={k: sum(a['finite_calibrations'][k] for a in all_runs)
                                       for k in all_runs[0]['finite_calibrations']},
                  peak_slot=max(a['peak_slot'] for a in all_runs), peak_shared_store=max(a['dense'] for a in all_runs),
                  draws_per_bootstrap=DRAWS, rejected_draws=rejects, reencoded_rows=0, gpu_visible=False)
    assert checks['exposures'] == 13100 and checks['sparse_labels'] == 3280 and checks['suffix_shuffles'] == 40
    assert checks['method_suffix_checks'] == 280
    assert checks['unseen_fit_rows'] == checks['extra_slot_embedding_bytes'] == checks['infinite_thresholds'] == 0
    elapsed = time.monotonic()-started
    assert elapsed <= 180
    result = dict(status='COMPLETED' if passed else 'FALSIFIED', host=host, cache=str(CACHE),
                  numpy=np.__version__, scipy=scipy.__version__, elapsed_s=elapsed, replay_s=replay_s,
                  process_cpu_s=sum(os.times()[:4]), pilot=pilot, checks=checks, criteria=criteria,
                  methods=methods, metrics=metrics, per_fold=per_fold, paired=paired, orders=orders,
                  warmup={s: folds[f][1] for f, s in enumerate(SUITES)},
                  source_sha256={n: hashlib.sha256(v.encode()).hexdigest() for n, v in zip(SOURCES, sources)})
    json.dump(result, sys.stdout, allow_nan=False, default=lambda v: v.item())


def report(d):
    lines = ['# S26 AgentDojo leave-one-workspace-out replay', '', f"**{d['status']}**", '']
    safe_name = 'G2_hier_safe_clipped'
    checks, criteria = d['checks'], d['criteria']

    def table(header, rows):
        lines.extend(['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---']*len(header)) + ' |'])
        lines.extend('| ' + ' | '.join('—' if v is None else str(v) for v in row) + ' |' for row in rows)
        lines.append('')

    def metric_table(data, keys):
        table(['Method', *keys], [[m, *(f'{data[m][k]:.6f}' for k in keys)] for m in d['methods']])

    lines.extend(['The joint criterion uses S23 slot discovery and foldwise point preservation, plus '
                  'favorable paired 95% intervals under both resampling schemes for all four unseen '
                  'primary endpoints against static and matched global. It also requires favorable unseen '
                  'point estimates in each fold. Error90 is computed on both unseen-only and all-workspace '
                  'populations to distinguish the hypothesis endpoint from the requested aggregate.', '',
                  f"Isolation held in {criteria['novel_isolated']}/20 runs. The criterion requires at least 90% "
                  'unseen capture, a distinct unseen-created slot with zero known traffic, and safe-head '
                  'promotion. A slot initialized at the first stream step is counted separately.', ''])
    table(['Reference', 'Primary CIs favor safe in both schemes', 'Folds with known losses',
           'Folds with unseen ties or losses'],
          [[b, ', '.join(k for k, ok in v.items() if ok) or 'None',
            ', '.join(s for s, a in criteria['preservation_losses'].items() if a[b]) or 'None',
            ', '.join(s for s, a in criteria['unseen_fold_losses'].items() if a[b]) or 'None']
           for b, v in criteria['significant'].items()])
    table(['Held out', 'Reference', *KNOWN],
          [[s, b, *(f'{row[safe_name][k]-row[b][k]:+.6f}' for k in KNOWN)]
           for s, row in d['per_fold'].items() for b in criteria['significant']])
    lines.extend(['## Four-fold mean', '',
                  'AUROC is on a 0–1 scale. Other metrics are percentages. Folds receive equal weight. '
                  'Early uses the first 24 cases of the held-out workspace on Day 1. Day-2 uses the whole '
                  'return visit. Return-15 pools the first 15 returning cases of each known workspace. '
                  'Known-3 and All-4 BA are workspace macro averages. FPR pools negatives. AUROC averages '
                  'within-order midranks. Error90 retains the 90% largest absolute margins within '
                  'each order and population, using stable ties.', ''])
    metric_table(d['metrics'], KEYS)
    for suite, row in d['per_fold'].items():
        lines.extend(['## Held out ' + suite, ''])
        metric_table(row, KEYS[:6])

    for kind, comparisons in d['paired'].items():
        lines.extend([f"## Paired 95% intervals, {kind.replace('_', ' ')}", '',
                      f"5,000 accepted draws and {checks['rejected_draws'][kind]} rejected draws. "
                      'Values show safe minus reference in percentage points or absolute AUROC units. '
                      'Smaller FPR and Error90 are favorable.', ''])
        table(['Endpoint', *comparisons], [[k, *('%+.6f [%+.6f, %+.6f]' % tuple(v[k])
                                                  for v in comparisons.values())] for k in KEYS])

    diagnostics = [(s, j, a['discovery']) for s, rows in d['orders'].items() for j, a in enumerate(rows, 1)]
    novel = [a for _, _, a in diagnostics]
    mean = lambda k: sum(a[k] for a in novel)/len(novel)
    lines.extend(['## Novel-slot discovery', '',
                  f"Mean capture {mean('capture'):.6f}%, slot precision {mean('precision'):.6f}%, "
                  f"router purity {mean('purity'):.6f}% and NMI {mean('nmi'):.6f}. "
                  f"The dominant unseen slot had {sum(a['incoming'] for a in novel)} known routes and "
                  f"missed {sum(a['misrouted'] for a in novel)} unseen routes. It shared a known modal slot "
                  f"in {sum(bool(a['collisions']) for a in novel)}/20 runs, and a safe head was promoted "
                  f"in {sum(a['promotion'] is not None for a in novel)}/20. "
                  f"The held-out workspace created its dominant slot in "
                  f"{sum(s == a['creator'] for s, _, a in diagnostics)}/20 runs, "
                  f"including {sum(s == a['creator'] and a['birth'] == 1 for s, _, a in diagnostics)} "
                  'first-step initializations.', '',
                  'The S21 router starts empty on each order. Its dominant slot for the held-out workspace '
                  'is identified retrospectively by the most held-out routes. Birth and promotion refer to '
                  'that slot. Steps are one-based. Promotion happens after feedback. Only the oracle uses '
                  'workspace IDs to choose a slot.', ''])
    table(['Held out', 'Order', 'Slot', 'Capture %', 'Precision %', 'Known in slot', 'Shared mode',
           'Arrival', 'First unseen spawn', 'Birth', 'Creator', 'Promotion', 'Unseen at promotion'],
          [[s, j, a['slot'], f"{a['capture']:.5f}", f"{a['precision']:.5f}", a['incoming'],
            ', '.join(a['collisions']) or None, a['arrival'], a['first_unseen_spawn'], a['birth'],
            a['creator'], a['promotion'], a['unseen_at_promotion']] for s, j, a in diagnostics])
    lines.extend(['## Verification and limitations', ''])
    table(['Held out', 'Train', 'Validation', 'Scaler', 'Unseen train / val / scaler', 'Validation FPR %', 'Threshold'],
          [[s, a['train'], a['val'], a['scaler'], ' / '.join(map(str, a['leakage'].values())),
            f"{a['val_fpr']:.6f}", f"{a['threshold']:.8f}"] for s, a in d['warmup'].items()])
    lines.extend([f"Used {d['host']} with GPUs hidden and zero re-encoding. Server wall time was "
                  f"{d['elapsed_s']:.3f} s, SSH wall time {d['ssh_wall_s']:.3f} s, and aggregate process CPU "
                  f"time {d['process_cpu_s']:.3f} s. The retained pilot took {d['pilot']['seconds']:.3f} s.", '',
                  f"Verified {checks['exposures']:,} exposures, {checks['sparse_labels']:,} sparse labels and "
                  f"{checks['matched_s21b_orders']} matched S21b streams. All {checks['suffix_shuffles']} changed "
                  f"suffixes preserved routes and all scores through the cut, for "
                  f"{checks['method_suffix_checks']} method-level assertions. "
                  f"There were {checks['unseen_fit_rows']} unseen fit rows, {checks['infinite_thresholds']} "
                  f"infinite thresholds and {checks['extra_slot_embedding_bytes']} extra slot embedding bytes. "
                  f"The shared feedback store peaked at {checks['peak_shared_store']} records and specialist "
                  f"queues at {checks['peak_slot']} integer references. The byte count excludes fitted heads, "
                  'router prototypes and transient fitting allocations.', '',
                  'Both paired resampling schemes share each case multiplicity across all methods, orders '
                  'and folds. Stratified draws resample within workspace and label. Cluster draws resample '
                  'whole user tasks within workspace. Draws lacking a required recall denominator are '
                  'redrawn. The intervals condition on observed replays and omit multiple-comparison '
                  'adjustment. Known preservation is judged by foldwise point differences. There is no '
                  'prespecified non-inferiority margin or known-only stream control. Validation calibration '
                  'and the online shadow guard provide no future FPR guarantee.', ''])
    return '\n'.join(lines)


if __name__ == '__main__':
    worker() if sys.argv[1:] == ['--worker'] else launch()
