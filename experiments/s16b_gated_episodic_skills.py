"""S16b. Run python -B scripts/s16b_gated_episodic_skills.py [--pilot].

The launcher streams code and reference data to serverx50. Only local results are written.
"""
import multiprocessing
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import time
import types
from collections import Counter, defaultdict, deque, namedtuple
from pathlib import Path

HERE = Path(__file__).resolve()
GATE = "${HVG_CACHE_ROOT:-./cache}"
PYTHON = "python3"
HOST = "serverx50"
CODES = ("G0", "G1", "G2", "G2t", "G3", "G4")
METHODS = ("static_deploy", "global_gated", "gated_skill_auto", "gated_skill_auto_rho45",
           "gated_skill_sparse25", "gated_skill_oracle")
PAIRS = (("G2", "G0"), ("G2t", "G0"), ("G2", "G1"), ("G2t", "G1"), ("G3", "G0"), ("G4", "G0"))
WINDOWS = ("visit1_early", "visit1_late", "visit2", "return15")
PRIMARY = ("macro", "pooled", "visit2")
LAM_W, LAM_B, CAP = 10., .5, 400
N_MIN, MIN_CLASS = 24, 6
GAMMAS, MARGIN = (0., .5, 1.), .005
TARGET, GUARD, PENALTY = .10, .12, .5
ANCHOR_NEG = 10  # one expected FP at the target rate
MILESTONES = (N_MIN, 35, 50, 75, 100, 150, 200, 300)
STEP = 100
CLOCK = time.perf_counter_ns


def launch(pilot):
    root = HERE.parents[1]
    payload = {}
    if not pilot:
        labels = {}
        for fname in ("targets", "sw_targets"):
            with (root / (fname + ".jsonl")).open(encoding="utf8") as f:
                for r in map(json.loads, f):
                    if r["lang"] in ("sw", "zh") or r.get("split") == "fresh":
                        labels[r["id"]] = (r["group"], r["positive"], r["br"])
        assert len(labels) == 1840
        ref = json.loads((root / "runs/S08-clean-skill-router/summary.json").read_text(encoding="utf8"))
        archived = {}
        for scene in ref["checks"]["static"]:
            with (root / f"english_{scene}.jsonl").open(encoding="utf8") as f:
                archived[scene] = {r["id"]: (r["joint"], r["acoustic"]) for r in map(json.loads, f)}
        archive = (root / "runs/S16-episodic-skill-consolidation/summary.json").read_bytes()
        payload = dict(s16=json.loads(archive), archive_sha256=hashlib.sha256(archive).hexdigest(),
                       labels=labels, archived=archived, ref=ref,
                       library=HERE.with_name("s08_clean_router_skill.py").read_text(encoding="utf8"))
    ssh = ["ssh", "-b", "YOUR_LOCAL_BIND_IP", "-p", "8850", "-o", "BatchMode=yes",
           "-o", "ConnectTimeout=8", "YOUR_USER@YOUR_CLUSTER_HOST"]
    cmd = (f'test "$(hostname -s)" = {HOST} && cd {GATE} && '
           "export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "
           "MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 && "
           f"timeout {75 if pilot else 455}s {PYTHON} -B -u -c "
           "'__file__=input();exec(bytes.fromhex(input()))' --worker")
    body = f"{GATE}/{HERE.name}\n{HERE.read_bytes().hex()}\n".encode() + json.dumps(payload).encode()
    result = json.loads(subprocess.check_output(ssh + [cmd], input=body, timeout=90 if pilot else 475))
    if pilot:
        print(result)
        return
    d = result["summary"]
    assert d["host"] == HOST and d["checks"]["future_shuffle"] and len(d["methods"]) == 6
    assert d["checks"]["max_static_logit_error"] == d["checks"]["max_s16_static_error"] == 0
    out = root / "runs/S16b-gated-episodic-skills"
    out.mkdir(parents=True, exist_ok=True)
    for name, content in (("summary.json", json.dumps(d, indent=2, allow_nan=False)+"\n"),
                          ("report.md", result["report"])):
        path = out / name
        path.write_bytes(content.encode("utf8"))
        assert path.read_bytes() == content.encode("utf8")
        print(path, path.stat().st_size)


def consolidate(records):
    # X = L Q with orthonormal rows of Q. The optimum has no component
    # outside row(X), so optimize v=Q dw with exactly the same Euclidean penalty.
    # The offsets are frozen deploy logits minus its decision threshold.
    samples = [sample for record in records for sample in record]
    if not samples:
        return None, {}
    x, offset, y = zip(*samples)
    y = np.asarray(y, dtype="d")
    n1 = int(y.sum())
    if n1 in (0, len(y)):  # balanced objective requires both classes
        return None, {}
    x, offset = np.asarray(x, dtype="d"), np.asarray(offset, dtype="d")
    weight = np.where(y > 0, .5/n1, .5/(len(y)-n1))
    try:
        design = np.linalg.cholesky(x @ x.T)
        if design.diagonal().min() < 1e-5 * design.diagonal().max():
            design = x
    except np.linalg.LinAlgError:
        design = x  # rank deficient: solve the full primal without adding jitter

    def objective(theta):
        w = theta[1:]
        z = offset + theta[0] + design @ w
        err = weight * (expit(z) - y)
        grad = np.empty_like(theta)
        grad[0] = err.sum() + LAM_B*theta[0]
        grad[1:] = err @ design + LAM_W*w
        return float(weight @ (np.logaddexp(0., z) - y*z) + .5*LAM_W*(w @ w)
                     + .5*LAM_B*theta[0]**2), grad

    opt = minimize(objective, np.zeros(design.shape[1]+1), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=500, gtol=1e-6, ftol=1e-12, maxcor=10))
    head = opt.x
    if design is not x:
        alpha = solve_triangular(design.T, opt.x[1:], lower=False)
        head = np.r_[opt.x[0], alpha @ x]
    design = x
    value, grad = objective(head)
    g = float(np.max(np.abs(grad)))
    assert abs(value-opt.fun) < 1e-7 and opt.success and g < 1e-4, (opt.message, g)
    return head, dict(ticks=len(y), positives=n1, iterations=opt.nit, grad_inf=g,
                      norm=float(np.linalg.norm(head[1:])), db=float(head[0]))


def pilot_fit():
    rng = np.random.default_rng(1227)
    records = [[(rng.standard_normal(4000), rng.normal(), i % 2)] for i in range(CAP)]
    out = {}
    for n in (N_MIN, CAP):
        start = CLOCK()
        _, info = consolidate(records[:n])
        out[n] = dict(info, ms=(CLOCK()-start)/1e6)
    out["gate"] = pilot_gate()
    return out


def load_s08(payload):
    global s08
    import gate
    import fit_heads
    import signals
    import other_collect
    s08 = types.ModuleType("s08_library")
    s08.__file__ = str(HERE.with_name("s08_clean_router_skill.py"))
    exec(compile(payload["library"], s08.__file__, "exec"), vars(s08))
    s08.np, s08.gate, s08.fit, s08.sig, s08.other = np, gate, fit_heads, signals, other_collect
    # Only the bootstrap uses these three lists. The router is S08's original R1.
    s08.CODES, s08.METHODS, s08.PAIRS = CODES, METHODS, PAIRS
    assert s08.CONFIG == payload["ref"]["settings"]
    data, threshold, checks = s08.prepare(payload["labels"], payload["archived"])
    assert checks["weight_sha"] == payload["ref"]["checks"]["weight_sha"]
    th, sigma = threshold["deploy_joint"], checks["sigma"]["deploy_joint"]
    for scene, tag in zip(s08.SCENES, s08.REFERENCES):
        logs = signals.rows(s08.runpath(tag) / f"deploy_{scene}.jsonl")
        for i, (row, log) in enumerate(zip(data[scene], logs)):
            _, group, obs, t, label = row
            # S08 already checked every cached logit against gate.score, bit for bit.
            margin = np.asarray(log["joint"], dtype="d") - th
            assert np.array_equal(margin / sigma, obs[0][:, 0])
            mu, scale = obs[6:]
            inv_sd = scale.astype("d").copy()
            inv_sd[:160] *= np.sqrt(160)/.5
            inv_sd[160:] *= np.sqrt(3840)
            x = (np.column_stack((obs[5], obs[4])) - mu) * inv_sd
            assert x.shape == (len(t), 4000) and np.isfinite(x).all()
            data[scene][i] = scene, group, (obs, x, margin), t, label
    return data, th, checks


def supervise(features, head, tick, times, label, event):
    # Only called after the completed utterance's feedback is delivered.
    obs, x, base = features
    active = obs[1]
    positive, br = label
    record = []
    if event in ("fp", "early"):
        record.append((x[tick], base[tick], 0))
    if positive or event == "tn":
        mask = active
        if positive:
            lag = times - (br or 0.)
            mask = active & (lag >= -1e-5) & (lag <= 2.000001)
        ids = np.flatnonzero(mask)
        if len(ids):
            scores = base[ids]
            if head is not None:
                scores = scores + head[0] + x[ids] @ head[1:]
            j = ids[int(scores.argmax())]
            record.append((x[j], base[j], int(positive)))
    return record


Turn = namedtuple("Turn", "features times label record")


def crossing(features, head):
    obs, x, base = features
    for j, active in enumerate(obs[1]):
        if active:
            score = base[j]
            if head is not None:
                score = (score + x[j] @ head[1:]) + head[0]
            if score > 0:
                return j
    return -1


def calibrate(turns, residual, gamma):
    # The order statistic caps FP on completed negatives, not on future turns.
    # Inactive negatives count in the denominator and cannot fire.
    head = gamma * residual
    maxima = []
    for turn in turns:
        if turn.label[0]:
            continue
        obs, x, base = turn.features
        maxima.append(max((base[j] + (x[j] @ head[1:]) for j in np.flatnonzero(obs[1])),
                          default=-np.inf))
    n = len(maxima)
    allowed = int(TARGET*n)
    limit = -sorted(maxima, reverse=True)[allowed]
    # Never spend spare budget by loosening beyond the anchored fitted bias.
    head[0] = min(head[0]*n/(n+ANCHOR_NEG), limit)
    count = sum(m + head[0] > 0 for m in maxima)
    assert count <= allowed
    return head, dict(db=float(head[0]), negatives=n, fp=int(count))


def validate(turns, head):
    events = [s08.outcome(t.times, t.label, crossing(t.features, head)) for t in turns]
    q = s08.counts(events)
    fp = q["fp"]/q["neg"]
    ba = q["ba_pct"]/100
    return dict(ba=ba, fp=fp, risk_ba=ba-PENALTY*max(0., fp-GUARD))


def gate_head(turns):
    n = len(turns)
    pos = sum(bool(t.label[0]) for t in turns)
    audit = dict(retained=n, pos=pos, neg=n-pos, gamma=0.)
    if n < N_MIN or min(pos, n-pos) < MIN_CLASS:
        return None, dict(audit, reason="support")
    cut = 65*n//100
    train, val = turns[:cut], turns[cut:]
    audit.update(train_n=cut, val_n=n-cut)
    if any(len({bool(t.label[0]) for t in part}) < 2 for part in (train, val)):
        return None, dict(audit, reason="single_class_split")
    candidate, audit["train"] = consolidate([t.record for t in train])
    if candidate is None:
        return None, dict(audit, reason="missing_train_ticks")
    scores = []
    for gamma in GAMMAS:
        head, cal = calibrate(train, candidate, gamma) if gamma else (None, None)
        scores.append(dict(gamma=gamma, calibration=cal, **validate(val, head)))
    audit["scores"] = scores
    best = max(scores, key=lambda r: r["risk_ba"])
    if best["risk_ba"] < scores[0]["risk_ba"] + MARGIN:
        return None, dict(audit, reason="margin")
    gamma = best["gamma"]
    residual, audit["full"] = consolidate([t.record for t in turns])
    assert residual is not None
    head, audit["calibration"] = calibrate(turns, residual, gamma)
    return head, dict(audit, gamma=gamma, reason="promoted")


def pilot_gate():
    # Exercise support, chronology, the FP cap and refit on synthetic utterances.
    global s08
    s08 = types.SimpleNamespace()
    s08.outcome = lambda t, y, j: ("tp" if j >= 0 else "miss") if y[0] else ("fp" if j >= 0 else "tn")
    def counts(events):
        c = Counter(events)
        n = c["tn"] + c["fp"]
        return dict(neg=n, fp=c["fp"], ba_pct=50*(c["tp"]/(len(events)-n) + c["tn"]/n))
    s08.counts = counts
    turns = []
    for i in range(N_MIN):
        y = i % 2
        x = np.full((1, 4000), 2.*y-1)
        feat = ((None, np.array([True])), x, np.array([-.1]))
        turns.append(Turn(feat, np.array([0.]), (y, 0.), [(x[0], -.1, y)]))
    assert gate_head(turns[:-1])[1]["reason"] == "support"
    head, q = gate_head(turns)
    assert head is not None and q["gamma"] == .5 and q["calibration"]["fp"] == 0
    return q


class Memory:
    def __init__(self):
        self.buffer = deque(maxlen=CAP)
        self.head = None
        self.n = self.empty = 0
        self.fits = []

    def add(self, turn):
        self.n += 1
        self.buffer.append(turn)
        self.empty += int(not turn.record)
        if self.n not in MILESTONES and not (self.n > MILESTONES[-1] and self.n % STEP == 0):
            return
        start = CLOCK()
        self.head, info = gate_head(list(self.buffer))
        self.fits.append(dict(n=self.n, ms=(CLOCK()-start)/1e6, **info))


def play(rows, code, seed, shuffled=None):
    auto = code in ("G2", "G2t", "G3")
    s08.CONFIG["rho_centered"] = .45 if code == "G2t" else .25
    router = s08.Policy("R1") if auto else None
    slots = defaultdict(Memory)
    decisions, events = [], []
    for i, (scene, _, features, times, label) in enumerate(rows):
        obs = features[0]
        k = router.centered_route(obs) if auto else s08.SCENES.index(scene) if code == "G4" else 0
        memory = slots[k]
        tick = crossing(features, memory.head)
        decisions.append((k, tick))
        if shuffled is not None:
            label = shuffled[i]
        event = s08.outcome(times, label, tick)
        events.append(event)
        if auto:
            router.finish(obs, k, None)
        provide = code != "G0" and (code != "G3" or hashlib.sha256(f"{seed}/{i}".encode()).digest()[0] < 64)
        if provide:
            record = supervise(features, memory.head, tick, times, label, event)
            memory.add(Turn(features, times, label, record))
    return decisions, events, slots


def run_order(seed):
    rows = sum(s08.schedule(DATA, seed), [])
    original = next(s for s in S16["streams"] if s["seed"] == seed)
    stream = dict(seed=seed, blocks=original["blocks"], slots={})
    labels = [r[4] for r in rows]
    cut = len(rows)//2
    shuffled = labels[:cut] + random.Random(seed).sample(labels[cut:], len(rows)-cut)
    assert shuffled != labels
    events = {}
    for code, name in zip(CODES, METHODS):
        ds, es, slots = play(rows, code, seed)
        changed = play(rows, code, seed, shuffled)[0]
        route = [k for k, _ in ds]
        assert ds[:cut+1] == changed[:cut+1] and route == [k for k, _ in changed]
        if code == "G0":
            assert ds == changed
            for scene, expected in zip(s08.SCENES, s08.REF):
                c = s08.counts([e for r, e in zip(rows, es) if r[0] == scene])
                assert tuple(c[k] for k in s08.FIELDS) == expected
        if code == "G2":
            auto_routes = route
        if code == "G3":
            assert route == auto_routes
            assert sum(m.n for m in slots.values()) == sum(m["n"] for m in original["slots"][S16["methods"][3]])
        profiles = []
        for k, mem in sorted(slots.items()):
            seen = Counter(r[0] for r, slot in zip(rows, route) if slot == k)
            profiles.append(dict(slot=k, exposures=dict(seen), n=mem.n, empty=mem.empty, fits=mem.fits))
        if code in ("G2", "G3"):
            assert [(p["slot"], p["exposures"]) for p in profiles] == [
                (p["slot"], p["exposures"]) for p in original["slots"][S16["methods"][2]]]
        stream["slots"][name] = profiles
        events[name] = es
    print("Verified seed", seed, flush=True)
    return stream, events


def timings(streams, name):
    slots = [m for s in streams for m in s["slots"][name]]
    scheduled = [f for m in slots for f in m["fits"]]
    eligible = [f for f in scheduled if f["reason"] != "support"]
    ms = [f["ms"] for f in eligible]
    promoted = sum(f["gamma"] > 0 for f in eligible)
    return dict(feedback=sum(m["n"] for m in slots), scheduled=len(scheduled), eligible=len(eligible),
                reasons=dict(Counter(f["reason"] for f in scheduled)), promoted=promoted,
                selected=dict(Counter(str(f["gamma"]) for f in eligible)),
                promotion_pct=100*promoted/len(eligible) if eligible else None,
                mean_ms=float(np.mean(ms)) if ms else None, p95_ms=float(np.percentile(ms,95)) if ms else None)


def diagnostics(streams, name):
    orders = []
    for stream in streams:
        profiles = stream["slots"][name]
        counts = [[p["exposures"].get(s,0) for s in ("av_early","sw_history")] for p in profiles]
        hist = np.array([c for c in counts if sum(c)])
        assert hist.sum(0).tolist() == [173,111]
        joint = hist/hist.sum()
        u, v = joint.sum(1), joint.sum(0)
        nz = joint > 0
        mi = (joint[nz] * np.log(joint[nz]/np.outer(u,v)[nz])).sum()
        denom = -.5*(u @ np.log(u) + v @ np.log(v))
        orders.append(dict(seed=stream["seed"], **s08.diagnostics(profiles),
                           history_counts=hist.tolist(), history_purity_pct=float(100*joint.max(1).sum()),
                           history_nmi=float(mi/denom), separated=not bool(hist.all(axis=1).any()),
                           one_slot=len(hist)==1))
    averages = {k:float(np.mean([o[k] for o in orders])) for k in
                ("purity_pct","nmi","history_purity_pct","history_nmi")}
    return dict(orders=orders, means=averages, separated=sum(o["separated"] for o in orders),
                one_slot=sum(o["one_slot"] for o in orders))


def evaluate(data, ref, checks):
    global DATA, S16
    DATA, S16 = data, ref
    assert ref["settings"]["router"]["rho_centered"] == s08.CONFIG["rho_centered"] == .25
    assert s08.CONFIG["namespace_cap"] == 4 and ref["checks"]["weight_sha"] == checks["weight_sha"]
    cases = []
    windows = {key: [] for key in WINDOWS}
    for seed, original in zip(s08.SEEDS, ref["streams"]):
        blocks = s08.schedule(data, seed)
        sizes = [[b[0][0], len(b)] for b in blocks]
        assert sizes == original["blocks"] and seed == original["seed"]
        for i, block in enumerate(blocks):
            assert len(block) >= 20
            ids = list(range(len(cases), len(cases)+len(block)))
            if i < 4:
                windows["visit1_early"].extend(ids[:20])
                windows["visit1_late"].extend(ids[20:])
            else:
                windows["visit2"].extend(ids)
                windows["return15"].extend(ids[:15])
            cases.extend(block)
    assert len(cases) == 9755 and len(windows["return15"]) == 300 and len(windows["visit1_early"]) == 400
    assert sum(len(windows[k]) for k in WINDOWS[:3]) == len(cases)
    # Read-only cache pages are shared. Each order has independent routers and buffers.
    with multiprocessing.get_context("fork").Pool(5) as pool:
        results = pool.map(run_order, s08.SEEDS)
    streams = [s for s,_ in results]
    matrix = np.array([sum((events[name] for _, events in results), []) for name in METHODS])
    metrics = s08.bootstrap(cases, matrix, ["pooled", *s08.SCENES])
    for key, ids in windows.items():
        metrics.update(s08.bootstrap([cases[i] for i in ids], matrix[:, ids], [key]))
    assert metrics["pooled"]["sampled_clusters"] == 203
    errors = []
    e2 = ref["methods"][2]
    for key, sec in metrics.items():
        assert sec["valid_draws"] == 6000
        a = sec["metrics"][METHODS[0]]
        b = ref["metrics"][key]["metrics"][METHODS[0]]
        assert a.keys() == b.keys()
        errors.extend(float(np.max(np.abs(np.asarray(a[k])-b[k]))) for k in a)
    assert max(errors) == 0.
    checks.update(max_s16_static_error=max(errors), future_shuffle=True, shuffle_runs=len(streams)*len(METHODS),
                  exposures=len(cases), window_sizes={k:len(v) for k,v in windows.items()},
                  s16_router_profiles_match=True, s16_blocks_match=True, sparse_routes_equal=True)
    timing = {name:timings(streams, name) for name in METHODS}
    routing = {c:diagnostics(streams, METHODS[CODES.index(c)]) for c in ("G2","G2t")}
    gains = {p:{k:metrics[k]["paired"][p]["ci95_pp"][0] > 0 for k in PRIMARY}
             for p in ("G2-G0", "G2-G1", "G2t-G0", "G2t-G1")}
    passed = {c:all(all(gains[c+"-"+b].values()) for b in ("G0","G1")) for c in routing}
    settings = dict(lam_w=LAM_W, lam_b=LAM_B, cap=CAP, milestones=MILESTONES, every_after_300=STEP,
                    min_class=MIN_CLASS, min_n=N_MIN, train_fraction=.65, gammas=GAMMAS,
                    target_fp=TARGET, anchor_neg=ANCHOR_NEG, guard=GUARD, penalty=PENALTY, margin=MARGIN,
                    features=ref["settings"]["features"], class_mass=[.5,.5],
                    router=ref["settings"]["router"], tight_rho=.45, bootstrap=6000, bootstrap_seed=1227)
    archive = dict(method=e2, metrics={k:v["metrics"][e2] for k,v in ref["metrics"].items()},
                   timing=ref["timing"][e2])
    archive["g2_minus_e2_pp"] = {k:sec["metrics"][METHODS[2]]["ba_pct"]-archive["metrics"][k]["ba_pct"]
                                 for k,sec in metrics.items()}
    archive["g2_minus_e2_pp"]["fp"] = metrics["pooled"]["metrics"][METHODS[2]]["fp_pct"]-archive["metrics"]["pooled"]["fp_pct"]
    return dict(codes=CODES, methods=METHODS, settings=settings, metrics=metrics, checks=checks,
                timing=timing, streams=streams, routing=routing, significant_gains=gains,
                s16_e2=archive, all_gains=passed, status="COMPLETED" if passed["G2"] else "FALSIFIED")


def report(d):
    metrics, checks, archive = d["metrics"], d["checks"], d["s16_e2"]
    lines = ["# S16b | Validation-gated episodic skills", "",
             f"**{d['status']}** for the core G2 test. A pass requires strictly positive lower paired 95% "
             "bounds on macro, pooled and visit-2 BA against both static G0 and global G1. "
             f"G2 passed all six comparisons = {d['all_gains']['G2']}. "
             f"G2t passed all six = {d['all_gains']['G2t']}.", "",
             f"{HOST}, CPU only, five independent orders, {d['elapsed_s']:.2f} s. "
             "9,755 exposures from 203 linked sources. Each order resets memory.", ""]

    def table(header, rows):
        lines.extend(["|"+"|".join(header)+"|", "|"+"---|"*len(header)])
        lines.extend("|"+"|".join(map(str, row))+"|" for row in rows)
        lines.append("")

    def fmt(v):
        return "-" if v is None else f"{v:.4f}"

    def row(c, name, section, timing):
        q = section["pooled"]
        return [f"{c} {name}", *[fmt(section[k]["ba_pct"]) for k in ("macro", "pooled", *WINDOWS)],
                fmt(q["fp_pct"]), fmt(q["early_pct"]), *[fmt(section[k]["ba_pct"]) for k in s08.SCENES],
                fmt(timing.get("promotion_pct")), fmt(timing["mean_ms"])]

    lines += ["## Balanced accuracy, errors and promotions (%) and mean consolidation time (ms)", "",
              "Macro weights each scenario equally. Each window pools utterances. V1 early is the first 20 per "
              "scene per order. V1 late is the rest of visit 1. Return-15 is the first 15 of visit 2. "
              "FP divides by negatives and Early by positives.", ""]
    rows = [row(c,m,{k:v["metrics"][m] for k,v in metrics.items()},d["timing"][m]) for c,m in zip(CODES,METHODS)]
    rows.append(row("E2", archive["method"], archive["metrics"], archive["timing"]))
    table(["Method","Macro","Pooled","V1 early","V1 late","V2","Return-15","FP","Early",*s08.SCENES,
           "Promoted","Mean ms"], rows)
    diff = archive["g2_minus_e2_pp"]
    lines += ["G2 minus archived S16 E2 in pp is " + ", ".join(f"{k} {diff[k]:+.4f}" for k in
              ("macro","pooled","visit2","fp","av_early","sw_history")) + ". "
              "E2 uses the original fit-only mean and has no validation gate. These archival differences "
              "are point estimates. The 57.4127% S16 sw_history value belonged to E4.", ""]
    for i in (2,3):
        c, m = CODES[i], METHODS[i]
        q = metrics["pooled"]["metrics"][m]
        av = metrics["av_early"]["paired"][c+"-G0"]
        lines += [f"{c} recorded {q['fp']}/{q['neg']} FP ({q['fp_pct']:.4f}%, "
                  f"{'within' if q['fp_pct']<=10 else 'above'} the 10% target). "
                  f"AV changed by {av['pp']:+.4f} pp vs static.", ""]
    lines += ["## Paired differences in BA, pp with 95% intervals", "",
              "6,000 paired source-cluster bootstrap draws per section, seed 1227. The same source is resampled "
              "jointly across methods, orders and views. The unadjusted percentile intervals condition on "
              "the realized trajectories without retraining. All draws were valid.", ""]

    def delta(k, p):
        v = metrics[k]["paired"][p]
        lo, hi = v["ci95_pp"]
        return f"{v['pp']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

    for keys in (("macro","pooled",*WINDOWS), s08.SCENES):
        table(["Contrast", *keys], [[p, *[delta(k,p) for k in keys]] for p in metrics["macro"]["paired"]])
    lines += ["## Routing", "",
              "Purity and arithmetic-mean normalized mutual information (NMI) are calculated within order, "
              "then averaged. History uses just av_early and sw_history. Separation requires no shared slot. "
              "Order rows show [AV, SW history] counts for each occupied history slot.", ""]
    table(["Router","Purity %","NMI","History purity %","History NMI","One history slot","Separated"],
          [[c, *[fmt(v) for v in r["means"].values()], f"{r['one_slot']}/5", f"{r['separated']}/5"]
           for c,r in d["routing"].items()])
    table(["Router","Seed","History counts","History purity %","History NMI"],
          [[c,o["seed"],o["history_counts"],fmt(o["history_purity_pct"]),fmt(o["history_nmi"])]
           for c,r in d["routing"].items() for o in r["orders"]])
    lines += ["## Gate decisions", "",
              "Promotion rate uses all support-eligible milestones, including single-class split fallbacks. "
              "Times include candidate training, calibration, validation and any refit at those milestones. "
              "They exclude shuffle runs, feedback collection and inference.", ""]
    table(["Method","Feedback","Scheduled","Eligible","Promoted","Gamma 0","Gamma 0.5","Gamma 1","p95 ms"],
          [[c,t["feedback"],t["scheduled"],t["eligible"],t["promoted"],
            *[t["selected"].get(str(g),0) for g in GAMMAS],fmt(t["p95_ms"])]
           for c,m in zip(CODES,METHODS) for t in [d["timing"][m]]])
    lines += ["## Protocol and checks", "",
              "G1 uses one FIFO. G2 and G3 use S16 centered cosine routing at 0.25, G2t at 0.45, with "
              "four slots per namespace. G3 uses the original seed/index hash feedback mask. Only G4 gets "
              "scenario IDs. Each slot holds up to 400 completed feedback turns. Separate buffers can change "
              "total capacity and update frequency relative to G1.", "",
              "Consolidate at 24, 35, 50, 75, 100, 150, 200, 300 and every 100 feedback turns thereafter. "
              "Require 24 turns and six per class in the retained buffer. Split at floor(0.65 N). "
              "Insufficient support, a single-class partition, missing training tick classes or failed "
              "promotion resets the head to static. S16 tick supervision and standardization are unchanged. "
              "Fit a residual by class-balanced mean logistic loss plus (10 ||dw||² + 0.5 db²)/2.", "",
              "Gamma 0 uses static. For 0.5 and 1, scale the fitted residual, shrink its bias correction "
              "by n/(n+10) for n training negatives, and cap it at minus the (floor(0.10 n)+1)th largest "
              "negative maximum active-tick margin before the bias correction. Inactive negatives never fire. "
              "This enforces a past-buffer ceiling with strict positive crossings. It cannot bound future FP.", "",
              "Replay first crossings on the most recent 35% and maximize BA minus 0.5 times excess FP "
              "above 12%, breaking ties toward smaller gamma. Require a 0.5 pp advantage over static. "
              "Refit and recalibrate selected nonzero blends on all retained turns before future prediction.", "",
              f"Max logit error {checks['max_static_logit_error']}. Max S16 static error across counts, "
              f"rates, BA and intervals {checks['max_s16_static_error']}. All {checks['shuffle_runs']} "
              "second-half label shuffles preserved decisions through the first shuffled feedback opportunity "
              "and routes throughout. Static decisions matched throughout. S16 orders, original router profiles "
              "and sparse feedback counts matched.", ""]
    return "\n".join(lines)


def worker():
    global np, minimize, expit, solve_triangular
    start = time.perf_counter()
    sys.stdout = sys.stderr
    assert socket.gethostname().split(".")[0] == HOST and Path.cwd() == Path(GATE)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:12])
    import numpy as np
    import scipy
    from scipy.optimize import minimize
    from scipy.linalg import solve_triangular
    from scipy.special import expit
    print("CPU imports ready", time.perf_counter()-start, flush=True)
    payload = json.load(sys.stdin)
    if not payload:
        json.dump(pilot_fit(), sys.__stdout__)
        return
    assert hashlib.sha256(payload["library"].encode()).hexdigest() == payload["s16"]["s08_sha256"]
    data, th, checks = load_s08(payload)
    assert th == payload["s16"]["threshold"]
    print("Cache verified", time.perf_counter()-start, flush=True)
    d = evaluate(data, payload["s16"], checks)
    d.update(host=HOST, archive_sha256=payload["archive_sha256"], elapsed_s=time.perf_counter()-start, numpy=np.__version__,
             scipy=scipy.__version__, threshold=th,
             s08_sha256=hashlib.sha256(payload["library"].encode()).hexdigest())
    print("Completed", d["elapsed_s"], "s", flush=True)
    json.dump(dict(summary=d, report=report(d)), sys.__stdout__, allow_nan=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        assert sys.argv[1:] in ([], ["--pilot"])
        launch("--pilot" in sys.argv)
