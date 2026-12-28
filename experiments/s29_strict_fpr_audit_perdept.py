"""S29. Run locally with python -B scripts/s29_strict_fpr_audit_perdept.py [--pilot].
All replay is in memory over SSH. Only completed full runs write local artifacts.
"""
import bisect
import ctypes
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

SPRINT = 'S29-strict-fpr-audit-perdept'
A, M, C, Q, D, L = DOMAINS = ('Audio', 'Medical', 'Agent-7B', 'Agent-Qwen3-8B',
                              'Dojo-Qwen2.5-7B', 'Dojo-Llama3.1-8B')
G0, G1, G2 = 'G0_static', 'G1_global_matched', 'G2_hier_safe_clipped'
V0, V1, V2, V3 = VAR = ('V0_S20b_ref', 'V1_NoRefit_ExactShadow', 'V2_StrictNonReg',
                        'V3_NoRefit_StrictNonReg')
LA, LB, LC = PROTO = ('L1a_SupT3A_Global', 'L1b_UnsupT3A_Original', 'L1c_SupT3A_PerSlot')
KEYS = ('macro', 'visit2', 'fpr', 'error90')
K = 100
clock = time.monotonic


def launch():
    import s19_hierarchical_skill_consolidation as lib
    here = Path(__file__).resolve()
    runs = here.parents[1]/'runs'
    assert sys.argv[1:] in ([], ['--pilot'])
    p = lib.inputs(here)
    archive, source = {}, {}
    for name in ('s19', 's20', 's20b', 's21', 's23', 's25', 's28'):
        path, = here.parent.glob(name+'_*.py')
        source[name] = path.read_text(encoding='utf-8-sig')
        p['hashes'][name+'_script'] = lib.sha(path.read_bytes())
    for name in ('20b','21b','23','25','27','28b'):
        path, = runs.glob('S'+name+'-*/summary.json')
        raw = path.read_bytes()
        archive[name] = json.loads(raw)
        p['hashes']['S'+name] = lib.sha(raw)
    for name, val in archive['20b']['sources'].items():
        if name in p['hashes']:
            assert p['hashes'][name] == val, name
    for d in (A,M,C):
        assert archive['25']['domains'][d]['metrics'][G2] == archive['20b']['domains'][d]['metrics'][G2]
    src = here.read_bytes()
    p['hashes']['s29_script'] = lib.sha(src)
    p.update(archive=archive, source=source, pilot='--pilot' in sys.argv)
    payload = src.hex().encode()+b'\n'+zlib.compress(json.dumps(p).encode(), 2)
    command = (f'test "$(hostname -s)" = serverx50 && cd {lib.ROOT.as_posix()} && '
               "export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "
               'HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 && '
               f'timeout -k 1s 375s {lib.PYTHON} -Bu -c '
               "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    start = clock()
    data = subprocess.check_output(['ssh','-b','YOUR_LOCAL_BIND_IP','-p','8850','-o','BatchMode=yes',
        '-o','ConnectTimeout=8','YOUR_USER@YOUR_CLUSTER_HOST',command], input=payload, timeout=385)
    result = json.loads(data)
    result['ssh_wall_s'] = clock()-start
    if p['pilot']:
        print(result)
        return
    assert result['status'] == 'COMPLETED' and result['ssh_wall_s'] < 600
    dest = runs/SPRINT
    contents = {'summary.json': json.dumps(result, indent=2, allow_nan=False)+'\n',
                'report.md': report(result)}
    dest.mkdir(exist_ok=True)
    for name, content in contents.items():
        path = dest/name
        path.write_bytes(content.encode())
        assert path.read_bytes() == content.encode()
        print(path)
    print(result['checks'], result['ssh_wall_s'])


def library(name, code):
    mod = types.ModuleType(name)
    mod.__file__ = str(Path.cwd()/(name+'.py'))
    sys.modules[name] = mod
    mod.np = np
    exec(compile(code, mod.__file__, 'exec'), vars(mod))
    return mod


def archived_reductions():
    # Match archived one-thread reduction order inside parallel replay workers.
    # Leave the requested shell environment at four threads.
    libs = {r.split()[-1] for r in open('/proc/self/maps') if 'libscipy_openblas' in r}
    assert len(libs) == 2
    for path in libs:
        lib = ctypes.CDLL(path)
        suffix = '64_' if 'openblas64' in path else ''
        getattr(lib, 'scipy_openblas_set_num_threads'+suffix)(1)
        assert getattr(lib, 'scipy_openblas_get_num_threads'+suffix)() == 1


def prepare(p):
    global s, ref, t25, b23, dojo, initial, archive
    from scipy.special import expit
    from scipy.optimize import minimize
    src, archive = p['source'], p['archive']
    s, ref, t25, b23, q28 = [library(k, src[k]) for k in ('s19','s20b','s25','s23','s28')]
    s.ENV, s.START, ref.s = {}, time.perf_counter(), s
    initial, dojo = {}, {}
    # Record the already fitted global binary classifiers for T3A initialization.
    original_module = s.module

    def capture(domain, code):
        mod = original_module(domain, code)
        if domain in (M,C):
            def record(*args, **kw):
                opt = minimize(*args, **kw)
                initial.setdefault(domain, opt.x)
                return opt
            mod.minimize = record
        return mod

    s.module = capture
    ref.prepare_inputs(p, ctx)
    s.module = original_module
    for d in (M,C):
        m, data = s.ENV[d][:2]
        m.minimize = minimize
        opt = initial[d]
        weight, intercept = opt[:-1], opt[-1]
        cfg = data['info']['E1'] if d == M else data['calibration'][G0]
        if d == M:
            intercept += data['mu'] @ weight
            weight = weight*data['sd']
        initial[d] = weight/cfg['scale'], (intercept-cfg['threshold'])/cfg['scale']
    m, data, _, prior = s.ENV[A]
    obs, _, base = next(iter(data.values()))[0][2]
    mu, inv = obs[6], obs[7].astype(float)
    inv[:160] *= np.sqrt(160)/.5
    inv[160:] *= np.sqrt(3840)
    coeff = m.s08.gate.load_npz(m.s08.runpath(m.s08.FIT)/'deploy.npz')['joint'].astype(float)
    initial[A] = coeff[1:]/inv, coeff[0]+mu@coeff[1:]-prior['threshold']
    for d in (A,M,C):
        m, data = s.ENV[d][:2]
        w, bias = initial[d]
        if d == A:
            for rows in data.values():
                for _, _, (_, x, z), _, _ in rows:
                    assert np.allclose(x@w+bias, z, atol=1e-4)
        else:
            assert np.allclose(data['x']@w+bias, data['base'], atol=1e-5)
    inputs = p['src'].copy()
    inputs[C] = q28.replace(inputs[C], 'h.shape==(1750,3584)', 'h.shape==(1750,4096)')
    inputs[C] = q28.replace(inputs[C], 'np.zeros(3585)', 'np.zeros(h.shape[1]+1)')
    m = s.module(C, inputs)
    frozen = q28.exact_inputs(m, q28.PRIOR, p['refs'][C])
    m.dataset = lambda: (*frozen[:-1], {k:v for k,v in frozen[-1].items() if k != 'verified_orders'})
    m.CACHE = q28.CACHE
    data = m.prepare()
    assert data['info']['model'] == q28.MODEL and data['info']['verified_orders'] == 5
    orders = m.schedules(data)
    assert all(np.array_equal(x[0],y[0]) for x,y in zip(orders,s.ENV[C][2]))
    s.ENV[Q] = m,data,orders,None
    for d, tag, file in [(D,'21b','s21b_cache/agentdojo_balanced_qwen25_7b.npz'),
                         (L,'27','s27_cache/agentdojo_llama31_8b.npz')]:
        code = src['s21']
        if d == L:
            code = q28.replace(code, 'h.shape==(len(y),3584)', 'h.shape==(len(y),4096)')
            code = q28.replace(code, 'np.zeros(3585)', 'np.zeros(h.shape[1]+1)')
        base = dojo[d] = library('dojo'+tag,code)
        base.CACHE, base.expit, base.minimize = s.ROOT/file, expit, minimize
        info = base.prepare()
        old = archive[tag]
        assert all(info[k] == old['meta'][k] for k in ('test_ids','ids','y','split','prompt_sha256'))
        assert old['meta']['test_ids'] == archive['21b']['meta']['test_ids']
        data = dict(x=base.X,base=base.B,images=base.IM,mu=base.MU,sd=base.SD,y=base.Y,d=base.D)
        orders = [(np.array(r['order']),None,None,dict(visit2=np.array(r['visit2']))) for r in old['streams']]
        assert all(np.array_equal(np.sort(o[0]), np.arange(len(base.Y))) for o in orders)
        s.ENV[d] = s.ENV[C][0],data,orders,old
    b23.load_inputs(dict(p['med'], **p['src'], s19=src['s19'], s20=src['s20'], sources={}))
    assert archive['23']['orders'] == p['med']['orders']
    b23.folds = {f:b23.warmup(f) for f in range(4)}


class Supervised:
    """S25 running normalized sums and online scores. Warm negatives use IDs only."""
    def __init__(self, width):
        self.sums = np.zeros((2,width))
        self.support = [0,0]
        self.neg, self.warm = [], []
        self.count = 0
        self.ready = False

    def direction(self):
        return t25.normalized(self.sums[1])-t25.normalized(self.sums[0])

    def predict(self, m, f, audio):
        if self.ready:
            u = t25.normalized(f[1])
            scores = u@self.direction()
            n = len(self.neg)
            rank = min(n, ((100-round(100*m.TARGET))*(n+1)+99)//100)
            proto = f[0],u,scores-self.neg[rank-1]
        else:
            proto, scores = f,None
        return t25.predict(m,proto,None,audio), proto, scores

    def update(self, m, store, i, times, y, output):
        pt, proto, scores = output
        t = t25.feedback(m,proto,times,y,None,pt)
        self.count += 1
        for v, _, label in t.record:
            self.sums[label] += v if self.ready else t25.normalized(v)
            self.support[label] += 1
        if not t.label[0]:
            if self.ready:
                bisect.insort(self.neg, max(scores[proto[0][1]], default=-np.inf))
            else:
                self.warm.append(int(i))
        if not self.ready and self.count >= 24 and min(self.support) and self.warm:
            direction = self.direction()
            def maximum(q):
                obs,x,_ = store[q]
                return max(t25.normalized(x)[obs[1]]@direction, default=-np.inf)
            self.neg = sorted(map(maximum,self.warm))
            self.ready = math.isfinite(self.neg[-1])
            if self.ready:
                self.warm.clear()


class Unsupervised:
    """Binary T3A. No feedback argument. Each current observation enters before scoring."""
    def __init__(self, d):
        self.w, self.bias = initial[d]
        self.ids = [[],[]]
        self.sums = np.zeros((2,len(self.w)))
        for sign in (-1,1):
            v = sign*self.w/2
            self.insert(None, -1, sign, v, v@self.w+self.bias)

    def insert(self, store, i, j, x, margin):
        label = int(margin > 0)
        a = abs(float(margin))
        entropy = math.log1p(math.exp(-a))+a*math.exp(-a)/(1+math.exp(-a))
        row = (entropy,int(i),int(j))
        bank = self.ids[label]
        if len(bank) == K and row >= bank[-1]:
            return
        bisect.insort(bank,row)
        self.sums[label] += t25.normalized(x)
        if len(bank) > K:
            _, q, tick = bank.pop()
            old = tick*self.w/2 if q == -1 else store[q][1][tick]
            self.sums[label] -= t25.normalized(old)

    def predict(self, store, i, audio):
        obs,x,z = store[i]
        first = -1
        for j in np.flatnonzero(obs[1]):
            self.insert(store,i,j,x[j],z[j])
            score = x[j]@(t25.normalized(self.sums[1])-t25.normalized(self.sums[0]))
            if not audio:
                return score
            if first < 0 and score > 0:
                first = int(j)
        assert audio
        return first

def specialist(m, turns, c, live):
    if c == V0:
        head,reason = ref.specialist(m,turns,True)
        return (head if head is None or live is None else live+head),reason
    n = len(turns)
    pos = sum(bool(t.label[0]) for t in turns)
    if n < m.N_MIN or min(pos,n-pos) < m.MIN_CLASS:
        return None,'support'
    cut = 65*n//100
    train,val = turns[:cut],turns[cut:]
    if any(len({bool(t.label[0]) for t in part}) < 2 for part in (train,val)):
        return None,'single_class_split'
    cand,_ = m.consolidate([t.record for t in train])
    if cand is None:
        return None,'missing_train_ticks'
    baseline = m.validate(val,None)
    limit = max(baseline['fp'],m.TARGET) if c == V1 else baseline['fp']
    eligible,blocked = [],False
    for gamma in m.GAMMAS[1:]:
        shadow,_ = (m.calibrate if c == V2 else lambda t,r,g: ref.calibrate_final(m,t,r,g))(train,cand,gamma)
        score = m.validate(val,shadow)
        if score['risk_ba'] < baseline['risk_ba']+m.MARGIN:
            continue
        if score['fp'] > limit:
            blocked = True
            continue
        eligible.append((score,gamma,shadow))
    if not eligible:
        return None,'fpr_guard' if blocked else 'margin'
    score,gamma,shadow = max(eligible,key=lambda item:item[0]['risk_ba'])
    assert score['fp'] <= limit
    if c == V2:
        residual,_ = m.consolidate([t.record for t in turns])
        head,clipped = ref.calibrate_final(m,turns,residual,gamma)
        return (head if live is None else live+head),'promoted_clipped' if clipped else 'promoted'
    # Keep the anchor and exact residual separate, preserving validation arithmetic.
    shadow.flags.writeable = False
    return (live,shadow),'promoted'


def deployed(f, head, audio):
    if not isinstance(head,tuple):
        return f,head
    anchor,shadow = head
    if anchor is None:
        return f,shadow
    obs,x,base = f
    # Audio validates on rebased features. S17 validates on the rebased record.
    z = (np.asarray(base)+anchor[0]+x@anchor[1:] if audio else
         (base[0]+anchor[0]+x[0]@anchor[1:],))
    return (obs,x,z),shadow


def replay(d,j,labels,cache,stop=None):
    m,data,orders,old = s.ENV[d]
    order = orders[j][0]
    audio,proto = d == A,d in (A,M,C)
    router = m.s08.Policy('R1') if audio else (dojo[d] if d in dojo else m).Router()
    n = len(order)
    arms = (G0,G1,*VAR)+ (PROTO if proto else ())
    vals = {c:[None]*n for c in arms}
    store,raw,history,live,trace = [],{},[],None,[]
    slots = {c:defaultdict(ref.Slot) for c in VAR}
    selections = {c:[] for c in VAR}
    gates = {c:Counter() for c in VAR}
    # Indicators indexed by archived row, matched to all bootstrap weights.
    masks = {c:np.zeros((3,n),dtype=bool) for c in VAR}
    promotion_time = {}
    if proto:
        sup = defaultdict(lambda:Supervised(len(initial[d][0])))
        unsup = Unsupervised(d)
    peak = 0
    for pos,i in enumerate(order):
        if audio:
            _,_,f,times,_ = orders[j][4][i]
            key = router.centered_route(f[0])
        else:
            key = router.route(data['images'][i],data['mu'],data['sd'])
            f,times = ((None,m.ACTIVE),data['x'][i:i+1],(data['base'][i],)),None
            assert np.shares_memory(f[1],data['x'][i])
            if d in dojo:
                assert key == old['streams'][j]['routes'][i]
        raw[int(i)] = f
        chosen = {c:slots[c][key] for c in VAR}
        active = {c:slot.head for c,slot in chosen.items() if slot.head is not None}
        actual = {c:deployed(f,h,audio) for c,h in active.items()}
        pred = {G0:t25.predict(m,f,None,audio),G1:t25.predict(m,f,live,audio)}
        for c in VAR:
            pred[c] = t25.predict(m,*actual[c],audio) if c in active else pred[G1]
        if proto:
            online = {LA:sup[None].predict(m,f,audio), LC:sup[key].predict(m,f,audio)}
            pred.update({c:v[0] for c,v in online.items()})
            pred[LB] = unsup.predict(raw,i,audio)
        trace.append((key,tuple(pred[c] for c in arms),tuple(active)))
        if pos == stop:
            return trace
        if audio:
            router.finish(f[0],key,None)
        y = labels[i]
        for c in arms:
            vals[c][i] = t25.outcome(m,times,y,pred[c])
        if proto:
            for c,k in [(LA,None),(LC,key)]:
                sup[k].update(m,raw,i,times,y,online[c])
        t = t25.feedback(m,f,times,y,live,pred[G1])
        assert t.features[1] is f[1] and all(np.shares_memory(v,f[1]) for v,_,_ in t.record)
        store.append(t)
        ticks = ref.ticks(t,t.record) if audio else None
        history.append((int(i),t.label,ticks))
        for c in VAR:
            sel = ticks
            if c in active:
                assert promotion_time[c,key] < pos
                masks[c][0,i] = not t.label[0]
                if audio:
                    feat,head = actual[c]
                    local = t25.feedback(m,feat,times,y,head,pred[c])
                    sel = ref.ticks(local,local.record)
            selections[c].append(sel)
        if ref.due(m,len(store)):
            sig = ('global',tuple(history))
            if stop is None:
                cache[sig] = m.gate_head(store)[0]
            live = cache[sig]
        for c,slot in chosen.items():
            slot.ids.append(pos)
            slot.count += 1
            peak = max(peak,len(slot.ids))
            assert len(slot.ids) == min(slot.count,400) and type(slot.ids[-1]) is int
            if not ref.due(m,slot.count):
                continue
            masks[c][1,i] = True
            sig = (c,ref.fingerprint(live),tuple((history[q],selections[c][q]) for q in slot.ids))
            if stop is None:
                turns = [ref.local_turn(store[q],selections[c][q]) for q in slot.ids]
                if live is not None:
                    turns = [s.rebase(t0,live) for t0 in turns]
                cache[sig] = specialist(m,turns,c,live)
            slot.head,reason = cache[sig]
            gates[c][reason] += 1
            if slot.head is not None:
                masks[c][2,i] = True
                promotion_time[c,key] = pos
                if c in (V1,V3):
                    assert slot.head[0] is live and not slot.head[1].flags.writeable
    assert len(raw) == len(store) == n <= (3200 if d in (C,Q) else 2400)
    if proto:
        assert sup[None].ready and sum(v.count for k,v in sup.items() if k is not None) == n
        assert all(type(q) is int for v in sup.values() for q in v.warm)
        assert all(len(b)<=K and all(type(q) is type(jj) is int for _,q,jj in b) for b in unsup.ids)
    audit = dict(gates=gates, records=n, peak_slot=peak, extra_slot_embedding_bytes=0,
                 replay_feature_bytes=sum(t.features[1].nbytes for t in store))
    return vals,trace,masks,audit


def one(job):
    d,j = job
    if type(d) is int:
        return b23.one_order(job)
    labels = ref.original(d,j)
    order = s.ENV[d][2][j][0]
    cache = {}
    vals,trace,masks,audit = replay(d,j,labels,cache)
    rng = np.random.default_rng(1227+j)
    cuts = []
    for cut in (len(order)//3,2*len(order)//3):
        suffix = order[cut:]
        altered = labels.copy()
        for i,k in zip(suffix,rng.permutation(suffix)):
            altered[i] = labels[k]
        i = suffix[0]
        if altered[i] == labels[i]:
            k = next(q for q in suffix if altered[q] != labels[i])
            altered[i],altered[k] = altered[k],altered[i]
        assert altered[i] != labels[i] and all(altered[q] == labels[q] for q in order[:cut])
        assert replay(d,j,altered,cache,cut) == trace[:cut+1]
        cuts.append(int(cut))
    audit['suffix_cuts'] = cuts
    print('Verified',d,j+1,round(clock()-start,2),flush=True)
    return vals,masks,audit


def interval(x):
    assert len(x) == 5001 and np.isfinite(x).all()
    return [float(x[0]),*np.percentile(x[1:],[2.5,97.5]).tolist()]


def discrepancy(a,b):
    if isinstance(b,dict):
        return max(discrepancy(a[k],v) for k,v in b.items())
    return float(np.max(np.abs(np.asarray(a)-b)))


def per_dept(results):
    b = b23
    b.results = {(f,j):results[f,j] for f in range(4) for j in range(5)}
    b.w = b.weights()
    jobs = [(f,c) for f in range(4) for c in b.METHODS]
    with ctx.Pool(6) as pool:
        raw = dict(zip(jobs,pool.map(b.measure,jobs,chunksize=1)))
    full = b.summarize(raw,list(b.results))
    old = archive['23']
    errors = {k:discrepancy(full[k],old[k]) for k in ('metrics','paired')}
    cells = []
    for f,name in enumerate(b.DEPTS):
        errors[name] = discrepancy(full['folds'][name]['metrics'],old['folds'][name]['metrics'])
        rows = {}
        for k,known in enumerate(b.DEPTS):
            if k == f:
                continue
            row = rows[k] = {}
            for c in (G0,G1,b.SAFE):
                scores = np.stack([results[f,j][0][c] for j in range(5)])
                good = (scores>0) == b.y
                val = np.zeros(len(b.w))
                for label in (0,1):
                    sel = np.broadcast_to((b.dept==k)&(b.y==label),good.shape)
                    val += 50*(b.w@(good&sel).sum(0))/(b.w@sel.sum(0))
                row[G2 if c==b.SAFE else c] = val
            cells.append(dict(unseen=name,known=known,metrics={c:interval(v) for c,v in row.items()},
                              paired={c:interval(row[G2]-row[c]) for c in (G0,G1)}))
        for c in (G0,G1,G2):
            avg = np.mean([v[c] for v in rows.values()],axis=0)
            assert np.array_equal(avg,raw[f,b.SAFE if c==G2 else c]['known_macro'])
    print('S23 errors', errors,flush=True)
    assert max(errors.values()) == 0 and len(cells)==12
    counts = {}
    for c in (G0,G1):
        vals = np.array([r['paired'][c] for r in cells])
        worst = cells[int(vals[:,0].argmin())]
        counts[c] = dict(positive=int(sum(vals[:,0]>0)),negative=int(sum(vals[:,0]<0)),
                         zero=int(sum(vals[:,0]==0)),ci_negative=int(sum(vals[:,2]<0)),
                         ci_positive=int(sum(vals[:,1]>0)),
                         worst=[worst['unseen'],worst['known'],worst['paired'][c]])
    return dict(cells=cells,counts=counts,errors=errors,checks=full['checks'],
                reproduced=full['metrics'],paired=full['paired'])

def additional(d, matrix, runs, weights):
    if d == A:
        cases = [r for o in s.ENV[A][2] for r in o[4]]
        g,idx = np.unique([r[1] for r in cases],return_inverse=True)
        assert len(g) == 203
        weights = np.vstack([np.ones(len(g)),np.random.default_rng(1227).multinomial(
            len(g),[1/len(g)]*len(g),size=5000)])
        def total(mask):
            return weights@np.bincount(idx,weights=mask.ravel(),minlength=len(g))
        fp = {c:v=='fp' for c,v in matrix.items()}
    else:
        def total(mask):
            return weights@mask.sum(0)
        fp = {c:v>0 for c,v in matrix.items()}
    result,rates = {},{}
    for c in VAR:
        active,attempt,promote = np.stack([r[1][c] for r in runs],axis=1)
        den = total(active)
        post = {b:100*total(active&fp[b])/den for b in (c,G1,V0)}
        rates[c] = 100*total(promote)/total(attempt)
        gates = sum((Counter(r[2]['gates'][c]) for r in runs),Counter())
        assert attempt.sum()==sum(gates.values()) and promote.sum()==sum(v for k,v in gates.items() if k.startswith('promoted'))
        result[c] = dict(post_fpr=interval(post[c]),post_fp=int((active&fp[c]).sum()),
                         post_neg=int(active.sum()),promotion_rate=interval(rates[c]),
                         promotions=int(promote.sum()),attempts=int(attempt.sum()),gates=gates,
                         post_paired={b:interval(post[c]-post[b]) for b in (G1,V0)})
    for c in VAR:
        result[c]['promotion_vs_V0'] = interval(rates[c]-rates[V0])
    return result


def scheme(d, runs, cluster):
    m,data,orders,prior = s.ENV[d]
    matrix = {c:np.stack([r[0][c] for r in runs]) for c in runs[0][0]}
    pairs = [(a,b) for a in (G1,*VAR) for b in (G1,V0) if a!=b]
    if d in (A,M,C):
        pairs += [(V0,b) for b in PROTO]
    weights = None
    if d == A:
        s.METHODS,s.PAIRS,s.BASE = tuple(matrix),pairs,(G0,)
        verified = s.audio_metrics(m,orders,matrix,prior)[0]
        # S08's groups and seed, taking 5000 draws for the new paired comparisons.
        m.s08.CONFIG['bootstrap'] = 5000
        ns = vars(s).copy()
        code = s.parts(payload['source']['s19'],('audio_metrics',)).replace('6000','5000')
        # The untouched 6000-draw call above verifies all archived S08 endpoints.
        # Only point estimates should match across different draw counts.
        assert code.count('for q in got)') == 1
        exec(code.replace('for q in got)',"for q in got if q != 'ci95_pct')"),ns)
        metrics,paired,_ = ns['audio_metrics'](m,orders,matrix,prior)
        m.s08.CONFIG['bootstrap'] = 6000
    elif d == M:
        m.KEYS,m.PAIRS = KEYS,[a+'-'+b for a,b in pairs]
        metrics,diffs,_ = m.bootstrap(data,orders,matrix,dict(reference={}))
        paired = {k.replace('-',' - '):v for k,v in diffs.items()}
        weights = b23.weights()
        assert np.array_equal(data['y'],b23.y) and np.array_equal(data['d'],b23.dept)
    elif d in (C,Q):
        sys.modules[m.__name__] = m
        m.DATA,m.ORDERS,m.MATRIX,m.METHODS,m.PAIRS,m.KEYS = data,orders,matrix,tuple(matrix),pairs,KEYS
        m.GROUPS = [np.flatnonzero((data['d']==k)&(data['y']==b)) for k in range(7) for b in (0,1)]
        metrics,paired = m.bootstrap(ctx,cluster)
        weights = m.weights(cluster)
    else:
        base = dojo[d]
        base.MATRIX,base.VIS = matrix,np.stack([r[3]['visit2'] for r in orders])
        base.W,rejected = base.sample_weights(cluster)
        weights = base.W
        with ctx.Pool(4) as pool:
            raw = dict(zip(matrix,pool.map(base.metrics,matrix)))
        metrics = {c:{k:interval(x) for k,x in v.items()} for c,v in raw.items()}
        paired = {a+' - '+b:{k:interval(raw[a][k]-raw[b][k]) for k in KEYS} for a,b in pairs}
        assert rejected == prior['results']['clustered' if cluster else 'stratified']['rejected']
    if d != A:
        verified = metrics
    if d in (D,L):
        prior_metrics = prior['results']['clustered' if cluster else 'stratified']['methods']
    elif d == Q:
        prior_metrics = archive['28b']['cluster_metrics' if cluster else 'metrics']
    else:
        prior_metrics = archive['20b']['domains'][d]['metrics']
    errors = {c:max(abs(metrics[c][k][0]-prior_metrics[b][k][0]) for k in ('macro','fpr'))
              for c,b in ((V0,G2),(G1,G1))}
    errors['V0_all_archived'] = discrepancy(verified[V0],prior_metrics[G2])
    if d in (A,M,C):
        errors[LA] = discrepancy(verified[LA],archive['25']['domains'][d]['metrics']['L1_T3A'])
    print(d,cluster,'errors',errors,round(clock()-start,2),flush=True)
    assert max(errors.values()) <= 1e-9 and errors.get(LA,0) == 0, errors
    return dict(metrics=metrics,paired=paired,extra=additional(d,matrix,runs,weights),errors=errors)


def evaluate(d,results):
    runs = [results[d,j] for j in range(5)]
    primary = {A:'source',M:'stratified',C:'stratified',Q:'stratified',D:'clustered',L:'clustered'}[d]
    schemes = {primary:scheme(d,runs,primary=='clustered')}
    if d in (Q,D,L):
        other = 'stratified' if d in (D,L) else 'clustered'
        schemes[other] = scheme(d,runs,other=='clustered')
    audited = [r[2] for r in runs]
    counts = {c:sum(len(r['suffix_cuts']) for r in audited) for c in (*VAR[1:],*(PROTO[1:] if d in (A,M,C) else ()))}
    return dict(primary=primary,schemes=schemes,orders=audited,suffix_by_method=counts)


def checked_job(job):
    try:
        return one(job)
    except Exception:
        import traceback
        print('Error in',job,flush=True)
        traceback.print_exc()
        raise


def batch(jobs):
    with ctx.Pool(min(10,len(jobs))) as pool:
        return dict(zip(jobs,pool.map(checked_job,jobs,chunksize=1)))


def worker():
    global np,ctx,start,payload
    start = clock()
    sys.stdout = sys.stderr
    assert socket.gethostname().split('.')[0] == 'serverx50' and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['OPENBLAS_NUM_THREADS'] == os.environ['OMP_NUM_THREADS'] == '4'
    import numpy as np
    import scipy.optimize
    archived_reductions()
    payload = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    ctx = mp.get_context('fork')
    prepare(payload)
    assert Path.cwd() == s.ROOT and sys.executable == s.PYTHON
    ready = clock()
    print('Setup complete',ready-start,flush=True)
    signal.alarm(60)
    tasks = (*DOMAINS,*range(4))
    results = batch([(d,0) for d in tasks])
    signal.alarm(0)
    pilot = dict(elapsed_s=clock()-ready,setup_s=ready-start,including_setup_s=clock()-start,
                 records={d:results[d,0][2]['records'] for d in DOMAINS},folds=4,orders=1)
    assert pilot['elapsed_s'] < 60
    print('Pilot passed',pilot,flush=True)
    if payload['pilot']:
        json.dump(pilot,sys.__stdout__)
        return
    results.update(batch([(d,j) for j in range(1,5) for d in tasks]))
    replay_s = clock()-start
    print('Replay complete',replay_s,flush=True)
    dept = per_dept(results)
    domains = {d:evaluate(d,results) for d in DOMAINS}
    counts = sum((Counter(r['suffix_by_method']) for r in domains.values()),Counter())
    errors = [v['errors'] for r in domains.values() for v in r['schemes'].values()]
    checks = dict(suffix_by_method=counts,suffix_total=sum(counts.values()),
                  v0_max_abs=max(e[V0] for e in errors),g1_max_abs=max(e[G1] for e in errors),
                  v0_all_archived=max(e['V0_all_archived'] for e in errors),
                  s25_max_abs=max(e.get(LA,0) for e in errors),s23_max_abs=max(dept['errors'].values()),
                  exposures=sum(o['records'] for r in domains.values() for o in r['orders']),
                  extra_slot_embedding_bytes=max([o['extra_slot_embedding_bytes'] for r in domains.values()
                                                  for o in r['orders']]+[dept['checks']['extra_slot_embedding_bytes']]))
    assert counts == Counter({V1:60,V2:60,V3:60,LB:30,LC:30}) and checks['extra_slot_embedding_bytes']==0
    out = dict(status='COMPLETED',host='serverx50',cpu_only=True,pilot=pilot,through_replay_s=replay_s,
               elapsed_s=clock()-start,cpu_s=sum(os.times()[:4]),checks=checks,domains=domains,
               medical_lodo=dept,sources=payload['hashes'],numpy=np.__version__,scipy=scipy.__version__,
               settings=dict(draws=5000,seed=1227,orders=5,filter_K=K,anchor='frozen at promotion',
                             shadow_calibration={V0:'archived',V1:'clipped',V2:'archived',V3:'clipped'},
                             bootstrap='paired percentile, fixed trajectories',threads_env=4,blas_per_worker=1))
    json.dump(out,sys.__stdout__,allow_nan=False,default=lambda v:v.item())

def report(result):
    def fmt(v):
        return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
    def pct(x):
        return f'{x[0]:.4f}' if x else '—'
    def header(*cols):
        lines.extend(['','|'+'|'.join(cols)+'|','|'+'---|'*len(cols)])
    def row(*cols):
        lines.append('|'+'|'.join(map(str,cols))+'|')
    def diff(r,c,b,k):
        return '—' if c==b else fmt(r['paired'][c+' - '+b][k])
    def primary(d):
        arm = result['domains'][d]
        return arm['schemes'][arm['primary']]
    q,p,b = result['checks'],result['pilot'],result['medical_lodo']
    lines = ['# S29 | Strict FPR, known departments and supervised T3A','',
             'All rates and BA are percentages. Paired differences are percentage points with 95% percentile intervals. '
             'The seed was 1227 for 5,000 draws per scheme. Dashes mark undefined quantities or self-comparisons.','',
             '## Verification']
    header('Check','Result')
    for k,v in q.items():
        if k != 'suffix_by_method':
            row(k,v)
    for c,n in q['suffix_by_method'].items():
        row(c+' suffix tests passed',n)
    row('S23 extra checks',str(b['checks']['suffix_checks'])+' suffix shuffles')
    row('Host and compute','serverx50, CPU only, no encoder calls')
    row('Frozen setup / one-order replay / combined (s)',f"{p['setup_s']:.3f} / {p['elapsed_s']:.3f} / {p['including_setup_s']:.3f}")
    row('Through replay / full worker / SSH wall (s)',f"{result['through_replay_s']:.3f} / {result['elapsed_s']:.3f} / {result['ssh_wall_s']:.3f}")
    lines.extend(['','The first order covered all six pairs and four folds before orders 2–5. '
                  'The environment sets OpenBLAS and OpenMP to four threads. Parallel workers use the archived single-thread BLAS reduction order. '
                  'Two label permutations per stream change the label at the cut. Routes, active sets and raw predictions must match through that arrival. '
                  'Fit reuse requires matching observed histories, anchor parameters and supervision indices. '
                  'Extra bytes count retained replay embeddings. Slots and warm supports use integer references to shared rows. '
                  'Classifier weights, prototype sums, router state, scalar metadata, transient arrays and verification caches are excluded.','',
                  '## A. Strict guard and exact deployment','',
                  'G1 is matched global. V0 runs the archived specialist. V2 changes only its validation FPR ceiling to the global validation FPR. '
                  'V1 and V3 freeze the global anchor and deploy the validated residual unchanged. V1 keeps the original ceiling max(global FPR, target), and V3 uses the strict ceiling. '
                  'S20b uses an ordinary empirical negative quantile on training for validation and a clipped rank on refit. '
                  'As requested, V1 and V3 use the clipped rank on training before validation. This also changes the shadow quantile relative to V0 and V2. '
                  'The global anchor follows the archived online updates and may have seen slot holdout labels. The no-refit claim applies to the specialist.','',
                  'Promotion rate uses all scheduled slot decisions, including support failures. Post FPR counts only subsequent negative arrivals with an active promoted head before feedback. '
                  'The counts are false positives / eligible negatives. Day 2 is the Visit 2 column for AgentDojo.'])
    header('Pair','Arm','Macro BA','Visit 2','FPR','Error90','Post FPR (FP/N)','Promoted % (n/N)','Δ BA vs G1','Δ BA vs V0','Δ FPR vs G1','Δ FPR vs V0')
    for d in DOMAINS:
        r = primary(d)
        for c in (G1,*VAR):
            v,e = r['metrics'][c],r['extra'].get(c)
            post = f"{pct(e['post_fpr'])} ({e['post_fp']}/{e['post_neg']})" if e else '—'
            prom = f"{pct(e['promotion_rate'])} ({e['promotions']}/{e['attempts']})" if e else '—'
            row(d,c,*(pct(v.get(k)) for k in KEYS),post,prom,*(diff(r,c,base,k) for k in ('macro','fpr') for base in (G1,V0)))
    lines += ['','### Risks on subsequent negatives','',
              'Each comparison evaluates both methods on the indicated variant’s active negatives. Active subsets can differ across variants. '
              'These are empirical conditional rates. Strict shadow screening does not guarantee any future FPR bound.']
    header('Pair','Arm','Post FPR [95% CI]','Δ post vs G1','Δ post vs V0','Δ promotion vs V0')
    for d in DOMAINS:
        for c,e in primary(d)['extra'].items():
            row(d,c,fmt(e['post_fpr']),fmt(e['post_paired'][G1]),fmt(e['post_paired'][V0]) if c!=V0 else '—',
                fmt(e['promotion_vs_V0']) if c!=V0 else '—')
    lines += ['','## B. S23 Medical leave-one-department-out','',
              'Each cell uses all five orders for one known department. G2 denotes the S23 clipped implementation archived under G2_hier_safe. '
              'The mean of three known cells recovers each fold’s known macro BA on every draw.']
    header('Unseen','Known','G0','G1','G2','Δ G2 − G0','Δ G2 − G1')
    for v in b['cells']:
        row(v['unseen'],v['known'],*(pct(v['metrics'][c]) for c in (G0,G1,G2)),*(fmt(v['paired'][c]) for c in (G0,G1)))
    for c,x in b['counts'].items():
        f,k,v = x['worst']
        lines += ['',f"Against {c}, {x['positive']} positive, {x['negative']} negative and {x['zero']} tied point differences. "
                  f"{x['ci_positive']} intervals entirely above zero and {x['ci_negative']} entirely below. "
                  f"Worst observed cell with {f} unseen and {k} known was {fmt(v)} pp."]
    lines += ['','These are relative performance changes on the same stream. Negative cells indicate possible forgetting. '
              'The cell intervals are unadjusted and the worst observed cell was selected after evaluation.','',
              '## C. Supervision and routing','',
              'L1a is S25 L1_T3A with ground-truth feedback. L1c applies the same supervised running sums, 24-arrival minimum, both-class support and bounded negative score rank independently within each G2 route. '
              'Both start with the frozen classifier. L1b follows the [T3A reference implementation](https://raw.githubusercontent.com/matsuolab/T3A/master/domainbed/adapt_algorithms.py) '
              'with binary weights ±w/2 in standardized coordinates, frozen-margin pseudo-labels, and the 100 lowest-entropy supports per class. '
              'It includes each current observation before scoring, updates on active Audio ticks in time order and uses no stream labels or supervised threshold. '
              'The support limit and binary representation were fixed for this audit. Scores measure these specific implementations.']
    header('Pair','Arm','Macro BA','FPR','Δ BA G2 − arm','Δ FPR G2 − arm')
    for d in (A,M,C):
        r = primary(d)
        for c in (LB,LA,LC,V0):
            row(d,G2 if c==V0 else c,pct(r['metrics'][c]['macro']),pct(r['metrics'][c]['fpr']),
                diff(r,V0,c,'macro'),diff(r,V0,c,'fpr'))
    lines += ['','## Bootstrap scope','',
              'Audio resamples 203 source groups across orders and views, with 6,000 draws separately for archive verification. '
              'Medical resamples images within department and label, sharing multiplicities across orders and folds. '
              'Agent-7B and Agent-Qwen3-8B use Agent-SafetyBench case resampling within regime and label. '
              'AgentDojo resamples user tasks within suite. The JSON also includes the archived alternative Qwen3 instruction-hash and AgentDojo suite-by-label schemes, '
              'paired Visit 2 and Error90 intervals, and raw order counts. Promotion decisions are attributed to their triggering arrival for resampling. '
              'All intervals condition on the observed trajectories and do not represent uncertainty from new orders.','']
    return '\n'.join(lines)

if __name__ == '__main__':
    worker() if '--worker' in sys.argv else launch()
