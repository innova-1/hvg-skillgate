"""Run locally with python -B scripts/s19_hierarchical_skill_consolidation.py [--pilot].
Only the launcher writes files. Prior evaluators are loaded in memory on serverx52.
"""
import ast
import hashlib
import json
import multiprocessing as mp
import os
import random
import signal
import socket
import subprocess
import sys
import time
import types
import zlib
from collections import Counter, defaultdict, deque
from pathlib import Path

ROOT = Path('${HVG_CACHE_ROOT:-./cache}')
PYTHON = 'python3'
DOMAINS = ('Audio', 'Medical', 'Agent-7B')
A, M, C = DOMAINS
STATIC, SMALL, MATCH, FLAT, HIER, SPARSE, ORACLE = METHODS = (
    'G0_static', 'G1_global_cap400', 'G1_global_matched', 'G2_flat',
    'G2_hier', 'G3_hier_sparse25', 'G4_hier_oracle')
PAIRS = ((FLAT,MATCH), (HIER,STATIC), (HIER,MATCH), (HIER,FLAT), (SPARSE,STATIC), (ORACLE,MATCH))
KEYS = ('macro','pooled','visit2','return15','fpr','auc','error90')
BASE = (STATIC, SMALL, FLAT)
REF = {A:('static_deploy','global_gated','gated_skill_auto'), M:('G0','G1','G2'),
       C:('G0_static','G1_global','G2_auto')}
CAPACITY = {A:2400, M:2400, C:3200}
CLOCK = time.perf_counter


def sha(b):
    return hashlib.sha256(b).hexdigest()


def inputs(here):
    root = here.parents[1]
    hashes = {}
    def archive(name):
        raw = (root/'runs'/name/'summary.json').read_bytes()
        hashes[name] = sha(raw)
        return json.loads(raw)
    src = {}
    for k,name in zip(('s08',A,M,C), ('s08_clean_router_skill','s16b_gated_episodic_skills',
                                      's17_medical_episodic_skills','s18_agent_audit_episodic_skills')):
        src[k] = here.with_name(name+'.py').read_text(encoding='utf8')
        hashes[name] = sha(src[k].encode())
    refs = {d:archive(name) for d,name in zip(DOMAINS, ('S16b-gated-episodic-skills',
                'S17-medical-episodic-skills','S18-agent-audit-episodic-skills'))}
    assert refs[A]['s08_sha256']==hashes['s08_clean_router_skill']
    assert all(hashes[k]==v for k,v in refs[C]['sources'].items())
    s15 = archive('S15-medical-scaleup')
    assert hashes['S15-medical-scaleup']==refs[M]['s15_sha256']
    med = dict(ids=s15['ids'],hashes=s15['hashes'],orders=s15['orders'],
               routes=s15['measurements']['routes'],reference={k:s15['methods'][n]['metrics']
                    for k,n in [('G0','M_S0'),('Bank','M_SkillBank')]})
    s08 = archive('S08-clean-skill-router')
    labels,archived = {},{}
    def rows(name):
        return map(json.loads,(root/(name+'.jsonl')).read_bytes().splitlines())
    for name in ('targets','sw_targets'):
        for r in rows(name):
            if r['lang'] in ('sw','zh') or r.get('split')=='fresh':
                labels[r['id']] = (r['group'],r['positive'],r['br'])
    assert len(labels)==1840
    for scene in s08['checks']['static']:
        archived[scene] = {r['id']:(r['joint'],r['acoustic']) for r in rows('english_'+scene)}
    audio = dict(labels=labels,archived=archived,ref=s08,library=src.pop('s08'))
    return dict(src=src,refs=refs,audio=audio,med=med,hashes=hashes)


def launch():
    here = Path(__file__).resolve()
    assert sys.argv[1:] in ([],['--pilot']) or (len(sys.argv)==3 and sys.argv[1]=='--after-pilot')
    pilot = '--pilot' in sys.argv
    p = inputs(here)
    p['pilot'] = pilot
    p['prior_pilot'] = json.loads(sys.argv[2]) if len(sys.argv)==3 else None
    body = here.read_text(encoding='utf-8-sig').encode().hex().encode()+b'\n'+zlib.compress(json.dumps(p).encode(),2)
    cmd = (f'test "$(hostname -s)" = serverx52 && cd {ROOT.as_posix()} && export CUDA_VISIBLE_DEVICES="" '
           'HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 '
           'OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && '
           f"timeout -k 2s {60 if pilot else 630}s {PYTHON} -Bu -c "
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    if p['prior_pilot']:
        cmd += ' --resume'
    t = CLOCK()
    raw = subprocess.check_output(['ssh','-b','YOUR_LOCAL_BIND_IP','-p','8852','-o','BatchMode=yes',
        '-o','ConnectTimeout=8','YOUR_USER@YOUR_CLUSTER_HOST',cmd],input=body,timeout=70 if pilot else 642)
    d = json.loads(raw)
    d['ssh_wall_s'] = CLOCK()-t
    if pilot:
        print(d)
        return
    assert d['checks']['max_abs_err']<=1e-8 and d['checks']['suffix_checks']>=90
    d['prior_failed_run_s'] = p['prior_pilot'].get('prior_failed_run_s',0) if p['prior_pilot'] else 0
    d['total_server_s'] = d['elapsed_s']+d['prior_failed_run_s']
    out = here.parents[1]/'runs/S19-hierarchical-skill-consolidation'
    out.mkdir(exist_ok=True)
    for name,content in [('summary.json',json.dumps(d,indent=2,allow_nan=False)+'\n'), ('report.md',report(d))]:
        path = out/name
        path.write_bytes(content.encode())
        assert path.read_bytes()==content.encode()
        print(path)
    print(d['status'],d['checks'],d['ssh_wall_s'])


def parts(src, names):
    found = [ast.get_source_segment(src,n) for n in ast.parse(src).body
             if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert len(found)==len(names)
    return '\n\n'.join(found)


def module(domain, src):
    from scipy.special import expit
    from scipy.optimize import minimize
    from scipy.linalg import solve_triangular
    m = types.ModuleType('s19_'+domain.replace('-','_'))
    sys.modules[m.__name__] = m
    m.__file__ = str(ROOT/(m.__name__+'.py'))
    m.np,m.expit,m.minimize,m.solve_triangular,m.ACTIVE = np,expit,minimize,solve_triangular,np.array([True])
    code = src[domain]
    if domain==C:
        # Omit model extraction and its configuration entirely.
        code = code[:code.index('def extract(')] + code[code.index('LAM_W, LAM_B'):]
        code = '\n'.join(line for line in code.splitlines() if not line.startswith('MODEL ='))
    exec(compile(code,m.__file__,'exec'),vars(m))
    if domain!=A:
        exec(parts(src[A],('consolidate','calibrate','gate_head')),vars(m))
    if domain==C:
        helpers = parts(src[M],('validate','score','Memory','Router'))
        exec(helpers.replace('len(sims)<6','len(sims)<8').replace('def __init__(self):\n        self.buffer = deque(maxlen=CAP)',
             'def __init__(self,cap=CAP):\n        self.buffer = deque(maxlen=cap)'),vars(m))
    # Keep the original solver callable for a direct primal vs row-space test.
    original = parts(src[A],('consolidate',))
    lo,hi = original.index('    try:'),original.index('    def objective')
    import textwrap
    fast = (original[:lo]+'    if len(samples) >= x.shape[1] or len(samples) > 1000:\n'
            '        design = x\n    else:\n'+textwrap.indent(original[lo:hi],'    ')+original[hi:])
    m.original = m.consolidate
    exec(fast,vars(m))
    exec(fast.replace('def consolidate(', 'def primal(').replace('if len(samples) >= x.shape[1] or len(samples) > 1000:', 'if True:'),vars(m))
    rng = np.random.default_rng(1227)
    records = [[(rng.normal(size=96),rng.normal(),i%2)] for i in range(40)]
    h0,h1 = m.original(records)[0],m.primal(records)[0]
    m.primal_error = float(np.max(abs(h0-h1)))
    assert m.primal_error<1e-8
    assert (m.LAM_W,m.LAM_B,m.CAP,m.N_MIN,m.MIN_CLASS,m.GAMMAS,m.MARGIN,m.PENALTY,m.ANCHOR_NEG)==(
        10.,.5,400,24,6,(0.,.5,1.),.005,.5,10)
    return m


def prepare(domain,p):
    m = module(domain,p['src'])
    ref = p['refs'][domain]
    if domain==A:
        data,threshold,checks = m.load_s08(p['audio'])
        assert threshold==ref['threshold'] and checks['max_static_logit_error']==0
        orders = []
        for seed,s in zip(m.s08.SEEDS,ref['streams']):
            blocks = m.s08.schedule(data,seed)
            assert seed==s['seed'] and [[b[0][0],len(b)] for b in blocks]==s['blocks']
            rows = sum(blocks,[])
            n = len(rows)
            labels = [r[4] for r in rows]
            fb = [hashlib.sha256(f'{seed}/{i}'.encode()).digest()[0]<64 for i in range(n)]
            masks = {k:np.zeros(n,bool) for k in m.WINDOWS}
            offset = 0
            for j,b in enumerate(blocks):
                end = offset+len(b)
                if j<4:
                    masks['visit1_early'][offset:offset+20] = True
                    masks['visit1_late'][offset+20:end] = True
                else:
                    masks['visit2'][offset:end] = True
                    masks['return15'][offset:offset+15] = True
                offset = end
            changes = []
            for cut in (n//3,2*n//3):
                sh = labels[:cut]+random.Random(seed+cut).sample(labels[cut:],n-cut)
                assert sh!=labels
                changes.append((cut,sh))
            orders.append((range(n),fb,changes,masks,rows))
    elif domain==M:
        data = m.prepare(p['med'])
        m.check_baselines(data,p['med'])
        orders = m.schedules(data,p['med'])
    else:
        data = m.prepare()
        orders = m.schedules(data)
        assert data['ids']==ref['ids'] and np.flatnonzero(orders[0][1]).tolist()==ref['settings']['feedback_indices']
        assert all(o[0].tolist()==s['order'] for o,s in zip(orders,ref['streams']))
    assert len(orders)==5
    ENV[domain] = (m,data,orders,ref)
    print(domain,'inputs verified',round(CLOCK()-START,2),flush=True)


def rebase(turn,anchor):
    # Preserve both the raw tick supervision and the full validation/calibration stream.
    obs,x,base = turn.features
    z = np.asarray(base)+anchor[0]+x@anchor[1:]
    records = [(v,b+anchor[0]+v@anchor[1:],y) for v,b,y in turn.record]
    return turn._replace(features=(obs,x,z),record=records)


class Memory:
    def __init__(self,capacity):
        self.buffer = deque(maxlen=capacity)
        self.head = None
        self.n = 0
        self.due = 24
        self.fits = []

    def add(self,m,turn,anchor=None):
        self.n += 1
        self.buffer.append(turn)
        if hasattr(m,'MILESTONES'):
            if self.n not in m.MILESTONES and not (self.n>m.MILESTONES[-1] and self.n%m.STEP==0):
                return
        else:
            if self.n<self.due:
                return
            self.due += 15 if self.n<50 else 25
        start = CLOCK()
        turns = list(self.buffer)
        if anchor is not None:
            turns = [rebase(t,anchor) for t in turns]
        residual,info = m.gate_head(turns)
        # None is a live fallback, whereas addition creates a detached snapshot.
        self.head = residual if anchor is None or residual is None else anchor+residual
        self.fits.append(dict(n=self.n,ms=1000*(CLOCK()-start),**info))


def state(memories):
    # Audit both the exact parameters and the feedback held by every occupied FIFO.
    return {k:(v.n,len(v.buffer),tuple(t.label for t in v.buffer),
               None if v.head is None else sha(v.head.tobytes())) for k,v in memories.items()}


def replay(domain,j,codes,change=None):
    m,data,orders,ref = ENV[domain]
    order,fb,changes,_ = orders[j][:4]
    audio = domain==A
    n = len(order)
    rows = orders[j][4] if audio else None
    labels = [r[4] for r in rows] if audio else data['y']
    if change is not None:
        labels = changes[change][1]
    sparse = SPARSE in codes
    assert not sparse or codes==(SPARSE,)
    # The dense hierarchies share one exact matched global trajectory. Global audio
    # feedback always uses that head's own crossings, independently of the specialist.
    glob = Memory(CAPACITY[domain]) if any(c in codes for c in (MATCH,HIER,ORACLE,SPARSE)) else None
    slots = {c:defaultdict(lambda:Memory(m.CAP)) for c in codes}
    auto = any(c in codes for c in (FLAT,HIER,SPARSE))
    router = (m.s08.Policy('R1') if audio else m.Router()) if auto else None
    routes = np.zeros(n,int)
    preds = {c:np.empty(n,int if audio else float) for c in codes}
    glob_pred = np.empty(n,int if audio else float)
    events = {c:[] for c in codes}
    snapshots = {}
    ns = 0
    used = Counter()
    counts = {c:defaultdict(Counter) for c in codes}
    for pos,i in enumerate(order):
        if audio:
            scene,_,feat,times,_ = rows[i]
            regime = m.s08.SCENES.index(scene)
            def predict(head):
                return m.crossing(feat,head)
        else:
            regime = int(data['d'][i])
            x,b = data['x'][i],data['base'][i]
            def predict(head):
                return m.score(x,b,head)
        if auto:
            start = time.perf_counter_ns()
            k = router.centered_route(feat[0]) if audio else router.route(data['images'][i],data['mu'],data['sd'])
            ns += time.perf_counter_ns()-start
            routes[i] = k
        live = glob.head if glob else None
        if glob:
            glob_pred[i] = predict(live)
        selected = {}
        for c in codes:
            index = regime if c==ORACLE else k if c in (FLAT,HIER,SPARSE) else 0
            counts[c][index][regime] += 1
            mem = slots[c][index]
            head = mem.head
            if c in (HIER,SPARSE,ORACLE):
                if head is None:
                    head = live
                else:
                    used[c] += 1
            selected[c] = (mem,head)
            preds[c][i] = glob_pred[i] if c==MATCH or (glob and head is live) else predict(head)
        if glob and pos in (changes[0][0],changes[1][0]):
            snapshots[pos] = (state({'global':glob}),{c:state(slots[c]) for c in codes})
        if auto and audio:
            router.finish(feat[0],k,None)
        # The first access to this exposure's feedback follows every prediction.
        label = labels[i]
        if audio:
            for c in codes:
                events[c].append(m.s08.outcome(times,label,preds[c][i]))
        if sparse and not fb[i if domain==C else pos]:
            continue
        def turn(head,tick):
            if audio:
                event = m.s08.outcome(times,label,tick)
                return m.Turn(feat,times,label,m.supervise(feat,head,tick,times,label,event))
            return m.Turn(((None,m.ACTIVE),x[None,:],(b,)),(int(label),),[(x,b,int(label))])
        if glob:
            glob.add(m,turn(live,glob_pred[i]))
        for c,(mem,head) in selected.items():
            if c not in (STATIC,MATCH):
                mem.add(m,turn(head,preds[c][i]),glob.head if c in (HIER,SPARSE,ORACLE) else None)
    if glob:
        assert glob.n==(sum(fb) if sparse else n)
    result = {}
    for c in codes:
        memories = {0:glob} if c==MATCH else slots[c]
        assert sum(v.n for v in memories.values())==(0 if c==STATIC else sum(fb) if sparse else n)
        result[c] = dict(values=events[c] if audio else preds[c],pred=preds[c],routes=routes,
            diagnostics=dict(routing_us=ns/1e3/n if c in (FLAT,HIER,SPARSE) else None,
                occupancy=len(memories),purity_pct=100*sum(max(x.values()) for x in counts[c].values())/n,
                specialized=used[c],exposures=n,feedback=sum(v.n for v in memories.values()),
                retained=sum(len(v.buffer) for v in memories.values()),
                global_retained=len(glob.buffer) if glob and c in (HIER,SPARSE,ORACLE) else 0),
            fits={k:v.fits for k,v in memories.items()})
    return result,snapshots,glob_pred,glob.fits if glob else []


def pilot_job(arg):
    d,kind = arg
    m,data,orders,ref = ENV[d]
    order,fb = orders[0][:2]
    if kind=='hier':
        replay(d,0,(MATCH,HIER,ORACLE))
        return
    if kind=='sparse':
        replay(d,0,(SPARSE,))
        return
    c = kind
    got = replay(d,0,(c,))[0][c]
    name = REF[d][BASE.index(c)]
    code = name if d==C else ('G0','G1','G2')[BASE.index(c)]
    stream = ref['streams'][0]
    if d==A:
        decisions,events,_ = m.play(orders[0][4],code,stream['seed'])
        assert got['values']==events
        routes,pred = zip(*decisions)
        archived = {r['slot']:r['fits'] for r in stream['slots'][name]}
    else:
        pred,routes,_,_ = m.play(data,code,order,fb,data['y'])
        archived = {r['k']:r['fits'] for r in stream['methods'][name]['memory']}
        if d==M:
            keep = np.argsort(-abs(pred),kind='stable')[:round(.9*len(pred))]
            assert int(((pred>0)!=data['y'])[keep].sum())==stream['methods'][name]['errors90']
    assert np.array_equal(got['routes'],routes)
    err = float(np.max(np.abs(got['pred']-pred)))
    assert err<=1e-8
    def decisions(fits):
        return {k:[(f['n'],f['reason'],f['gamma'],f.get('scores')) for f in values] for k,values in fits.items()}
    assert decisions(got['fits'])==decisions(archived),(d,c)
    return err


def run_order(arg):
    d,j = arg
    m,data,orders,ref = ENV[d]
    order,fb,changes,_ = orders[j][:4]
    out = replay(d,j,BASE)[0]
    checks = 0
    for codes in ((MATCH,HIER,ORACLE),(SPARSE,)):
        result,states,global_pred,gfits = replay(d,j,codes)
        out.update(result)
        for c in codes:
            if c!=MATCH:
                result[c]['global_fits'] = gfits
        for idx,(cut,sh) in enumerate(changes):
            orig = [r[4] for r in orders[j][4]] if d==A else data['y']
            assert all(orig[i]==sh[i] for i in order[:cut]) and any(orig[i]!=sh[i] for i in order[cut:])
            altered,other,gl,_ = replay(d,j,codes,idx)
            prefix = list(order[:cut+1])
            assert states[cut]==other[cut] and np.array_equal(global_pred[prefix],gl[prefix])
            for c in codes:
                if c==MATCH:
                    continue
                assert np.array_equal(result[c]['pred'][prefix],altered[c]['pred'][prefix])
                assert np.array_equal(result[c]['routes'],altered[c]['routes'])
                checks += 1
    assert all(np.array_equal(out[FLAT]['routes'],out[c]['routes']) for c in (HIER,SPARSE))
    assert checks==6
    print(d,'order',j+1,'verified',round(CLOCK()-START,2),flush=True)
    return {c:out[c]['values'] for c in METHODS},{c:out[c]['diagnostics'] for c in METHODS},{
        c:([f for fs in out[c]['fits'].values() for f in fs],out[c].get('global_fits',[])) for c in METHODS},checks


def gate_stats(d,fits):
    excluded = ('support','single_class_split') if d==C else ('support',)
    eligible = [f for f in fits if f['reason'] not in excluded]
    promoted = sum(f['gamma']>0 for f in eligible)
    return dict(scheduled=len(fits),eligible=len(eligible),promoted=promoted,
                promotion_pct=100*promoted/len(eligible) if eligible else None,
                reasons=dict(Counter(f['reason'] for f in fits)),
                consolidation_ms=float(np.mean([f['ms'] for f in eligible])) if eligible else None)


def diagnostics(d,results):
    out = {}
    for c in METHODS:
        rows = [r[1][c] for r in results]
        n = sum(r['exposures'] for r in rows)
        hier = c in (HIER,SPARSE,ORACLE)
        gates = [gate_stats(d,[f for r in results for f in r[2][c][idx]]) for idx in (0,1)]
        out[c] = dict(orders=rows,feedback=sum(r['feedback'] for r in rows),
            routing_us=float(np.mean([r['routing_us'] for r in rows])) if rows[0]['routing_us'] is not None else None,
            purity_pct=float(np.mean([r['purity_pct'] for r in rows])),
            specialist_exposures=sum(r['specialized'] for r in rows) if hier else None,
            specialist_pct=100*sum(r['specialized'] for r in rows)/n if hier else None,
            global_gate=gates[1] if hier else None,**gates[0])
    return out


def audio_metrics(m,orders,matrix,ref):
    s = m.s08
    s.METHODS = s.CODES = METHODS
    s.PAIRS = PAIRS
    cases = sum([o[4] for o in orders],[])
    e = np.array([matrix[c].ravel() for c in METHODS])
    sections = s.bootstrap(cases,e,['pooled',*s.SCENES])
    for k in m.WINDOWS:
        idx = np.flatnonzero(np.concatenate([o[3][k] for o in orders]))
        assert len(idx)==ref['checks']['window_sizes'][k]
        sections.update(s.bootstrap([cases[i] for i in idx],e[:,idx],[k]))
    assert sections['pooled']['sampled_clusters']==203 and all(q['valid_draws']==6000 for q in sections.values())
    err = {}
    for c,name in zip(BASE,REF[A]):
        errors = []
        for k,old in ref['metrics'].items():
            got = sections[k]['metrics'][c]
            expected = old['metrics'][name]
            assert got.keys()==expected.keys()
            errors.extend(float(np.max(abs(np.asarray(got[q])-expected[q]))) for q in got)
        err[c] = max(errors)
    assert max(err.values())<=1e-8,err
    metrics = {c:{k:[v['ba_pct'],*v['ci95_pct']] for k,q in sections.items()
                  for v in [q['metrics'][c]]} for c in METHODS}
    diffs = {a+' - '+b:{k:[v['pp'],*v['ci95_pp']] for k,q in sections.items()
             for v in [q['paired'][a+'-'+b]]} for a,b in PAIRS}
    # The S08 function returns FP counts but no FP intervals. Repeat its exact draws.
    groups,idx = np.unique([r[1] for r in cases],return_inverse=True)
    g = len(groups)
    w = np.random.default_rng(1227).multinomial(g,[1/g]*g,size=6000)
    neg = np.array([not r[4][0] for r in cases])
    den = w@np.bincount(idx,weights=neg,minlength=g)
    assert min(den)>0
    raw = {}
    for c,events in zip(METHODS,e):
        raw[c] = 100*(w@np.bincount(idx,weights=events=='fp',minlength=g))/den
        metrics[c]['fpr'] = [sections['pooled']['metrics'][c]['fp_pct'],*np.percentile(raw[c],[2.5,97.5]).tolist()]
    for a,b in PAIRS:
        diffs[a+' - '+b]['fpr'] = [metrics[a]['fpr'][0]-metrics[b]['fpr'][0],
                                    *np.percentile(raw[a]-raw[b],[2.5,97.5]).tolist()]
    return metrics,diffs,err


def evaluate(d,results):
    m,data,orders,ref = ENV[d]
    matrix = {c:np.stack([r[0][c] for r in results]) for c in METHODS}
    if d==A:
        metrics,diffs,errors = audio_metrics(m,orders,matrix,ref)
    else:
        m.KEYS = KEYS
        if d==M:
            m.PAIRS = [a+'-'+b for a,b in PAIRS]
            metrics,pairs,_ = m.bootstrap(data,orders,matrix,dict(reference={}))
            diffs = {p.replace('-',' - '):v for p,v in pairs.items()}
        else:
            m.DATA,m.ORDERS,m.MATRIX,m.METHODS,m.PAIRS = data,orders,matrix,METHODS,PAIRS
            m.GROUPS = [np.flatnonzero((data['d']==k)&(data['y']==b)) for k in range(7) for b in (0,1)]
            metrics,diffs = m.bootstrap(mp.get_context('fork'),False)
        errors = {}
        for c,name in zip(BASE,REF[d]):
            old = ref['metrics'][name]
            assert old.keys()==metrics[c].keys()
            errors[c] = max(float(np.max(abs(np.asarray(metrics[c][k])-v))) for k,v in old.items())
        assert max(errors.values())<=1e-8,(d,errors)
    checks = sum(r[3] for r in results)
    assert checks>=30 and matrix[STATIC].size=={A:9755,M:6780,C:6650}[d]
    print(d,'archive errors',errors,'elapsed',round(CLOCK()-START,2),flush=True)
    return dict(metrics=metrics,paired=diffs,diagnostics=diagnostics(d,results),
                checks=dict(errors=errors,max_abs_err=max(errors.values()),suffix_checks=checks,
                            exposures=int(matrix[STATIC].size),primal_error=m.primal_error),
                settings=dict(cap=m.CAP,matched=CAPACITY[d],target=m.TARGET,guard=m.GUARD,
                              milestones='24,35,50,75,100,150,200,300 then +100' if d==A else '24,39,54 then +25',
                              units=203 if d==A else len(data['y']),draws=6000 if d==A else 5000))


def worker():
    global ENV,START,np,scipy
    START = CLOCK()
    if '--resume' not in sys.argv:
        signal.alarm(60)
    sys.stdout = sys.stderr
    assert socket.gethostname().split('.')[0]=='serverx52' and Path.cwd()==ROOT and os.environ['CUDA_VISIBLE_DEVICES']==''
    import numpy as np
    import scipy
    p = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    ENV = {}
    ctx = mp.get_context('fork')
    for d in (M,C):
        prepare(d,p)
    if p['prior_pilot']:
        pilot = p['prior_pilot']
        assert pilot['elapsed_s']<60 and pilot['max_prediction_error']<=1e-8 and pilot['archived_gate_decisions_match']
        prepare(A,p)
        assert all(ENV[d][0].primal_error==pilot['primal_error'][d] for d in DOMAINS)
    else:
        pilot = run_pilot(ctx,p)
    if p['pilot']:
        json.dump(pilot,sys.__stdout__)
        return
    full_run(ctx,p,pilot)


def run_pilot(ctx,p):
    jobs = [(d,c) for d in (M,C) for c in (*BASE,'hier','sparse')]
    with ctx.Pool(len(jobs)) as pool:
        first = pool.map_async(pilot_job,jobs)
        prepare(A,p)
        errs = first.get()
    with ctx.Pool(5) as pool:
        errs += pool.map(pilot_job,[(A,c) for c in (*BASE,'hier','sparse')])
    pilot = dict(elapsed_s=CLOCK()-START,orders=1,max_prediction_error=max(v for v in errs if v is not None),
                 archived_gate_decisions_match=True,primal_error={d:ENV[d][0].primal_error for d in DOMAINS})
    assert pilot['elapsed_s']<60
    signal.alarm(0)
    print('Pilot passed',pilot,flush=True)
    return pilot


def full_run(ctx,p,pilot):
    jobs = [(d,j) for d in DOMAINS for j in range(5)]
    with ctx.Pool(15) as pool:
        runs = dict(zip(jobs,pool.map(run_order,jobs)))
    domains = {d:evaluate(d,[runs[d,j] for j in range(5)]) for d in DOMAINS}
    checks = dict(max_abs_err=max(v['checks']['max_abs_err'] for v in domains.values()),
                  suffix_checks=sum(v['checks']['suffix_checks'] for v in domains.values()),
                  exposures=sum(v['checks']['exposures'] for v in domains.values()))
    assert checks['exposures']==23185 and checks['suffix_checks']>=90 and checks['max_abs_err']<=1e-8
    wins = {d:all(domains[d]['paired'][HIER+' - '+b][k][1]>0 for b in (STATIC,MATCH)
                  for k in ('macro','pooled','visit2')) for d in (A,M)}
    agent = domains[C]['paired'][HIER+' - '+MATCH]
    wins[C] = agent['macro'][0]>=0 and agent['fpr'][0]<=0
    out = dict(status='COMPLETED' if all(wins.values()) else 'FALSIFIED',host='serverx52',cpu_only=True,
               elapsed_s=CLOCK()-START+(pilot['elapsed_s'] if p['prior_pilot'] else 0),checks=checks,pilot=pilot,domains=domains,criteria_met=wins,
               sources=p['hashes'],numpy=np.__version__,scipy=scipy.__version__,
               settings=dict(seed=1227,lam_w=10.,lam_b=.5,anchor_neg=10,min_class=6,min_n=24,
                             gammas=[0,.5,1],margin=.005,penalty=.5,train_fraction=.65,orders=5))
    json.dump(out,sys.__stdout__,allow_nan=False,default=lambda v:v.item())


def report(d):
    ch = d['checks']
    lines = ['# S19 | Hierarchical skill consolidation','',
        f"**{d['status']}** for the joint hypothesis. {ch['exposures']:,} exposures across five orders per domain. "
        f"CPU only on serverx52. Pilot {d['pilot']['elapsed_s']:.3f} s, successful run including pilot "
        f"{d['elapsed_s']:.3f} s. Maximum archive error {ch['max_abs_err']:.3g}. "
        f"{ch['suffix_checks']} suffix checks passed.",'',
        '## Findings','',
        'The fairness audit compares flat skills with one global FIFO of 2,400 records for Audio and Medical '
        'and 3,200 for Agent. Each matched FIFO can retain its whole order. The hierarchy also stores '
        'slot FIFOs of up to 400 each. Its total replay storage can exceed the matched global budget.','']
    if d.get('prior_failed_run_s'):
        lines[4:4] = [f"Total CPU-server wall time was approximately {d['total_server_s']:.2f} s including "
                      f"{d['prior_failed_run_s']:.2f} s from a prior run that failed during version reporting "
                      "after verification. The rerun used the same evaluation and seeds.",'']
    def table(header,rows):
        lines.extend(['|'+'|'.join(header)+'|','|'+'---|'*len(header)])
        lines.extend('|'+'|'.join(row)+'|' for row in rows)
        lines.append('')
    def fmt(x):
        return '-' if x is None else f'{x:.4f}'
    def delta(v):
        return f'{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]'
    def verdict(v):
        return 'higher' if v[1]>0 else 'lower' if v[2]<0 else 'inconclusive'
    for name,r in d['domains'].items():
        pairs = r['paired']
        f,h = [pairs[c+' - '+MATCH] for c in (FLAT,HIER)]
        cap = r['metrics'][SMALL]['macro'][0]
        gain = r['metrics'][MATCH]['macro'][0]-cap
        lines += [f"**{name}**. Expanding the global FIFO changed macro BA by {gain:+.4f} pp. "
                  f"Flat vs matched was {delta(f['macro'])} pp ({verdict(f['macro'])}). "
                  f"Hierarchical vs matched was {delta(h['macro'])} pp ({verdict(h['macro'])}), "
                  f"with FPR changing by {delta(h['fpr'])} pp. "
                  f"Domain criterion met = {d['criteria_met'][name]}.",'']
    med = d['domains'][M]['paired']
    agent = d['domains'][C]['paired']
    lines += ['For Medical, the pooled BA differences for hierarchical skills were '
              f"{delta(med[HIER+' - '+STATIC]['pooled'])} pp against static and "
              f"{delta(med[HIER+' - '+MATCH]['pooled'])} pp against matched global. "
              "Both intervals include zero, even though macro and visit-2 BA improved.",'',
              f"On Agent, the FPR gap relative to matched global went from {delta(agent[FLAT+' - '+MATCH]['fpr'])} pp "
              f"for flat skills to {delta(agent[HIER+' - '+MATCH]['fpr'])} pp for hierarchical skills. "
              "The macro BA loss reversed, but the remaining FPR increase excludes zero. "
              "That alone rules out the joint claim even under a macro-only reading of the Audio and Medical objectives.",'']
    lines += ['For Audio and Medical, this report interprets a broad win as positive paired lower bounds on macro, pooled and visit-2 '
              'BA against both static and matched global. The Agent criterion compares point estimates for '
              'macro BA (at least matched) and FPR (at most matched). No equivalence margin was specified. '
              'A confidence interval containing zero cannot establish equivalence.','',
              'BA, FPR, Error90 and usage rates are percentages. AUROC is on the 0 to 1 scale. '
              'Contrasts show point differences and percentile 95% intervals in percentage points except AUROC, '
              'which uses raw differences. Lower FPR and Error90 are favorable.','']
    for name,r in d['domains'].items():
        cfg,q = r['settings'],r['checks']
        keys = KEYS[:5] if name==A else KEYS
        headings = ['Macro','Pooled','Visit-2','Return-15','FPR','AUROC','Error90'][:len(keys)]
        lines += ['## '+name,'',f"{q['exposures']:,} exposures, {cfg['units']:,} resampling units, "
                  f"{cfg['draws']:,} draws. Archive error {q['max_abs_err']:.3g}, "
                  f"{q['suffix_checks']} suffix shuffles. Target {cfg['target']:.0%}, guard {cfg['guard']:.0%}. "
                  f"Milestones at {cfg['milestones']}.",'']
        table(['Method',*headings],[[c,*[fmt(row[k][0]) for k in keys]] for c,row in r['metrics'].items()])
        table(['Contrast',*headings],[[p,*[delta(row[k]) for k in keys]] for p,row in r['paired'].items()])
        rows = []
        for c,t in r['diagnostics'].items():
            glob = t['global_gate'] or (t if c in (MATCH,SMALL) else {})
            slot = t if c in (FLAT,HIER,SPARSE,ORACLE) else {}
            n = slot.get('eligible',0)
            spec = t['specialist_pct']
            rows.append([c,str(t['feedback']),fmt(t['purity_pct']) if slot else '-',
                         f"{t['promoted']}/{n}" if n else '-',fmt(slot.get('promotion_pct')),fmt(spec),
                         fmt(100-spec if spec is not None else None),fmt(t['routing_us']),
                         fmt(slot.get('consolidation_ms')),fmt(glob.get('consolidation_ms'))])
        table(['Method','Feedback','Purity %','Promoted/eligible','Promoted %','Specialist %',
               'Live fallback %','Route us','Slot ms','Global ms'],rows)
    lines += ['## Protocol and limits','',
        'Each prediction precedes feedback. On a shared milestone the global update runs first. '
        'The slot uses that live global offset on its retained examples, with the original chronological '
        '65/35 gate. Gamma zero leaves the global head unchanged. Positive blends use past-negative bias '
        'calibration. A promotion snapshots the combined head. A failed gate clears the snapshot. '
        'Global audio tick selection follows its own crossings. Slots use the deployed decision for feedback.','',
        'The original masks apply by seed and position for Audio, position for Medical, and case ID for Agent. '
        'The original Audio namespaces are unchanged. The requested six-slot budget sets the matched capacity. '
        'Actual slot counts and retained records per order are in summary.json.','',
        'Promotion rates count eligible updates. As in the archives, support failures are excluded, and Agent '
        'also excludes single-class splits. Flat promotion is against static. Specialist use and live fallback '
        'count actual predictions, including warm-up. Routing measures automatic route selection only. '
        'Consolidation is the mean per eligible gate, including offset computation, validation and refitting.','',
        'The bootstrap resamples Audio sources jointly across orders and views, Medical images within department '
        'and label, and Agent cases within regime and label. Seed 1227. Visit-2 pools Audio turns and averages '
        'regime BA on Medical and Agent. Return-15 pools the first 15 per returning block. Error90 measures '
        'error among the 90% largest absolute margins per order. Intervals condition on realized trajectories '
        'and are unadjusted. Agent case resampling does not account for repeated instruction hashes.','',
        'The pilot compared original and new baseline predictions, routes and archived gate decisions. '
        f"Maximum prediction error {d['pilot']['max_prediction_error']:.3g}. The small solver check compared "
        f"primal and row-space coefficients with maximum error {max(d['pilot']['primal_error'].values()):.3g}. "
        'The full reproduction gate compared every archived baseline metric and interval, including Audio counts. '
        'Each hierarchy was rerun with two shuffled suffixes per order. Exact predictions through the first '
        'shuffled step, routes throughout, and global and slot parameters and retained labels before that '
        'feedback were checked.','']
    return '\n'.join(lines)


if __name__=='__main__':
    worker() if '--worker' in sys.argv else launch()
