"""S42. Run locally with python -B scripts/s42_medical_dojo_mechanism_audit.py --pilot, then without --pilot."""
import hashlib
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import types
import zlib
from collections import deque
import multiprocessing.pool
from pathlib import Path
from time import perf_counter as clock

SPRINT = 'S42-medical-dojo-mechanism-audit'
MC, MED, LO, DJ = NAMES = ('MedMNIST-16way-LODO','Medical','Medical LODO','Dojo Qwen2.5-7B')
O, S, N = CONDITIONS = ('Original','Shuffled','Shuffled_NoEMA')
G0, G1, F, V, T = ARMS = ('G0_static','G1_global_proper','G2_flat_proper','FixedAvg_GF','G2_tristack')
OLD = G0,G1,F,T
PAIRS = [(T,V),(T,G1),(T,F),(V,G1),(F,G1)]
SHORT = dict(zip(ARMS,('Static','Global','Flat','FixedAvg_GF','Tri-Stack')))
SHUFFLE = 20261228
SIZE = dict(zip(NAMES,(27120,6780,27120,3275)))
SEED,DRAWS = 1227,5000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload(here,pilot):
    root = here.parents[1]
    hashes = {}
    def read(path):
        raw = path.read_bytes()
        hashes[path.relative_to(root).as_posix()] = sha(raw)
        return raw
    def archive(tag):
        path, = (root/'runs').glob('S'+tag+'-*/summary.json')
        return json.loads(read(path))
    a,b = archive('39'),archive('40')
    src = {}
    for tag in '16b 17 18 19 20 20b 21 23 26 34 37 39 40'.split():
        path, = here.parent.glob('s'+tag+'_*.py')
        src[tag] = read(path).decode('utf-8-sig').replace('\r\n','\n')
    med,lodo,dojo,geo,prev = map(archive,('15','23','21b','34','35'))
    for k,digest in hashes.items():
        if k.startswith(('runs/S39-','runs/S40-')):
            continue
        key = k.split('/')[-1] if k.startswith('scripts/s39_') else k
        pins = [book[key] for book in (a['pilot']['hashes'],b['sources']) if key in book]
        assert pins and set(pins)=={digest}, k
    assert med['orders']==lodo['orders'] and a['seed']==b['seed']==SEED and a['draws']==b['draws']==DRAWS
    refs = {n:b['domains'][n] for n in (MED,LO,DJ)}
    for row in refs.values():
        for q in row['orders']:
            del q['logs']
    p = dict(src=src,pilot=pilot,med=dict(ids=med['ids'],hashes=med['hashes'],orders=med['orders'],
        routes=med['measurements']['routes']),folds=lodo['folds'],med_hash=lodo['sources']['med_array'],
        dojo=dict(meta=dojo['meta'],streams=dojo['streams']),specs=dict(geo['router'],dojo=prev['domains'][DJ]['spec'][0]),
        ref=refs,warm=a['warmup'],mc_ref=a['domains'][MC],mc_folds=a['folds'],audits=a['audits'],
        cadence=b['cadence'],prior_eval_s=b['worker_s']-b['replay_s']-b['setup_s'])
    core = here.read_bytes().split(b'\n# Local reporting only')[0]
    hashes[here.name+' (replay)'] = sha(core)
    return core,hashes,p


def module(tag,source=None,**extra):
    obj = types.ModuleType('archived_'+tag)
    obj.__dict__.update(np=np,**extra)
    exec(compile(P['src'][tag] if source is None else source,'<S'+tag+'>','exec'),vars(obj))
    return obj


def replace(code,old,new):
    assert code.count(old)==1,old
    return code.replace(old,new)


def setup():
    global mc,bi,lo,dojo,sets,folds,norders
    from scipy.special import logsumexp,expit
    from scipy.optimize import minimize,brentq,_lbfgsb
    from scipy.linalg import cholesky,solve_triangular,cho_solve
    from scipy.linalg.lapack import dpotrf,dtrtri,dpotri
    src = P['src']
    norders = 1 if P['pilot'] else 5
    folds = range(1 if P['pilot'] else 4)
    mc = module('39',logsumexp=logsumexp,minimize=minimize,brentq=brentq,_lbfgsb=_lbfgsb,
                cholesky=cholesky,solve_triangular=solve_triangular,dpotrf=dpotrf,dtrtri=dtrtri)
    # Restrict S39's loader to the archived medical cache and original dataset labels.
    code = src['39']
    exec("def load():\n    data = {}\n"+code[code.index("    with np.load('s15_cache/"):
         code.index('    for name,path in [(A,')]+'    return data\n',vars(mc))
    med = P['med']
    mc.P = dict(pilot=P['pilot'],mi=med['ids'],mh=med['hashes'],orders={mc.M:med['orders']},
        router=module('19').parts(src['17'],('unit','Router')),
        scalers={k:r['warmup']['scaler_sha'] for k,r in P['folds'].items()},
        selected={k:r['selected'] for k,r in P['warm'].items()},
        counts={k:[q['discovery']['counts'] for q in r['orders']] for k,r in P['folds'].items()})
    mc.RAW = mc.load()
    assert mc.L==MC and mc.CADENCE==P['cadence'][:len(mc.CADENCE)]
    lib = module('37',minimize=minimize,brentq=brentq,expit=expit)
    t = module('34',cholesky=cholesky,cho_solve=cho_solve,dpotri=dpotri,expit=expit)
    t.cadence,t.ref,t.setters = set(P['cadence']),module('20b'),[None,lambda n:None]
    lo = module('23')
    lo.load_inputs(dict(med,Medical=src['17'],Audio=src['16b'],s19=src['19'],s20=src['20'],sources={}))
    assert sha(lo.features.tobytes())==P['med_hash'] and lo.DEPTS==mc.DEPTS
    model = lo.m
    data = model.prepare(med)
    sets = {MED:(model,data,lo.orders,None)}
    lo.folds = {}
    for f in folds:
        (mu,sd,x,base),info = lo.folds[f] = lo.warmup(f)
        assert info==P['folds'][lo.DEPTS[f]]['warmup']
        sets[f] = model,dict(mu=mu,sd=sd,x=x,base=base,d=lo.dept,y=lo.y,images=lo.images),lo.orders,None
    # S35/S40 binds the S21 router and feature preparation to S21b's balanced cache.
    dojo = module('21',minimize=minimize,expit=expit)
    dojo.CACHE = module('26').CACHE
    meta = dojo.prepare()
    assert all(meta[k]==P['dojo']['meta'][k] for k in ('ids','split','y','test_ids','prompt_sha256','calibration'))
    dojo.VIS = np.array([r['visit2'] for r in P['dojo']['streams']])
    orders = [(np.array(r['order']),) for r in P['dojo']['streams']]
    agent = types.SimpleNamespace(Router=dojo.Router,score=model.score,Turn=model.Turn,CAP=400,ACTIVE=model.ACTIVE)
    sets[DJ] = (agent,dict(mu=dojo.MU,sd=dojo.SD,x=dojo.X,base=dojo.B,images=dojo.IM,d=dojo.D,y=dojo.Y),orders,None)
    assert len(set(zip(dojo.D,dojo.U)))==58 and dojo.SEED==model.SEED==SEED and dojo.DRAWS==model.DRAWS==DRAWS
    t.sets,t.specs = sets,{}
    for d,(_,data,_,_) in sets.items():
        if d==DJ:
            with np.load(dojo.CACHE) as z:
                warm = z['hidden'][z['split']==0].astype(float)
        else:
            mask = lo.ids[:,1]==0
            if d!=MED:
                mask &= lo.ids[:,0]!=d
                assert not np.any(mask & (lo.ids[:,0]==d))
            warm = lo.features[mask]
        t.specs[d] = t.spec((warm-data['mu'])/data['sd'],model.TARGET)
        assert t.specs[d]==P['specs']['dojo' if d==DJ else str(d)]
    lib.bind = lambda name,f,j:f if name==LO else name
    # Keep the archived proper replay, removing only the Safe and Oracle side arms.
    code = src['40']
    code = code[:code.index("if '--worker' in sys.argv:")]+code[code.index("SPRINT = "):]
    for old,new in [
        ('local = (FLAT,TRI,ORACLE)','local = (FLAT,TRI)'),
        ('outputs = (G0,G1,*local,SAFE)','outputs = (G0,G1,*local)'),
        ('heads = {G0:None,G1:live,SAFE:live_safe if chosen[TRI].count<first else safe[k]}','heads = {G0:None,G1:live}'),
        ('if a in (G1,TRI):\n                            cal = safe_head(m,store,ids,keys,h,loo,audio)',''),
        ('return values,trace,digest(routes)','return values,trace,np.array(routes)'),
        ('else m.Router()','else fresh_router(m.Router,noema)')]:
        code = replace(code,old,new)
    bi = module('40',code,s=lib,t=t,expit=expit,p={'pilot':False},fresh_router=fresh_router)
    assert (bi.M,bi.LO,bi.D)==(MED,LO,DJ)
    # No pilot-only LAPACK threading. Single-threaded reductions match the full archive.
    mc.P['pilot'] = False


def fresh_router(cls,noema):
    r = cls()
    assert r.history.maxlen==3
    if noema:
        r.history = deque(maxlen=0)
    return r


def shuffled(n):
    rng = np.random.default_rng(SHUFFLE)
    return [rng.permutation(n) for _ in range(5)]


def warm(f):
    name = mc.DEPTS[f]
    a = mc.warm(name)
    assert all(a['audit'][k]==v for k,v in P['warm'][name].items() if k!='wall_s')
    assert a['audit']['held_out_in_fit']==0
    return a


def diagnostics(d,order,route):
    assert np.array_equal(np.sort(order),np.arange(len(d))) and route.min()>=0 and route.max()<6
    counts = np.bincount(6*d+route,minlength=24).reshape(4,6)
    return dict(R=int(1+np.count_nonzero(np.diff(d[order]))),purity_pct=float(100*counts.max(0).sum()/len(d)),
        counts=counts.tolist(),order_sha256=bi.digest(order),route_sha256=bi.digest(route))


def run_mc(f,j):
    name = mc.DEPTS[f]
    a = mc.DATA[name].copy()
    mc.DATA = {name:a}
    d = sets[f][1]
    q = shuffled(len(a['y']))[j]
    a['orders'] = [a['orders'][j],q,q.copy()]
    a['routes'] = [a['routes'][j]]
    for c in (S,N):
        r = fresh_router(lo.m.Router,c==N)
        route = np.empty(len(q),int)
        for i in q:
            route[i] = r.route(d['images'][i],d['mu'],d['sd'])
        a['routes'].append(route)
    return a


class ForkWorker(mp.get_context().Process):
    # Allow an order worker to start its independent archived prefix fits.
    daemon = property(lambda self:False,lambda self,v:None)


class OrderPool(mp.pool.Pool):
    @staticmethod
    def Process(ctx,*args,**kwargs):
        return ForkWorker(*args,**kwargs)


def prefix(name,i):
    return mc.global_job((name,i,[985,*mc.CADENCE[:-2]]))[0]


def condition(job):
    name,f,j,c = job
    if name!=MC:
        return run_bin(name,f,j,c)
    name = mc.DEPTS[f]
    a = mc.DATA[name]
    i = CONDITIONS.index(c)
    with mp.get_context('fork').Pool(1) as pool:
        large = pool.apply_async(prefix,(name,i))
        banks = mc.local_paths(name,i,False)
        updates = mc.global_job((name,i,[656]))[0]
        updates.update(large.get())
    assert sorted(updates)==mc.CADENCE
    z,logs = {G0:a['base']},{}
    for arm in (G1,F,T):
        z[arm],log = mc.replay(name,i,arm,banks,updates)
        if c==O:
            assert log==P['audits'][f'{name}/{j}/{arm}'],(name,j,arm,log)
        logs[arm] = log
    diag = diagnostics(a['d'],a['orders'][i],a['routes'][i])
    diag.update(fits=sum(r['fits'] for r in logs.values()),mix=logs[T]['mixtures']['all'],
            max_gap=max(r['max_gap'] for r in logs.values()),cuts=sum(r['suffix_checks'] for r in logs.values()),
            extra_slot_embedding_bytes=max(r['extra_slot_embedding_bytes'] for r in logs.values()),audits=logs)
    return z,diag


def run_bin(name,f,j,c):
    d = bi.s.bind(name,f,j)
    _,data,orders,_ = sets[d]
    labels = bi.t.original(d,j)
    old = P['ref'][name]['orders'][(f or 0)*5+j]
    q = shuffled(len(labels))[j]
    order = orders[j][0] if c==O else q
    bi.noema = c==N
    vals,route,logs = bi.proper(name,f,j,d,labels,order,old['cuts'])
    z = {k:np.asarray(vals[k]) for k in OLD}
    diag = diagnostics(data['d'],order,route)
    if c==O:
        assert diag['route_sha256']==old['route_sha256']
        for arm in OLD:
            assert sha(z[arm].tobytes())==old['score_sha256'][arm],(name,f,j,arm)
    w = [r['mix'] for r in logs if r['arm']==T]
    diag.update(fits=len(logs),mix=[*np.sum(w,axis=0).tolist(),len(w)],
        max_gap=max(r['gap'] for r in logs),cuts=len(old['cuts'])*3,extra_slot_embedding_bytes=0)
    return z,diag


def task(key):
    start = clock()
    name,f,j = key
    if name==MC:
        saved = mc.DATA
        run_mc(f,j)
    with OrderPool(3) as pool:
        out = dict(zip(CONDITIONS,pool.map(condition,[(*key,c) for c in CONDITIONS])))
    if name==MC:
        mc.DATA = saved
    for c,(z,diag) in out.items():
        z[V] = .5*z[G1]+.5*z[F]
        diag['score_sha256'] = {k:sha(z[k].tobytes()) for k in ARMS}
        assert np.array_equal(z[G0],out[O][0][G0])
    assert out[S][1]['order_sha256']==out[N][1]['order_sha256']
    assert np.array_equal(out[S][0][G1],out[N][0][G1])
    elapsed = clock()-start
    print(key,round(elapsed,3),round(clock()-START,3),flush=True)
    return key,out,elapsed


def variants(name):
    return ('stratified','clustered') if name==DJ else ('stratified',)


def group(name):
    return folds if name in (MC,LO) else [None]


def metrics_job(job):
    c,name,kind,f,arm = job
    if name==MC:
        key = mc.DEPTS[f]
        mc.ARMS = (mc.ZERO,G0) if P['pilot'] else (mc.ZERO,*ARMS)
        mc.RESULTS = {(key,j,a):(RESULTS[name,f,j][c][0][a],) for j in range(norders) for a in ARMS}
        return mc.bootstrap(key)[0]
    # Preserve the archived VIS masks by item, even when the stream changes.
    bi.RESULTS = {(name,f,j):(RESULTS[name,f,j][c][0],) for j in range(norders)}
    if P['pilot']:
        # Static is order invariant. Check all archived reductions on this fold.
        bi.RESULTS = {(name,f,j):bi.RESULTS[name,f,0] for j in range(5)}
    return bi.binary((name,kind,f,arm))


def summarize(raw):
    interval = bi.s.interval
    return dict(metrics={a:{m:interval(v) for m,v in row.items()} for a,row in raw.items()},
        paired={a+' - '+b:{m:interval(v-raw[b][m]) for m,v in raw[a].items()}
                for a,b in PAIRS if a in raw and b in raw})


def verify(actual,ref):
    err = {}
    for arm in ((G0,) if P['pilot'] else OLD):
        row = actual['metrics'][arm]
        prev = ref['metrics'][arm]
        assert row.keys()==prev.keys()
        err[arm] = {m:max(abs(x-y) for x,y in zip(row[m],prev[m],strict=True)) for m in row}
    if not P['pilot']:
        for arm in (G1,F):
            row = actual['paired'][T+' - '+arm]
            prev = ref['paired'][arm]
            err[T+' - '+arm] = {m:max(abs(x-y) for x,y in zip(row[m],prev[m],strict=True)) for m in row}
    return err


def evaluate(out,ctx):
    med = lo.weights()
    bi.WEIGHTS = {(n,'stratified'):med for n in (MED,LO)}
    out['dojo_rejections'] = {}
    for i,kind in enumerate(variants(DJ)):
        bi.WEIGHTS[DJ,kind],out['dojo_rejections'][kind] = dojo.sample_weights(i)
    jobs = [(c,name,kind,f,a) for c in ((O,) if P['pilot'] else CONDITIONS)
            for name in NAMES for kind in variants(name) for f in group(name)
            for a in ([None] if name==MC else [G0] if P['pilot'] else ARMS)]
    with ctx.Pool(4 if P['pilot'] else 16) as pool:
        raw = dict(zip(jobs,pool.map(metrics_job,jobs,chunksize=1)))
    for c in ((O,) if P['pilot'] else CONDITIONS):
        for name in NAMES:
            schemes = out['conditions'][c][name]['schemes'] = {}
            for kind in variants(name):
                ref = P['mc_ref'] if name==MC else P['ref'][name]['schemes'][kind]
                arms = (G0,) if P['pilot'] else ARMS
                rows = []
                for f in group(name):
                    key = c,name,kind,f
                    vals = raw[key+(None,)] if name==MC else {a:raw[key+(a,)] for a in arms}
                    rows.append(vals)
                    if c==O and f is not None:
                        dept = mc.DEPTS[f]
                        prior = (P['mc_folds'] if name==MC else ref['folds'])[dept]
                        out['errors'][name+'/'+kind+'/'+dept] = verify(summarize(vals),prior)
                if P['pilot'] and name in (LO,MC):
                    continue
                avg = rows[0] if len(rows)==1 else {a:{m:np.mean([r[a][m] for r in rows],axis=0)
                              for m in rows[0][a]} for a in arms}
                summary = schemes[kind] = summarize(avg)
                if c==O:
                    out['errors'][name+'/'+kind] = verify(summary,ref)
    out['checks']['max_abs_error'] = max(v for book in out['errors'].values() for row in book.values() for v in row.values())


def worker():
    global P,START,np,RESULTS
    START = clock()
    sys.stdout = sys.stderr
    assert socket.gethostname().split('.')[0]=='serverx50' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sys.executable=='python3'
    import numpy as np
    import scipy
    P = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    setup()
    ctx = mp.get_context('fork')
    with ctx.Pool(4) as pool:
        mc.DATA = dict(zip(mc.DEPTS,pool.map(warm,folds)))
    warmups = {k:a['audit'] for k,a in mc.DATA.items()}
    checks = dict(held_out_warmup_rows=sum(r['held_out_in_fit'] for r in warmups.values())+
                  sum(sum(r['leakage'].values()) for _,r in lo.folds.values()))
    out = dict(host='serverx50',cpu_only=True,workers=4,numpy=np.__version__,scipy=scipy.__version__,
               shuffle_seed=SHUFFLE,bootstrap_seed=SEED,draws=DRAWS,dojo_clusters=58,
               conditions={},checks=checks,errors={},warmup={MC:warmups,LO:[r for _,r in lo.folds.values()]})
    out['setup_s'] = clock()-START
    print('Ready',out['setup_s'],flush=True)
    jobs = [(name,f,j) for name in (MC,LO,MED,DJ) for j in range(norders) for f in group(name)]
    RESULTS = {}
    costs = out['task_s'] = {k:[] for k in NAMES}
    with OrderPool(4) as pool:
        for key,res,elapsed in pool.imap_unordered(task,jobs,chunksize=1):
            RESULTS[key] = res
            costs[key[0]].append(elapsed)
    out['replay_s'] = clock()-START-out['setup_s']
    for c in CONDITIONS:
        results = out['conditions'][c] = {}
        for name in NAMES:
            logs = [dict(RESULTS[k][c][1],fold=k[1],order=k[2]) for k in jobs if k[0]==name]
            total = np.sum([r['mix'] for r in logs],axis=0)
            row = results[name] = dict(orders=logs,R=sum(r['R'] for r in logs),
                purity_pct=float(np.mean([r['purity_pct'] for r in logs])),
                exposures=sum(sum(map(sum,r['counts'])) for r in logs),
                weights=(total[:3]/total[3]).tolist(),tri_fits=int(total[3]),
                max_gap=max(r['max_gap'] for r in logs),suffix_checks=sum(r['cuts'] for r in logs),
                extra_slot_embedding_bytes=max(r['extra_slot_embedding_bytes'] for r in logs))
            assert row['exposures']==(655 if name==DJ else 1356)*len(logs)
            assert row['suffix_checks']==len(logs)*(18 if name==MED else 6)
            if not P['pilot']:
                assert row['exposures']==SIZE[name]
            if name in (MC,LO):
                assert all(r['route_sha256']==results[MC]['orders'][i]['route_sha256'] for i,r in enumerate(logs))
        print(c,[(n,r['R'],r['purity_pct']) for n,r in results.items()],flush=True)
    rows = [r for book in out['conditions'].values() for r in book.values()]
    checks.update(max_kkt_gap=max(r['max_gap'] for r in rows),suffix_checks=sum(r['suffix_checks'] for r in rows),
        extra_slot_embedding_bytes=max(r['extra_slot_embedding_bytes'] for r in rows),
        original_binary_score_hashes=4*sum(len(costs[n]) for n in (MED,LO,DJ)),
        original_mc_fit_audits=3*len(costs[MC]),matched_shuffled_global=len(jobs))
    assert checks['max_kkt_gap']<1e-7 and checks['held_out_warmup_rows']==checks['extra_slot_embedding_bytes']==0
    evaluate(out,ctx)
    out['worker_s'] = clock()-START
    out['evaluation_s'] = out['worker_s']-out['replay_s']-out['setup_s']
    sys.__stdout__.buffer.write(zlib.compress(json.dumps(out,allow_nan=False,default=lambda x:x.item()).encode(),2))


def launch():
    assert sys.argv[1:] in ([],['--pilot'])
    pilot = bool(sys.argv[1:])
    here = Path(__file__).resolve()
    src,hashes,p = payload(here,pilot)
    dest = here.parents[1]/'runs'/SPRINT
    dest.mkdir(exist_ok=True)
    path = dest/'summary.json'
    previous = json.loads(path.read_bytes()) if path.exists() else {}
    if not pilot:
        gate = json.loads(path.read_bytes())['pilot']
        assert gate['passed'] and gate['hashes']==hashes and gate['projection_s']<=480
    body = src.hex().encode()+b'\n'+zlib.compress(json.dumps(p).encode(),2)
    cmd = ('test "$(hostname -s)" = serverx50 && cd <WORK_DIR> && '
           'export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
           'OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 && '
           f'timeout -k 1s {115 if pilot else 476}s python3 -Bu -c '
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    start = clock()
    try:
        proc = subprocess.run(['ssh','-b','<CLUSTER_HOST>','-p','8850','-o','BatchMode=yes',
            '-o','ConnectTimeout=8','<USER>@<CLUSTER_HOST>',cmd],input=body,stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,timeout=120 if pilot else 480)
    except subprocess.TimeoutExpired as exc:
        proc = subprocess.CompletedProcess(exc.cmd,124,exc.stdout or b'',exc.stderr or b'')
    wall = clock()-start
    progress = proc.stderr.decode(errors='replace').splitlines()
    print(*progress,sep='\n',flush=True)
    if proc.returncode:
        data = dict(status='BLOCKED',progress=progress,exit_code=proc.returncode,wall_s=wall,hashes=hashes)
    else:
        data = json.loads(zlib.decompress(proc.stdout))
        data.update(wall_s=wall,hashes=hashes,progress=progress)
        ok = data['checks']['max_abs_error']==0.
        if pilot:
            # Four workers, three conditions per job. Charge 10% replay margin.
            # S40's 16-way evaluation covered 7 arms x 21 binary fold/scheme
            # combinations, including 8 smaller LOWO folds. Use its 16-way metric pool and budget twice its time.
            work = sum(data['task_s'][n][0]*k for n,k in zip(NAMES,(20,5,20,5)))
            estimate = wall-data['replay_s']+1.10*work/4+2*p['prior_eval_s']
            data.update(projection_s=estimate,passed=ok and estimate<=480,projected_worker_s=work)
            print('Projection',estimate,flush=True)
            data = dict(status='PILOT' if data['passed'] else 'BLOCKED',pilot=data)
        else:
            data['status'] = 'COMPLETED' if ok else 'BLOCKED'
    if not pilot:
        data['pilot'] = gate
    if pilot and previous.get('status')=='BLOCKED':
        data.get('pilot',data)['prior_attempt'] = previous
    path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n',encoding='utf8')
    assert json.loads(path.read_bytes())==data
    print(data['status'],wall,data.get('checks',data.get('pilot',{}).get('checks')),flush=True)
    if data['status']=='BLOCKED':
        sys.exit(1)


if __name__=='__main__' and '--worker' in sys.argv:
    worker()

# Local reporting only

def minimax(data):
    results = {}
    for c in (O,N):
        stage = results[c] = {}
        for metric in ('nll','top1','ece','auc'):
            names = NAMES[1:] if metric=='auc' else NAMES
            sign = 1 if metric in ('nll','ece') else -1
            vals = {n:{a:data['conditions'][c][n]['schemes']['stratified']['metrics'][a][metric][0]
                       for a in ARMS} for n in names}
            best = {n:min(sign*x for x in row.values()) for n,row in vals.items()}
            book = stage[metric] = {}
            for a in ARMS:
                regrets = {n:sign*vals[n][a]-best[n] for n in names}
                book[a] = dict(mean=sum(vals[n][a] for n in names)/len(names),regrets=regrets,
                    worst=max(regrets.values()),worst_at=[n for n,v in regrets.items() if v==max(regrets.values())])
    return results


def direction(row,a,b,m):
    spans = [q['paired'][a+' - '+b][m] for q in row['schemes'].values()]
    if m=='nll':
        spans = [(-v,-hi,-low) for v,low,hi in spans]
    if all(low>0 for _,low,_ in spans):
        return 'win'
    if all(hi<0 for _,_,hi in spans):
        return 'loss'
    return 'unclear'


def outcomes(data):
    q = {}
    for c,group in data['conditions'].items():
        q[c] = {}
        for name,row in group.items():
            metrics = ['nll','top1' if name==MC else 'auc']
            if name in (MC,LO):
                metrics.append('unseen_macro' if name==MC else 'unseen_ba')
            q[c][name] = {SHORT[a]+' vs '+SHORT[b]:{k:direction(row,a,b,k) for k in metrics}
                          for a,b in PAIRS}
    return q

def render(data):
    lines = ['# S42 | Medical and AgentDojo mechanism audit','',f"**{data['status']}**",'']
    def table(head,rows):
        for row in [head,['---']*len(head),*rows]:
            lines.append('| '+' | '.join(map(str,row))+' |')
        lines.append('')
    if data['status']!='COMPLETED':
        return '\n'.join(lines+['~~~',*data.get('progress',[]),'~~~',''])
    groups = data['conditions']
    def fmt(x):
        return f'{x:.6f}'
    def ci(v):
        return f'{v[0]:+.6f} [{v[1]:+.6f}, {v[2]:+.6f}]'
    lines.extend(data['verdict']+['','## Routing and learned fusion','',
        'R counts contiguous department or suite runs including the first, resetting each order. '
        'Totals include every fold. Purity is the fraction in each slot’s majority regime, pooled over '
        'slots within each order and averaged over orders and folds. Weights are means over Tri-Stack fits.',''])
    table(['Benchmark','Condition','Exposures','Total R','R per order (first fold)','Purity %','Fits','Static','Share','Specialize'],
          ([name,c,r['exposures'],r['R'],', '.join(str(q['R']) for q in r['orders'] if q['fold'] in (None,0)),fmt(r['purity_pct']),
            r['tri_fits'],*map(fmt,r['weights'])] for name in NAMES for c in CONDITIONS for r in [groups[c][name]]))
    lines += ['## Worst-case regret','',
        'Each benchmark has equal weight. Regret is the gap to the best point estimate among all five arms '
        'on that benchmark, reversing direction for higher-is-better metrics. Worst regret is the maximum gap. '
        'NLL, Top-1 and ECE cover four benchmarks. AUROC covers only the three binary benchmarks. '
        'These are descriptive summaries. The medical tasks reuse images and are statistically dependent.','']
    for c in (O,N):
        lines.extend(['### '+c,''])
        book = data['minimax'][c]
        table(['Arm','Mean NLL','Worst NLL','Mean Top-1','Worst Top-1','Mean ECE','Worst ECE','Mean AUROC','Worst AUROC'],
            ([SHORT[a],*[fmt(book[m][a][k]) for m in ('nll','top1','ece','auc') for k in ('mean','worst')]] for a in ARMS))
        table(['Arm','Worst NLL on','Worst Top-1 on','Worst AUROC on'],
            ([SHORT[a],*[', '.join(book[m][a]['worst_at']) for m in ('nll','top1','auc')]] for a in ARMS))
    lines += ['## Primary tests','',
        'Each entry describes the arm on the left. A win or loss requires a paired 95% interval excluding zero '
        'in the corresponding direction under every applicable scheme. Unclear includes intervals containing zero '
        'and disagreement across schemes. It does not establish equivalence. All intervals are unadjusted.','']
    table(['Condition','Benchmark','Contrast','NLL','Top-1 or AUROC','Unseen recall or BA'],
        ([c,n,pair,v['nll'],v.get('top1',v.get('auc')),v.get('unseen_macro',v.get('unseen_ba','—'))]
        for c,b in data['outcomes'].items() for n,rows in b.items() for pair,v in rows.items()))
    lines += ['## Scores and paired differences','',
        'NLL is in nats and AUROC is a fraction. Other metrics use percentages, with differences in percentage points. '
        'For the 16-class benchmark, macro means macro recall and unseen means held-out macro recall. '
        'For binary benchmarks, macro means mean department or suite balanced accuracy and unseen means held-out BA. '
        'Medical 4-Dept and AgentDojo have no held-out regime. Top-1 is binary accuracy for those tasks. '
        'The first value of each paired cell is the difference, followed by its 95% interval. Lower NLL and ECE are better.','']
    for c in CONDITIONS:
        lines += ['### '+c,'']
        for name in NAMES:
            r = groups[c][name]
            cols = ['nll','top1']+([] if name==MC else ['auc'])+['macro']
            if name in (MC,LO):
                cols.append('unseen_macro' if name==MC else 'unseen_ba')
            cols.append('ece')
            titles = dict(nll='NLL ↓',top1='Top-1 ↑',auc='AUROC ↑',macro='Macro ↑',
                          unseen_macro='Unseen recall ↑',unseen_ba='Unseen BA ↑',ece='ECE ↓')
            header = [titles[k] for k in cols]
            lines += ['#### '+name,'']
            scores = r['schemes']['stratified']['metrics']
            table(['Arm',*header],([SHORT[a],*[fmt(scores[a][m][0]) for m in cols]] for a in ARMS))
            for kind,book in r['schemes'].items():
                lines += ['Paired differences with '+('58-task clustered' if kind=='clustered' else 'stratified')+' resampling','']
                table(['Contrast',*header],([SHORT[a]+' − '+SHORT[b],*[ci(book['paired'][a+' - '+b][m]) for m in cols]]
                    for a,b in PAIRS))
    pilot = data['pilot']
    lines += ['## Verification','',
        'The pilot checked the first order of each benchmark and the Pneumonia fold of each LODO benchmark. '
        'For S39 it matched warmup, the three original online fit audits and the order-invariant static metrics. '
        'S39 has no order-specific online performance table. For S40 all 12 first-order score hashes matched. '
        'Full reproduction compares every archived metric and both interval endpoints for all four original arms, '
        'by fold and in aggregate, plus paired Tri-Stack differences against Global and Flat.','']
    table(['Benchmark','Maximum original error','Original suffix tests','Shuffled suffix tests','NoEMA suffix tests','Max KKT gap','Extra slot embedding bytes'],
        ([n,max(x for key,arms in data['errors'].items() if key.startswith(n+'/') for row in arms.values() for x in row.values()),
          *[groups[c][n]['suffix_checks'] for c in CONDITIONS],max(groups[c][n]['max_gap'] for c in CONDITIONS),
          max(groups[c][n]['extra_slot_embedding_bytes'] for c in CONDITIONS)] for n in NAMES))
    checks = data['checks']
    rows = [('Host',data['host']),('CPU only',data['cpu_only']),('Pilot maximum error',pilot['checks']['max_abs_error']),
            ('Pilot wall seconds',pilot['wall_s']),('Projected full seconds',pilot['projection_s']),
            ('Full wall seconds',data['wall_s']),('Held-out warmup rows',checks['held_out_warmup_rows']),
            ('Original binary score hashes matched',checks['original_binary_score_hashes']),
            ('Original multiclass fit audits matched',checks['original_mc_fit_audits']),
            ('Matched shuffled Global trajectories',checks['matched_shuffled_global']),
            ('All suffix tests',checks['suffix_checks']),('Maximum KKT gap',checks['max_kkt_gap']),
            ('Extra embedding bytes per slot',checks['extra_slot_embedding_bytes'])]
    if 'prior_attempt' in pilot:
        rows.append(('Earlier pilot exit code and wall seconds',str(pilot['prior_attempt'].get('exit_code'))+
            ', '+str(pilot['prior_attempt'].get('wall_s'))))
    table(['Check','Result'],rows)
    lines += ['## Replay and inference details','',
        'Each fold and order starts at its archived warmup. The five shuffled orders use NumPy default_rng(20261228) '
        'on test-row indices, restarting per benchmark. Folds share orders. NoEMA empties the three-item deque at '
        'every step by setting its capacity to zero. The current standardized vector is normalized before cosine '
        'routing. The archived online prototype bank, update rate, cap and novelty threshold are unchanged. '
        'This removes query smoothing while preserving dependence on previously discovered prototypes. '
        'Medical routing uses the archived 1,152-dimensional med array.','',
        'Static, Global, Flat and Tri-Stack correspond to G0_static, G1_global_proper, G2_flat_proper and G2_tristack. '
        'FixedAvg_GF takes half the sum of the two causal Global and Flat logits before any decision or softmax. '
        'Each defaults to Static when untrained. Untrained Tri-Stack uses live Global. A fitted all-static slot stays static. '
        'Suffix checks permute current and future labels and test unchanged scores through each cut for Global, Flat and '
        'Tri-Stack using the original prefix caches. FixedAvg_GF is a deterministic function of two checked scores. '
        'The embedding byte count excludes transient solver arrays and offline audit records.','',
        'The archived bootstrap uses 5,000 paired draws with seed 1227. Draws share row multiplicities across orders '
        'and folds. Medical strata use department and class. Dojo uses suite and label and separately samples whole '
        'tasks within suites. Intervals condition on the fitted histories. Archived visit masks remain attached to '
        'items for reproduction and auxiliary fields only. Shuffled items have no genuine second visit. '
        'The summary stores the paired differences, arm intervals, per-order routing counts and hashes at full precision.','']
    return '\n'.join(lines)


def verdict(data):
    lines = ['## Findings','',
        '**The medical router identifies departments from individual inputs. The stronger specialization claim fails the '
        'pre-registered test on all three medical benchmarks.** High purity alone does not establish a gain over Global. '
        'In 16-way LODO, both local methods improve unseen recall, and Tri-Stack also improves NLL. Neither improves '
        'Top-1 significantly. In binary LODO, both improve AUROC and NLL, while unseen BA remains inconclusive. '
        'On Medical 4-Dept, only FixedAvg_GF significantly improves both AUROC and NLL over Global.','',
        '**Use FixedAvg_GF for the shuffled, unsmoothed four-benchmark comparison.** It has the lowest mean and '
        'worst-case NLL and the highest mean and lowest worst-case regret for Top-1. Tri-Stack retains the lowest '
        'mean ECE and improves 16-way unseen recall over FixedAvg_GF. On the original streams, Tri-Stack leads '
        'on the four NLL and Top-1 summaries. Global is the strongest AgentDojo choice under either shuffle.','']
    for name in (MC,MED,LO):
        purity = data['conditions'][N][name]['purity_pct']
        findings = []
        for arm in (F,T):
            tests = data['outcomes'][N][name][SHORT[arm]+' vs Global']
            labels = dict(nll='NLL',top1='Top-1',auc='AUROC',unseen_macro='unseen macro recall',unseen_ba='unseen BA')
            failed = [labels[k]+' ('+v+')' for k,v in tests.items() if v!='win']
            findings.append(SHORT[arm]+(' beats Global on all required metrics.' if not failed else
                ' fails the all-metric test against Global on '+', '.join(failed)+'.'))
        lines.extend([f'**Q1 · {name}.** Shuffled_NoEMA purity is {purity:.3f}% and '
                     +('clears' if purity>90 else 'misses')+' the 90% threshold. '+' '.join(findings),''])
    lines += ['**Q1 · AgentDojo.** Purity is '+', '.join(f"{data['conditions'][c][DJ]['purity_pct']:.3f}% ({c})"
              for c in CONDITIONS)+'.','']
    for c in (S,N):
        for metric in ('auc','nll'):
            tests = data['outcomes'][c][DJ]
            weaker = [SHORT[a] for a in (F,V,T) if tests[SHORT[a]+' vs Global'][metric]=='loss']
            stronger = [SHORT[a] for a in (F,V,T) if tests[SHORT[a]+' vs Global'][metric]=='win']
            unclear = [SHORT[a] for a in (F,V,T) if tests[SHORT[a]+' vs Global'][metric]=='unclear']
            desc = []
            if weaker:
                desc.append('Global beats '+', '.join(weaker))
            if stronger:
                desc.append('Global loses to '+', '.join(stronger))
            if unclear:
                desc.append('the comparison with '+', '.join(unclear)+' is inconclusive')
            lines += [f"- Under {c} on "+('AUROC' if metric=='auc' else 'NLL')+', '+', and '.join(desc)+'.']
    lines += ['','**Q2 · Learned fusion.** The following counts cover twelve benchmark and condition pairs. '
              'Decision metrics are 16-class Top-1 and binary AUROC. The counts describe correlated tests.','']
    for a in (V,F,G1):
        for m in ('nll','decision'):
            results = [row['Tri-Stack vs '+SHORT[a]]['nll' if m=='nll' else 'top1' if name==MC else 'auc']
                       for stage in data['outcomes'].values() for name,row in stage.items()]
            lines += [f"- Against {SHORT[a]} on {m.upper() if m=='nll' else m+' metrics'}, Tri-Stack has "
                      f"{results.count('win')} wins, {results.count('loss')} losses and {results.count('unclear')} inconclusive."]
    lines.append('')
    for c in (O,N):
        b = data['minimax'][c]
        fixed,learned = [],[]
        for m in ('nll','top1'):
            for k in ('mean','worst'):
                d = (b[m][V][k]-b[m][T][k])*(-1 if m=='top1' and k=='mean' else 1)
                label = ('mean ' if k=='mean' else 'worst-case ')+('NLL' if m=='nll' else 'Top-1')+(' regret' if k=='worst' else '')
                if d>0:
                    learned.append(label)
                elif d<0:
                    fixed.append(label)
        msg = []
        if fixed:
            msg.append('FixedAvg_GF is better on '+', '.join(fixed)+'.')
        if learned:
            msg.append('Tri-Stack is better on '+', '.join(learned)+'.')
        msg.append('The fixed average '+('does not meet' if learned else 'meets')+
                   ' the joint four-benchmark simplification criterion for NLL and Top-1.')
        lines += [f'**{c}.** '+' '.join(msg),'']
    return lines


def publish():
    here = Path(__file__).resolve()
    dest = here.parents[1]/'runs'/SPRINT
    path = dest/'summary.json'
    data = json.loads(path.read_bytes())
    if data['status']=='COMPLETED':
        assert data['hashes']==data['pilot']['hashes']
        core = here.read_bytes().split(b'\n# Local reporting only')[0]
        assert data['hashes'][here.name+' (replay)']==sha(core)
        data['minimax'] = minimax(data)
        data['outcomes'] = outcomes(data)
        data['verdict'] = verdict(data)
        data['script_sha256'] = sha(here.read_bytes())
        path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n',encoding='utf8')
        assert json.loads(path.read_bytes())==data
    report = render(data)
    (dest/'report.md').write_text(report,encoding='utf8')
    assert (dest/'report.md').read_text(encoding='utf8')==report
    print(data['status'],dest)


if __name__=='__main__' and '--worker' not in sys.argv:
    if sys.argv[1:]!=['--report']:
        launch()
    if '--pilot' not in sys.argv:
        publish()
