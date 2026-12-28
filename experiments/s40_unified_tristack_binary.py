"""CPU replay of the S39 stacking rule on frozen S37 streams.
Run locally with python -B scripts/s40_unified_tristack_binary.py --pilot, then without --pilot.
"""
import json
import math
import mmap
import multiprocessing as mp
import pickle
from concurrent.futures import ProcessPoolExecutor
import os
import socket
import subprocess
import sys
import types
import zlib
from collections import defaultdict, Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter as clock

if '--worker' in sys.argv:
    s = sys.modules['s37'] = types.ModuleType('s37')
    exec(compile(bytes.fromhex(sys.stdin.buffer.readline().decode()),'s37.py','exec'),vars(s))
else:
    import s37_continuous_loo_shrinkage as s

SPRINT = 'S40-unified-tristack-binary'
A,M,C,Q,D,L,LO,LOW = DOM = s.DOM[:-1]
PILOT = (A,M,C,D)
G0,REF,G1,FLAT,TRI,ORACLE,SAFE = ARMS = ('G0_static','G2_S20b_ref','G1_global_proper',
    'G2_flat_proper','G2_tristack','G4_oracle_tristack','G2_tristack+Safe')
BASE = (G0,G1,FLAT)
PATH,BIAS,sha = s.PATH,s.BIAS,s.sha
SEED,DRAWS = 1227,5000
WORKERS = 24


def launch():
    import s19_hierarchical_skill_consolidation as lib
    assert sys.argv[1:] in ([],['--pilot'])
    pilot = bool(sys.argv[1:])
    here = Path(__file__).resolve()
    runs = here.parents[1]/'runs'
    dest = runs/SPRINT
    dest.mkdir(exist_ok=True)
    hashes = {}
    def read(path):
        raw = path.read_bytes()
        hashes[path.relative_to(here.parents[1]).as_posix()] = sha(raw)
        return raw
    def archive(tag):
        path, = runs.glob('S'+tag+'-*/summary.json')
        return json.loads(read(path))
    prior = archive('37')
    src = {}
    for tag in '16b 17 18 19 20 20b 21 21b 23 26 27 28 34 35 36 37b'.split():
        path, = here.parent.glob('s'+tag+'_*.py')
        src[tag] = read(path).decode('utf-8-sig')
    a,b = map(archive,('34','35'))
    inputs = lib.inputs(here)
    for tag in ('19','20','20b','23'):
        inputs['s'+tag] = src[tag]
    inputs['lodo'] = archive('23')
    archives = dict(zip((Q,D,L,LOW),map(archive,('28b','21b','27','26'))))
    frozen = read(here.with_name('s37_continuous_loo_shrinkage.py'))
    assert prior['checks']['max_abs_error']==0 and prior['input_hashes']==inputs['hashes']
    assert all(prior['sources'][k]==v for k,v in hashes.items() if not ('/S37-' in k or '/s37b_' in k))
    assert prior['cadence']==a['cadence'] and prior['lambda_path']==list(PATH) and prior['bias']==BIAS
    script = read(here)
    record = dest/'summary.json'
    if not pilot:
        gate = json.loads(record.read_bytes())['pilot']
        assert gate['source']==sha(script) and gate['wall_s']<=75 and gate['projection_s']<=480
        assert gate['sources']==hashes
    old = {name:dict(orders=[{k:r[k] for k in ('route_sha256','score_sha256','cuts')}
                for r in z['orders']],schemes={k:{a:v['metrics'][a] for a in (G0,REF)}
                for k,v in z['schemes'].items()}) for name,z in prior['domains'].items() if name in DOM}
    payload = dict(src=src,inputs=inputs,archives=archives,prior=old,pilot=pilot,
                   old={n:dict(spec=b['domains'][n]['spec']) for n in (Q,D,L,LOW)},
                   cadence=a['cadence'],scales=a['router'])
    body = script.hex().encode()+b'\n'+frozen.hex().encode()+b'\n'+zlib.compress(json.dumps(payload).encode(),2)
    cmd = (f'test "$(hostname -s)" = serverx50 && cd {lib.ROOT.as_posix()} && '
           'export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
           'MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 && '
           f'timeout -k 1s {73 if pilot else 477}s {lib.PYTHON} -Bu -c '
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    start = clock()
    raw = subprocess.check_output(['ssh','-b','<CLUSTER_HOST>','-p','8850','-o','BatchMode=yes',
          '-o','ConnectTimeout=8','<USER>@<CLUSTER_HOST>',cmd],input=body,timeout=75 if pilot else 480)
    wall = clock()-start
    result = json.loads(zlib.decompress(raw))
    if pilot:
        # Charge S37 reference plus T1 timings for archived controls. Map both
        # held-out tests and alternate backbones to the matching pilot stream.
        costs = prior['pilot']['task_s']
        controls = {d:max(v for k,v in costs.items() if d in k and REF in k) for d in (A,M,C)}
        controls[D] = controls[C]
        sec = {d:result['cases'][d]['seconds']+controls[d] for d in PILOT}
        work = sum(sec[d]*orders for d,orders in zip(PILOT,(5,25,10,30)))
        peak = max(sec.values())
        estimate = max(prior['setup_s'],wall)+1.6*work/WORKERS+peak+100
        result.update(source=sha(script),sources=hashes,wall_s=wall,projection_s=estimate,
                      projected_worker_s=work,reference_budget=controls,bootstrap_io_s=100)
        print('Pilot',wall,'projected',estimate,flush=True)
        out = dict(pilot=result,status='PILOT' if wall<=75 and estimate<=480 else 'BLOCKED')
    else:
        out = dict(result,pilot=gate,wall_s=wall,sources=hashes,input_hashes=inputs['hashes'])
    record.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n',encoding='utf8')
    assert json.loads(record.read_bytes())==out
    if pilot:
        assert wall<=75 and estimate<=480
        return
    (dest/'report.md').write_text(report(out),encoding='utf8')
    print(out['status'],wall,out['checks'],out['criteria'])


def stream_into_memory(*args):
    import fit_heads
    data = fit_heads.feats(*args)
    buf = buffers[args[1]]
    pickle.dump(data,buf,protocol=5)
    return buf.tell()


def read_stream(key,future):
    size = future.get()
    buf = buffers[key]
    buf.seek(0)
    result = pickle.load(buf)
    assert buf.tell()==size
    buf.close()
    return result


def sw_stream(mode):
    return audio_lib.sw_data(mode)


def prefetch(inputs,ctx):
    # Same S08 readers as S20b. Start the two Swahili streams alongside
    # English, AV and Mandarin instead of waiting for training_stats.
    global audio_lib,buffers
    import fit_heads,signals,gate,other_collect
    audio_lib = types.ModuleType('audio_inputs')
    audio_lib.__file__ = str(s.t.s.ROOT/'s08_clean_router_skill.py')
    src = inputs['audio']['library']
    exec(src,vars(audio_lib))
    audio_lib.fit,audio_lib.np,audio_lib.sig = fit_heads,np,signals
    audio_lib.gate,audio_lib.other = gate,other_collect
    # Anonymous fork-shared buffers avoid sending GB-scale cached arrays
    # through a single serialized process-pool results pipe.
    buffers = {k:mmap.mmap(-1,2**31) for k in ('en','av','zh')}
    helper = s.t.s.parts(p['src']['20b'],('prepare_inputs',))
    helper = helper.replace('pool.apply_async(reader, a)','pool.apply_async(stream_into_memory, a)')
    helper = helper.replace('return streams.pop(a[1]).get()','return read_stream(a[1],streams.pop(a[1]))')
    helper = helper.replace('ctx.Pool(3) as pool:', '''ctx.Pool(5) as pool:
        sw = {k:pool.apply_async(sw_stream,(k,)) for k in ('clean','history')}
        fit_heads.s40_sw = lambda mode:sw.pop(mode).get()''')
    env = dict(vars(s.t.ref),sw_stream=sw_stream,stream_into_memory=stream_into_memory,read_stream=read_stream)
    exec(helper,env)
    patched = src.replace('rows = sw_data(s.split(', 'rows = fit.s40_sw(s.split(')
    assert patched!=src
    try:
        inputs['audio']['library'] = patched
        env['prepare_inputs'](inputs,ctx)
    finally:
        inputs['audio']['library'] = src
        del fit_heads.s40_sw


def setup():
    global t,b
    # Reuse S37's modules, warmup transforms, fold masks and binding. Omit
    # MMLU and its tests. In the pilot skip the unused clinic warmup fits.
    s.mmlu = lambda:None
    s.units = lambda:None
    original_module = s.module
    def load(tag):
        obj = original_module(tag)
        if tag=='20b':
            obj.prepare_inputs = prefetch
        if tag=='34' and p['pilot']:
            code = p['src'][tag]
            code = code[code.index('def setup('):code.index('def original(')]
            code = code[:code.index('    lo.folds =')] + code[code.index('    specs = {}'):]
            exec(code,vars(obj))
        return obj
    s.module = load
    if p['pilot']:
        p['scales'] = {k:v for k,v in p['scales'].items() if k in s.OLD.values()}
    s.setup()
    t,b = s.t,s.b
    if p['pilot']:
        b.src = {k:v.replace('\r\n','\n') for k,v in p['src'].items()}
        b.archives,b.t,b.env,b.warmups = p['archives'],t,{},{}
        b.prepare_dojo(D)
        assert [b.env[D]['scale']]==p['old'][D]['spec']
    exec(t.s.parts(p['src']['37b'],('audio_negatives','calibrate')),globals())


def bank(store,keys,scale):
    y = np.array([v for q,k,v in keys],int)
    x = np.array([store[q].features[1][k] for q,k,_ in keys],float)
    z = np.array([store[q].features[2][k] for q,k,_ in keys],float)
    X = x/scale
    K = X@X.T+1/BIAS
    omega = np.ones(len(y))
    heads,cols,a = [],[z],None
    if p['pilot'] and len(y)>600:
        t.setters[1](3)  # Parallel LAPACK factorization for the single-order pilot.
    for lam in PATH[1:]:
        a,R,root,eta = t.mode(K,z,y,omega,lam,a)
        loo,_ = t.loo_terms(R,root,eta,y,lam)
        heads.append(np.r_[a.sum()/BIAS,(a@X)/scale])
        cols.append(loo)
    t.setters[1](1)
    return x,y,np.column_stack(cols),np.stack(heads)


def combine(path,keys,audio,live=None,fit_n=0,lookup=None):
    x,y,Z,heads = path
    counts = Counter()
    if live is not None:
        share = np.empty(len(y))
        for i,(q,k,_) in enumerate(keys):
            if q<fit_n and (not audio or (q,k) in lookup):
                share[i] = lookup[q,k] if audio else lookup[q]
                counts['loo'] += 1
            else:
                assert q>=fit_n or (audio and (q,k) not in lookup)
                share[i] = Z[i,0]+x[i]@live[1:]+live[0]
                counts['new_tick' if q<fit_n else 'new_turn'] += 1
        Z = np.column_stack((Z[:,0],share,Z[:,1:]))
    # Omitting the duplicate share column enforces its equality constraint.
    w,gap = s.simplex(Z,y,np.ones(len(y)))
    loo = Z@w
    grad = Z.T@(expit(loo)-y)/len(y)
    gap = max(gap,float(grad@w-grad.min()))
    assert gap<1e-7 and np.isfinite(loo).all()
    mix = [float(w[0]),float(w[1]) if live is not None else 0.,float(w[-8:].sum())]
    assert abs(sum(mix)-1)<1e-12
    head = None
    if mix[1]+mix[2]>1e-6:
        head = w[-8:]@heads
        if live is not None:
            head += w[1]*live
        assert np.isfinite(head).all()
    return head,loo,dict(mix=mix,gap=gap,sources=dict(counts))


def safe_head(m,store,ids,keys,head,loo,audio):
    # S37b's one-sided cap on the already-fitted mixture. It never participates
    # in supervision, choice of ticks, fit, routing or subsequent prediction by TRI.
    if head is None:
        return None
    turns = [store[q] for q in ids]
    if audio:
        index = {q:i for i,q in enumerate(ids)}
        samples = [(index[q],k,v) for q,k,v in keys]
        neg = audio_negatives(turns,samples,loo-head[0],head)
    else:
        neg = [v-head[0] for v,(_,_,y) in zip(loo,keys) if not y]
    if not len(neg):
        return head
    clipped = calibrate(neg,head,m.TARGET,{})
    return head if clipped is None else clipped


def shuffles(labels,order,cuts,j):
    rng = np.random.default_rng(SEED+j)
    for cut in cuts:
        alt = labels.copy()
        suffix = order[cut:]
        for i,k in zip(suffix,rng.permutation(suffix)):
            alt[i] = labels[k]
        i = suffix[0]
        if alt[i]==labels[i]:
            q = next(q for q in suffix if alt[q]!=labels[i])
            alt[i],alt[q] = alt[q],alt[i]
        assert alt[i]!=labels[i] and all(alt[k]==labels[k] for k in order[:cut])
        yield alt,cut


def digest(routes):
    return sha(np.asarray(routes,dtype='<i8').tobytes())


def reference(d,j,labels,order,cuts):
    # Original S20b dense reference, including its state snapshots. Rebind
    # the medical module to the held-out fold without changing its procedure.
    r = t.ref
    domain = M if type(d)==int else d
    r.s.ENV = {domain:t.sets[d]}
    cache = {}
    scores,(routes,preds,states),audit = r.replay(domain,j,(r.SAFE,),labels,cuts,cache)
    for alt,cut in shuffles(labels,order,cuts,j):
        keys,trace,snap = r.replay(domain,j,(r.SAFE,),alt,(cut,),cache,stop=cut)
        assert keys==routes[:cut+1] and trace==preds[:cut+1] and snap[cut]==states[cut]
    assert audit['extra_slot_embedding_bytes']==0
    idx = np.empty(len(order),int)
    idx[list(order)] = routes
    return {G0:scores[r.STATIC],REF:scores[r.SAFE]},digest(idx)


def check_prefix(args):
    alt,cut = args
    assert prefix_play(alt,cut)==prefix_trace[:cut+1]
    return cut


def proper(name,f,j,d,labels,order,cuts):
    m,data,orders,_ = t.sets[d]
    audio = name==A
    scale = t.specs[d]['rms']
    cache,logs = {},[]
    local = (FLAT,TRI,ORACLE)
    outputs = (G0,G1,*local,SAFE)
    first = min(t.cadence)
    assert first==5 and m.CAP==400
    def play(y,stop=None):
        router = m.s08.Policy('R1') if audio else m.Router()
        slots = {a:defaultdict(t.ref.Slot) for a in local}
        ticks = {a:[] for a in (G1,*local)}
        store,history,trace = [],[],[]
        safe = {}
        live = live_safe = lookup = None
        fit_n = 0
        values = {a:[None]*len(order) for a in outputs}
        routes = [None]*len(order)
        for pos,i in enumerate(order):
            if audio:
                scene,_,feat,times,_ = orders[j][4][i]
                k = int(router.centered_route(feat[0]))
                regime = m.s08.SCENES.index(scene)
                def score(h):
                    return m.crossing(feat,h)
            else:
                x,z = data['x'][i],data['base'][i]
                k = int(router.route(data['images'][i],data['mu'],data['sd']))
                regime = int(data['d'][i])
                def score(h):
                    return m.score(x,z,h)
            routes[i] = k
            chosen = {a:slots[a][regime if a==ORACLE else k] for a in local}
            heads = {G0:None,G1:live,SAFE:live_safe if chosen[TRI].count<first else safe[k]}
            for a,slot in chosen.items():
                heads[a] = live if a!=FLAT and slot.count<first else slot.head
            pred = {a:score(h) for a,h in heads.items()}
            assert all(math.isfinite(v) for v in pred.values())
            trace.append((k,regime,*pred.values()))
            if pos==stop:
                return trace
            label = y[i]
            if audio:
                router.finish(feat[0],k,None)
                for a,v in pred.items():
                    values[a][i] = m.s08.outcome(times,label,v)
                for a in ticks:
                    rows = m.supervise(feat,heads[a],pred[a],times,label,values[a][i])
                    if a==G1:
                        turn = m.Turn(feat,times,label,rows)
                    ticks[a].append(t.ref.ticks(turn,rows))
                    assert all(feat[0][1][kk] for kk,v in ticks[a][-1])
                assert turn.features[1] is feat[1]
            else:
                for a,v in pred.items():
                    values[a][i] = v
                turn = m.Turn(((None,m.ACTIVE),x[None,:],(z,)),(label,),[(x,z,label)])
                assert np.shares_memory(turn.features[1],data['x'])
                for a in ticks:
                    ticks[a].append(((0,label),))
            store.append(turn)
            history.append((int(i),label,k,regime,tuple(v[-1] for v in ticks.values())))
            n = pos+1
            paths = {}
            def fit(a,ids):
                keys = tuple((q,kk,v) for q in ids for kk,v in ticks[a][q])
                sig = (a,n,tuple(history),keys,fit_n)
                if stop is None:
                    assert len(set((q,kk) for q,kk,_ in keys))==len(keys)
                    h = cal = table = None
                    if keys:
                        if keys not in paths:
                            paths[keys] = bank(store,keys,scale)
                        shared = live if a in (TRI,ORACLE) else None
                        h,loo,info = combine(paths[keys],keys,audio,shared,fit_n,lookup)
                        if a==G1:
                            table = {(q,kk):v for (q,kk,_),v in zip(keys,loo)} if audio else loo
                            assert audio or table.shape==(n,)
                        if a in (G1,TRI):
                            cal = safe_head(m,store,ids,keys,h,loo,audio)
                    else:
                        assert audio
                        info = dict(mix=[1.,0.,0.],gap=0.,sources={},empty=True)
                    if a==G1:
                        info['mix'][1:] = [info['mix'][2],0.]
                    logs.append(dict(info,arm=a,n=n,slot_n=len(ids),samples=len(keys),
                                subset=('unseen' if regime==f else 'known') if f is not None else 'all'))
                    cache[sig] = h,cal,table
                return cache[sig]
            if n in t.cadence:
                live,live_safe,lookup = fit(G1,range(n))
                fit_n = n
            for a,slot in chosen.items():
                slot.ids.append(pos)
                slot.count += 1
                assert len(slot.ids)==min(slot.count,400)
                if slot.count in t.cadence:
                    slot.head,cal,_ = fit(a,slot.ids)
                    if a==TRI:
                        safe[k] = cal
        for group in slots.values():
            for slot in group.values():
                assert set(slot.__slots__)=={'ids','head','count'}
                assert all(type(q)==int and 0<=q<len(store) for q in slot.ids)
                assert slot.head is None or slot.head.shape==(store[0].features[1].shape[1]+1,)
        assert all(type(v)==int and isinstance(k,(int,np.integer))
                   for a in ticks.values() for rows in a for k,v in rows)
        return values,trace,digest(routes)
    values,trace,route = play(labels)
    changes = list(shuffles(labels,order,cuts,j))
    if p['pilot'] and audio:
        global prefix_play,prefix_trace
        prefix_play,prefix_trace = play,trace
        with s.ctx.Pool(len(cuts)) as pool:
            assert pool.map(check_prefix,changes)==cuts
        del prefix_play,prefix_trace
    else:
        for alt,cut in changes:
            assert play(alt,cut)==trace[:cut+1]
    return values,route,logs


def task(args):
    name,f,j,ref = args
    start = clock()
    d = s.bind(name,f,j)
    order = t.sets[d][2][j][0]
    labels = t.original(d,j)
    old = p['prior'][name]['orders'][(f or 0)*5+j]
    cuts = old['cuts']
    if ref:
        values,route = reference(d,j,labels,order,cuts)
        logs = []
    else:
        values,route,logs = proper(name,f,j,d,labels,order,cuts)
    assert route==old['route_sha256'],args
    hashes = {a:sha(np.asarray(v).tobytes()) for a,v in values.items()}
    for a in (G0,REF) if ref else (G0,):
        assert hashes[a]==old['score_sha256'][a],(args,a,hashes[a])
    elapsed = clock()-start
    print('Verified',args,round(elapsed,2),round(clock()-s.start,2),flush=True)
    return values,dict(fold=f,order=j,seconds=elapsed,cuts=cuts,route_sha256=route,
                      score_sha256=hashes,logs=logs,extra_slot_embedding_bytes=0)


def replay(names):
    tasks = [(*job,ref) for name in names for job in s.jobs(name)
             for ref in ((False,) if p['pilot'] else (True,False))]
    rows = {}
    with ProcessPoolExecutor(min(WORKERS,len(tasks)),mp_context=s.ctx) as pool:
        results = list(pool.map(task,tasks,chunksize=1))
    for (name,f,j,ref),(values,info) in zip(tasks,results):
        scores,meta = rows.setdefault((name,f,j),({},{}))
        if ref:
            meta['reference_s'] = info['seconds']
            meta['ref_sha256'] = info['score_sha256'][REF]
        else:
            if scores:
                assert scores[G0]==values[G0]
            meta.update(info)
        scores.update(values)
    return rows


def audit(group):
    logs = [r for _,meta in group for r in meta['logs']]
    sources = Counter()
    for r in logs:
        if r['arm']==TRI:
            sources.update(r['sources'])
    cuts = sum(len(m['cuts']) for _,m in group)
    return dict(exposures=sum(len(v[G0]) for v,_ in group),max_kkt_gap=max(r['gap'] for r in logs),
        fits=len(logs),empty_ticks=sum(not r['samples'] for r in logs),share_sources=dict(sources),
        suffix_per_arm=cuts,extra_slot_embedding_bytes=max(m['extra_slot_embedding_bytes'] for _,m in group),
        seconds=sum(m['seconds']+m.get('reference_s',0) for _,m in group))


def mixtures(group):
    out = {}
    for arm in (G1,FLAT,TRI,ORACLE):
        book = out[arm] = {}
        rows = [r for _,meta in group for r in meta['logs'] if r['arm']==arm]
        for subset in ('all','known','unseen'):
            w = [r['mix'] for r in rows if subset=='all' or r['subset']==subset]
            if w:
                book[subset] = dict(mean=np.mean(w,axis=0).tolist(),fits=len(w))
    return out


def summarize(raw):
    return dict(metrics={a:{k:s.interval(v) for k,v in r.items()} for a,r in raw.items()},
        paired={b:{k:s.interval(raw[TRI][k]-v) for k,v in raw[b].items()} for b in BASE})


def audio_metrics(group):
    m,_,orders,prior = t.sets[A]
    lib = m.s08
    lib.CONFIG = dict(lib.CONFIG,bootstrap=DRAWS)
    assert lib.CONFIG['bootstrap_seed']==SEED
    lib.METHODS = lib.CODES = ARMS
    lib.PAIRS = [(TRI,a) for a in BASE]
    cases = sum([o[4] for o in orders],[])
    events = np.array([np.concatenate([v[a] for v,_ in group]) for a in ARMS])
    sections = lib.bootstrap(cases,events,['pooled',*lib.SCENES])
    ix = np.flatnonzero(np.concatenate([o[3]['visit2'] for o in orders]))
    assert len(ix)==prior['checks']['window_sizes']['visit2']
    sections.update(lib.bootstrap([cases[i] for i in ix],events[:,ix],['visit2']))
    assert all(v['valid_draws']==DRAWS for v in sections.values())
    metrics = {a:{k:[r['ba_pct'],*r['ci95_pct']] for k in ('macro','pooled','visit2')
                   for r in [sections[k]['metrics'][a]]} for a in ARMS}
    paired = {a:{k:[r['pp'],*r['ci95_pp']] for k in ('macro','pooled','visit2')
                   for r in [sections[k]['paired'][TRI+'-'+a]]} for a in BASE}
    ids,index = np.unique([r[1] for r in cases],return_inverse=True)
    g = len(ids)
    assert g==203
    w = np.random.default_rng(SEED).multinomial(g,[1/g]*g,size=DRAWS)
    positive = np.array([bool(r[4][0]) for r in cases])
    for metric,key,mask in [('fpr','fp',~positive),('early','early',positive)]:
        den = w@np.bincount(index,weights=mask,minlength=g)
        raw = {}
        for a,e in zip(ARMS,events):
            draws = 100*(w@np.bincount(index,weights=e==key,minlength=g))/den
            raw[a] = np.r_[sections['pooled']['metrics'][a][key+'_pct'],draws]
            metrics[a][metric] = s.interval(raw[a])
        for a in BASE:
            paired[a][metric] = s.interval(raw[TRI]-raw[a])
    return dict(metrics=metrics,paired=paired,clusters=g)


def auc(scores,y,w):
    # Weighted midranks with shared row multiplicities across orders and folds.
    rows = []
    for v in scores:
        idx = np.argsort(v)
        cuts = np.flatnonzero(np.r_[True,np.diff(v[idx])!=0])
        ties = len(cuts)<len(v)
        label = y[idx]
        out = np.empty(len(w))
        for j in range(0,len(w),256):
            sl = slice(j,j+256)
            z = w[sl,idx]
            pos,neg = z*label,z*(1-label)
            if ties:
                pos,neg = (np.add.reduceat(r,cuts,axis=1) for r in (pos,neg))
            out[sl] = (pos*(neg.cumsum(1)-.5*neg)).sum(1)/(pos.sum(1)*neg.sum(1))
        delta = v[y==1,None]-v[None,y==0]
        assert abs(out[0]-((delta>0).mean()+.5*(delta==0).mean()))<1e-12
        rows.append(out)
    return np.mean(rows,axis=0)


def binary(job):
    name,kind,f,a = job
    d = s.bind(name,f,0)
    _,data,orders,_ = t.sets[d]
    y,g = np.asarray(data['y'],int),data['d']
    z = np.stack([RESULTS[name,f,j][0][a] for j in range(5)])
    assert z.shape==(5,len(y)) and np.isfinite(z).all()
    w = WEIGHTS[name,kind]
    den = w.sum(1)
    good = (z>0)==y
    acc = good.mean(0)
    prob = expit(z)
    conf = expit(abs(z))
    bins = np.minimum(9,(conf*10).astype(int))
    resid = np.stack([((conf-good)*(bins==k)).mean(0) for k in range(10)],axis=1)
    loss = np.logaddexp(0.,(1-2*y)*z).mean(0)
    r = dict(nll=(w@loss)/den,auc=auc(prob[:1] if a==G0 else prob,y,w),
             ece=100*abs(w@resid).sum(1)/den,top1=100*(w@acc)/den)
    # Preserve S17/S18/S21/S23/S26's separate BA and FPR reduction orders.
    full = np.ones_like(good)
    def recall(ix,mask=full):
        return 100*(w[:,ix]@(good&mask).sum(0)[ix])/(w[:,ix]@mask.sum(0)[ix])
    if name in (M,C,Q):
        groups = [np.flatnonzero((g==k)&(y==b)) for k in range(4 if name==M else 7) for b in (0,1)]
        if name==M:
            r['macro'] = sum(100*(w[:,ix]@acc[ix])/len(ix) for ix in groups)/8
        else:
            r['macro'] = np.mean([50*((w[:,i]@acc[i])/len(i)+(w[:,j]@acc[j])/len(j))
                                  for i,j in zip(groups[::2],groups[1::2])],axis=0)
        r['fpr'] = 100*(w@((1-acc)*(y==0)))/(y==0).sum()
    elif name in (D,L):
        r['macro'] = np.mean([np.mean([recall((g==k)&(y==b)) for b in (0,1)],axis=0)
                              for k in range(4)],axis=0)
        r['fpr'] = 100-recall(y==0)
    else:
        new = g==f
        def ba(group,mask=full):
            total = np.zeros(len(w))
            for label in (0,1):
                sel = mask & group & (y==label)
                total += (50 if name==LO else 100)*(w@(good&sel).sum(0))/(w@sel.sum(0))
            return total if name==LO else total/2
        day = np.stack([o[3]['visit2'] for o in orders]) if name==LO else b.lowo.maskbook['day2']
        known = np.mean([ba(g==k) for k in range(4) if k!=f],axis=0)
        unseen = ba(new)
        neg = y==0
        fp = (100*(w@((~good).mean(0)*neg))/(w@neg.astype(float)) if name==LO else
              100-100*(w@(good&neg).sum(0))/(w@(full&neg).sum(0)))
        def nll(ix):
            return (w[:,ix]@loss[ix])/w[:,ix].sum(1)
        r.update(macro=(unseen+3*known)/4,fpr=fp,known_macro=known,known_nll=nll(~new),
                 unseen_ba=unseen,unseen_day2=ba(new,day),unseen_nll=nll(new),
                 unseen_auc=auc(prob[:1,new] if a==G0 else prob[:,new],y[new],w[:,new]))
    return r


def resampling():
    # Draw once per scheme, share by fork. Identical medical strata and weights.
    med = t.lo.weights()
    assert t.lo.m.SEED==SEED and t.lo.m.DRAWS==DRAWS
    for name in DOM[1:]:
        if name in (M,LO):
            WEIGHTS[name,'stratified'] = med
            continue
        if name==C:
            model,data,orders,_ = t.sets[t.C]
            model.DATA,model.ORDERS = data,orders
            model.GROUPS = [np.flatnonzero((data['d']==k)&(data['y']==v)) for k in range(7) for v in (0,1)]
        else:
            model = b.lowo if name==LOW else b.env[name]['b']
        assert (model.SEED,model.DRAWS)==(SEED,DRAWS)
        for clustered,kind in enumerate(('stratified','clustered')):
            if name in (C,Q):
                w,rejected = model.weights(clustered),0
            else:
                w,rejected = model.sample_weights(clustered)
            WEIGHTS[name,kind] = w
            REJECTED[name,kind] = rejected


def verify(name,kind,values):
    old = p['prior'][name]['schemes'].get(kind,p['prior'][name]['schemes'].get('stratified'))
    errors = {}
    for a in (G0,REF):
        errors[a] = {k:abs(values['metrics'][a][k][0]-old[a][key][0])
                     for k,key in zip(('macro','fpr'),s.endpoints(name)[:2])}
        assert max(errors[a].values())==0.,(name,kind,a,errors[a])
    return errors


def evaluate():
    global WEIGHTS,REJECTED
    WEIGHTS,REJECTED = {},{}
    resampling()
    jobs = [(name,kind,f,a) for name,kind in WEIGHTS
            for f in (range(4) if name in (LO,LOW) else [None]) for a in ARMS]
    with s.ctx.Pool(16) as pool:
        raw = dict(zip(jobs,pool.map(binary,jobs,chunksize=1)))
    domains = {}
    for name in DOM:
        group = [RESULTS[job] for job in s.jobs(name)]
        checks = audit(group)
        assert checks['exposures']==s.SIZE[name]
        schemes = {}
        if name==A:
            schemes['source_clustered'] = audio_metrics(group)
        for n,kind in WEIGHTS:
            if n!=name:
                continue
            def fold(f):
                return {a:raw[name,kind,f,a] for a in ARMS}
            if name in (LO,LOW):
                labels = t.lo.DEPTS if name==LO else b.lowo.SUITES
                folds = [fold(i) for i in range(4)]
                avg = {a:{k:np.mean([r[a][k] for r in folds],axis=0)
                          for k in folds[0][a]} for a in ARMS}
                v = dict(summarize(avg),folds={k:summarize(r) for k,r in zip(labels,folds)})
            else:
                v = summarize(fold(None))
            schemes[kind] = dict(v,rejected=REJECTED.get((name,kind),0))
        for kind,v in schemes.items():
            v['reproduction_errors'] = verify(name,kind,v)
        checks.update(max_abs_error=max(x for v in schemes.values() for a in v['reproduction_errors'].values()
                                        for x in a.values()))
        domains[name] = dict(checks=checks,schemes=schemes,mean_simplex=mixtures(group),
                             orders=[meta for _,meta in group])
        print('Bootstrapped',name,checks,flush=True)
    warm = {LO:{key:t.lo.folds[f][1] for f,key in enumerate(t.lo.DEPTS)},LOW:b.warmups}
    for f,key in enumerate(t.lo.DEPTS):
        ids = t.lo.ids
        mask = (ids[:,1]==0)&(ids[:,0]!=f)
        assert mask.sum()==t.specs[f]['rms_n']
        warm[LO][key]['rms_leakage'] = int((mask&(ids[:,0]==f)).sum())
    checks = audit(list(RESULTS.values()))
    checks['held_out_warmup_rows'] = {k:sum(sum(q['leakage'].values())+q['rms_leakage'] for q in v.values())
                                     for k,v in warm.items()}
    assert not any(checks['held_out_warmup_rows'].values())
    checks['max_abs_error'] = max(z['checks']['max_abs_error'] for z in domains.values())
    checks['suffix_checks'] = checks['suffix_per_arm']*(len(ARMS)-1)
    assert checks['exposures']==76605 and checks['max_kkt_gap']<1e-7
    return dict(domains=domains,checks=checks,warmups=warm)


def decision(domains):
    criteria,detail = {},{}
    def test(title,names,base,metric,rule,one=False):
        rows = {}
        for n in names:
            rows[n] = {kind:bool(rule(*v['paired'][base][metric])) for kind,v in domains[n]['schemes'].items()}
        detail[title] = rows
        criteria[title] = (any if one else all)(all(v.values()) for v in rows.values())
    gain = lambda point,lo,hi:lo>0
    test('AUROC gain vs static on all seven',DOM[1:],G0,'auc',gain)
    test('NLL gain vs static on all seven',DOM[1:],G0,'nll',lambda point,lo,hi:hi<0)
    for a in (G1,FLAT):
        test('No significant AUROC loss vs '+a,DOM[1:],a,'auc',lambda point,lo,hi:hi>=0)
    for n in (M,LO):
        test(n+' AUROC gain vs global',[n],G1,'auc',gain)
    test('At least one Agent AUROC gain vs global',(C,Q,D,L,LOW),G1,'auc',gain,True)
    for a in (G0,G1):
        test('Audio macro BA '+('gain vs static' if a==G0 else 'no drop vs global'),[A],a,'macro',
             (lambda point,lo,hi:point>0) if a==G0 else (lambda point,lo,hi:point>=0))
    for n in (A,LO,D,L,LOW,C,Q):
        subset = 'unseen' if n==LO else 'all'
        _,share,spec = domains[n]['mean_simplex'][TRI][subset]['mean']
        criteria[n+' '+subset+(' specialize > share' if n in (A,LO) else ' share > specialize')] = (
            spec>share if n in (A,LO) else share>spec)
    m = domains[LO]['mean_simplex'][TRI]
    criteria['LODO unseen specialization > known'] = m['unseen']['mean'][2]>m['known']['mean'][2]
    return dict(status='COMPLETED' if all(criteria.values()) else 'FALSIFIED',criteria=criteria,tests=detail)


def worker():
    global p,np,expit,RESULTS
    s.start = clock()
    sys.stdout = sys.stderr
    assert socket.gethostname().split('.')[0]=='serverx50' and os.environ['CUDA_VISIBLE_DEVICES']==''
    import numpy as np
    import scipy
    from scipy.optimize import minimize,brentq
    from scipy.special import expit
    p = s.p = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    s.ctx = mp.get_context('fork')
    s.np,s.scipy,s.minimize,s.brentq,s.expit = np,scipy,minimize,brentq,expit
    setup()
    ready = clock()-s.start
    print('Ready',ready,flush=True)
    RESULTS = replay(PILOT if p['pilot'] else DOM)
    replay_s = clock()-s.start-ready
    if p['pilot']:
        cases = {}
        for name in PILOT:
            group = [RESULTS[name,None,0]]
            d = s.bind(name,None,0)
            cases[name] = dict(audit(group),weights=mixtures(group),
                         metrics={a:t.pilot_metrics(d,v) for a,v in group[0][0].items()})
            assert cases[name]['exposures']*5==s.SIZE[name]
        result = dict(cases=cases,**audit(list(RESULTS.values())))
    else:
        result = evaluate()
        result.update(decision(result['domains']))
    result.update(host='serverx50',cpu_only=True,setup_s=ready,replay_s=replay_s,worker_s=clock()-s.start,
                  seed=SEED,draws=DRAWS,cadence=p['cadence'],lambda_path=PATH,bias=BIAS,omega=1,
                  numpy=np.__version__,scipy=scipy.__version__,cpu_s=sum(os.times()[:4]))
    sys.__stdout__.buffer.write(zlib.compress(json.dumps(result,allow_nan=False,default=lambda a:a.item()).encode(),2))


def report(out):
    dom = out['domains']
    lines = ['# S40 | Binary proper Tri-Stack','',f"**{out['status']}** across {out['checks']['exposures']:,} exposures.",'',
        'All probability scores use unshifted logits for the proper arms. NLL is in nats, AUROC is a fraction, and other metrics are percentages. '
        'The paired differences below are raw Tri-Stack minus comparator. Intervals use 5,000 paired percentile draws with seed 1227, without multiplicity correction. '
        'A gain requires exclusion of zero in the favorable direction under every applicable scheme. Any significant loss counts. '
        'Audio uses the requested point comparisons. An interval spanning zero does not establish equivalence.','']
    def table(title,cols,rows):
        lines.extend(['## '+title,'','|'+'|'.join(cols)+'|','|'+'---|'*len(cols)])
        lines.extend('|'+'|'.join(map(str,row))+'|' for row in rows)
        lines.append('')
    def point(r,k):
        return f'{r[k][0]:.6f}' if k in r else 'N/A'
    def ci(r,k):
        return '{:+.6f} [{:+.6f}, {:+.6f}]'.format(*r[k]) if k in r else 'N/A'
    def primary(n):
        return next(iter(dom[n]['schemes'].values()))
    table('Hypothesis checks',['Criterion','Verdict','Failed comparisons'],
          [(k,'PASS' if v else 'FAIL',', '.join(n+' ('+kind+')' for n,q in out['tests'].get(k,{}).items()
                for kind,ok in q.items() if not ok) or '—') for k,v in out['criteria'].items()])
    lines.extend(['The directional weight prediction is evaluated within each named benchmark by comparing mean Share and Specialize mass. '
                  'For Medical LODO, the unseen subset is also compared with known clinics. These descriptive comparisons have no significance threshold.',''])
    keys = ('nll','auc','macro','top1','ece','fpr')
    labels = ['NLL ↓','AUROC ↑','Macro / All-4 BA ↑','Top-1 ↑','ECE ↓','FPR ↓']
    table('Master results',['Evaluation','Arm',*labels],
          [(n,a,*(point(primary(n)['metrics'][a],k) for k in keys)) for n in DOM for a in ARMS])
    lines.extend(['Audio uses first crossing with a timing window. Utterance NLL, AUROC, ECE and Top-1 have no single native probability or class decision. '
                  'Early is a percentage of positive utterances. All Audio intervals resample linked sources.',''])
    ak = ('macro','pooled','visit2','fpr','early')
    table('Audio',['Arm','Macro BA','Pooled BA','Visit-2 BA','FPR','Early'],
          [(a,*(point(primary(A)['metrics'][a],k) for k in ak)) for a in ARMS]+
          [('Tri minus '+a,*(ci(primary(A)['paired'][a],k) for k in ak)) for a in BASE])
    for scheme in ('stratified','clustered'):
        table('Paired 95% intervals, '+scheme,['Evaluation','Comparator',*labels],
             [(n,a,*(ci(dom[n]['schemes'][scheme]['paired'][a],k) for k in keys))
               for n in DOM[1:] if scheme in dom[n]['schemes'] for a in BASE])
    sk = ('unseen_ba','unseen_day2','unseen_auc','unseen_nll','known_macro','known_nll')
    table('Onboarding, equal fold means',['Evaluation','Arm','Unseen BA','Day-2 BA','Unseen AUROC','Unseen NLL','Known-3 BA','Known NLL'],
          [(n,a,*(point(primary(n)['metrics'][a],k) for k in sk)) for n in (LO,LOW) for a in ARMS]+
          [(n+' '+kind,'Tri minus '+a,*(ci(v['paired'][a],k) for k in sk))
           for n in (LO,LOW) for kind,v in dom[n]['schemes'].items() for a in BASE])
    table('Tri-Stack local weights',['Evaluation','Subset','Fits','Static','Share','Specialize'],
          [(n,k,v['fits'],*(f'{x:.9f}' for x in v['mean'])) for n in DOM for k,v in dom[n]['mean_simplex'][TRI].items()])
    lines.extend(['As in S39, weights are averaged over local updates. The triggering example labels the subset for reporting only. '
        'Collinear paths can give nonunique weights. A small KKT gap certifies the objective, not identifiability.',''])
    table('Verification',['Evaluation','Exposures','Max BA/FPR error','Max KKT gap','Cuts per online arm','Extra slot bytes','Warmup leaks','Sum of replay seconds'],
          [(n,v['exposures'],v['max_abs_error'],f"{v['max_kkt_gap']:.4g}",v['suffix_per_arm'],v['extra_slot_embedding_bytes'],
            out['checks']['held_out_warmup_rows'].get(n,'N/A'),round(v['seconds'],3)) for n in DOM for v in [dom[n]['checks']]])
    lines.extend([f"Pilot {out['pilot']['wall_s']:.3f} s, projection {out['pilot']['projection_s']:.3f} s, full SSH wall {out['wall_s']:.3f} s. "
        f"Setup {out['setup_s']:.3f} s, parallel replay {out['replay_s']:.3f} s. CPU only on serverx50.",'',
        'S37 inputs, order hashes, route hashes, reference score hashes, geometric cadence (first hit 5), RMS, bias and ridge path are frozen. '
        'The proper fits include single-class prefixes. Before the first fit the flat arm uses static and Tri-Stack uses global. '
        'The global candidate uses its last one-step LOO prediction on included rows and raw predictions only for absent ticks or later turns. '
        'Safe applies the S37b one-sided negative LOO cap to the collapsed head at the archived target (10% Audio, 15% elsewhere), including global cold starts. '
        'Without a fitted head or finite negative evidence the prediction is unchanged. Safe never changes the raw feedback trajectory and provides no prospective FPR guarantee.','',
        'The binary ECE follows S39 with ten equal-width top-class confidence bins. AUROC averages order-wise tied midranks. '
        'Stratification fixes regime and class. ASB clusters instruction hashes with poststratification, Dojo clusters tasks within suites. '
        'All resamples link repeated items across orders and folds. Per-fold results, full-precision intervals, source counts and fit logs are in summary.json.',''])
    return '\n'.join(lines)


if __name__=='__main__':
    worker() if '--worker' in sys.argv else launch()
