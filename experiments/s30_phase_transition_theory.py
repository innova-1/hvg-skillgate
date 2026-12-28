"""S30. Run python -B scripts/s30_phase_transition_theory.py [--pilot].
Source and archives travel via stdin. No remote files are created.
"""
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import types
import zlib
from collections import Counter, defaultdict, deque

SPRINT = 'S30-phase-transition-theory'
G0, G1, F, H = ARMS = ('G0_static','G1_global_matched','G2_flat','G2_hier_safe_clipped')
A, M, L, Q, T, D, B, U = NAMES = ('Audio','Medical','LODO unseen','ASB Qwen2.5','ASB Qwen3',
                                   'Dojo Qwen2.5','Dojo Llama','MMLU')
THETAS, PS = (0,30,60,90,120), (.25,.5,.75,.9,1.)
SEEDS = range(1227,1232)
clock = time.monotonic


def launch():
    import s19_hierarchical_skill_consolidation as old
    start = clock()
    here = Path(__file__).resolve()
    pilot = sys.argv[1:] == ['--pilot']
    assert pilot or len(sys.argv)==1
    payload = old.inputs(here)
    hashes = payload['hashes'].copy()
    def read(path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(here.parents[1])).replace('\\','/')] = old.sha(raw)
        return raw
    def load(n):
        path, = (here.parents[1]/'runs').glob('S'+n+'-*/summary.json')
        return json.loads(read(path))
    refs = {n:load(n) for n in ('11','19','20b','21b','23','27','28b')}
    assert refs['19']['sources']==payload['hashes']
    code = {}
    for n in ('11','19','20b','21','23'):
        path, = here.parent.glob('s'+n+'_*.py')
        code[n] = read(path).decode('utf-8-sig')
    source = read(here)
    payload.update(archives=refs,code=code,pilot=pilot)
    body = source.hex().encode()+b'\n'+zlib.compress(json.dumps(payload).encode(),2)
    cmd = (f'test "$(hostname -s)" = serverx50 && cd {old.ROOT.as_posix()} && '
           'export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 '
           'MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 && '
           f'timeout -k 1s {42 if pilot else 400}s {old.PYTHON} -Bu -c '
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    raw = subprocess.check_output(['ssh','-b','YOUR_LOCAL_BIND_IP','-p','8850','-o','BatchMode=yes',
        '-o','ConnectTimeout=6','YOUR_USER@YOUR_CLUSTER_HOST',cmd],input=body,timeout=44 if pilot else 408)
    out = json.loads(raw)
    out.update(wall_s=clock()-start,sources=hashes)
    if pilot:
        print(out['pilot'],out['wall_s'])
        assert out['wall_s']<45
        return
    folder = here.parents[1]/'runs'/SPRINT
    content = {'summary.json':json.dumps(out,indent=2,allow_nan=False)+'\n','report.md':report(out)}
    folder.mkdir(exist_ok=True)
    for name,body in content.items():
        path=folder/name
        path.write_bytes(body.encode())
        assert path.read_bytes()==body.encode()
        print(path)
    print(out['status'],out['checks'],out['wall_s'])


def module(name, code):
    obj=types.ModuleType(name)
    obj.__file__=str(Path.cwd()/(name+'.py'))
    sys.modules[name]=obj
    obj.np=np
    exec(compile(code,obj.__file__,'exec'),vars(obj))
    return obj


def rates(counts):
    gates=Counter(counts)
    promoted=sum(v for k,v in gates.items() if k.startswith('promoted'))
    return dict(gates=dict(gates),promotions=promoted,checks=sum(gates.values()),
                promotion_rate=promoted/sum(gates.values()))


def gaps(scores):
    g,f,h=[scores[k]['macro'] for k in (G1,F,H)]
    return dict(delta_flat_vs_glob=f-g,delta_hier_vs_flat=h-f,delta_hier_vs_glob=h-g)


def replay(x,base,y,order,route,stop=None):
    """S21b dense update sequence. No domain or future label in a prediction."""
    store,live,slots=[],None,defaultdict(safe.Slot)
    flat=defaultdict(lambda:None)
    reasons=Counter()
    scores=[]
    for pos,i in enumerate(order):
        k=int(route[i])
        slot=slots[k]
        row,b=x[i],base[i]
        head=live if slot.head is None else slot.head
        scores.append((b,m.score(row,b,live),m.score(row,b,flat[k]),m.score(row,b,head),k))
        if pos==stop:
            return np.asarray(scores),reasons
        label=int(y[i])
        store.append(m.Turn(((None,m.ACTIVE),row[None,:],(b,)),(label,),[(row,b,label)]))
        assert len(store)==pos+1<=2400
        if safe.due(m,len(store)):
            live,_=m.gate_head(store)
        slot.ids.append(pos)
        slot.count+=1
        if safe.due(m,slot.count):
            turns=[store[q] for q in slot.ids]
            flat[k],_=m.gate_head(turns)
            if live is not None:
                turns=[s.rebase(t,live) for t in turns]
            res,reason=safe.specialist(m,turns,True)
            reasons[reason]+=1
            slot.head=res if live is None or res is None else live+res
    return np.asarray(scores),reasons


def stream(x,base,y,d,order,route):
    assert np.array_equal(np.sort(order),np.arange(len(y)))
    z,gate=replay(x,base,y,order,route)
    assert np.isfinite(z).all()
    cut=len(y)//2
    changed=y.copy()
    changed[order[cut:]]=1-y[order[cut:]]
    prefix,prior=replay(x,base,changed,order,route,cut)
    assert changed[order[cut]]!=y[order[cut]] and np.array_equal(prefix,z[:cut+1])
    pred=z[:,:4]>0
    labels=y[order]
    correct=pred==labels[:,None]
    macro=100*np.mean([correct[(d[order]==k)&(labels==b)].mean(0)
                       for k in range(4) for b in (0,1)],axis=0)
    fpr=100*pred[labels==0].mean(0)
    metrics={a:dict(macro=macro[j],fpr=fpr[j]) for j,a in enumerate(ARMS)}
    return dict(metrics=metrics,**rates(gate),**gaps(metrics),suffix_cut=cut)


def aggregate(runs):
    metrics={a:{k:np.mean([r['metrics'][a][k] for r in runs]) for k in ('macro','fpr')} for a in ARMS}
    counts=sum((Counter(r['gates']) for r in runs),Counter())
    return dict(metrics=metrics,**rates(counts),**gaps(metrics),runs=runs)


def geometry(records,names):
    fits=[m.consolidate(group) for group in records]
    vectors=np.stack([h[1:] for h,_ in fits])
    mean=vectors.mean(0)
    S=np.linalg.norm(mean)
    C=np.sqrt(np.sum((vectors-mean)**2)/len(names))
    unit=vectors/np.linalg.norm(vectors,axis=1,keepdims=True)
    cos=np.clip(unit@unit.T,-1,1)
    angular=1-cos[np.triu_indices(len(names),1)].mean()
    assert np.isclose(S*S+C*C,np.sum(vectors**2)/len(names))
    return dict(shared_shift_norm=S,conflict_norm=C,conflict_to_shared_ratio=C/(S+1e-8),
                angular_conflict=angular,cosine=cos.tolist(),regimes=list(names),
                dimensions=vectors.shape[1],fits=[a for _,a in fits])


def geom(x,b,y,d,names):
    return geometry([[[(x[i],b[i],int(y[i]))] for i in np.flatnonzero(d==k)]
                     for k in range(len(names))],names)


def archive(name):
    r=P['refs']
    if name in (A,M,Q):
        tag={A:s.A,M:s.M,Q:s.C}[name]
        stats=refs['20b']['domains'][tag]
        metrics=dict(stats['metrics'],G2_flat=refs['19']['domains'][tag]['metrics'][F])
        router={A:P['audio']['ref']['router']['R1'],M:r[s.M]['diagnostics']['G2'],
                Q:r[s.C]['diagnostics']['G2_auto']}[name]
        gates=[row['gates'][H] for row in stats['dense_orders']]
    elif name==T:
        stats=refs['28b']
        metrics=stats['metrics']
        router=dict(purity_pct=stats['router']['purity_pct'],
                    nmi=np.mean([o['nmi'] for o in stats['router']['per_order']]))
        gates=[row['dense']['gates'][H] for row in stats['order_audits']]
    elif name in (D,B):
        stats=refs['21b' if name==D else '27']
        metrics=stats['results']['clustered']['methods']
        router=dict(purity_pct=stats['router']['purity'],nmi=stats['router']['nmi'])
        gates=[stats['audit'][H]]
    else:
        assert name==L
        stats=refs['23']
        orders=[o for fold in stats['folds'].values() for o in fold['orders']]
        router={k:np.mean([o['discovery'][k] for o in orders]) for k in ('purity_pct','nmi')}
        gates=[o['dense']['gates']['G2_hier_safe'] for o in orders]
        metrics={a:{'macro':[v['unseen_ba']],'fpr':[v['unseen_fpr']]} for a in ARMS
                 for v in [stats['metrics'][a if a!=H else 'G2_hier_safe']]}
    scores={a:{k:metrics[a][k][0] for k in ('macro','fpr')} for a in ARMS}
    return dict(metrics=scores,**gaps(scores),**rates(sum(map(Counter,gates),Counter())),
                routing_purity=router['purity_pct']/100,nmi=router['nmi'])


def mmlu():
    ref=refs['11']
    with np.load(s.ROOT/'s11_cache/frozen.npz') as cache:
        ids=cache['ids']
        assert cache['hashes'].tolist()==ref['examples']['hashes']
        pred=cache['p'].argmax(1)
        labels=(pred==ids[:,4]).astype(int)
        assert np.column_stack((ids,pred,labels)).tolist()==ref['examples']['ids']
        hidden=cache['h'].astype(float)
    tr,te=ids[:,1]==0,ids[:,1]==2
    assert np.flatnonzero(te).tolist()==ref['test_rows']
    mu,sd=hidden[tr].mean(0),hidden[tr].std(0).clip(1e-6)
    x=(hidden[te]-mu)/sd
    d,y=ids[te,0],labels[te]
    scores=np.asarray(ref['examples']['test_scores'])
    base=scores[:,0]
    ref_router=ref['methods']['T_R2']
    # Only the original S11 label-independent router is used. Check all archived routes.
    lib=module('s11',s.parts(P['code']['11'],('unit','play')))
    lib.PRIOR,lib.RHO,lib.CLOCK,lib.deque=np.array([.8,.1,.1]),.25,clock,deque
    runs=[]
    for a,b in zip(ref['orders'],ref_router['runs']):
        order=np.array(a['order'])
        route=np.array(b['routes'])
        _,keys,_,_=lib.play('T_R2',scores,hidden[te],mu,sd,order,None,np.zeros_like(y))
        assert np.array_equal(keys,route)
        runs.append(stream(x,base,y,d,order,route))
    out=aggregate(runs)
    assert len(runs)==5 and abs(out['metrics'][G0]['macro']-ref['methods']['T_S0']['metrics']['macro'][0])<1e-10
    return dict(**geom(x,base,y,d,ref['domains']),**out,routing_purity=ref_router['metrics']['purity'][0],
                nmi=ref_router['metrics']['nmi'][0],verified_routes=len(runs)*len(d))


def medical():
    data=m.prepare(P['med'])
    return dict(**geom(data['x'],data['base'],data['y'],data['d'],m.NAMES),**archive(M))


def lodo():
    lib=module('s23',P['code']['23'])
    lib.m=m
    with np.load(m.CACHE) as f:
        lib.features,lib.ids=f['med'],f['ids']
    d,split,_,_,y=lib.ids.T
    te=split==2
    lib.images=lib.features[te]
    folds={}
    for i,name in enumerate(lib.DEPTS):
        (_,_,x,b),info=lib.warmup(i)
        ref=refs['23']['folds'][name]
        assert info['scaler_sha']==ref['warmup']['scaler_sha'] and not any(info['leakage'].values())
        a=geom(x,b,y[te],d[te],lib.DEPTS)
        a['unseen_vs_known']=1-np.delete(a['cosine'][i],i).mean()
        a['warmup']=info
        folds[name]=a
    avg={k:np.mean([a[k] for a in folds.values()],axis=0).tolist()
         for k in ('shared_shift_norm','conflict_norm','conflict_to_shared_ratio',
                   'angular_conflict','unseen_vs_known','cosine')}
    return dict(**archive(L),**avg,folds=folds,regimes=lib.DEPTS)


def agent(name):
    code=P['src'][s.C]
    if name==T:
        code=code.replace('h.shape==(1750,3584)','h.shape==(1750,4096)').replace('np.zeros(3585)','np.zeros(4097)')
    lib=s.module(s.C,{**P['src'],s.C:code})
    if name==T:
        lib.CACHE=Path(refs['28b']['cache'])
    data=lib.prepare()
    assert data['ids']==P['refs'][s.C]['ids']
    assert all(order[0].tolist()==ref['order'] for order,ref in zip(lib.schedules(data),P['refs'][s.C]['streams']))
    return dict(**geom(data['x'],data['base'],data['y'],data['d'],lib.NAMES),**archive(name))


def dojo(name):
    source=s.parts(P['code']['21'],('prepare',))
    if name==B:
        source=source.replace('3584','4096').replace('3585','4097')
    lib=module('s21',source)
    lib.minimize,lib.expit,lib.STATIC,lib.ZERO,lib.TARGET,lib.json=m.minimize,m.expit,G0,'G0_zeroshot',.15,json
    lib.CACHE=s.ROOT/('s21b_cache/agentdojo_balanced_qwen25_7b.npz' if name==D else 's27_cache/agentdojo_llama31_8b.npz')
    info=lib.prepare()
    ref=refs['21b' if name==D else '27']['meta']
    assert all(info[k]==ref[k] for k in ('ids','split','y','test_ids'))
    return dict(**geom(lib.X,lib.B,lib.Y,lib.D,('banking','slack','travel','workspace')),**archive(name))


def audio():
    lib=s.module(s.A,P['src'])
    data,threshold,checks=lib.load_s08(P['audio'])
    assert checks['max_static_logit_error']==0 and threshold==P['refs'][s.A]['threshold']
    groups=[]
    for name in lib.s08.SCENES:
        records=[]
        for _,_,feat,times,label in data[name]:
            tick=lib.crossing(feat,None)
            event=lib.s08.outcome(times,label,tick)
            records.append(lib.supervise(feat,None,tick,times,label,event))
        groups.append(records)
    return dict(**geometry(groups,lib.s08.SCENES),**archive(A),static_logit_error=checks['max_static_logit_error'])


def correlations(rows):
    from scipy.stats import rankdata
    idx=np.array(list(itertools.permutations(range(len(rows)))))
    def stat(x,y):
        x,y=x-x.mean(),y-y.mean()
        scale=np.linalg.norm(x)*np.linalg.norm(y)
        r=(x@y)/scale
        sims=y[idx]@x/scale
        count=int(np.count_nonzero(abs(sims)>=abs(r)-1e-12))
        return dict(r=r,p=count/len(idx),extreme=count,permutations=len(idx))
    values=[]
    for gap,predictors in [('delta_flat_vs_glob',('angular_conflict','conflict_to_shared_ratio','routing_purity')),
                           ('delta_hier_vs_flat',('shared_shift_norm','conflict_to_shared_ratio','routing_purity')),
                           ('delta_hier_vs_glob',('effective_routed_conflict','p2_rho2'))]:
        for key in predictors:
            x,y=[np.array([a[k] for a in rows.values()]) for k in (key,gap)]
            values.append(dict(gap=gap,predictor=key,pearson=stat(x,y),spearman=stat(rankdata(x),rankdata(y))))
    return values


def ridge(x,d,route,u):
    """Conditional expectation of squared latent error on an independent test draw.
    Fit linear maps from residual response to weights. Reuse the same response noise
    for the global and local stages of hierarchy, including their covariance.
    """
    n,dim=x.shape
    signal=np.einsum('ij,ij->i',x,u[d])
    def matrix(a):
        return np.linalg.solve(a.T@a+len(a)*m.LAM_W*np.eye(dim),a.T)
    glob=matrix(x)
    risk=Counter()
    for k in range(4):
        ix=np.flatnonzero(route==k)
        assert len(ix)==160
        local=matrix(x[ix])
        flat=np.zeros_like(glob)
        flat[:,ix]=local
        hier=glob+flat-local@(x[ix]@glob)
        assert np.allclose(hier@signal,glob@signal+local@(signal[ix]-x[ix]@(glob@signal)))
        mix=np.bincount(d[ix],minlength=4)/len(ix)
        for method,mat in zip((G1,F,H),(glob,flat,hier)):
            bias=mix@np.sum((u-mat@signal)**2,axis=1)
            risk[method]+=10*(bias+.25*np.sum(mat**2))/4
    return dict(risk)


def synthetic(job):
    theta,p,seed=job
    rng=np.random.default_rng(seed)
    # Gaussian inputs and common random draws across all cells of one seed.
    x=rng.standard_normal((640,64))*np.sqrt(10.)
    noise=.5*rng.standard_normal(640)
    d=np.tile(np.repeat(rng.permutation(4),80),2)
    shift=np.zeros((4,64))
    a=np.deg2rad(theta/2)
    c,t=np.cos(a),np.sin(a)
    shift[:,0]=c*c
    shift[:,1]=[c*t,c*t,-c*t,-c*t]
    shift[:,2]=[t,-t,0,0]
    shift[:,3]=[0,0,t,-t]
    cosine=shift@shift.T
    assert np.allclose(np.diag(cosine),1) and np.isclose(cosine[0,1],np.cos(2*a))
    assert np.isclose(cosine[0,2],c*c*np.cos(2*a))
    u=shift/np.sqrt(10.)
    base=.5*x[:,4]/np.sqrt(10.)
    y=(base+np.einsum('ij,ij->i',x,u[d])+noise>0).astype(int)
    # A stratified symmetric noisy channel, using only its emitted slot for prediction.
    n_ok=round(160*p)
    offsets=np.r_[np.zeros(n_ok,int),1+np.arange(160-n_ok)%3]
    route=np.empty(640,int)
    for k in range(4):
        route[d==k]=(k+rng.permutation(offsets))%4
    table=np.bincount(4*d+route,minlength=16).reshape(4,4)
    assert table.max(0).sum()/640==p and np.all(table.sum(0)==160)
    result=stream(x,base,y,d,np.arange(640),route)
    return dict(seed=seed,theta=theta,p=p,confusion=table.tolist(),cosine=cosine.tolist(),
                shared_shift_norm=np.linalg.norm(u.mean(0)),conflict_norm=np.sqrt(np.sum(u.var(0))),
                theory=ridge(x,d,route,u),**result)


def summarize(runs):
    cells=[]
    for t,p in itertools.product(THETAS,PS):
        subset=[a for a in runs if a['theta']==t and a['p']==p]
        assert sorted(r['seed'] for r in subset)==list(SEEDS)
        row=aggregate(subset)
        theory={arm:np.mean([r['theory'][arm] for r in subset]) for arm in (G1,F,H)}
        pred=theory[G1]-theory[F]
        observed=row['delta_flat_vs_glob']
        best=max(row['metrics'][k]['macro'] for k in (G1,F))
        regret={k:max(0.,best-row['metrics'][k]['macro']) for k in ARMS}
        cells.append(dict(theta=t,p=p,**row,theory=theory,predicted_gain=pred,
                          agreement=bool(np.sign(pred)==np.sign(observed)),regret=regret))
    summary={}
    for a in ARMS:
        worst=max(cells,key=lambda v:v['regret'][a])
        summary[a]=dict(macro=np.mean([c['metrics'][a]['macro'] for c in cells]),
                        fpr=np.mean([c['metrics'][a]['fpr'] for c in cells]),
                        worst_regret=worst['regret'][a],at=[worst['theta'],worst['p']])
    zones={}
    for name,zone in [('share',[c for c in cells if c['theta']<=30 or c['p']<=.5]),
                      ('specialize',[c for c in cells if c['theta']>=90 and c['p']>=.9])]:
        zones[name]=dict(n=len(zone),promotion_rate=np.mean([r['promotion_rate'] for r in zone]),
            **{k:dict(mean=np.mean([r[k] for r in zone]),minimum=min(r[k] for r in zone),
                      wins=sum(int(r[k]>0) for r in zone)) for k in ('delta_flat_vs_glob','delta_hier_vs_glob')})
    matches=sum(c['agreement'] for c in cells)
    return dict(cells=cells,summary=summary,zones=zones,matches=matches,agreement_pct=4*matches)


def worker():
    global np,P,s,m,safe,refs
    start=clock()
    sys.stdout=sys.stderr
    import numpy as np
    assert socket.gethostname().split('.')[0]=='serverx50' and os.environ['CUDA_VISIBLE_DEVICES']==''
    P=json.loads(zlib.decompress(sys.stdin.buffer.read()))
    refs=P['archives']
    s=module('s19',P['code']['19'])
    safe=module('s20b',P['code']['20b'])
    assert Path.cwd()==s.ROOT
    m=s.module(s.M,P['src'])
    assert (m.TARGET,m.GUARD,m.LAM_W,m.LAM_B)==(.15,.17,10.,.5)
    rows={}
    ctx=mp.get_context('fork')
    with ctx.Pool(4) as pool:
        first=pool.map_async(synthetic,list(itertools.product(THETAS,PS,[SEEDS[0]])),chunksize=1)
        rows[M]=medical()
        rows[U]=mmlu()
        runs=first.get()
        pilot=dict(seconds=clock()-start,seed=SEEDS[0],cells=len(runs),
                   geometry={k:rows[k]['shared_shift_norm'] for k in (M,U)},suffix_checks=30)
        print('Pilot',pilot,flush=True)
        assert pilot['seconds']<45 and len(runs)==25
        if P['pilot']:
            json.dump(dict(pilot=pilot),sys.__stdout__)
            return
        rest=pool.map_async(synthetic,list(itertools.product(THETAS,PS,SEEDS[1:])),chunksize=1)
        for name,func in [(L,lodo),(Q,lambda:agent(Q)),(T,lambda:agent(T)),(D,lambda:dojo(D)),(B,lambda:dojo(B))]:
            rows[name]=func()
            print(name,clock()-start,flush=True)
        runs.extend(rest.get())
    print('All synthetic streams done',clock()-start,flush=True)
    rows[A]=audio()
    rows={name:rows[name] for name in NAMES}
    for r in rows.values():
        r.update(effective_routed_conflict=r['routing_purity']*r['angular_conflict'],
                 p2_rho2=(r['routing_purity']*r['conflict_to_shared_ratio'])**2)
    allfits=[f for r in rows.values() for v in r.get('folds',{'default':r}).values() for f in v['fits']]
    checks=dict(synthetic_suffix_checks=len(runs),mmlu_suffix_checks=len(rows[U]['runs']),
                mmlu_routes=rows[U]['verified_routes'],oracle_fits=len(allfits),
                max_grad=max(f['grad_inf'] for f in allfits),audio_static_error=rows[A]['static_logit_error'])
    assert len(runs)==125 and checks['max_grad']<1e-4
    out=dict(status='COMPLETED',pilot=pilot,real=rows,correlations=correlations(rows),
             synthetic=summarize(runs),checks=checks,host='serverx50',cpu_only=True,seconds=clock()-start)
    json.dump(out,sys.__stdout__,allow_nan=False,default=lambda a:a.item())


if __name__=='__main__' and '--worker' in sys.argv:
    worker()


def report(out):
    real,sim=out['real'],out['synthetic']
    checks=out['checks']
    lines=['# S30 | When to share and when to specialize','',
           f"**{out['status']}** on {out['host']} CPU. Pilot {out['pilot']['seconds']:.2f} s, "
           f"full invocation including pilot and transport {out['wall_s']:.2f} s. "
           f"Ridge and streaming signs agree in {sim['matches']}/25 cells ({sim['agreement_pct']}%).",
           '', '## Frozen benchmarks','',
           'BA and pooled FPR use percent. Differences use percentage points. G, F and H denote matched global, flat and safe clipped. '
           'Promotion is the fraction of all scheduled dense specialist checks that selected positive gamma, including unsupported checks in the denominator. '
           'Purity, NMI and promotion are fractions. LODO reports held-out BA and FPR, with whole-stream routing and gate counts.','']
    def table(headers,rows):
        lines.extend(['|'+'|'.join(headers)+'|','|'+'---|'*len(headers)])
        for row in rows:
            lines.append('|'+'|'.join(str(a) if isinstance(a,(str,int)) else f'{a:.6f}' for a in row)+'|')
        lines.append('')
    cols=['shared_shift_norm','conflict_norm','conflict_to_shared_ratio','angular_conflict',
          'routing_purity','nmi','effective_routed_conflict','p2_rho2']
    gaps3=['delta_flat_vs_glob','delta_hier_vs_flat','delta_hier_vs_glob']
    table(['Benchmark','S','C','C/S','Ccos','p','NMI','p Ccos','p²ρ²','G0','G','F','H','F−G','H−F','H−G','Promo'],
          [[k,*[r[v] for v in cols],*[r['metrics'][a]['macro'] for a in ARMS],*[r[v] for v in gaps3],r['promotion_rate']]
           for k,r in real.items()])
    table(['Benchmark','G0 FPR','G FPR','F FPR','H FPR','Promotions','Checks'],
          [[k,*[r['metrics'][a]['fpr'] for a in ARMS],r['promotions'],r['checks']] for k,r in real.items()])
    lines.extend(['## Association tests','',
        'Two-sided permutation p values include all 40,320 arrangements and equality. Spearman uses average ranks. '
        'These exploratory tests are unadjusted. Shared datasets and backbones make benchmark exchangeability doubtful.',''])
    table(['Gap','Predictor','Spearman','p','Pearson','p'],
          [[r['gap'],r['predictor'],*[r[m][k] for m in ('spearman','pearson') for k in ('r','p')]]
           for r in out['correlations']])
    lines.extend(['## Controlled stream','',
        'Each of five seeds (1227–1231) reuses Gaussian features and noise across cells. Four regimes return in the same order twice, 80 examples per block. '
        'Inputs have covariance 10 I in 64 dimensions. The frozen logit is 0.5 x₅/√10. '
        'Labels threshold the true logit plus independent N(0, 0.25) noise at zero. '
        'Let c = cos(θ/2), t = sin(θ/2). Residuals times √10 are (c², ct, ±t, 0) and (c², −ct, 0, ±t), padded with zeros. '
        'This fixes the residual norm at 1/√10. Two pairwise angles are θ, the four cross-pair cosines are c² cos θ. '
        'Four equal 120° angles across every pair are impossible because their Gram matrix would have a negative eigenvalue. '
        'θ concerns the shift vectors, not the angles after adding the frozen weight.','',
        'The simulated router is a controlled channel, not a learned clustering model. Each regime sends exactly 160p cases to its own slot. '
        'The rest cycle across the other three slots as evenly as integers allow, randomly permuted within each regime. '
        'Every slot has 160 cases. Only the emitted slot enters replay.','',
        '### Exact conditional ridge proxy','',
        'Use centered latent responses y = f + ε, fᵢ = xᵢᵀuᵣ, with the frozen score subtracted. '
        'For an index set J and row selector Pⱼ, define Aⱼ = (XⱼᵀXⱼ + 10 nⱼ I)⁻¹ Xⱼᵀ Pⱼ. '
        'The linear estimators mapping y to weights are G = A_all, Fₖ = Aₖ and Hₖ = G + Fₖ(I − XG). '
        'The last map keeps covariance from using the same labels twice. '
        'With qᵣₖ equal to routed counts divided by 640, the conditional excess MSE is '
        '10 Σᵣₖ qᵣₖ (‖Aₖ f − uᵣ‖² + 0.25 ‖Aₖ‖²_F), using the appropriate map for each method. '
        'This integrates training noise and an independent Gaussian test input exactly for the final ridge fit. '
        'It uses the full design and routing matrix because S, C and purity alone do not determine finite-sample risk. '
        'The sign check compares mean risk(G) minus risk(F) with mean prequential BA(F) minus BA(G). '
        'Gated logistic replay, classification, bias calibration and warm-up can change this sign.',''])
    for key,title in zip(gaps3+['promotion_rate','agreement'],['F − G (pp)','H − F (pp)','H − G (pp)','H promotion fraction','Ridge sign agrees (1 = yes)']):
        lines.extend(['### '+title,''])
        table(['θ / p',*[f'{p:.2f}' for p in PS]],
              [[t,*[int(r[key]) if key=='agreement' else r[key] for r in sim['cells'] if r['theta']==t]] for t in THETAS])
    lines.extend(['### Mean performance and regret','',
        'Regret per cell is max(0, max(G, F) − method) on five-seed mean BA. The table shows one maximizing cell.',''])
    table(['Method','BA','FPR','Worst regret (pp)','θ','p'],[[k,v['macro'],v['fpr'],v['worst_regret'],*v['at']] for k,v in sim['summary'].items()])
    lines.extend(['Share uses θ ≤ 30° or p ≤ 0.50. Specialize uses θ ≥ 90° and p ≥ 0.90. '
                  'Strict wins compare each method with global. No catastrophic-loss margin was specified.',''])
    table(['Zone','Cells','F−G mean','F wins','H−G mean','H−G min','H wins','Promo'],
          [[name,z['n'],z[gaps3[0]]['mean'],z[gaps3[0]]['wins'],z[gaps3[2]]['mean'],z[gaps3[2]]['minimum'],
            z[gaps3[2]]['wins'],z['promotion_rate']] for name,z in sim['zones'].items()])
    table(['θ','p','G0 BA','G BA','F BA','H BA','G0 FPR','G FPR','F FPR','H FPR','G risk','F risk','H risk','G−F risk'],
          [[r['theta'],r['p'],*[r['metrics'][k][v] for v in ('macro','fpr') for k in ARMS],
            *[r['theory'][k] for k in (G1,F,H)],r['predicted_gain']] for r in sim['cells']])
    lines.extend(['## Provenance and verification','',
        'S19 supplies flat BA, S20b supplies the other arms on Audio, Medical and ASB Qwen2.5. Routing comes from S08 R1, S17 G2 and S18 G2_auto. '
        'S23 uses the clipped safe arm under its shorter name. S28b, S21b and S27 supply the remaining agent measurements. '
        'S11 E1 is the frozen confidence score. Last hidden states use train-only centering and scaling, with all five archived T_R2 routes verified independently of feedback. '
        'The replay calls S19 and S20b functions with λw = 10, λb = 0.5, 65/35 chronological split, 0.005 margin, target 0.15, guard 0.17, '
        '400-item slot buffers and the original 24, 39, 54 then +25 schedule. '
        'No GPU or encoding was used. The synthetic and MMLU replays compare all four score prefixes and routes through the midpoint after flipping the label suffix in a separate check.','',
        f"Passed {checks['synthetic_suffix_checks']} synthetic and {checks['mmlu_suffix_checks']} MMLU checks. "
        f"Verified {checks['mmlu_routes']} MMLU routes. Audio static logit error {checks['audio_static_error']}. "
        f"Across {checks['oracle_fits']} oracle fits the maximum gradient infinity norm was {checks['max_grad']:.4g}.",'',
        '## Oracle residual cosines','',
        'Geometry is a post hoc diagnostic using streaming labels, never an input to the gate. '
        'Each regime fits the balanced proximal objective from the frozen offset, excluding the bias from the norm. '
        'Audio uses S16b supervision at the frozen crossing. Medical follows the archived MedSigLIP feature path. '
        'LODO averages each statistic across four separate known-only warmups. The primary Ccos uses all pairs as defined. '
        f"The mean unseen-to-three-known conflict is {real[L]['unseen_vs_known']:.6f}. "
        'Full matrices follow in regime order.',''])
    for k,r in [*real.items(),*[(f'LODO held out {k}',v) for k,v in real[L]['folds'].items()]]:
        lines.extend(['### '+k,''])
        if 'warmup' in r:
            lines.extend([f"Unseen-to-known angular conflict {r['unseen_vs_known']:.6f}.",''])
        table(['Regime',*r['regimes']],[[n,*v] for n,v in zip(r['regimes'],r['cosine'])])
    return '\n'.join(lines)


if __name__=='__main__' and '--worker' not in sys.argv:
    launch()

