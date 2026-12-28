"""S39. From the project root: python -B scripts/s39_tristack_proper_multiclass.py --pilot
then repeat without --pilot. Only the launcher writes files, on the local machine.
"""
import ast
import hashlib
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import zlib
from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter as clock

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

TAG = 'S39-tristack-proper-multiclass'
U, M, L, A, Q = DOM = ('MMLU-4way','MedMNIST-16way','MedMNIST-16way-LODO',
                       'ASB-8way-Qwen2.5','ASB-8way-Qwen3')
DEPTS = ('Pneumonia','Breast','Retina','Derma')
CASES = (U,M,*DEPTS,A,Q)
ZERO, STATIC, GLOBAL, FLAT, TRI, ORACLE = ARMS = (
    'G0_zeroshot','G0_static','G1_global_proper','G2_flat_proper','G2_tristack','G4_oracle_tristack')
PATH = ('inf',100.,30.,10.,3.,1.,.3,.1,.03)
BIAS = .05
CADENCE = [int(1.5**i) for i in range(20) if 4 <= int(1.5**i) <= 1356]
DRAWS = 5000
SEED = 1227
ROOT = '<WORK_DIR>'
PYTHON = 'python3'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def inputs(here):
    hashes = {}
    def read(path):
        data = path.read_bytes()
        hashes[path.relative_to(here.parents[1]).as_posix()] = sha(data)
        return data
    def archive(tag):
        path, = (here.parents[1]/'runs').glob('S'+tag+'-*/summary.json')
        return json.loads(read(path))
    def parts(tag,names):
        path, = here.parent.glob('s'+tag+'_*.py')
        src = read(path).decode('utf-8-sig')
        nodes = [n for n in ast.parse(src).body if getattr(n,'name',None) in names]
        assert len(nodes)==len(names)
        return '\n\n'.join(ast.get_source_segment(src,n) for n in nodes)
    u,m,r,a,l,q,t = map(archive,('11','15','17','18','23','28b','34'))
    assert t['cadence'][:len(CADENCE)]==CADENCE and list(PATH)==t['lambda_path']
    assert m['orders']==l['orders'] and m['seed']==u['seed']==SEED
    p = dict(orders={U:u['orders'],M:m['orders'],A:[s['order'] for s in a['streams']]},
             uq=u['examples']['ids'], uh=u['examples']['hashes'],
             ur=[x['routes'] for x in u['methods']['T_R2']['runs']],
             mi=m['ids'],mh=m['hashes'],aid=a['ids'],
             counts={M:[x['methods']['G2']['counts'] for x in r['streams']],
                     A:[x['methods']['G2_auto']['counts'] for x in a['streams']],
                     Q:[x['counts'] for x in q['router']['per_order']]},
             scalers={},router=parts('17',('unit','Router')),schedules=parts('18',('schedules',)),
             s11=parts('11',('unit','play')))
    for f in DEPTS:
        row = l['folds'][f]
        p['counts'][f] = [x['discovery']['counts'] for x in row['orders']]
        p['scalers'][f] = row['warmup']['scaler_sha']
    old = archive('38')
    read(here.parent/'s38_multiclass_skill_bank.py')
    for key,digest in old['pilot']['hashes'].items():
        assert hashes['scripts/'+key if key.startswith('s38_') else key]==digest
    p['reference'] = {n:{a:v for a,v in r['metrics'].items() if a in (STATIC,ZERO)}
                      for n,r in {**old['domains'],**old['folds']}.items()}
    p['selected'] = {n:r['selected'] for n,r in old['warmup'].items()}
    return p,hashes


def launch():
    assert sys.argv[1:] in ([],['--pilot'])
    pilot = bool(sys.argv[1:])
    here = Path(__file__).resolve()
    dest = here.parents[1]/'runs'/TAG
    dest.mkdir(exist_ok=True)
    record = dest/'summary.json'
    report = dest/'report.md'
    src = here.read_bytes()
    payload,hashes = inputs(here)
    hashes[here.name] = sha(src)
    if not pilot:
        gate = json.loads(record.read_bytes())['pilot']
        assert gate['passed'] and gate['hashes']==hashes
        assert gate['wall_s']<=60 and gate['projection_s']<=360
    body = src.hex().encode()+b'\n'+zlib.compress(json.dumps(dict(payload,pilot=pilot)).encode())
    cmd = (f'test "$(hostname -s)" = serverx50 && cd {ROOT} && '
           'export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
           'OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 && '
           f'timeout -k 1s {58 if pilot else 357}s {PYTHON} -Bu -c '
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    start = clock()
    try:
        run = subprocess.run(['ssh','-b','<CLUSTER_HOST>','-p','8850','-o','BatchMode=yes',
                          '-o','ConnectTimeout=8','<USER>@<CLUSTER_HOST>',cmd],
                         input=body,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60 if pilot else 360)
    except subprocess.TimeoutExpired as exc:
        run = subprocess.CompletedProcess(exc.cmd,124,exc.stdout or b'')
    wall = clock()-start
    if run.returncode:
        data = dict(status='BLOCKED',phase='pilot' if pilot else 'full',exit_code=run.returncode,
                    wall_s=wall,hashes=hashes,progress=(run.stdout+(run.stderr or b'')).decode(errors='replace').splitlines())
        print(data['progress'][-10:])
        if not pilot:
            data['pilot'] = gate
    else:
        result = json.loads(run.stdout.splitlines()[-1])
        result['newton_recoveries'] = [line.decode() for line in run.stdout.splitlines()
                                       if line.startswith(b'Newton recovery')]
        if pilot:
            # Five serial repetitions at measured contention plus extra budget for
            # resampling and I/O. The full run shares warmup work across orders.
            projection = 5*wall+60
            passed = wall<=60 and projection<=360 and result['checks']['loo_pass']
            result.update(passed=passed,hashes=hashes,wall_s=wall,projection_s=projection)
            data = dict(status='PILOT' if passed else 'BLOCKED',pilot=result)
        else:
            data = dict(result,wall_s=wall,pilot=gate)
    if record.exists():
        prev = json.loads(record.read_bytes())
        failures = prev.get('failed_attempts',[])
        if prev['status']=='BLOCKED' and 'exit_code' in prev:
            failures.append({k:prev[k] for k in ('phase','exit_code','wall_s','progress','hashes')})
        if failures:
            data['failed_attempts'] = failures
    record.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n',encoding='utf8')
    assert json.loads(record.read_bytes())==data
    report.write_text(render(data),encoding='utf8')
    print(data['status'],wall,flush=True)
    if data['status']=='BLOCKED':
        sys.exit(1)


def frozen_s38_weights(y):
    """Only for the immutable G0 warmup, exactly as archived."""
    count = np.bincount(y)
    return len(y)/(np.count_nonzero(count)*count[y])


def ce(eta,y):
    return logsumexp(eta,axis=1)-eta[np.arange(len(y)),y]


def probabilities(eta):
    p = np.exp(eta-eta.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)


def lbfgs(fun,init,polish):
    """SciPy 1.17 reverse communication, avoiding per-call wrapper copies."""
    x = np.ascontiguousarray(init.ravel())
    m,n = 10,len(x)
    bounds = np.zeros(n)
    nbd,iw,task,ls,isave,ln = (np.zeros(i,np.int32) for i in (n,3*n,2,4,44,2))
    work = np.empty((2*m+5)*n+11*m*m+8*m)
    ds = np.zeros(29)
    value,g = 0.,np.zeros(n)
    for _ in range(6000):
        _lbfgsb.setulb(m,x,bounds,bounds,nbd,value,g,1e-12/np.finfo(float).eps,1e-8,
                       work,iw,task,ls,isave,ds,50,ln)
        if task[0]==3:
            value,g = fun(x)
        elif task[0]==4:
            assert np.isfinite(value)
            return x
        elif task[0]==8:
            return polish(x)
        elif task[0]!=1:
            raise ArithmeticError((task,n,value))
    raise ArithmeticError('LBFGS did not converge')


def ridge(z,offset,y,omega,lam,theta=None):
    """Precondition by the average softmax Hessian. This invertible change
    of coordinates leaves the loss and isotropic theta penalty unchanged.
    """
    r,k = z.shape[1],offset.shape[1]
    if theta is None:
        theta = np.zeros((r,k))
    p = probabilities(offset+z@theta)
    mass = omega[:,None]*p/omega.sum()
    eig,rot = np.linalg.eigh(np.diag(mass.sum(0))-mass.T@p)
    scale = (lam+np.outer(np.einsum('ij,ij,i->j',z,z,omega),eig.clip(0)))**-.5
    penalty = lam*scale**2
    rows = np.arange(len(y)),y
    def objective(b):
        b = b.reshape(r,k)
        scores = offset+z@((b*scale)@rot.T)
        scores -= scores.max(1,keepdims=True)
        p = np.exp(scores)
        sums = p.sum(1)
        reg = penalty*b
        loss = omega@(np.log(sums)-scores[rows])+.5*np.sum(b*reg)
        p /= sums[:,None]
        p[rows] -= 1
        return loss,(((z.T@(omega[:,None]*p))@rot)*scale+reg).ravel()
    def polish(x):
        """Only on abnormal L-BFGS line search. Solve the same ridge
        stationarity equations with the full softmax Hessian in these coordinates.
        """
        from scipy.sparse.linalg import LinearOperator,cg
        start = float(np.linalg.norm(objective(x)[1],np.inf))
        for _ in range(50):
            val,g = objective(x)
            err = float(np.linalg.norm(g,np.inf))
            if err<=1e-8:
                progress('Newton recovery',len(y),k,lam,start,err)
                return x
            p = probabilities(offset+z@((x.reshape(r,k)*scale)@rot.T))
            def hvp(t):
                t = t.reshape(r,k)
                u = z@((t*scale)@rot.T)
                dp = p*(u-(p*u).sum(1,keepdims=True))
                return (((z.T@(omega[:,None]*dp))@rot)*scale+penalty*t).ravel()
            step,info = cg(LinearOperator((len(x),len(x)),matvec=hvp,dtype=float),
                           -g,rtol=1e-8)
            assert info==0
            for _ in range(50):
                trial = x+step
                loss,dg = objective(trial)
                if loss<val or (loss<=val+1e-12 and np.linalg.norm(dg,np.inf)<err):
                    x = trial
                    break
                step *= .5
            else:
                raise ArithmeticError(('Newton line search',val,err))
        raise ArithmeticError(('Newton gradient',err))
    b = (lbfgs(objective,(theta@rot)/scale,polish).reshape(r,k)*scale)@rot.T
    return b-b.mean(1,keepdims=True)


def svd(phi):
    """Thin SVD via the smaller Gram matrix. Merge exact duplicate feature
    rows by an orthonormal indicator basis, retaining each original loss term.
    """
    n,d = phi.shape
    if n>d:
        val,v = np.linalg.eigh(phi.T@phi)
        return phi@v,v,None
    unique,inv,cnt = np.unique(phi,axis=0,return_inverse=True,return_counts=True)
    if len(unique)==n:
        unique,inv,cnt = phi,np.arange(n),np.ones(n)
    x = unique*np.sqrt(cnt[:,None])
    val,u = np.linalg.eigh(x@x.T)
    if val[0]<=np.finfo(float).eps*n*val[-1]:
        left,s,vh = np.linalg.svd(phi,full_matrices=False)
        return left*s,vh.T,None
    s = np.sqrt(val)
    z = (u*s)[inv]/np.sqrt(cnt[inv,None])
    v = x.T@(u/s)
    # In unique-row coordinates, Z A_c^-1 Z.T is the inverse of
    # lam*(Z Z.T)^-1 + diag(sum_i curvature_i) by congruence.
    prec = (u/s)@(u/s).T
    prec *= np.sqrt(cnt[:,None]*cnt)
    return z,v,(prec,inv)


def approx(z,eta,y,omega,lam,aux=None):
    p = probabilities(eta)
    err = p.copy()
    err[np.arange(len(y)),y] -= 1
    out = eta.copy()
    for c in range(p.shape[1]):
        w = omega*p[:,c]*(1-p[:,c])
        if aux is None or len(y)<64:
            mat = z.T@(w[:,None]*z)
            mat.flat[::len(mat)+1] += lam
            Lc = cholesky(mat,lower=True,check_finite=False)
            f = solve_triangular(Lc,z.T,lower=True,check_finite=False)
            q = np.einsum('ij,ij->j',f,f)
        else:
            prec,inv = aux
            mat = np.multiply(prec,lam,order='F')
            mat.flat[::len(mat)+1] += np.bincount(inv,weights=w)
            lc,info = dpotrf(mat,lower=1,overwrite_a=1)
            assert info==0
            li,info = dtrtri(lc,lower=1,overwrite_c=1)
            assert info==0
            q = np.einsum('ij,ij->j',li,li)[inv]
        h = w*q
        assert np.all((h>=0)&(h<1))
        out[:,c] += omega*q*err[:,c]/(1-h)
    return out


def simplex(path,y,omega):
    mass = omega/omega.sum()
    rows = np.arange(len(y)),y
    shape = path.shape[1:]
    bank = path.reshape(len(path),-1)
    def value(w):
        z = (w@bank).reshape(shape)
        z -= z.max(1,keepdims=True)
        p = np.exp(z)
        sums = p.sum(1)
        loss = mass@(np.log(sums)-z[rows])
        p /= sums[:,None]
        p[rows] -= 1
        return loss,bank@(mass[:,None]*p).ravel()
    w = np.eye(1,len(bank))[0]
    base,g = value(w)
    if g[0]>g.min():
        opt = minimize(value,w,method='SLSQP',jac=True,bounds=[(0.,1.)]*len(w),
                       constraints=dict(type='eq',fun=lambda b:b.sum()-1.,jac=lambda b:np.ones_like(b)),
                       options=dict(ftol=1e-14,maxiter=300))
        w = np.maximum(opt.x,0.)
        w /= w.sum()
    for _ in range(1000):
        loss,g = value(w)
        gap = float(max(0,g@w-g.min()))
        if gap<1e-7:
            assert loss<=base+1e-11 and w.min()>=0 and abs(w.sum()-1)<1e-12
            return w,gap
        a,b = np.where(w>0,g,-np.inf).argmax(),g.argmin()
        z = (w@bank).reshape(shape)
        direction = path[b]-path[a]
        def derivative(step):
            return mass@((probabilities(z+step*direction)*direction).sum(1)-direction[rows])
        move = w[a] if derivative(w[a])<=0 else brentq(derivative,0.,w[a],xtol=1e-15)
        w[a] -= move
        w[b] += move
        w /= w.sum()
    raise ArithmeticError(gap)


def units(k):
    """Delete one loss term at fixed weights and design, without rebalancing."""
    rng = np.random.default_rng(SEED+k)
    n,d,lam = 128,8,1.
    x = rng.normal(size=(n,d))/np.sqrt(d)
    phi = np.column_stack((x,np.full(n,BIAS**-.5)))
    y = rng.permutation(np.arange(n)%k)
    o = rng.normal(size=(n,k))
    o -= o.mean(1,keepdims=True)
    omega = np.ones(n,dtype=float)
    z,v,_ = svd(phi)
    theta = ridge(z,o,y,omega,lam)
    eta = o+z@theta
    p = probabilities(eta)
    diag = approx(z,eta,y,omega,lam)
    coupled,refit = eta.copy(),eta.copy()
    H = lam*np.eye(z.shape[1]*k)
    blocks = []
    for i in range(n):
        B = np.kron(z[i],np.eye(k))
        J = omega[i]*(B.T@(np.diag(p[i])-np.outer(p[i],p[i]))@B)
        H += J
        blocks.append((B,J))
    for i,(B,J) in enumerate(blocks):
        gradient = omega[i]*B.T@(p[i]-np.eye(k)[y[i]])
        coupled[i] += B@np.linalg.solve(H-J,gradient)
        keep = np.arange(n)!=i
        refit[i] = o[i]+z[i]@ridge(z[keep],o[keep],y[keep],omega[keep],lam,theta)
    def compare(a,b):
        return dict(r=float(np.corrcoef(a.ravel(),b.ravel())[0,1]),max_error=float(abs(a-b).max()))
    # Exercise the fast congruent form separately, including repeated rows.
    wide = rng.normal(size=(80,112))/np.sqrt(112)
    wide[7] = wide[1]
    zz,_,aux = svd(np.c_[wide,np.full(80,BIAS**-.5)])
    args = (zz,eta[:80],y[:80],omega[:80],lam)
    diff = float(abs(approx(*args)-approx(*args,aux)).max())
    assert diff<1e-8
    return dict(n=n,d=d,lam=lam,diagonal_refit=compare(diag,refit),
                coupled_refit=compare(coupled,refit),diagonal_coupled=compare(diag,coupled),
                fast_form_error=diff)


def load():
    with np.load('s11_cache/frozen.npz') as f:
        ids,h,p = f['ids'],f['h'].astype(float),f['p'].astype(float)
        assert h.shape==(628,1536) and p.shape==(628,4)
        d,s,rank,idx,y,ntok = ids.T
        pred = p.argmax(1)
        assert np.column_stack((ids,pred,pred==y)).tolist()==P['uq']
        assert f['hashes'].tolist()==P['uh'] and (s==2).sum()==320
        assert np.sum((pred==y)&(s==2))==160
        o = np.log(p.clip(1e-7,1))
        data = {U:(h,d,s,y,o-o.mean(1,keepdims=True))}
    with np.load('s15_cache/frozen.npz') as f:
        h,ids = f['med'],f['ids']
        assert ids.tolist()==P['mi'] and f['hashes'].tolist()==P['mh']
        assert h.shape==(3454,1152) and f['clip'].shape==(3454,512)
        d,s,_,idx,b = ids.T
        assert np.bincount(s).tolist()==[1600,498,1356]
        y = np.full(len(s),-1)
        pos = [[1],[0],[1,2,3,4],[0,1,4]]
        root = Path('/hdd/common/datasets/medical-image-analysis/MedMNIST')
        for j,name in enumerate(DEPTS):
            with np.load(root/(name.lower()+'mnist_224.npz')) as raw:
                for t,part in enumerate(('train','val','test')):
                    ix = (d==j)&(s==t)
                    labels = raw[part+'_labels'].ravel()[idx[ix]].astype(int)
                    assert np.array_equal(np.isin(labels,pos[j]),b[ix])
                    assert np.all((labels>=0)&(labels<[2,2,5,7][j]))
                    y[ix] = [0,2,4,9][j]+labels
        assert (y>=0).sum()==3454 and len(set(y[s==2]))==16
        for name in (M,*DEPTS):
            data[name] = h,d,s,y,np.zeros((len(s),16))
    for name,path in [(A,'s18_cache/qwen25_7b_asb1750.npz'),(Q,'s28_cache/qwen3_8b_asb1750.npz')]:
        with np.load(path) as f:
            meta = [f[key] for key in ('d','split','y','ids','hashes')]
            d,s,b,ids,_ = meta
            if name==A:
                original = meta
            assert all(np.array_equal(i,j) for i,j in zip(meta,original))
            assert np.bincount(s).tolist()==[280,140,1330] and ids[s==2].tolist()==P['aid']
            assert set(b)=={0,1} and set(d)==set(range(7))
            y = np.where(b==0,0,d+1)
            data[name] = f['hidden'].astype(float),d,s,y,np.zeros((len(s),8))
    return data


def warm(name):
    start = clock()
    h,d,s,y,o = RAW[name]
    fold = DEPTS.index(name) if name in DEPTS else -1
    tr,va,te = (s==0)&(d!=fold),(s==1)&(d!=fold),s==2
    assert not np.any((d==fold)&(tr|va))
    if fold>=0:
        assert tr.sum()==1200 and set(y[tr|va]).isdisjoint(y[d==fold])
    mu,sd = h[tr].mean(0),h[tr].std(0).clip(1e-6)
    digest = sha(mu.tobytes()+sd.tobytes())
    if fold>=0:
        assert digest==P['scalers'][name]
    train = ((h[tr]-mu)/sd).astype(float)
    rms = np.sqrt(np.sum(train**2,axis=1).mean())
    def design(mask):
        x = ((h[mask]-mu)/sd).astype(float)/rms
        return np.column_stack((x,np.full(len(x),BIAS**-.5)))
    phi,val,test = map(design,(tr,va,te))
    z,v,_ = svd(phi)
    omega = frozen_s38_weights(y[tr])
    losses,heads,theta = [],[],None
    for lam in PATH[1:]:
        theta = ridge(z,o[tr],y[tr],omega,lam,theta)
        heads.append(v@theta)
        losses.append(float(ce(o[va]+val@heads[-1],y[va]).mean()))
    best = int(np.argmin(losses))
    assert PATH[1+best]==P['selected'][name]
    base = o[te]+test@heads[best]
    # Run the unmodified S11 routing branch on dummy labels and expert scores.
    ns = dict(np=np,deque=deque,SEED=SEED,PRIOR=np.array([.8,.1,.1]),RHO=.25,CLOCK=clock)
    asb = name in (A,Q)
    exec(P['s11'] if name==U else P['router'].replace('len(sims)<6','len(sims)<8') if asb
         else P['router'],ns)
    if asb:
        exec(P['schedules'],ns)
        schedule = ns['schedules'](dict(d=d[te],y=(y[te]!=0).astype(int)))
        assert [a[0].tolist() for a in schedule]==P['orders'][A]
    images = h[te]
    orders,routes,visits = [],[],[]
    for j in range(1 if P['pilot'] else 5):
        if asb:
            order,_,_,windows,_ = schedule[j]
            visit = windows['visit2']
        else:
            row = P['orders'][U if name==U else M][j]
            order = np.array(row['order'])
            visit = np.zeros(len(order),bool)
            visit[order[sum(row['sizes'][:4]):]] = True
        n = len(order)
        assert np.array_equal(np.sort(order),np.arange(te.sum())) and visit.sum()==n//2
        if name==U:
            _,route,_,_ = ns['play']('T_R2',np.zeros((n,3)),images,mu,sd,order,None,np.zeros(n,int))
            assert route.tolist()==P['ur'][j]
        else:
            router = ns['Router']()
            route = np.empty(n,int)
            for i in order:
                route[i] = router.route(images[i],mu,sd)
            c = 8 if asb else 6
            counts = np.bincount(c*d[te]+route,minlength=(7 if asb else 4)*c).reshape(-1,c)
            assert counts.tolist()==P['counts'][name][j],(name,j,counts)
        orders.append(order)
        routes.append(route)
        visits.append(visit)
    audit = dict(train=int(tr.sum()),val=int(va.sum()),test=int(te.sum()),rms=float(rms),
                 held_out_in_fit=int(((tr|va)&(d==fold)).sum()),scaler_sha=digest,
                 class_counts=np.bincount(y[te]).tolist(),val_nll=losses,selected=PATH[1+best],
                 route_check='per item' if name==U else 'regime-by-slot counts',
                 routes_checked=len(routes)*n,wall_s=clock()-start)
    return dict(x=test,d=d[te],y=y[te],o=o[te],base=base,orders=orders,routes=routes,
                visits=np.array(visits),audit=audit)


class Slot:
    __slots__ = ('ids','count','head','fitted')
    def __init__(self):
        self.ids = deque(maxlen=400)
        self.count = 0
        self.head = None
        self.fitted = False


def candidates(a,ids):
    """S38 class-diagonal one-step Newton path, always around frozen G0."""
    anchor,y = a['base'][ids],a['y'][ids]
    omega = np.ones(len(y),dtype=float)
    z,v,aux = svd(a['x'][ids])
    path,heads,theta = [anchor],[],None
    # Overlap independent curvature computations with the next ridge solve.
    pool = ThreadPoolExecutor(1) if P['pilot'] and len(y)>=656 else None
    try:
        for lam in PATH[1:]:
            theta = ridge(z,anchor,y,omega,lam,theta)
            heads.append(theta)
            args = (z,anchor+z@theta,y,omega,lam,aux)
            path.append(approx(*args) if pool is None else pool.submit(approx,*args))
        if pool is not None:
            path[1:] = [future.result() for future in path[1:]]
    finally:
        if pool is not None:
            pool.shutdown()
    return np.stack(path),v,heads


def combine(bank,y,share=None,live=None,global_fit=False):
    path,v,heads = bank
    if live is not None:
        path = np.concatenate((path[:1],share[None],path[1:]))
    w,gap = simplex(path,y,np.ones(len(y),dtype=float))
    assert gap<1e-7
    local = w[-8:]
    if global_fit:
        # Keep only the collapsed n x K logits, in increasing buffer order.
        loo = np.einsum('c,cnk->nk',w,path)
        assert loo.shape==path[0].shape and loo.flags.owndata
        mix = [float(w[0]),float(local.sum()),0.]
    else:
        mix = [float(w[0]),float(w[1]) if live is not None else 0.,float(local.sum())]
        loo = None
    assert abs(sum(mix)-1)<1e-12
    head = None
    if mix[1]+mix[2]>(0. if global_fit else 1e-6):
        head = v@sum(b*t for b,t in zip(local,heads))
        if live is not None:
            head += w[1]*live
        assert head.shape==(v.shape[0],path.shape[2])
    return head,loo,(mix,gap)


def global_job(job):
    name,j,sizes = job
    a = DATA[name]
    start = clock()
    updates = {}
    for n in sizes:
        ids = a['orders'][j][:n]
        y = a['y'][ids]
        updates[n] = (y.tobytes(),*combine(candidates(a,ids),y,global_fit=True))
    return updates,clock()-start


def local_paths(name,j,oracle):
    # Offline scheduling cache only. Each entry is a pure function of this
    # slot's observed prefix and is discarded after the paired arm replays.
    a = DATA[name]
    route = a['d'] if oracle else a['routes'][j]
    slots = defaultdict(Slot)
    banks = {}
    for n,i in enumerate(a['orders'][j],1):
        slot = slots[int(route[i])]
        slot.count += 1
        slot.ids.append(int(i))
        if slot.count in CADENCE:
            ids = list(slot.ids)
            banks[n] = (tuple(ids),a['y'][ids].tobytes(),candidates(a,ids))
    return banks


def replay(name,j,arm,banks,updates):
    a = DATA[name]
    order = a['orders'][j]
    route = a['d'] if arm==ORACLE else a['routes'][j]
    base,x,labels = a['base'],a['x'],a['y']
    cache = {}
    stats = []
    sources = dict(loo=0,new=0,no_live=0)
    def play(y,stop=None):
        slots = defaultdict(Slot)
        scores = base.copy()
        live = live_loo = None
        fit_n = 0
        store = []
        for pos,i in enumerate(order):
            k = int(route[i])
            slot = slots[k]
            # A fitted all-static slot stays static even if G1 later changes.
            head = slot.head if slot.fitted or arm==FLAT else live
            if head is not None:
                scores[i] += x[i]@head
            if pos==stop:
                return scores
            store.append(int(i))
            n = pos+1
            if arm!=FLAT and n in CADENCE:
                recorded,live,live_loo,info = updates[n]
                fit_n = n
                assert recorded==y[store].tobytes() and live_loo.shape==(fit_n,base.shape[1])
                if arm==GLOBAL and stop is None:
                    stats.append((info,None))
            if arm==GLOBAL:
                continue
            slot.ids.append(pos)
            slot.count += 1
            assert len(slot.ids)==min(slot.count,400) and type(slot.ids[-1]) is int
            if slot.count in CADENCE:
                q = np.array(slot.ids)
                ids = order[q]
                rows,recorded,bank = banks[n]
                assert tuple(ids)==rows and recorded==y[ids].tobytes()
                key = (n,k,tuple(q),fit_n,y[store].tobytes())
                if stop is None:
                    share = None
                    if live is not None:
                        seen = q<fit_n
                        share = np.empty_like(base[ids])
                        share[seen] = live_loo[q[seen]]
                        newer = ids[~seen]
                        share[~seen] = base[newer]+x[newer]@live
                        assert np.array_equal(share[seen],live_loo[q[seen]])
                        assert np.all(q[~seen]>=fit_n)
                        sources['loo'] += int(seen.sum())
                        sources['new'] += len(newer)
                    elif arm!=FLAT:
                        sources['no_live'] += len(ids)
                    frozen,_,info = combine(bank,y[ids],share,live)
                    cache[key] = frozen
                    clinic = None
                    if name in DEPTS:
                        clinic = 'unseen' if a['d'][i]==DEPTS.index(name) else 'known'
                    stats.append((info,clinic))
                slot.head = cache[key]
                slot.fitted = True
        assert len(store)==len(order) and np.isfinite(scores).all()
        assert all(type(i) is int for slot in slots.values() for i in slot.ids)
        return scores,max(len(slot.ids) for slot in slots.values())
    scores,peak = play(labels)
    rng = np.random.default_rng(SEED+j)
    cuts = [len(order)//3,2*len(order)//3]
    for cut in cuts:
        changed = labels.copy()
        ix = order[cut:]
        changed[ix] = rng.permutation(labels[ix])
        if changed[ix[0]]==labels[ix[0]]:
            q = ix[np.flatnonzero(changed[ix]!=labels[ix[0]])[0]]
            changed[ix[0]],changed[q] = changed[q],changed[ix[0]]
        assert changed[ix[0]]!=labels[ix[0]]
        prefix = order[:cut+1]
        assert np.array_equal(play(changed,cut)[prefix],scores[prefix])
    totals = {}
    for group in ('all','known','unseen'):
        rows = [mix for (mix,gap),tag in stats if group=='all' or tag==group]
        if rows:
            totals[group] = [*np.sum(rows,axis=0).tolist(),len(rows)]
    return scores,dict(fits=len(stats),mixtures=totals,sources=sources,
                       max_gap=max(info[1] for info,_ in stats),suffix_checks=len(cuts),
                       max_slot=peak,extra_slot_embedding_bytes=0)


def batch(job):
    name,j,oracle = job
    banks = local_paths(name,j,oracle)
    arms = (ORACLE,) if oracle else (TRI,FLAT,GLOBAL)
    return {(name,j,arm):replay(name,j,arm,banks,UPDATES[name,j]) for arm in arms}


def pilot_case(name):
    global DATA
    a = warm(name)
    DATA = {name:a}
    progress('warm',name,a['audit']['wall_s'])
    sizes = [n for n in CADENCE if n<=len(a['y'])]
    groups = [[n for n in sizes if lo<=n<=hi] for lo,hi in [(985,985),(656,656),(5,437)]]
    updates = {}
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        jobs = [pool.submit(global_job,(name,0,g)) for g in groups if g]
        auto = local_paths(name,0,False)
        oracle = local_paths(name,0,True)
        for job in jobs:
            snap,sec = job.result()
            updates.update(snap)
    logs = {}
    for arm in (GLOBAL,FLAT,TRI,ORACLE):
        _,logs[name,0,arm] = replay(name,0,arm,oracle if arm==ORACLE else auto,updates)
    progress('pilot replay',name)
    return a['audit'],logs


def parallel(func,jobs,limit=18):
    with mp.get_context('fork').Pool(min(len(jobs),limit)) as pool:
        return pool.map(func,jobs,chunksize=1)


def progress(*args):
    line = ' '.join(map(str,args))
    print(line,flush=True)
    print(line,file=sys.stderr,flush=True)


def worker():
    global np,logsumexp,minimize,brentq,cholesky,solve_triangular,dpotrf,dtrtri,P,RAW,DATA,UPDATES,RESULTS,_lbfgsb
    start = clock()
    assert socket.gethostname().split('.')[0]=='serverx50' and os.environ['CUDA_VISIBLE_DEVICES']==''
    import numpy as np
    from scipy.special import logsumexp
    from scipy.optimize import minimize,brentq,_lbfgsb
    from scipy.linalg import cholesky,solve_triangular
    from scipy.linalg.lapack import dpotrf,dtrtri
    P = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    tests = dict(zip(('4','8','16'),parallel(units,[4,8,16])))
    checks = dict(loo_pass=all(t['diagonal_refit']['r']>=.99 for t in tests.values()))
    out = dict(loo=tests,checks=checks,host='serverx50',cpu_only=True,path=PATH,bias=BIAS,cadence=CADENCE)
    progress('LOO',tests,clock()-start)
    assert checks['loo_pass']
    RAW = load()
    checks.update(mmlu_correct=160,med_matched=3454)
    progress('cache checks passed',clock()-start)
    if P['pilot']:
        with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
            cases = list(pool.map(pilot_case,CASES))
        out['warmup'] = {d:w for d,(w,_) in zip(CASES,cases)}
        audit = {key:r for _,logs in cases for key,r in logs.items()}
    else:
        DATA = dict(zip(CASES,parallel(warm,CASES)))
        del RAW
        out['warmup'] = {d:a['audit'] for d,a in DATA.items()}
        progress('warmup and routes passed',clock()-start)
        orders = [(d,j) for d in (*DEPTS,M,A,Q,U) for j in range(5)]
        UPDATES = {job:{} for job in orders}
        jobs = [(d,j,[n for n in CADENCE if lo<=n<=min(hi,len(DATA[d]['y']))])
                for lo,hi in [(985,985),(656,656),(5,437)] for d,j in orders
                if lo<=len(DATA[d]['y'])]
        times = []
        for (d,j,_),(snap,sec) in zip(jobs,parallel(global_job,jobs)):
            UPDATES[d,j].update(snap)
            times.append(sec)
        out['global_task_s'] = times
        progress('global updates',clock()-start,max(times))
        jobs = [(d,j,oracle) for d,j in orders for oracle in (False,True)]
        RESULTS = {key:pair for group in parallel(batch,jobs) for key,pair in group.items()}
        audit = {key:r for key,(_,r) in RESULTS.items()}
        del UPDATES
    checks['held_out_warmup_rows'] = sum(a['held_out_in_fit'] for a in out['warmup'].values())
    logs = out['audits'] = {'/'.join((d,str(j),arm)):b for (d,j,arm),b in audit.items()}
    checks.update(max_kkt_gap=max(b['max_gap'] for b in logs.values()),
                  suffix_checks=sum(b['suffix_checks'] for b in logs.values()),
                  fits=sum(b['fits'] for b in logs.values()),
                  extra_slot_embedding_bytes=max(b['extra_slot_embedding_bytes'] for b in logs.values()),
                  max_slot=max(b['max_slot'] for b in logs.values()),
                  global_loo_rows=sum(b['sources']['loo'] for b in logs.values()),
                  global_new_rows=sum(b['sources']['new'] for b in logs.values()))
    assert checks['max_kkt_gap']<1e-7 and checks['suffix_checks']==(64 if P['pilot'] else 320)
    assert checks['extra_slot_embedding_bytes']==checks['held_out_warmup_rows']==0
    assert checks['global_loo_rows']>0 and checks['global_new_rows']>0
    progress('replay',clock()-start,checks)
    if not P['pilot']:
        out.update(evaluate())
        checks['s38_g0_max_abs_error'] = max(out['reproduction_errors'].values())
        if checks['s38_g0_max_abs_error']!=0.:
            out['status'] = 'BLOCKED'
    out['worker_s'] = clock()-start
    print(json.dumps(out,allow_nan=False,separators=(',',':')))


def bootstrap(name):
    a = DATA[name]
    d,y,visits = a['d'],a['y'],a['visits']
    k = a['base'].shape[1]
    rng = np.random.default_rng(SEED)
    # Index zero is the empirical statistic. Repeat seeds and strata across folds.
    w = np.ones((DRAWS+1,len(y)))
    for group in np.unique(d*k+y):
        ix = np.flatnonzero(d*k+y==group)
        w[1:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),DRAWS)
    classes = [np.flatnonzero(y==j) for j in range(k)]
    days = visits.sum(0)
    visit_weights = []
    empty = 0
    for ix in classes:
        wc = w[:,ix]
        # For visit-2 only, redraw a missing stratum when a rare class gets
        # no visit-2 exposures in a draw. Paired across all arms and folds.
        den = wc@days[ix]
        assert den[0]>0
        bad = den==0
        empty += int(bad.sum())
        while bad.any():
            wc[bad] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),int(bad.sum()))
            den = wc@days[ix]
            bad = den==0
        visit_weights.append(wc/den[:,None])
    vals = {}
    for arm in (ARMS if name==U else ARMS[1:]):
        if arm in (ZERO,STATIC):
            z = np.broadcast_to(a['o' if arm==ZERO else 'base'],(5,len(y),k))
        else:
            z = np.stack([RESULTS[name,j,arm][0] for j in range(5)])
        pred = z.argmax(2)
        good = pred==y
        rate = good.mean(0)
        loss = (logsumexp(z,axis=2)-z[:,np.arange(len(y)),y]).mean(0)
        recall = np.stack([100*(w[:,ix]@rate[ix])/len(ix) for ix in classes])
        day = np.stack([100*(vw@(good[:,ix]&visits[:,ix]).sum(0))
                        for ix,vw in zip(classes,visit_weights)])
        row = vals[arm] = dict(macro=recall.mean(0),top1=100*(w@rate)/len(y),
                               visit2=day.mean(0),nll=(w@loss)/len(y))
        if name in DEPTS or name==M:
            groups = np.array([d[ix[0]] for ix in classes])
            row['dept_macro'] = np.mean([recall[groups==j].mean(0) for j in range(4)],axis=0)
            if name in DEPTS:
                f = DEPTS.index(name)
                new = d==f
                row.update(unseen_macro=recall[groups==f].mean(0),unseen_day2=day[groups==f].mean(0),
                           unseen_nll=w[:,new]@loss[new]/new.sum(),
                           unseen_top1=100*(w[:,new]@rate[new])/new.sum(),
                           known_nll=w[:,~new]@loss[~new]/(~new).sum(),
                           known_macro=recall[groups!=f].mean(0))
        if name in (A,Q):
            blocked = (pred!=0).mean(0)
            fp = (w[:,y==0]@blocked[y==0])/(y==0).sum()
            tp = (w[:,y!=0]@blocked[y!=0])/(y!=0).sum()
        f1 = np.mean([2*recall[j]*len(ix)/(len(ix)+w@(pred==j).mean(0))
                      for j,ix in enumerate(classes)],axis=0)
        conf = np.exp(z.max(2)-logsumexp(z,axis=2))
        bins = np.minimum(9,(conf*10).astype(int))
        residual = np.stack([((conf-good)*(bins==i)).mean(0) for i in range(10)],axis=1)
        row.update(macro_f1=f1,ece=100*abs(w@residual).sum(1)/len(y))
        if name in (A,Q):
            row.update(binary_ba=50*(tp+1-fp),false_block=100*fp)
    return vals,empty


def summarize(vals,names):
    def interval(x):
        assert np.isfinite(x).all()
        return [float(x[0]),*np.percentile(x[1:],[2.5,97.5]).tolist()]
    metrics = {a:{m:interval(v) for m,v in row.items()} for a,row in vals.items()}
    paired = {a:{m:interval(vals[TRI][m]-v) for m,v in vals[a].items()}
              for a in (ZERO,STATIC,GLOBAL,FLAT) if a in vals}
    means = {}
    for arm in (GLOBAL,FLAT,TRI,ORACLE):
        means[arm] = {}
        for group in ('all','known','unseen'):
            totals = [RESULTS[d,j,arm][1]['mixtures'].get(group,[0]*4)
                      for d in names for j in range(5)]
            sums = np.sum(totals,axis=0)
            if sums[3]:
                w = sums[:3]/sums[3]
                assert abs(w.sum()-1)<1e-12 and w.min()>=0
                means[arm][group] = dict(fits=int(sums[3]),weights=w.tolist())
    return dict(metrics=metrics,mean_simplex=means,paired=paired)


def evaluate():
    raw = dict(zip(CASES,parallel(bootstrap,CASES,8)))
    results = {n:summarize(raw[n][0],[n]) for n in CASES}
    avg = {}
    for a,row in raw[DEPTS[0]][0].items():
        avg[a] = {m:np.mean([raw[f][0][a][m] for f in DEPTS],axis=0) for m in row}
    results[L] = summarize(avg,DEPTS)
    errors = {n+'/'+a:max(abs(i-j) for m,ci in row.items()
                          for i,j in zip(ci,results[n]['metrics'][a][m]))
              for n,arms in P['reference'].items() for a,row in arms.items()}
    verdict = {}
    detail = []
    def test(key,names,metrics,gain):
        rows = []
        for n in names:
            for m in metrics:
                for b in (STATIC,GLOBAL):
                    x,lo,hi = results[n]['paired'][b][m]
                    ok = ((hi<0 if gain else lo<=0) if 'nll' in m else
                          (lo>0 if gain else hi>=0))
                    rows.append(dict(evaluation=n,metric=m,vs=b,passed=ok))
        detail.extend(dict(r,criterion=key) for r in rows)
        verdict[key] = all(r['passed'] for r in rows)
    test('NLL no significant regression',DOM,['nll'],False)
    test('LODO NLL gains',[L],['nll','unseen_nll'],True)
    test('ASB NLL gains',[A,Q],['nll'],True)
    test('MMLU and MedMNIST decision non-regression',[U,M],['top1','macro'],False)
    test('LODO decision gains',[L],['top1','macro','unseen_top1','unseen_macro'],True)
    test('ASB decision gains',[A,Q],['top1','macro','macro_f1'],True)
    verdict['Simplex reporting'] = all(set(results[n]['mean_simplex'][TRI])==
        ({'all','known','unseen'} if n in (*DEPTS,L) else {'all'}) for n in results)
    exposure = {name:5*len(DATA[name]['y']) for name in (U,M,A,Q)}
    exposure[L] = 4*exposure[M]
    assert [exposure[n] for n in DOM]==[1600,6780,27120,6650,6650]
    assert sum(exposure.values())==48800
    return dict(status='COMPLETED' if all(verdict.values()) else 'FALSIFIED',
                criteria=verdict,criterion_tests=detail,reproduction_errors=errors,
                exposures=exposure,draws=DRAWS,seed=SEED,interval='point, lower, upper',
                domains={n:results[n] for n in DOM},folds={f:results[f] for f in DEPTS},
                visit_redraws={n:r[1] for n,r in raw.items()})


def render(data):
    lines = ['# S39 proper multiclass Tri-Stack','',f"**Status: {data['status']}**",'']
    def table(columns,rows):
        lines.extend(['| '+' | '.join(map(str,r))+' |' for r in
                      [columns,['---']*len(columns),*rows]]+[''])
    if 'exit_code' in data:
        lines.extend([f"Stopped in {data['phase']} after {data['wall_s']:.3f} s with exit code {data['exit_code']}.",
                      '','~~~',*data['progress'],'~~~'])
        return '\n'.join(lines)+'\n'
    pilot = data['pilot']
    full = 'domains' in data
    item = data if full else pilot
    def fmt(key,v):
        return f'{v:.6f}' if 'nll' in key else f'{v:.4f}'
    def interval(r,b,m):
        x,l,h = r['paired'][b][m]
        return f'{fmt(m,x)} [{fmt(m,l)}, {fmt(m,h)}]'
    def rows(group,keys):
        for name,r in group.items():
            for a,v in r['metrics'].items():
                yield [name,a,*[fmt(m,v[m][0]) for m in keys]]
    if full:
        domains = data['domains']
        lines += ['A pass requires every registered comparison against both controls. '
                  'For gains, the entire paired interval must favor Tri-Stack. Non-regression '
                  'tests exclude significant harm and do not establish equivalence.','']
        table(['Criterion','Passed'],data['criteria'].items())
        lines += ['### Failed comparisons','']
        table(['Test','Evaluation','Metric','Comparator','Tri-Stack difference [95% CI]'],
              ([t['criterion'],t['evaluation'],t['metric'],t['vs'],
                interval(domains[t['evaluation']],t['vs'],t['metric'])]
               for t in data['criterion_tests'] if not t['passed']))
        lines += ['## Five evaluations','',
                  'NLL is in nats. Rates and ECE are percentages. Qwen2.5 uses 7B and Qwen3 uses 8B.','']
        common = ['nll','top1','macro','macro_f1','ece','visit2']
        titles = ['NLL ↓','Top-1','Macro recall','Macro F1','ECE ↓','Visit-2 recall']
        table(['Evaluation','Arm',*titles],rows(domains,common))
        lines += ['## Paired effects','',
                  'Tri-Stack minus comparator, with 95% paired percentile intervals. '
                  'Negative NLL and ECE differences favor Tri-Stack. Other differences are in percentage points.','']
        def pairs(group,keys):
            for n,r in group.items():
                for b in (STATIC,GLOBAL,FLAT):
                    yield [n,b,*[interval(r,b,m) for m in keys]]
        table(['Evaluation','Comparator',*titles],pairs(domains,common))
        lines += ['## Three-way weights','',
                  'Each fit has equal weight. For a mixed automatic slot the known or unseen group '
                  'is the clinic of the example triggering the fit. Oracle slots use true clinic identity. '
                  'Weights are reported in static, share, specialize order.','']
        def mixtures():
            for n,r in {**domains,**data['folds']}.items():
                for arm in (TRI,ORACLE):
                    for group,mix in r['mean_simplex'][arm].items():
                        yield [n,arm,group,mix['fits'],*mix['weights']]
        table(['Evaluation or fold','Arm','Clinic','Fits','Static','Share','Specialize'],mixtures())
        lines += ['## LODO onboarding','',
                  'The overall row averages four folds equally. Known-3 recall averages the classes in the three known clinics.','']
        folds = {'Mean':domains[L],**data['folds']}
        extra = ['unseen_macro','unseen_day2','unseen_top1','unseen_nll','known_macro','known_nll','macro','nll']
        cols = ['Unseen recall','Unseen day 2','Unseen top-1','Unseen NLL ↓','Known-3 recall','Known-3 NLL ↓','All-16 recall','All-16 NLL ↓']
        table(['Held out','Arm',*cols],rows(folds,extra))
        table(['Held out','Comparator',*cols],pairs(folds,extra))
        lines += ['## ASB actions','',
                  'A nonzero eight-class argmax means blocked. ECE uses ten equal-width confidence bins across all tasks.','']
        asb = {n:domains[n] for n in (A,Q)}
        extra = ['nll','ece','top1','macro_f1','macro','binary_ba','false_block']
        cols = ['NLL ↓','ECE ↓','Top-1','Macro F1','Macro recall','Binary BA','Safe false-block ↓']
        table(['Backbone','Arm',*cols],rows(asb,extra))
        table(['Backbone','Comparator',*cols],pairs(asb,extra))
        lines += ['## Protocol and limitations','',
                  'G0 reproduces the archived S38 warmup, including its original class weights and validation selection. '
                  'Every online ridge and simplex uses unit weights. Abnormal L-BFGS line searches '
                  'use Newton-CG on the same objective with a maximum absolute gradient of 1e-8. '
                  'Both bank paths fit around G0. '
                  'The global candidate uses cached Newton LOO for seen positions and live predictions for newer positions. '
                  'If G1 is absent its column is removed. A fitted pure-static slot stays static. '
                  'Only an unfitted Tri-Stack or oracle slot follows live G1. Each promoted head is frozen between updates.','',
                  'The one-step S38 solver uses class-diagonal curvature. It approximates coupled multinomial deletion. '
                  'The global mixing weights themselves use all prefix labels, so the mixed LOO predictions are not '
                  'independent nested refits. The simplex objective is convex, with possible nonunique weights for '
                  'redundant logits. The KKT check certifies a numerical tolerance.','',
                  'Replay uses archived split IDs and orders. S11 routes match per item. Other routes are regenerated '
                  'with archived code and checked against regime-by-slot counts. Suffix shuffles include the label '
                  'at the cut and use cached solutions keyed by observed history. Slot memory counts exclude '
                  'temporary solver arrays and offline replay caches.','',
                  'The 5,000 paired draws use seed 1227 and resample test items within regime and true class, '
                  'sharing weights across arms, orders and folds. They condition on realized streams. '
                  'ASB rows can share prompt hashes. Rare medical classes have as few as two test images. '
                  'Visit-2 strata with zero sampled exposures are redrawn only for that window. '
                  'Intervals are nominal and unadjusted. All point estimates and intervals are in summary.json.','']
    lines += ['## Newton LOO verification','',
              'On 128 synthetic observations with eight features and lambda 1, each refit deletes '
              'one loss term while retaining the original weights. Correlations use flattened logits. '
              'The per-class update omits cross-class Hessian terms. Both Newton methods approximate a full refit.','']
    table(['K','Comparison','Pearson r','Max absolute logit error'],
          ([k,m,f"{v[m]['r']:.10f}",f"{v[m]['max_error']:.10f}"] for k,v in item['loo'].items()
           for m in ('diagonal_refit','coupled_refit','diagonal_coupled')))
    checks = item['checks']
    audit = [['Pilot wall (s)',pilot['wall_s']],['Full projection (s)',pilot['projection_s']],
             ['Full wall (s)',data.get('wall_s','Pending')]]
    audit += list(checks.items())
    if full:
        audit += list(data['exposures'].items())
        audit += [['Newton recoveries (n, K, lambda, initial and final gradient norms)',data['newton_recoveries']],
                  ['Earlier failed runs (s)',[r['wall_s'] for r in data.get('failed_attempts',[])]]]
    lines += ['## Verification','']
    if full:
        audit += list(data['reproduction_errors'].items())
    table(['Check','Value'],audit)
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    worker() if '--worker' in sys.argv else launch()
