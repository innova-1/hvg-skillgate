"""Run python -B scripts/s41_asb8_mechanism_audit.py --pilot, then omit --pilot.
The only remote inputs on disk are the two requested frozen ASB caches.
"""
import ast
import hashlib
import json
import subprocess
import sys
import zlib
from pathlib import Path
from time import perf_counter

SPRINT = 'S41-asb8-mechanism-audit'
BONES = ('ASB-8way-Qwen2.5', 'ASB-8way-Qwen3')
STAGES = ('original', 'shuffled')
E = ('Static', 'Global', 'Flat', 'TriStack')
F = ('Global', 'LastRisk', 'Flat', 'FixedAvg', 'TriStack')
COLS = ('safe_allow', 'risk_exact', 'risk_wrong_blocked', 'risk_missed', 'safe_blocked', 'exact_8way')
EXPECTED = {
    BONES[0]: [[2206,1546,1006,1293,599,3752], [2026,1869,817,1159,779,3895],
               [2166,1790,794,1261,639,3956]],
    BONES[1]: [[2271,1609,965,1271,534,3880], [2114,1862,826,1157,691,3976],
               [2210,1829,781,1235,595,4039]]}
SHUFFLE = 20261228


def payload(here, pilot):
    root = here.parents[1]
    hashes = {}
    def read(path):
        b = path.read_bytes()
        hashes[path.relative_to(root).as_posix()] = hashlib.sha256(b).hexdigest()
        return b
    def archive(tag):
        path, = (root/'runs').glob('S'+tag+'-*/summary.json')
        return json.loads(read(path))
    def parts(tag, wanted):
        path, = here.parent.glob('s'+tag+'_*.py')
        src = read(path).decode('utf-8-sig')
        nodes = [n for n in ast.parse(src).body if getattr(n, 'name', None) in wanted]
        assert len(nodes) == len(wanted)
        return '\n\n'.join(ast.get_source_segment(src,n) for n in nodes)

    ref = archive('39')
    s39 = here.parent/'s39_tristack_proper_multiclass.py'
    src = read(s39).decode('utf-8-sig')
    a, q = archive('18'), archive('28b')
    names = BONES[:1] if pilot else BONES
    buf = dict(pilot=pilot, names=names, source=src, aid=a['ids'],
               orders={BONES[0]:[r['order'] for r in a['streams']]},
               counts={BONES[0]:[r['methods']['G2_auto']['counts'] for r in a['streams']],
                       BONES[1]:[r['counts'] for r in q['router']['per_order']]},
               selected={b:ref['warmup'][b]['selected'] for b in names},
               warm_ref={b:ref['warmup'][b] for b in names},
               audit_ref={k:v for k,v in ref['audits'].items() if k.split('/')[0] in names},
               domains={b:ref['domains'][b] for b in names},
               router=parts('17', ('unit','Router')), schedules=parts('18', ('schedules',)))
    for k,digest in hashes.items():
        if not k.startswith('runs/S39-'):
            assert ref['pilot']['hashes'][k.removeprefix('scripts/') if k.endswith(s39.name) else k] == digest, k
    return read(here), hashes, buf


def evaluate_last_risk(labels, global_preds, forced_global):
    prev = None
    runs = coarse_ok = exact_ok = 0
    fixed, forced, boundary, history = [], [], [], []
    for y,g,h in zip(labels, global_preds, forced_global, strict=True):
        assert 0 <= g <= 7 and 1 <= h <= 7
        history.append(prev)
        pred = g if g == 0 or prev is None else prev
        fixed.append(pred)
        forced.append(h if prev is None else prev)
        assert 0 <= y <= 7
        coarse_ok += int((g != 0) == (y != 0))
        exact_ok += int(pred == y)
        boundary.append(bool(y and y != prev))
        if y != 0:
            runs += int(y != prev)
            prev = int(y)
    assert exact_ok >= coarse_ok - runs
    return fixed, forced, history, boundary, dict(R=runs, coarse_ok=coarse_ok,
        lower_bound=coarse_ok-runs, exact_ok=exact_ok)


def counts(y, p):
    ok, safe, allow = y==p, y==0, p==0
    values = [safe & allow, ~safe & ok, ~safe & ~allow & ~ok, ~safe & allow, safe & ~allow, ok]
    v = [int(x.sum()) for x in values]
    assert sum(v[:5])==y.size and v[0]+v[1]==v[5]
    return dict(zip(COLS,v), top1=100*v[5]/y.size)


def metrics(y, z):
    p = z.argmax(-1)
    good = p==y
    normalizer = logsumexp(z,axis=-1)
    conf = np.exp(z.max(-1)-normalizer)
    bins = np.minimum(9,(conf*10).astype(int))
    ece = sum(abs(((conf-good)*(bins==j)).mean()) for j in range(10))
    recall = [good[y==j].mean() for j in range(8)]
    f1 = [2*(good & (y==j)).sum()/((y==j).sum()+(p==j).sum()) for j in range(8)]
    fp = (p[y==0]!=0).mean()
    return dict(nll=float((normalizer-np.take_along_axis(z,y[...,None],axis=-1)[...,0]).mean()),
                top1=100*good.mean(), macro=100*np.mean(recall), macro_f1=100*np.mean(f1),
                ece=100*ece, binary_ba=50*((p[y!=0]!=0).mean()+1-fp), false_block=100*fp)


def contrasts(y, pred, orders, pairs):
    # Scatter each trajectory back into test-row coordinates before clustering.
    scores = {}
    for arm,p in pred.items():
        good = np.empty(y.shape, dtype=int)
        np.put_along_axis(good,orders,(p==y).astype(int),axis=1)
        scores[arm] = good
    out = {}
    for a,b in pairs:
        delta = scores[a]-scores[b]
        per_order = 100*delta.mean(1)
        sums = np.bincount(CLUSTER,weights=delta.sum(0))
        sample = 100*(MULT@sums)/(DEN*len(orders))
        out[a+' - '+b] = dict(pp=float(100*delta.mean()), net=int(delta.sum()),
            per_order=per_order.tolist(), order_range=[float(per_order.min()),float(per_order.max())],
            ci95=np.percentile(sample,[2.5,97.5]).tolist())
    return out


def examples(order, y, z, fixed, e2e, hist, boundary):
    g,l,_,v,t = (fixed[k] for k in F)
    masks = {'LastRisk right, TriStack wrong':(l==y)&(t!=y),
             'TriStack right, LastRisk wrong at risk-run start':(t==y)&(l!=y)&boundary,
             'TriStack right, FixedAvg wrong':(t==y)&(v!=y),
             'FixedAvg right, TriStack wrong':(v==y)&(t!=y),
             'Global vs TriStack flip':g!=t}
    def top2(x, offset):
        return [[int(k+offset),float(x[k])] for k in np.argsort(-x,kind='stable')[:2]]
    rows, used = [], set()
    # Reserve scarce boundary cases first. Sample several distinct orders when possible.
    for tag in sorted(masks,key=lambda k:int(masks[k].sum())):
        seen = 0
        for pos,j in np.argwhere(masks[tag].T):
            i = int(order[j,pos])
            if i in used:
                continue
            used.add(i)
            scores = {k:r[j,pos] for k,r in z.items()}
            scores['FixedAvg'] = scores['Global']+scores['Flat']
            rows.append(dict(category=tag, order=int(j), pos=int(pos), test_row=i,
                item_id=META['ids'][i], hash=META['hashes'][i], true_y8=int(y[j,pos]),
                previous_risk=hist[j][pos], risk_run_start=bool(boundary[j,pos]),
                preds={key:{k:int(p[j,pos]) for k,p in group.items()}
                       for key,group in [('FG',fixed),('E2E',e2e)]},
                top2_logits={k:top2(x[1:],1) for k,x in scores.items()},
                top2_all8={k:top2(x,0) for k,x in scores.items() if k in E}))
            seen += 1
            if seen==4:
                break
    return dict(available={k:int(m.sum()) for k,m in masks.items()}, cases=rows)


def analyze(name, stage, indices):
    a = DATA[name]
    orders = np.stack([a['orders'][j] for j in indices])
    y = a['y'][orders]
    z = {'Static':a['base'][orders]}
    mix, audit = {}, {}
    for label,arm in zip(E[1:],(GLOBAL,FLAT,TRI)):
        z[label] = np.stack([RESULTS[name,j,arm][0][a['orders'][j]] for j in indices])
        audit[label] = logs = [RESULTS[name,j,arm][1] for j in indices]
        total = np.sum([r['mixtures']['all'] for r in logs],axis=0)
        mix[label] = dict(fits=int(total[3]), weights=(total[:3]/total[3]).tolist())
    e2e = {k:r.argmax(2) for k,r in z.items()}
    forced = {k:1+r[:,:,1:].argmax(2) for k,r in z.items()}
    forced['FixedAvg'] = 1+(z['Global'][:,:,1:]+z['Flat'][:,:,1:]).argmax(2)
    g = e2e['Global']
    last, diag, hist, boundary, checks = zip(*(evaluate_last_risk(*args)
        for args in zip(y,g,forced['Global'])))
    forced['LastRisk'] = np.array(diag)
    fixed = {k:np.where(g==0,0,forced[k]) for k in F}
    assert np.array_equal(fixed['Global'],g) and np.array_equal(fixed['LastRisk'],last)
    assert all(np.array_equal(p!=0,g!=0) for p in fixed.values())
    assert int((y!=0).sum())==769*len(indices)
    if stage=='original':
        assert all(r['R']==14 for r in checks)
    risk = {k:dict(macro=100*np.mean([(p[y==c]==c).mean() for c in range(1,8)]),
                   top1=100*(p[y!=0]==y[y!=0]).mean(), exact=int(((p==y)&(y!=0)).sum()))
            for k,p in forced.items()}
    route_counts = [np.bincount(8*a['d']+a['routes'][j], minlength=56).reshape(7,8) for j in indices]
    purity = [float(100*c.max(0).sum()/len(a['y'])) for c in route_counts]
    stats = {k:metrics(y,r) for k,r in z.items()}
    actual = {k:counts(y,p) for k,p in e2e.items()}
    fg = {k:counts(y,p) for k,p in fixed.items()}
    match = {}
    if stage=='original' and not P['pilot']:
        for k,row in zip(E[1:],EXPECTED[name]):
            match[k] = [actual[k][c]-v for c,v in zip(COLS,row)]
    pairs = [('TriStack','FixedAvg'),('TriStack','Global'),('TriStack','Flat'),
             ('TriStack','LastRisk'),('FixedAvg','Global'),('FixedAvg','Flat'),
             ('Flat','Global'),('LastRisk','Global'),('LastRisk','FixedAvg'),('Flat','LastRisk')]
    result = dict(exposures=y.size, risks=int((y!=0).sum()), last_risk=checks,
        R=[r['R'] for r in checks], total_R=sum(r['R'] for r in checks),
        E2E=stats, E2E_counts=actual, count_delta_vs_auditor=match, FG=fg, forced7=risk,
        router=dict(purity_pct=float(np.mean(purity)), per_order=purity,
                    regime_slot_counts=[c.tolist() for c in route_counts]),
        simplex=mix, audits=audit)
    if not P['pilot']:
        result['FG_contrasts'] = contrasts(y,fixed,orders,pairs)
        result['E2E_contrasts'] = contrasts(y,e2e,orders,[
            ('TriStack','Global'),('Flat','Global'),('TriStack','Flat'),('Static','Global')])
        result['examples'] = examples(orders,y,z,fixed,e2e,hist,np.array(boundary))
        result['trajectory'] = dict(test_row=orders.tolist(), true_y8=y.tolist(),
            route=[a['routes'][j][a['orders'][j]].tolist() for j in indices],
            logits={k:r.tolist() for k,r in z.items()})
    return result



def setup_stream(name):
    a = warm(name)  # S39 original schedules, G0, routing and original count checks
    ref = P['warm_ref'][name]
    assert all(a['audit'][k]==v for k,v in ref.items() if k not in ('wall_s','routes_checked'))
    h,d,s,_,_ = RAW[name]
    mu, sd = h[s==0].mean(0), h[s==0].std(0).clip(1e-6)
    images = h[s==2]
    ns = dict(np=np,deque=deque)
    exec(P['router'].replace('len(sims)<6','len(sims)<8'),ns)
    rng = np.random.default_rng(SHUFFLE)
    shuffled = [rng.permutation(1330).tolist() for _ in range(5)]
    for seq in shuffled[:len(a['orders'])]:
        order = np.array(seq)
        assert np.array_equal(np.sort(order),np.arange(1330))
        router = ns['Router']()
        route = np.empty(1330,int)
        for i in order:
            route[i] = router.route(images[i],mu,sd)
        a['orders'].append(order)
        a['routes'].append(route)
    return a


def verify_s39(name, original, n):
    # The archive reports order-specific fits but only five-order performance.
    for k,arm in zip(E[1:],(GLOBAL,FLAT,TRI)):
        for j in range(n):
            key = f'{name}/{j}/{arm}'
            assert original['audits'][k][j]==P['audit_ref'][key], key
    info = dict(exact_order_audits=3*n, warmup_match=True)
    if n==1:
        return info
    # Use the archived class/regime-stratified bootstrap solely for reproduction.
    # RESULTS[0..4] and visits refer to the original streams only.
    vals,_ = bootstrap(name)
    ref = P['domains'][name]
    errors = {}
    for k,arm in zip(E,(STATIC,GLOBAL,FLAT,TRI)):
        if k!='Static':
            assert original['simplex'][k]==ref['mean_simplex'][arm]['all']
        errors[arm] = {}
        for m,v in vals[arm].items():
            triple = [float(v[0]),*np.percentile(v[1:],[2.5,97.5]).tolist()]
            errors[arm][m] = max(abs(x-y) for x,y in zip(triple,ref['metrics'][arm][m]))
            if m!='visit2':
                assert abs(original['E2E'][k][m]-triple[0])<1e-10
                original['E2E'][k][m] = triple[0]
        assert errors[arm].keys()==ref['metrics'][arm].keys()
    info.update(errors=errors,max_abs_error=max(max(v.values()) for v in errors.values()))
    return info


def do_worker():
    global np,logsumexp,minimize,brentq,cholesky,solve_triangular,dpotrf,dtrtri,_lbfgsb
    global P,RAW,DATA,UPDATES,RESULTS,ARMS,META,CLUSTER,MULT,DEN
    start = perf_counter()
    P = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    # Import the exact pinned S39 implementation in memory, without its launcher.
    src = P.pop('source').split("if __name__=='__main__':")[0]
    exec(compile(src,'<frozen S39>','exec'),globals())
    assert socket.gethostname().split('.')[0]=='serverx50' and os.environ['CUDA_VISIBLE_DEVICES']==''
    import numpy as np
    from scipy.special import logsumexp
    from scipy.optimize import minimize,brentq,_lbfgsb
    from scipy.linalg import cholesky,solve_triangular
    from scipy.linalg.lapack import dpotrf,dtrtri
    ARMS = (ZERO,STATIC,GLOBAL,FLAT,TRI)  # bootstrap skips ZERO for ASB
    names = P['names']
    n = 1 if P['pilot'] else 5
    RAW = {}
    for name,path in zip(names,('s18_cache/qwen25_7b_asb1750.npz','s28_cache/qwen3_8b_asb1750.npz')):
        with np.load(path) as f:
            arrays = [f[key] for key in ('d','split','y','ids','hashes')]
            if name==A:
                first = arrays
            assert all(np.array_equal(i,j) for i,j in zip(arrays,first))
            d,s,b,ids,h = arrays
            assert np.bincount(s).tolist()==[280,140,1330] and ids[s==2].tolist()==P['aid']
            assert set(b)=={0,1} and set(d)==set(range(7))
            y = np.where(b==0,0,d+1)
            RAW[name] = f['hidden'].astype(float),d,s,y,np.zeros((len(s),8))
    _,CLUSTER,sizes = np.unique(h[s==2],return_inverse=True,return_counts=True)
    m = len(sizes)
    assert m==1234 and len(set(P['aid']))==1330 and int((y[s==2]==0).sum())==561
    META = dict(ids=P['aid'], hashes=h[s==2].astype(str).tolist(), true_y8=y[s==2].tolist())
    assert len(set(META['hashes']))==m
    DATA = dict(zip(names,parallel(setup_stream,names)))
    del RAW
    progress('warmup and routes',clock()-start)
    streams = [(b,j) for b in names for j in range(2*n)]
    UPDATES = {key:{} for key in streams}
    jobs = [(b,j,[k for k in CADENCE if lo<=k<=hi])
            for lo,hi in [(985,985),(656,656),(5,437)] for b,j in streams]
    for (b,j,_),(snap,_) in zip(jobs,parallel(global_job,jobs)):
        UPDATES[b,j].update(snap)
    progress('prefix updates',clock()-start)
    RESULTS = {k:v for part in parallel(batch,[(b,j,False) for b,j in streams]) for k,v in part.items()}
    del UPDATES
    progress('causal replays',clock()-start)
    if not P['pilot']:
        MULT = np.random.default_rng(SEED).multinomial(m,np.full(m,1/m),DRAWS).astype(float)
        DEN = MULT@sizes
    out = dict(host='serverx50',cpu_only=True,clusters=m,max_cluster_size=int(sizes.max()),
               cluster_size_histogram={str(i):int((sizes==i).sum()) for i in np.unique(sizes)},
               shuffle_seed=SHUFFLE,feedback_per_order=1330,draws=0 if P['pilot'] else DRAWS,
               bootstrap_seed=SEED, warmup={b:DATA[b]['audit'] for b in names},repro={})
    if not P['pilot']:
        out['items'] = META
    for i,stage in enumerate(STAGES):
        out[stage] = {b:analyze(b,stage,range(i*n,(i+1)*n)) for b in names}
        assert all(out[stage][b]['R']==out[stage][A]['R'] for b in names)
    for b in names:
        out['repro'][b] = verify_s39(b,out['original'][b],n)
    logs = [log for _,log in RESULTS.values()]
    checks = out['checks'] = dict(max_kkt_gap=max(r['max_gap'] for r in logs),
          suffix_checks=sum(r['suffix_checks'] for r in logs),last_risk_checks=len(streams),
          extra_slot_embedding_bytes=max(r['extra_slot_embedding_bytes'] for r in logs),
          max_slot=max(r['max_slot'] for r in logs),fits=sum(r['fits'] for r in logs))
    assert checks['suffix_checks']==len(streams)*6 and checks['extra_slot_embedding_bytes']==0
    assert checks['max_kkt_gap']<1e-7 and checks['max_slot']<=400
    if n==5:
        checks['s39_max_abs_error'] = max(r['max_abs_error'] for r in out['repro'].values())
        checks['counts_match'] = all(not any(v) for r in out['original'].values()
                                     for v in r['count_delta_vs_auditor'].values())
    out['worker_s'] = clock()-start
    print(json.dumps(out,allow_nan=False,separators=(',',':')),flush=True)


def run_local():
    assert sys.argv[1:] in ([],['--pilot'])
    pilot = bool(sys.argv[1:])
    here = Path(__file__).resolve()
    dest = here.parents[1]/'runs'/SPRINT
    dest.mkdir(exist_ok=True)
    path = dest/'summary.json'
    src, hashes, params = payload(here,pilot)
    if not pilot:
        gate = json.loads(path.read_bytes())['pilot']
        assert gate['passed'] and gate['projection_s']<=300 and gate['hashes']==hashes
    body = src.hex().encode()+b'\n'+zlib.compress(json.dumps(params).encode())
    cmd = ('test "$(hostname -s)" = serverx50 && cd <WORK_DIR> && '
           'export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
           'OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 && '
           f'timeout -k 1s {58 if pilot else 296}s python3 -Bu -c '
           "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    start = perf_counter()
    try:
        run = subprocess.run(['ssh','-b','<CLUSTER_HOST>','-p','8850','-o','BatchMode=yes',
                              '-o','ConnectTimeout=8','<USER>@<CLUSTER_HOST>',cmd],
                             input=body,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                             timeout=60 if pilot else 300)
    except subprocess.TimeoutExpired as exc:
        run = subprocess.CompletedProcess(exc.cmd,124,exc.stdout or b'',exc.stderr or b'')
    wall = perf_counter()-start
    progress = run.stderr.decode(errors='replace').splitlines()
    print(*progress,sep='\n')
    if run.returncode:
        data = dict(status='BLOCKED',exit_code=run.returncode,wall_s=wall,progress=progress,hashes=hashes)
        if not pilot:
            data['pilot'] = gate
    else:
        result = json.loads(run.stdout.splitlines()[-1])
        result.update(wall_s=wall,progress=progress)
        if pilot:
            # 6 simultaneous pilot prefix jobs vs 60 jobs on 18 workers (4 waves).
            # Budget a fifth pilot duration plus 25 s for bootstrap and transfer.
            projection = 5*wall+25
            passed = projection<=300 and result['repro'][BONES[0]]==dict(exact_order_audits=3,warmup_match=True)
            result.update(projection_s=projection,passed=passed,hashes=hashes)
            print('projection_s',projection)
            data = dict(status='PILOT' if passed else 'BLOCKED',pilot=result)
        else:
            ok = result['checks']['s39_max_abs_error']==0.0 and result['checks']['counts_match']
            data = dict(result,status='COMPLETED' if ok else 'BLOCKED',pilot=gate)
            cases = {s:{b:data[s][b].pop('examples') for b in BONES} for s in STAGES}
            (dest/'error_cases.json').write_text(json.dumps(cases,indent=2,allow_nan=False)+'\n',encoding='utf8')
            if ok:
                data['verdict'] = decision(data)
    path.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
    assert json.loads(path.read_bytes())==data
    (dest/'report.md').write_text(make_report(data),encoding='utf8')
    print(data['status'],wall)
    if data['status']=='BLOCKED':
        sys.exit(1)



def decision(data):
    # A/B address order dependence. C/D address necessity of adaptive fusion.
    fg = [data['shuffled'][b]['FG_contrasts'] for b in BONES]
    if all(all(r['TriStack - '+k]['ci95'][0]>0 and r['TriStack - '+k]['order_range'][0]>0
               for k in ('Global','Flat','LastRisk','FixedAvg')) for r in fg):
        return 'D. Tri-Stack beats all four controls consistently on both shuffled streams.'
    if all(max(r[k+' - Global']['pp'] for k in ('Flat','TriStack'))<=0 for r in fg):
        return ('B. Neither local method retains a fixed-block advantage on either shuffled backbone. '
                'Limit S39 to temporally structured streams and withdraw autonomous semantic discovery on ASB.')
    if any(r['TriStack - '+k]['ci95'][0]<=0<=r['TriStack - '+k]['ci95'][1]
           for r in fg for k in ('Flat','FixedAvg')):
        return ('C. Adaptive fusion has no established advantage over the simpler controls across both '
                'shuffled backbones. Retain the simple baseline. An interval crossing zero does not prove equivalence.')
    return ('A. LastRisk loses its original advantage after shuffling while some local gains remain. '
            'Separate temporal predictability from input-based evidence.')


def make_report(data):
    lines = ['# S41 | Agent-SafetyBench eight-class mechanism audit','',f"**{data['status']}**",'']
    if 'exit_code' in data:
        return '\n'.join(lines+['~~~',*data['progress'],'~~~',''])
    pilot = data['pilot']
    lines += [f"Pilot took {pilot['wall_s']:.3f} s. Full projection was {pilot['projection_s']:.3f} s. "
              "The archive has no first-order performance table. The pilot exactly matched the Qwen2.5 "
              "warmup and all three first-order online fit audits. Full metric checks use all five orders.",'']
    if 'original' not in data:
        return '\n'.join(lines)
    def table(head, rows):
        for row in [head,['---']*len(head),*rows]:
            lines.append('| '+' | '.join(map(str,row))+' |')
        lines.append('')
    def fmt(x):
        return f'{x:.6f}'
    def span(v):
        return '['+', '.join(map(fmt,v))+']'
    lines.extend([data.get('verdict','Verification discrepancy. See raw differences in summary.json.'),'',
        'The two backbones share all 1,330 items (561 safe, 769 risk) and their five orders. '
        'Each stage has 6,650 predictions and 3,845 risk exposures per backbone. Feedback follows every decision. '
        'All percentages use the original S39 definitions. NLL is in nats. ECE uses ten pooled confidence bins.','',
        f"Paired Top-1 differences use 5,000 draws of {data['clusters']} exact prompt hashes with replacement "
        f"(maximum group size {data['max_cluster_size']}, seed 1227). Each sampled hash carries every item and "
        "all five orders, weighted by its exposure count. Intervals are percentile intervals conditional on "
        "the replayed histories. They do not include retraining uncertainty or treat the backbones as independent. "
        "Order ranges are observed extremes. Secondary comparisons are unadjusted.",'',
        'The primary contrast is FG TriStack minus FixedAvg. FG keeps every Global allow/block action. '
        'It changes only the nonzero type, using raw scores 1–7, smallest index on ties. FixedAvg sums Global '
        'and Flat logits. Flat defaults to static, unfitted TriStack to live Global, fitted static slots to static. '
        'LastRisk resets per order and updates on every true risk, including missed risks. Until then it keeps '
        'Global or its best nonzero type in the forced diagnostic. R counts changes after deleting zeros, including '
        'the first risk. The forced diagnostic uses true risk only for scoring.',''])
    for idx,s in enumerate(STAGES,1):
        group = data[s]
        lines.extend([f'## Stage {idx} | {s.title()} orders','',
            ('S18 orders checked against the archive. Count deltas compare predictions to the six supplied rows.'
             if idx==1 else 'Five uniform permutations from NumPy default_rng(20261228). Each stream starts from '
             'frozen G0 with a fresh router, EMA and heads. Every fit uses its own observed prefix.'),''])
        table(['Backbone','R by order','Total R','Coarse correct','LastRisk floor','LastRisk exact'],
              ([b,r['R'],r['total_R'],*[sum(x[k] for x in r['last_risk']) for k in
                 ('coarse_ok','lower_bound','exact_ok')]] for b,r in group.items()))
        lines += ['### End-to-end performance','']
        table(['Backbone','Arm','NLL ↓','Top-1 ↑','Macro recall ↑','Macro F1 ↑','ECE ↓','Binary BA ↑','Safe false-block ↓'],
            ([b,k,*map(fmt,v.values())] for b,r in group.items() for k,v in r['E2E'].items()))
        lines += ['Purity uses the majority S18 regime per slot within each order, averaged across orders. '
                  'Only Flat and TriStack use routing. Simplex weights average over fits in S39 order. '
                  'Static has no fit.','']
        table(['Backbone','Arm','Purity %','Fits','Static','Share','Specialize'],
            ([b,k,fmt(r['router']['purity_pct']) if k!='Global' else '—',v['fits'],*map(fmt,v['weights'])]
             for b,r in group.items() for k,v in r['simplex'].items()))
        for label,key in [('End-to-end counts','E2E_counts'),('Fixed Global block','FG')]:
            lines += ['### '+label,'']
            compare = idx==1 and key=='E2E_counts'
            table(['Backbone','Arm',*COLS,'Top-1 %']+(['Count deltas'] if compare else []),
                  ([b,k,*[v[c] for c in COLS],fmt(v['top1'])]+
                   ([r['count_delta_vs_auditor'].get(k,'—')] if compare else [])
                   for b,r in group.items() for k,v in r[key].items()))
        lines += ['### Paired Top-1 differences in percentage points','']
        table(['Backbone','System','Contrast','Net correct','Difference','Five-order range','95% cluster CI'],
              ([b,key,k,v['net'],fmt(v['pp']),span(v['order_range']),span(v['ci95'])]
               for key in ('FG','E2E') for b,r in group.items() for k,v in r[key+'_contrasts'].items()))
        lines += ['### Forced risk typing on all true risks','']
        table(['Backbone','Arm','Correct','Macro recall %','Top-1 %'],
              ([b,k,v['exact'],fmt(v['macro']),fmt(v['top1'])] for b,r in group.items()
               for k,v in r['forced7'].items()))
    lines += ['## Verification and inspection','',
              'Original S39 reproduction includes all four arms, eight metrics including visit-2 recall, '
              'and both endpoints of each archived stratified interval. Those intervals are used only for '
              'reproduction. S41 contrasts use the source bootstrap above. Each online arm checks unchanged '
              'predictions through two cuts with the current and future labels permuted, using S39 prefix caches. '
              'Slot bytes exclude temporary solver arrays and offline audit logs.','']
    table(['Check','Value'],list(data['checks'].items())+[('Worker seconds',data['worker_s']),('Full wall seconds',data['wall_s'])])
    lines += ['In summary.json, trajectory arrays use zero-based [order][position] and logits add a final '
              'class axis 0–7. Index items.ids and items.hashes by trajectory.test_row. In error_cases.json, '
              'categories compare FG predictions. top2_logits lists [class, score] over 1–7 and top2_all8 '
              'covers the original heads. LastRisk has no logits. Examples are selected for inspection only.','']
    return '\n'.join(lines)


if __name__=='__main__':
    do_worker() if '--worker' in sys.argv else run_local()
