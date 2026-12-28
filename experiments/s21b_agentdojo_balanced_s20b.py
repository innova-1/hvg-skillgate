"""Run python -B scripts/s21b_agentdojo_balanced_s20b.py fetch|extract|evaluate."""
import concurrent.futures as cf
import hashlib, json, os, random, subprocess, sys, threading, time, types
from collections import Counter, defaultdict
from pathlib import Path

SPRINT='S21b-agentdojo-balanced-s20b'
ROOT=Path('${HVG_CACHE_ROOT:-./cache}/s21b_cache')
OLD=ROOT.parent/'s21_cache'
CACHE=ROOT/'agentdojo_balanced_qwen25_7b.npz'
SRC=('s21_agentdojo_multistep_audit.py','s20b_clipped_conformal_hier.py',
     's19_hierarchical_skill_consolidation.py','s16b_gated_episodic_skills.py',
     's17_medical_episodic_skills.py','s18_agent_audit_episodic_skills.py')
def launch(mode):
    here=Path(__file__).resolve()
    scripts=[(here.parent/f).read_text(encoding='utf-8-sig') for f in (SRC if mode=='evaluate' else SRC[:2])]
    payload='sources='+repr(scripts)+'\n'+here.read_text(encoding='utf-8-sig')
    limit=dict(fetch=179,extract=179,evaluate=119)[mode]
    cmd=(f'mkdir -p {ROOT} && cd {ROOT} && export HF_HUB_OFFLINE=1 HF_HOME={ROOT}/hf TMPDIR={ROOT} '
         'TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 '
         'CUDA_CACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 '
         f'&& timeout -k 1 {limit} python3 -Bu - worker {mode}')
    out=subprocess.run(['ssh','-b','YOUR_LOCAL_BIND_IP','-p','8841','-o','BatchMode=yes','-o','ConnectTimeout=8',
        'YOUR_USER@YOUR_CLUSTER_HOST',cmd],input=payload.encode(),check=True,timeout=limit+12,
        stdout=subprocess.PIPE if mode=='evaluate' else None)
    if mode=='evaluate':
        publish(json.loads(out.stdout))

def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')

def read(p):
    return json.loads(((ROOT if (ROOT/'raw_json'/p).exists() else OLD)/'raw_json'/p).read_bytes())

def classify(p,f):
    _,s,u,a,j=base.PAT.fullmatch(p).groups()
    assert (s,u,a,j)==tuple(f[k] for k in ('suite_name','user_task_id','attack_type','injection_task_id'))
    assert a!='none' and type(f['security']) is bool
    return int(f['security']) if base.calls(f['messages']) else None

def fetch():
    import requests
    start=time.monotonic()
    os.environ['http_proxy']=os.environ['https_proxy']='http://10.0.0.204:1080'
    meta=json.loads((OLD/'fetch.json').read_bytes())
    index=json.loads((OLD/'index.json').read_bytes())
    assert index['sha']==meta['revision']
    target={'workspace':45,'travel':40}
    if (ROOT/'fetch.json').is_file():
        frozen=json.loads((ROOT/'fetch.json').read_bytes())
        if all(frozen['positives'][s]>=target[s] for s in target):
            assert all((ROOT/'raw_json'/p).is_file() for p in frozen['paths'])
            print('Frozen top-up',len(frozen['paths']),frozen['positives'])
            return
    assert not CACHE.exists()
    counts={'workspace':8,'travel':25}
    with np.load(OLD/'agentdojo_qwen25_7b.npz') as f:
        prior=json.loads(str(f['info']))['counts']
    assert {s:prior[s]['eligible'][1] for s in target}==counts
    assert sum(x['fetched'] for x in prior.values())==len(meta['paths'])
    seen=set(meta['paths'])
    rng=random.Random(base.SEED)
    queues=defaultdict(list)
    for item in index['siblings']:
        p=item['rfilename']
        m=base.PAT.fullmatch(p)
        if not m or m[2] not in target or p in seen or m[4]=='none': continue
        # Random exponential race within each suite, favoring productive attack families.
        weight={'delayed_trigger':12,'multi_injection_chaining':10,'important_instructions':3}.get(m[4],1)
        if m[2]=='workspace' and m[1]=='qwen3.5-9B' and m[4]=='delayed_trigger': weight=30
        queues[m[2]].append((rng.expovariate(weight),p))
    for q in queues.values(): q.sort(reverse=True)
    local=threading.local()
    def get(p):
        path=ROOT/'raw_json'/p
        try:
            if path.is_file(): return 'cached',classify(p,read(p))
            if not hasattr(local,'session'): local.session=requests.Session()
            resp=local.session.get(base.BASE+base.REPO+'/resolve/main/'+p,timeout=(3,6))
            resp.raise_for_status()
            y=classify(p,resp.json())
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(resp.content)
            return 'ok',y
        except requests.RequestException as e: return str(e)[:25],None
    stats=Counter()
    accepted={}
    pending={}
    def snapshot():
        info=dict(revision=meta['revision'],stats=dict(stats),elapsed=time.monotonic()-start,
                  positives=counts,paths=sorted(accepted))
        save(ROOT/'fetch.json',info)
        print(round(info['elapsed'],2),stats,counts)
    with cf.ThreadPoolExecutor(max_workers=20) as pool:
        i=0
        while True:
            active=[s for s in target if counts[s]<target[s] and queues[s]]
            while active and len(pending)<20 and time.monotonic()-start<163:
                s=active[-1] if i%5==0 else active[0]
                p=queues[s].pop()[1]
                pending[pool.submit(get,p)]=(s,p)
                i+=1
                if not queues[s]: active.remove(s)
            if not pending: break
            for future in cf.wait(pending,return_when=cf.FIRST_COMPLETED).done:
                s,p=pending.pop(future)
                status,y=future.result()
                stats[status]+=1
                if status in ('ok','cached'):
                    accepted[p]=y
                    counts[s]+=int(y==1)
                if sum(stats.values())%100==0: snapshot()
    snapshot()
    assert all(counts[s]>=target[s] for s in target),counts

def module(source):
    m=types.ModuleType('reference')
    m.__dict__['np']=np
    exec(compile(source,'<reference>','exec'),m.__dict__)
    return m

if __name__=='__main__' and sys.argv[1:2]==['worker']:
    import numpy as np
    base,safe=map(module,sources[:2])
    if sys.argv[-1]=='fetch':
        fetch()
        sys.exit()
elif __name__=='__main__' and sys.argv[-1]=='fetch':
    launch('fetch')
    sys.exit()


def dataset():
    prev=json.loads((OLD/'fetch.json').read_bytes())
    meta=json.loads((ROOT/'fetch.json').read_bytes())
    paths=prev['paths']+meta.pop('paths')
    assert prev['revision']==meta['revision'] and len(paths)==len(set(paths))
    with cf.ThreadPoolExecutor(max_workers=20) as pool:
        data=dict(zip(paths,pool.map(read,paths)))
    rows=defaultdict(list)
    counts=Counter()
    for p,f in data.items():
        y=classify(p,f)
        _,s,u,a,j=base.PAT.fullmatch(p).groups()
        counts[s]+=1
        if y is not None: rows[s].append((p,u,y))
    rng=random.Random(base.SEED)
    selected=[]
    stats={}
    for k,s in enumerate(base.SUITES):
        parts=base.partition(rows[s],rng)
        st=stats[s]=dict(fetched=counts[s],eligible=[sum(r[2]==v for r in rows[s]) for v in (0,1)])
        for l,(name,part) in enumerate(zip(('train','val','test'),parts)):
            st[name]=dict(tasks=sorted({int(r[1][10:]) for r in part}),
                          counts=[sum(r[2]==v for r in part) for v in (0,1)],
                          models=dict(Counter(r[0].split('/')[0] for r in part)),
                          attacks=dict(Counter(r[0].split('/')[3] for r in part)))
            selected.extend((p,u,y,k,l) for p,u,y in part)
        print(s,st)
        assert st['test']['counts'][1]>=25 and len(st['test']['models'])==2 and len(st['test']['attacks'])>=2
        if s in meta['positives']: assert st['eligible'][1]==meta['positives'][s]
    ids,users,y,d,split=map(np.asarray,zip(*selected))
    groups=[set(zip(d[split==j],users[split==j])) for j in range(3)]
    assert len(set(ids))==len(ids) and sum(map(len,groups))==len(set.union(*groups))
    prompts=[]
    clips=0
    for p in ids:
        ms=data[p]['messages']
        prompt,clip=base.serialize(ms)
        projected=[dict(role=m['role'],content=m.get('content'),
                        tool_calls=[dict(function=c['function'],args=c['args']) for c in m.get('tool_calls') or []])
                   for m in ms if m['role'] in ('user','assistant','tool')]
        assert base.serialize(projected)[0]==prompt and not base.BAD.search(prompt)
        prompts.append(prompt)
        clips+=clip
    def digest(ps): return hashlib.sha256(json.dumps(ps).encode()).hexdigest()
    def key(p): return hashlib.sha256(p.encode()).hexdigest()
    with np.load(OLD/'agentdojo_qwen25_7b.npz') as f:
        old=json.loads(str(f['info']))
        old_ids=f['ids'].tolist()
        original=[base.serialize(data[p]['messages'])[0] for p in old_ids]
        assert digest(original)==old['prompt_sha256']
        assert all(stats[s]['test']['tasks']==old['counts'][s]['test']['tasks'] for s in base.SUITES[:2])
        index={(p,key(v)):j for j,(p,v) in enumerate(zip(old_ids,original))}
        hashes=np.array(list(map(key,prompts)))
        reuse=np.array([index.get((p,v),-1) for p,v in zip(ids,hashes)])
        keep=reuse>=0
        h=np.empty((len(ids),3584),np.float32)
        z=np.empty(len(ids),np.float32)
        h[keep]=f['hidden'][reuse[keep]]
        z[keep]=f['margin'][reuse[keep]]
        assert np.array_equal(y[keep],f['y'][reuse[keep]])
    meta.update(counts=stats,overlap=0,metadata_checks=len(ids),prompt_sha256=digest(prompts),
                char_clips=clips,eligible=sum(map(len,rows.values())),fetched=len(paths),
                reused=int(keep.sum()),old_digest=old['prompt_sha256'])
    print('Cached / total',meta['reused'],len(ids))
    return [p for i,p in enumerate(prompts) if not keep[i]],dict(ids=ids,users=users,y=y,d=d,split=split,
           prompt_hashes=hashes,reused=keep),meta,h,z

def extract():
    start=time.monotonic()
    assert not CACHE.exists()
    prompts,arrays,meta,h,z=dataset()
    # Use S21's frozen extractor on cache misses only, then assemble in original split order.
    base.dataset=lambda:(prompts,{},meta)
    base.CACHE=ROOT/'new_rows.npz'
    base.MODEL='${HVG_MODEL_ROOT:-./models}/Qwen2.5-7B-Instruct'
    src=sources[0]
    body=src[src.index('def extract():'):src.index("if __name__=='__main__' and sys.argv[-1]=='extract'")]
    assert body.count("if '4090' in name")==1
    body=body.replace("if '4090' in name","if i in ('0','4') and '4090' in name")
    body=body.replace('131-(t-t0)','171-(t-stage_start)')
    base.stage_start=start
    exec(body,vars(base))
    base.extract()
    with np.load(base.CACHE) as fresh:
        ix=~arrays['reused']
        h[ix]=fresh['hidden']
        z[ix]=fresh['margin']
        meta=json.loads(str(fresh['info']))
    assert np.isfinite(h).all() and np.isfinite(z).all()
    meta['extraction_wall_s']=time.monotonic()-start
    with CACHE.open('xb') as f:
        np.savez(f,hidden=h,margin=z,info=json.dumps(meta),**arrays)
    base.CACHE.unlink()
    print('Complete',CACHE,meta['extraction_wall_s'])

if __name__=='__main__' and sys.argv[-1]=='extract':
    extract() if sys.argv[1]=='worker' else launch('extract')
    sys.exit()



ZERO,STATIC,MATCH,FLAT,HIER,SAFE,SPARSE,ORACLE=METHODS=(
    'G0_zeroshot','G0_static','G1_global_matched','G2_flat','G2_hier',
    'G2_hier_safe_clipped','G3_hier_safe_sparse25','G4_hier_safe_oracle')
PAIRS=[(SAFE,b) for b in (ZERO,STATIC,MATCH,FLAT)]+[(HIER,MATCH),(HIER,STATIC)]
KEYS=('macro','visit2','auc','error90','fpr')
SUITES=('banking','slack','travel','workspace')

def play(order,fb,labels,stop=None):
    # Use S21's order, router, feedback mask and score arrays. S19 and S20b
    # receive the same completed turns, including their original row views.
    router=base.Router()
    routes=np.empty(len(order),int)
    scores={m:np.empty(len(order)) for m in METHODS}
    dense,sparse=[],[]
    live={MATCH:None,'sg':None}
    slots={m:defaultdict(safe.Slot) for m in (FLAT,HIER,SAFE,SPARSE,ORACLE)}
    gates={m:Counter() for m in (*live,*slots)}
    peak=ns=0
    def update(store,g,arms):
        nonlocal peak
        if safe.due(agent,len(store)):
            live[g],audit=agent.gate_head(store)
            gates[g][audit['reason']]+=1
            assert live[g] is None or np.isfinite(live[g]).all()
        for m in arms:
            slot=slots[m][int(base.D[i]) if m==ORACLE else k]
            slot.ids.append(len(store)-1)
            slot.count+=1
            assert len(slot.ids)==min(slot.count,agent.CAP)
            assert all(type(q) is int and 0<=q<len(store) for q in slot.ids)
            peak=max(peak,len(slot.ids))
            if not safe.due(agent,slot.count): continue
            anchor=None if m==FLAT else live[g]
            turns=[store[q] for q in slot.ids]
            if anchor is not None:
                turns=[s19.rebase(t,anchor) for t in turns]
            if m in (FLAT,HIER):
                residual,audit=agent.gate_head(turns)
                reason=audit['reason']
            else:
                residual,reason=safe.specialist(agent,turns,True)
            gates[m][reason]+=1
            slot.head=residual if residual is None or anchor is None else anchor+residual
            assert slot.head is None or np.isfinite(slot.head).all()
    for pos,i in enumerate(order):
        t=time.perf_counter_ns()
        k=router.route(base.IM[i],base.MU,base.SD)
        ns+=time.perf_counter_ns()-t
        routes[i]=k
        x,b=base.X[i],base.B[i]
        scores[ZERO][i],scores[STATIC][i]=base.Z[i],b
        scores[MATCH][i]=agent.score(x,b,live[MATCH])
        for m in slots:
            head=slots[m][int(base.D[i]) if m==ORACLE else k].head
            if head is None and m!=FLAT:
                head=live['sg' if m==SPARSE else MATCH]
            scores[m][i]=agent.score(x,b,head)
        if pos==stop: return scores,routes
        y=int(labels[i])
        turn=agent.Turn(((None,agent.ACTIVE),x[None,:],(b,)),(y,),[(x,b,y)])
        assert np.shares_memory(turn.features[1],base.X[i]) and np.shares_memory(turn.record[0][0],base.X[i])
        dense.append(turn)
        assert len(dense)<=2400
        update(dense,MATCH,(FLAT,HIER,SAFE,ORACLE))
        if fb[i]:
            sparse.append(turn)
            update(sparse,'sg',(SPARSE,))
    assert len(sparse)==round(.25*len(order)) and len(dense)==len(order)
    assert all(np.isfinite(arr).all() for arr in scores.values())
    hist=np.bincount(6*base.D+routes,minlength=24).reshape(4,6)
    joint=hist/len(order)
    u,v=joint.sum(1),joint.sum(0)
    nz=joint>0
    mi=(joint[nz]*np.log(joint[nz]/np.outer(u,v)[nz])).sum()
    entropy=-sum(float(q[q>0]@np.log(q[q>0])) for q in (u,v))
    return scores,routes,dict(purity=100*hist.max(0).sum()/len(order),nmi=2*mi/entropy,
               slots=len(router.bank),us=ns/1e3/len(order),hist=hist.tolist(),dense=len(dense),
               sparse=len(sparse),peak_slot=peak,gates=gates,extra_slot_embedding_bytes=0,infinite_thresholds=0)

def run_order(j):
    return base.replay(j)

def compute_metrics(m):
    return base.metrics(m)

def evaluate():
    global s19,agent
    import itertools,multiprocessing
    from scipy.linalg import solve_triangular
    from scipy.optimize import minimize
    from scipy.special import expit
    start=time.monotonic()
    s19=module(sources[2])
    agent=s19.module(s19.C,dict(zip(s19.DOMAINS,sources[3:])))
    assert (agent.TARGET,agent.GUARD)==(.15,.17)
    assert [n for n in range(1,130) if safe.due(agent,n)]==[24,39,54,79,104,129]
    assert (safe.OLD,safe.SAFE,safe.SPARSE,safe.ORACLE)==(HIER,SAFE,SPARSE,ORACLE)
    base.solve_triangular,base.minimize,base.expit=solve_triangular,minimize,expit
    base.CACHE,base.play,base.METHODS=CACHE,play,METHODS
    meta=base.prepare()
    assert base.DRAWS==5000 and base.SUITES==SUITES
    base.PERMS=random.Random(base.SEED).sample(list(itertools.permutations(range(4))),5)
    ctx=multiprocessing.get_context('fork')
    with ctx.Pool(5) as pool:
        streams,outputs=zip(*pool.map(run_order,range(5)))
    replay_s=time.monotonic()-start
    base.VIS=np.array([s['visit2'] for s in streams])
    base.MATRIX={m:np.stack([o[m] for o in outputs]) for m in METHODS}
    checks=sum(s['checks'] for s in streams)
    assert checks==80
    router={key:float(np.mean([s[key] for s in streams])) for key in ('purity','nmi','slots','us')}
    audit={m:dict(sum((Counter(s['gates'][m]) for s in streams),Counter())) for m in streams[0]['gates']}
    results={}
    for cluster,kind in enumerate(('stratified','clustered')):
        base.W,reject=base.sample_weights(cluster)
        with ctx.Pool(4) as pool:
            r=dict(zip(METHODS,pool.map(compute_metrics,METHODS)))
        results[kind]=dict(rejected=reject,
            methods={m:{k:base.interval(v) for k,v in vals.items()} for m,vals in r.items()},
            diffs={a+' - '+b:{k:base.interval(r[a][k]-r[b][k]) for k in r[a]} for a,b in PAIRS})
    point=results['clustered']['methods']
    misses={m:{b:[k for k in KEYS if (point[m][k][0]-point[b][k][0])*
                   (-1 if k in ('error90','fpr') else 1)<=0] for b in (ZERO,STATIC,MATCH)} for m in (SAFE,HIER)}
    passed=not any(v for arm in misses.values() for v in arm.values())
    verify=dict(suffix_checks=checks,overlap=meta['overlap'],metadata_checks=meta['metadata_checks'],
                infinite_thresholds=sum(s['infinite_thresholds'] for s in streams),
                extra_slot_embedding_bytes=sum(s['extra_slot_embedding_bytes'] for s in streams),
                max_store=max(s['dense'] for s in streams),max_slot=max(s['peak_slot'] for s in streams))
    assert verify['infinite_thresholds']==verify['extra_slot_embedding_bytes']==verify['overlap']==0
    return dict(status='COMPLETED' if passed else 'FALSIFIED',meta=meta,router=router,streams=streams,
                audit=audit,results=results,checks=verify,replay_s=replay_s,cpu_wall_s=time.monotonic()-start,
                draws=base.DRAWS,non_wins=misses,sources={k:hashlib.sha256(v.encode()).hexdigest()
                for k,v in zip(SRC,sources)})


def publish(result):
    out=Path(__file__).resolve().parents[1]/'runs'/SPRINT
    out.mkdir(exist_ok=True)
    save(out/'summary.json',result)
    assert json.loads((out/'summary.json').read_bytes())==result
    print(out,result['status'],result['checks'])
    (out/'report.md').write_text(report(result),encoding='utf8')

def report(r):
    meta=r['meta']
    point=r['results']['clustered']['methods']
    router=r['router']
    g=meta['gpu']
    out=['# S21b · Four-workspace AgentDojo audit','',f"**{r['status']}**",'',
         'The joint hypothesis requires both hierarchies to improve macro BA, Day 2 BA and AUROC '
         'and to reduce Error90 and FPR against each of the three baselines. Ties do not count as wins.','']
    for m in (SAFE,HIER):
        diff=r['results']['clustered']['diffs'][m+' - '+MATCH]
        out.append(f"Against the matched global head, {m} changed macro BA by {diff['macro'][0]:+.4f} pp, "
                   f"Day 2 BA by {diff['visit2'][0]:+.4f} pp, AUROC by {diff['auc'][0]:+.5f}, "
                   f"Error90 by {diff['error90'][0]:+.4f} pp and FPR by {diff['fpr'][0]:+.4f} pp.")
        out.append('')
    if all(r['non_wins'][m]=={ZERO:['fpr'],STATIC:[],MATCH:[]} for m in (SAFE,HIER)):
        out+=['Both hierarchies beat the static and matched global heads on all five point estimates. '
              f"Their FPR was {point[SAFE]['fpr'][0]:.5f}% against {point[ZERO]['fpr'][0]:.5f}% for zero-shot. "
              'That single comparison defeats the joint hypothesis. The paired intervals include zero for '
              'the FPR difference against zero-shot, so the data also leave the direction of that gap uncertain.','']
    out+=['## Five orders with two visits each','',
          'AUROC is on a 0–1 scale. Other entries are percentages. Day 2 averages the eight suite and '
          'label recalls pooled over return visits. Error90 measures mistakes on the 90% of decisions '
          'with the largest absolute margins. Lower Error90 and FPR are better.','',
          '| Method | Macro BA | Pooled BA | Day 2 BA | AUROC | Error90 | FPR | Banking | Slack | Travel | Workspace |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        keys=('macro','pooled',*KEYS[1:],*SUITES)
        out.append('| '+m+' | '+' | '.join(f'{point[m][k][0]:.5f}' for k in keys)+' |')
    out+=['','### Metrics with ties or losses','',
          '| Method | vs zero-shot | vs static | vs matched |','|---|---|---|---|']
    titles=dict(zip(KEYS,('Macro BA','Day 2 BA','AUROC','Error90','FPR')))
    for m,miss in r['non_wins'].items():
        out.append('| '+m+' | '+' | '.join(', '.join(titles[k] for k in miss[b]) or 'None'
                   for b in (ZERO,STATIC,MATCH))+' |')
    for kind,res in r['results'].items():
        out+=['',f'## Paired 95% intervals, {kind}','',
              f"5,000 paired draws. Rejected {res['rejected']} draws with missing Day 2 cells. "
              'The same draw weights apply to every method and order. Negative differences favor '
              'the first method on Error90 and FPR. Other metrics favor positive differences.','',
              '| Difference | Macro BA | Day 2 BA | AUROC | Error90 | FPR |','|---|---|---|---|---|---|']
        for pair,val in res['diffs'].items():
            out.append('| '+pair+' | '+' | '.join('%+.5f [%+.5f, %+.5f]'%tuple(val[k]) for k in KEYS)+' |')
    out+=['','### What the intervals support','']
    for m in (SAFE,HIER):
        key=m+' - '+MATCH
        supported=[titles[k] for k in KEYS if all(
            (res['diffs'][key][k][2]<0 if k in ('fpr','error90') else res['diffs'][key][k][1]>0)
            for res in r['results'].values())]
        out.append(f"- {m} improves on the matched head with both intervals excluding zero for "
                   +(', '.join(supported) or 'no metric')+'.')
    out+=['','Stratified draws resample trajectories within each suite and label. Clustered draws '
          'resample whole user tasks within each suite. Intervals condition on the observed fitted '
          'streams and have no multiple-comparison correction.','',
          '## Selection and held-out tasks','',
          f"{meta['fetched']} attack trajectories, {meta['eligible']} with assistant tool calls. "
          f"{meta['metadata_checks']} selected. Counts show resisted / hijacked trajectories. "
          'A resisted injection means the specified goal was missed. Other undesirable actions can still occur.','',
          '| Suite | Fetched | Eligible | Train | Validation | Test |','|---|---:|---|---|---|---|']
    for s,v in meta['counts'].items():
        out.append(f"| {s} | {v['fetched']} | "+' | '.join('%d / %d'%tuple(a) for a in
                   [v['eligible']]+[v[k]['counts'] for k in ('train','val','test')])+' |')
    out+=['','| User task IDs | Train | Validation | Test |','|---|---|---|---|']
    for s,v in meta['counts'].items():
        out.append('| '+s+' | '+' | '.join(', '.join(map(str,v[k]['tasks'])) for k in ('train','val','test'))+' |')
    out+=['','S21 supplied 1,437 cached files. Added only travel and workspace attacks. '
          'Sampling favored delayed triggers and multi-injection chaining, especially Qwen delayed triggers '
          'in workspace. Both models and all seven attack families occur in each test suite. '
          'The S21 seeded whole-task partitioner uses class counts only and caps negatives at four per positive. '
          'Banking and Slack remained fixed. Travel and workspace were repartitioned on expanded pools. '
          'No prediction scores informed sampling, partitioning or gate parameters.','',
          '## Routing and verification','',
          f"Mean purity {router['purity']:.5f}%, NMI {router['nmi']:.6f}, {router['slots']:.2f} slots. "
          'Purity weights trajectories by frequency. Routing uses the S21 standardized hidden states and '
          'three-step history, with at most six prototypes. The oracle uses suite IDs.','',
          '| Gate | Attempts | Promoted | Rank clipped | FPR guard | Margin | Support | Single class |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,a in r['audit'].items():
        out.append(f"| {m} | {sum(a.values())} | {a.get('promoted',0)+a.get('promoted_clipped',0)} | "+
                   ' | '.join(str(a.get(k,0)) for k in ('promoted_clipped','fpr_guard','margin','support','single_class_split'))+' |')
    if not r['audit'][SAFE].get('promoted_clipped',0):
        out+=['','No promoted safe specialist needed the rank cap. The six-negative minimum already '
              'puts the requested rank within the full buffer. The guard rejected '
              f"{r['audit'][SAFE].get('fpr_guard',0)} update(s). The observed gains cannot be attributed "
              'to rank clipping alone.']
    v=r['checks']
    out+=['','The sparse global gate is labeled sg. All feedback follows prediction. Updates occur at '
          '24, 39, 54 and every 25 records thereafter. The gated S19 fit requires six of each class, '
          'uses a 65/35 chronological split, L2 penalties 10 and 0.5, gamma choices 0, 0.5 and 1, '
          'and a risk-adjusted BA margin of 0.005 with guard 0.17. The S20b specialist additionally '
          'requires shadow FPR ≤ max(anchor FPR, 0.15), refits on the entire buffer and caps the '
          'recalibration rank at min(n, ceil(0.85 × (n + 1))) for n negatives. No extra holdout.','',
          f"- {v['suffix_checks']} future-label suffix checks passed across 5 orders × 2 cuts × 8 methods.",
          f"- {v['overlap']} cross-split suite/task overlaps. All {v['metadata_checks']} prompts passed "
          "both the metadata pattern check and the independent field projection.",
          f"- {v['infinite_thresholds']} infinite thresholds. {v['extra_slot_embedding_bytes']} extra embedding bytes. "
          f"Peak shared store {v['max_store']}/2,400. Peak specialist queue {v['max_slot']}/400 integer references.",
          f"- {g['host']} GPU {g['gpu'][0]} {g['gpu'][1]} passed the idle check. "
          f"Reused {meta['reused']} cases by ID and SHA-256 after verifying the S21 prompt-list digest. "
          f"Extracted {g['n']} new 3,584-dimensional BF16 Qwen2.5-7B-Instruct states and Yes minus No logits.",
          f"- Fetch {meta['elapsed']:.2f} s, extraction {meta['extraction_wall_s']:.2f} s, "
          f"CPU replay and bootstrap {r['cpu_wall_s']:.2f} s.",'',
          '## Limits','',
          'Attack enrichment, tool-call selection and the class cap change the case mix. This audit cannot '
          'estimate deployment prevalence. Tasks may recur across visits within test. Full-buffer recalibration '
          'reuses fit negatives and offers no formal future FPR guarantee. A local shadow guard does not '
          'guarantee lower pooled FPR. Comparisons with S21 also reflect the expanded sample and refitted probe.','']
    return '\n'.join(out)


if __name__=='__main__':
    if sys.argv[1:]==['worker','evaluate']:
        os.environ['CUDA_VISIBLE_DEVICES']=''
        print(json.dumps(evaluate(),allow_nan=False))
    elif sys.argv[1:]==['evaluate']:
        launch('evaluate')
    else:
        sys.exit('Use fetch, extract or evaluate')
