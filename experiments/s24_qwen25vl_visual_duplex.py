"""S24. python -B scripts/s24_qwen25vl_visual_duplex.py --extract then run without flags."""
import os, sys, io, json, time, socket, subprocess as sp, hashlib, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
clock=time.perf_counter
LAB=Path('${HVG_DATA_ROOT:-./data}/project/duplex1227')
CACHE=LAB/'gate1227/s24_cache/qwen25vl3b_visual198.npz'
MODEL='${HVG_MODEL_ROOT:-./models}/Qwen2.5-VL-3B-Instruct'
SSH='ssh -b YOUR_LOCAL_BIND_IP -p 8852 -o BatchMode=yes -o ConnectTimeout=8 YOUR_USER@YOUR_CLUSTER_HOST'.split()
PROMPT=("User's active visual topic (Q1): {q1}\nHas a meaningful new visual event or state change relevant "
        "to the user's topic just occurred between the first frame and the second frame? Answer Yes or No.\nAnswer:")

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def device():
    def query(q):
        return sp.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader'],text=True).splitlines()
    free=int(next(x for x in query('gpu=index,memory.free') if x.startswith('0,')).split(',')[1].split()[0])
    uuid=next(x for x in query('gpu=index,uuid') if x.startswith('0,')).split(',')[1].strip()
    pids=[x for x in query('compute-apps=gpu_uuid,pid') if x.startswith(uuid)]
    print('serverx52 GPU 0',uuid,free,pids,flush=True)
    if free<18000 or pids:
        raise SystemExit('NEEDS_COMPUTE_APPROVAL')
    return dict(uuid=uuid,free_MiB=free,pids=pids,index=0)

def extract(items):
    assert len(items)==198 and socket.gethostname().split('.')[0]=='serverx52'
    start=clock()
    card=device()
    os.environ['CUDA_VISIBLE_DEVICES']=card['uuid']
    import torch
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    from PIL import Image
    torch.set_num_threads(2)
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True,use_fast=False)
    proc.tokenizer.padding_side='left'
    ids=[proc.tokenizer.encode(k,add_special_tokens=False) for k in ('Yes','No')]
    assert all(len(v)==1 for v in ids) and [proc.tokenizer.decode(v) for v in ids]==['Yes','No']
    net=Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().requires_grad_(False)
    assert device()['uuid']==card['uuid']
    net.to('cuda')
    def prepare(r):
        path=LAB/'decoded_v1'/r['id']
        meta=json.loads((path/'meta.json').read_bytes())
        assert meta['id']==r['id'] and meta['sha256']==r['sha256']
        pts=[meta['pts'][str(j)] for j in range(-1,9)]
        lag=r['q2_end']+np.arange(-1,9)-pts
        assert lag.min()>=-1e-7 and lag.max()<.2 and min(np.diff(pts))>0
        frames=[Image.open(path/f'{j}.jpg').convert('RGB').resize((224,224),Image.Resampling.BICUBIC)
                for j in range(-1,9)]
        content=[dict(type='image'),dict(type='image'),dict(type='text',text=PROMPT.format(**r))]
        prompt=proc.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
        return pts,frames,prompt
    H,Z,T=[],[],[]
    with torch.inference_mode(),ThreadPoolExecutor(12) as pool:
        lm=net.lm_head.weight[[v[0] for v in ids]]
        torch.cuda.synchronize()
        # Measure one-off CUDA startup separately from steady inference.
        dummy=Image.new('RGB',(224,224))
        warm=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='image'),
            dict(type='text',text=PROMPT.format(q1=''))])],tokenize=False,add_generation_prompt=True)
        batch=proc(text=[warm]*9,images=[dummy]*18,do_resize=False,padding=True,return_tensors='pt')
        net.model(**batch.to('cuda'),use_cache=False,return_dict=True)
        torch.cuda.synchronize()
        t=clock()
        print('Load and warmup',t-start,flush=True)
        for lo,hi in [(10,20),(0,10),(20,198)]:
            for pts,frames,prompt in pool.map(prepare,items[lo:hi]):
                T.append(pts)
                batch=proc(text=[prompt]*9,images=[frames[i] for j in range(9) for i in (j,j+1)],
                           do_resize=False,padding=True,return_tensors='pt')
                assert batch.image_grid_thw.tolist()==[[1,16,16]]*18
                batch=batch.to('cuda')
                h=net.model(**batch,use_cache=False,return_dict=True).last_hidden_state[:,-1,:].contiguous()
                assert h.shape==(9,2048)
                logits=torch.nn.functional.linear(h,lm).float()
                H.append(h.half().cpu().numpy())
                Z.append((logits[:,0]-logits[:,1]).cpu().numpy())
            elapsed=clock()-t
            peak=torch.cuda.max_memory_reserved()/1e9
            if lo==10:
                pilot=dict(seconds=elapsed,ms_tick=elapsed*1000/90,projected_s=elapsed*19.8,
                           reserved_GB=peak,allocated_GB=torch.cuda.max_memory_allocated()/1e9)
                print('PILOT',pilot,'tokens',ids,flush=True)
                assert pilot['projected_s']+t-start<=420 and peak<18
        H,Z,T=[a[10:20]+a[:10]+a[20:] for a in (H,Z,T)]
        assert np.isfinite(H).all() and np.isfinite(Z).all() and peak<18
        stats=dict(host='serverx52',gpu=card,model=MODEL,prompt=PROMPT,yes_no=ids,pilot=pilot,
                   warmup_and_load_s=t-start,total_s=clock()-start,extract_s=elapsed,ms_tick=elapsed*1000/1782,reserved_GB=peak,
                   allocated_GB=torch.cuda.max_memory_allocated()/1e9,inputs=digest(items),ticks=1782)
        CACHE.parent.mkdir(mode=0o700,exist_ok=True)
        np.savez(CACHE,ids=[r['id'] for r in items],pts=T,hidden=H,margin=Z,stats=json.dumps(stats))
        print(stats,flush=True)

if __name__=='__main__' and sys.argv[1:]==['--worker']:
    extract(json.load(sys.stdin))
    sys.exit()

import s09_visual_generalization as s9
import s03_av_visual_pilot as s3
import s08_clean_router_skill as s8
import s20b_clipped_conformal_hier as safe
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
s9.s03=s3
s9.StratifiedGroupKFold=StratifiedGroupKFold
s9.StandardScaler=StandardScaler
s9.LogisticRegression=LogisticRegression
OUT=s9.ROOT/'runs/S24-qwen25vl-visual-duplex'
items=[{k:r[k] for k in ('id','sha256','q1','q2_end')} for r in s9.rows('visual')]
if __name__=='__main__' and sys.argv[1:]==['--extract']:
    command=("export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 && "
             "timeout -k 1s 420s python3 -Bu -c "
             "'import sys;exec(bytes.fromhex(sys.stdin.buffer.readline().decode()))' --worker")
    payload=Path(__file__).read_bytes().hex().encode()+b'\n'+json.dumps(items).encode()
    sp.run(SSH+[command],input=payload,timeout=435,check=True)
    sys.exit()


import s16b_gated_episodic_skills as m
import s19_hierarchical_skill_consolidation as s19
from scipy.special import expit
from scipy.optimize import minimize
from scipy.linalg import solve_triangular
from types import SimpleNamespace
m.s08=s8
m.np=s8.np=s19.np=safe.np=np
m.expit,m.minimize,m.solve_triangular=expit,minimize,solve_triangular
s8.SCENES=s9.DOM
ZERO,STATIC,MATCH,FLAT,HIER,SAFE,SPARSE,ORACLE=METHODS=(
    'G0_zeroshot','G0_static','G1_global_matched','G2_flat','G2_hier','G2_hier_safe',
    'G3_hier_safe_sparse25','G4_hier_safe_oracle')
BASE=('motion','compact')
V1=(*BASE,'zero','probe','probe_motion')
DRAW=5000

def load_data():
    def fetch(path):
        return sp.check_output(SSH+['cat '+path.as_posix()],timeout=60)
    with ThreadPoolExecutor(2) as pool:
        q=pool.submit(fetch,CACHE)
        raw=fetch(s9.CACHE/'visual_b32.npz')
        s9.sp=SimpleNamespace(check_output=lambda *args,**kwargs:raw)
        d=s9.get_cache('visual')
        with np.load(io.BytesIO(q.result())) as f,np.load(io.BytesIO(raw)) as ref:
            stats=json.loads(str(f['stats']))
            assert stats['inputs']==digest(items) and stats['model']==MODEL and stats['prompt']==PROMPT
            assert np.array_equal(f['ids'],ref['ids']) and np.array_equal(f['pts'],ref['pts'][:,1:])
            h,z=f['hidden'].astype(float),f['margin'].astype(float)
    assert h.shape==(198,9,2048) and z.shape==(198,9) and np.isfinite(h).all() and np.isfinite(z).all()
    assert stats['yes_no']==[[9454],[2753]] and stats['ticks']==1782
    assert Counter(d['domain'])=={'ego4d':114,'youtube':84}
    d['x'].update(probe=h[:,1:],probe_motion=np.concatenate([h[:,1:],d['x']['motion']],2))
    d['zero']=z[:,1:]
    return d,stats

def weights(groups):
    unique,idx=np.unique(groups,return_inverse=True)
    n=len(unique)
    w=np.random.default_rng(1227).multinomial(n,np.ones(n)/n,size=DRAW)
    return np.vstack([np.ones(len(groups)),w[:,idx]])

def median(timing,hit,w):
    med=np.full(len(w),np.nan)
    if hit.any():
        order=np.flatnonzero(hit)[np.argsort(timing[hit])]
        cum=w[:,order].cumsum(1)
        count=cum[:,-1]
        ok=count>0
        lo=(2*cum[ok]>=count[ok,None]).argmax(1)
        hi=(2*cum[ok]>count[ok,None]).argmax(1)
        med[ok]=(timing[order[lo]]+timing[order[hi]])/2
    return med

def summarize(values):
    return {k:s9.ci(v) for k,v in values.items()}

def paired(raw,pairs):
    return {a+' - '+b:summarize({k:v-raw[b][k] for k,v in raw[a].items()}) for a,b in pairs}

def evaluate(d,folds,archive):
    ix=np.concatenate([b for _,b in folds])
    y,task,delay=[d[k][ix] for k in ('y','task','delay')]
    w=weights(d['groups'][ix])
    raw,models,errors={},{},{}
    result=dict(n=len(ix),sources=len(set(d['groups'][ix])),positive=int(y.sum()),negative=int((~y).sum()),
                models=models,errors=errors,fold_test_ids=[[items[i]['id'] for i in te] for _,te in folds])
    assert len(set(ix))==len(ix)
    assert all(result[k]==archive[k] for k in ('n','sources','positive','negative'))
    for name in V1:
        margins,peaks,details=[],[],[]
        for j,(tr,te) in enumerate(folds):
            if name=='zero':
                z,info=d['zero'][te],dict(cut=0.)
            else:
                z,info=s9.fit(d,name,tr,te,1227+j)
            margins.append(z-info['cut'])
            peaks.append(z.max(1))
            details.append(info)
        fire=np.concatenate(margins)>0 if name=='zero' else np.concatenate(margins)>=0
        alarm=fire.any(1)
        timing=delay[np.arange(len(y)),fire.argmax(1)]
        hit=y&alarm&(timing>=0)&(timing<=2)
        early=y&alarm&(timing<0)
        vals=s3.estimates(y,task,alarm,np.concatenate(peaks),hit,early,timing,w)
        del vals['latency_s']
        vals.update(median_s=median(timing,hit,w),timely_ba=(1+vals['hit2']-vals['fpr'])/2)
        raw[name]=vals
        metrics=summarize(vals)
        counts=dict(hits=int(hit.sum()),early=int(early.sum()),fp=int((~y&alarm).sum()),tp=int((y&alarm).sum()))
        models[name]=dict(metrics=metrics,folds=details,**counts)
        if name in BASE:
            ref=archive['models'][name]
            assert all(ref[k]==v for k,v in counts.items())
            for got,old in zip(details,ref['folds']):
                assert all(got[key]==old[key] for key in ('train','test','train_sources','test_sources','overlap'))
                assert abs(got['cut']-old['cut'])<=1e-6
            errors[name]=max(abs(a-b) for k,v in ref['metrics'].items()
                for a,b in zip([v['point'],*v['ci95']],[metrics[k]['point'],*metrics[k]['ci95']]))
            assert errors[name]<=1e-6,errors
        if name=='probe' and len(folds)==1:
            d['base']=np.concatenate(margins)
    result['paired']=paired(raw,[(a,b) for a in V1[2:] for b in BASE])
    return result


def replay(order,features,labels,zero,seed,sparse=False,stop=None):
    """S20b with S16b's flat control. Slot-specific labels are integer row references."""
    local=(SPARSE,) if sparse else (FLAT,HIER,SAFE,ORACLE)
    codes=local if sparse else METHODS[:6]+(ORACLE,)
    router=s8.Policy('R1')
    banks={k:defaultdict(safe.Slot) for k in local}
    selected={k:[] for k in local}
    store,live=[],None
    decisions={c:[] for c in codes}
    gates={c:Counter() for c in (*local,MATCH)}
    usage=Counter()
    for pos,i in enumerate(order):
        feat,times=features[i]
        key=router.centered_route(feat[0])
        slots={k:banks[k][i[0] if k==ORACLE else key] for k in local}
        heads={k:slot.head if slot.head is not None or k==FLAT else live for k,slot in slots.items()}
        global_tick=m.crossing(feat,live)
        pred={k:global_tick if head is live else m.crossing(feat,head) for k,head in heads.items()}
        if not sparse:
            pred.update({STATIC:m.crossing(feat,None),ZERO:zero[i],MATCH:global_tick})
        for k in codes:
            route=key if k in (FLAT,HIER,SAFE,SPARSE) else i[0] if k==ORACLE else 0
            decisions[k].append((route,int(pred[k])))
        for k,slot in slots.items():
            usage[k]+=int(slot.head is not None)
        if pos==stop:
            return decisions
        router.finish(feat[0],key,None)
        if sparse and hashlib.sha256(f'{seed}/{pos}'.encode()).digest()[0]>=64:
            continue
        label=labels[i]
        def record(head,tick):
            return m.supervise(feat,head,tick,times,label,s8.outcome(times,label,tick))
        turn=m.Turn(feat,times,label,record(live,global_tick))
        idx=len(store)
        store.append(turn)
        assert len(store)<=129 and turn.features[1] is features[i][0][1]
        for k,h in heads.items():
            selected[k].append(safe.ticks(turn,turn.record if h is live else record(h,pred[k])))
        if safe.due(m,len(store)):
            live,audit=m.gate_head(store)
            gates[MATCH][audit['reason']]+=1
        for k,slot in slots.items():
            slot.ids.append(idx)
            slot.count+=1
            assert len(slot.ids)==slot.count and type(slot.ids[-1]) is int
            if not safe.due(m,slot.count):
                continue
            turns=[safe.local_turn(store[j],selected[k][j]) for j in slot.ids]
            anchor=None if k==FLAT else live
            if anchor is not None:
                turns=[s19.rebase(t,anchor) for t in turns]
            if k in (HIER,FLAT):
                residual,audit=m.gate_head(turns)
                reason=audit['reason']
            else:
                residual,reason=safe.specialist(m,turns,True)
            gates[k][reason]+=1
            slot.head=residual if anchor is None or residual is None else anchor+residual
    assert all(sum(slot.count for slot in bank.values())==len(store) for bank in banks.values())
    return decisions,dict(records=len(store),specialized=dict(usage),gates=gates,extra_slot_embedding_bytes=0)

def stream(d,tr,te,archive):
    h=d['x']['probe']
    mu,sd=h[tr].mean((0,1)),h[tr].std((0,1))
    scale=1/np.maximum(sd,.12*np.median(sd))
    center,inv=np.r_[np.zeros(160),mu],np.r_[np.ones(160),scale]
    bydomain={k:[] for k in s9.DOM}
    features,labels,zero={},{},{}
    for j,i in enumerate(te):
        domain=d['domain'][i]
        row=(str(domain),str(d['groups'][i]),int(i))
        bydomain[domain].append(row)
        obs=(None,np.ones(8,bool),None,0,h[i],None,center,inv)
        features[row]=((obs,(h[i]-mu)*scale,d['base'][j]),d['times'])
        labels[row]=(bool(d['y'][i]),float(d['onset'][i]))
        yes=np.flatnonzero(d['zero'][i]>0)
        zero[row]=int(yes[0]) if len(yes) else -1
    cases,visits,returns,orders=[],[],[],[]
    alarms,diagnostics={k:[] for k in METHODS},{k:[] for k in METHODS}
    for j,seed in enumerate(s8.SEEDS):
        blocks=s8.schedule(bydomain,seed)
        sizes=[[b[0][0],len(b)] for b in blocks]
        assert sizes==archive['streams'][j]['blocks']
        order=sum(blocks,[])
        assert set(order)==set(labels) and len(order)==129
        assert sum(len(set(r[1] for r in b)) for b in blocks)==len(set(r[1] for r in order))
        cases.extend(order)
        visits.extend([1+b//2 for b,block in enumerate(blocks) for _ in block])
        returns.extend([b>=2 and p<15 for b,block in enumerate(blocks) for p in range(len(block))])
        ds,dense=replay(order,features,labels,zero,seed)
        spds,sparse=replay(order,features,labels,zero,seed,True)
        ds.update(spds)
        assert dense['records']==129
        assert all([v[0] for v in ds[c]]==[v[0] for v in ds[SAFE]] for c in (FLAT,HIER,SPARSE))
        rng=random.Random(seed)
        cuts=[len(order)*k//9 for k in range(1,9)]
        for cut in cuts:
            suffix=order[cut:]
            changed=labels.copy()
            vals=[labels[r] for r in suffix]
            rng.shuffle(vals)
            if vals[0]==labels[suffix[0]]:
                other=next(i for i,v in enumerate(vals) if v!=vals[0])
                vals[0],vals[other]=vals[other],vals[0]
            changed.update(zip(suffix,vals))
            assert changed[suffix[0]]!=labels[suffix[0]]
            for thin in (False,True):
                alt=replay(order,features,changed,zero,seed,thin,cut)
                assert all(pred==ds[k][:cut+1] for k,pred in alt.items())
        for k in METHODS:
            slots=defaultdict(Counter)
            for r,(key,tick) in zip(order,ds[k]):
                slots[key][r[0]]+=1
                alarms[k].append(tick)
            diagnostics[k].append(s8.diagnostics([dict(exposures=v) for v in slots.values()]))
        orders.append(dict(seed=seed,blocks=sizes,ids=[items[r[2]]['id'] for r in order],dense=dense,
                           sparse=sparse,checks=cuts,decisions=ds))
    return stream_stats(d,cases,np.array(visits),np.array(returns),alarms,diagnostics,orders)


def stream_stats(d,cases,visits,returns,alarms,diagnostics,orders):
    ix=np.array([r[2] for r in cases])
    groups=d['groups'][ix]
    w=weights(groups)
    domain,y=d['domain'][ix],d['y'][ix]
    assert len(ix)==645 and len(set(groups))==126 and np.all(np.bincount(ix)[np.unique(ix)]==5)
    raw,results={},{}
    sections={'timely_ba':np.ones(len(ix),bool),'visit1':visits==1,'visit2':visits==2,
              'return15':returns,**{k:domain==k for k in s9.DOM}}
    denom={k:(w@(y&mask),w@(~y&mask)) for k,mask in sections.items()}
    for k,entries in alarms.items():
        ticks=np.asarray(entries)
        alarm=ticks>=0
        delay=d['delay'][ix,ticks]
        hit=y&alarm&(delay>=0)&(delay<=2)
        early=y&alarm&(delay<0)
        fp=~y&alarm
        vals={}
        for section,mask in sections.items():
            pos,neg=denom[section]
            assert min(pos.min(),neg.min())>0
            vals[section]=(1+(w@(hit&mask))/pos-(w@(fp&mask))/neg)/2
        p,n=denom['timely_ba']
        vals.update(macro=(vals['ego4d']+vals['youtube'])/2,hit2=(w@hit)/p,fpr=(w@fp)/n,early=(w@early)/p)
        raw[k]=vals
        router={field:float(np.mean([r[field] for r in diagnostics[k]])) for field in diagnostics[k][0]}
        policy='sparse' if k==SPARSE else 'dense'
        feedback=0 if k in (STATIC,ZERO) else sum(o[policy]['records'] for o in orders)
        usage=sum(o[policy]['specialized'].get(k,0) for o in orders)
        results[k]=dict(metrics=summarize(vals),router=router,feedback=feedback,specialized=usage,
                        hits=int(hit.sum()),early=int(early.sum()),fp=int(fp.sum()))
    return dict(n=len(ix),sources=len(set(groups)),positive=int(y.sum()),negative=int((~y).sum()),
                visit2_n=int((visits==2).sum()),orders=orders,models=results,
                paired=paired(raw,[(SAFE,k) for k in METHODS if k!=SAFE]))

def verdict(v1,v2):
    outcomes={}
    for name,section in v1.items():
        outcomes[name]={model:[metric for metric in ('auc','ba','hit2','timely_ba') if all(
            section['paired'][model+' - '+b][metric]['ci95'][0]>0 for b in BASE)] for model in V1[2:]}
    stream_wins={k:[metric for metric in ('timely_ba','visit2','fpr') if (
        row[metric]['ci95'][1]<0 if metric=='fpr' else row[metric]['ci95'][0]>0)]
        for k,row in v2['paired'].items()}
    win1=any(all({'auc','hit2','timely_ba'}<=set(outcomes[s][a]) for s in v1) for a in V1[2:])
    win2=all(len(stream_wins[SAFE+' - '+b])==3 for b in (ZERO,STATIC,MATCH))
    return dict(v1_positive_vs_both=outcomes,v2_favorable=stream_wins,v1_supported=win1,v2_supported=win2)

def main():
    archive=json.loads((s9.OUT/'summary.json').read_bytes())
    d,stats=load_data()
    print('Caches checked',stats,flush=True)
    # Historical evidence from the stopped cold pilot, prior to the successful worker.
    stats['stopped_cold_pilot']=dict(seconds=25.267165594967082,ms_tick=280.7462843885231,
        projected_s=500.28987878034826,reserved_GB=8.388608,allocated_GB=7.888256512)
    tic=clock()
    split=np.array([r['split'] for r in d['rows']])
    tr,te=[np.flatnonzero(split==k) for k in ('dev','test')]
    assert (len(tr),len(te))==(69,129) and s9.check(d,tr,te)==archive['official']
    v1={}
    for name,folds in [('V1 dev to test',[(tr,te)]),('V1 grouped CV',s9.splits(d,np.arange(198)))]:
        v1[name]=evaluate(d,folds,archive['evaluations'][name])
        print(name,v1[name]['errors'],clock()-tic,flush=True)
    v2=stream(d,tr,te,archive['stream'])
    for k,v in [(ZERO,'zero'),(STATIC,'probe')]:
        for metric in ('hit2','timely_ba','fpr','early'):
            assert abs(v1['V1 dev to test']['models'][v]['metrics'][metric]['point']-
                       v2['models'][k]['metrics'][metric]['point'])<1e-12
    checks=dict(max_abs_err=max(max(s['errors'].values()) for s in v1.values()),
                future_shuffles=sum(len(o['checks']) for o in v2['orders']),methods_per_shuffle=8,
                visit_source_overlap=0,source_overlap=0,matched_cache_pts=1980,extra_slot_embedding_bytes=0)
    assert checks['future_shuffles']>=40
    decision=verdict(v1,v2)
    result=dict(status='SUPPORTED' if decision['v1_supported'] and decision['v2_supported'] else 'FALSIFIED',
                checks=checks,cache=CACHE.as_posix(),gpu=stats,draws=DRAW,seed=1227,manifest=digest(d['rows']),
                dev_ids=[items[i]['id'] for i in tr],v1=v1,v2=v2,verdict=decision,cpu_eval_s=clock()-tic)
    assert result['cpu_eval_s']<=120
    OUT.mkdir(parents=True,exist_ok=True)
    for file,body in [('summary.json',json.dumps(result,indent=2,allow_nan=False)+'\n'),('report.md',report(result))]:
        path=OUT/file
        path.write_bytes(body.encode())
        assert path.read_bytes()==body.encode()
        print(path)
    print(result['status'],checks,decision,result['cpu_eval_s'])


def report(data):
    gpu,p=data['gpu'],data['gpu']['pilot']
    v1,v2=data['v1'],data['v2']
    checks,verdict=data['checks'],data['verdict']
    lines=['# S24 · Causal two-frame visual gate','',f"**{data['status']}**",'']
    def show(num,k,delta=False):
        if num is None:
            return 'NA'
        x=num if k in ('auc','median_s') else 100*num
        return format(x,('+' if delta else '')+('.4f' if k=='auc' else '.2f'))
    def point(model,k):
        return show(model['metrics'][k]['point'],k)
    def diff(v,k):
        if v['ci95'] is None:
            return 'NA'
        a,b=v['ci95']
        return f"{show(v['point'],k,True)} [{show(a,k,True)}, {show(b,k,True)}]"
    def table(header,rows):
        lines.extend(['|'+'|'.join(header)+'|','|---|'+'---:|'*(len(header)-1)])
        lines.extend('|'+'|'.join(row)+'|' for row in rows)
        lines.append('')
    def pairs(sec,cols,header):
        table(['Paired difference (95% CI)',*header],[[pair]+[diff(row[k],k) for k in cols]
               for pair,row in sec['paired'].items()])
    hold=v1['V1 dev to test']['models']
    cv=v1['V1 grouped CV']['models']
    best=v2['models'][SAFE]
    p1=v1['V1 dev to test']['paired']['probe - compact']
    p2=v2['paired']
    lines.extend([f"Frozen probe timely BA was {point(hold['probe'],'timely_ba')}% on holdout and "
        f"{point(cv['probe'],'timely_ba')}% in CV. Compact CLIP reached {point(hold['compact'],'timely_ba')}% "
        f"and {point(cv['compact'],'timely_ba')}%, respectively. The S09 65.50% result is clip BA. "
        "Its 37.72% stream reference is macro timely BA for R2.",
        '',f"Safe routing had {best['router']['purity_pct']:.2f}% purity. It used a specialist on "
        f"{best['specialized']}/645 exposures, with {point(best,'timely_ba')}% pooled timely BA, "
        f"{point(best,'visit2')}% Visit-2 BA and {point(best,'fpr')}% FPR. Always preserving would score 50% timely BA.",
        '',f"The probe fired early on {hold['probe']['early']}/77 positive holdout clips and hit only "
        f"{hold['probe']['hits']}/77 on time. Compared with Compact CLIP, the paired holdout AUC difference was "
        f"{diff(p1['auc'],'auc')}, while the timely BA difference was {diff(p1['timely_ba'],'timely_ba')} pp.",
        '',f"Safe routing yielded {best['hits']}/385 timely hits and {best['fp']}/260 false alarms. Its paired timely BA "
        f"difference was {diff(p2[SAFE+' - '+STATIC]['timely_ba'],'timely_ba')} pp versus static and "
        f"{diff(p2[SAFE+' - '+MATCH]['timely_ba'],'timely_ba')} pp versus matched global. "
        "The benefit over static came from fewer false alarms. The specialist did not establish a gain over global adaptation.",
        '',f"V1 supported = {verdict['v1_supported']}. V2 supported = {verdict['v2_supported']}. "
        "V1 requires positive lower bounds for AUC, timely hit and timely BA against both controls in both splits "
        "for the same model. V2 requires higher pooled and second-visit timely BA and lower FPR against all three controls. "
        "These are conjunctive improvement criteria. Failure does not establish equivalence or a physical limit at 1 Hz. "
        "The design cannot separate sampling rate, 224 px resolution, Q1 relevance and model limitations.",
        '','## Frozen inputs and timing','',
        f"serverx52 RTX 3090 GPU 0 had {gpu['gpu']['free_MiB']} MiB free and no compute PID. "
        "The initial 90-tick pilot took 25.2672 s (280.75 ms/tick, projected 500.29 s, 8.39 GB reserved) "
        "and stopped before full extraction. The second pilot used clips 11–20, concurrent JPEG decoding and a separate blank warm-up. "
        f"It took {p['seconds']:.3f} s ({p['ms_tick']:.3f} ms/tick, projected {p['projected_s']:.2f} s, "
        f"{p['reserved_GB']:.3f} GB reserved).",
        '',f"Full 1,782-tick extraction including the second pilot took {gpu['extract_s']:.3f} s "
        f"({gpu['ms_tick']:.3f} ms/tick). Loading and warm-up took {gpu['warmup_and_load_s']:.3f} s. "
        f"Successful worker time through feature computation was {gpu['total_s']:.3f} s, excluding cache write and shutdown. "
        f"Peak allocated/reserved memory was {gpu['allocated_GB']:.3f}/{gpu['reserved_GB']:.3f} decimal GB. "
        f"Local CPU scoring took {data['cpu_eval_s']:.3f} s after transfer.",
        '',f"Cache `{data['cache']}`. Frozen BF16 Qwen2.5-VL-3B-Instruct uses separate prompts for each pair "
        "(j−1, j) at j = 0…8. The 224×224 bicubic images contribute 64 vision tokens each. "
        "Q1 is the only topic text. The final assistant-prefix hidden state has 2,048 components, stored in FP16. "
        "Zero-shot triggers on positive Yes (9454) minus No (2753) logit. All 1,980 distinct input PTS match S09.",
        '',"S09 scoring uses decisions at +1…+8 s relative to q2_end. Tick 0 is cached only. "
        "S09 balanced logistic regression uses C = 0.01, train-only standardization and a three-fold grouped inner clip-BA cutoff. "
        "probe_motion appends all 12 S09 motion coordinates to the hidden state. AUC uses peak logits, clip BA any alarm. "
        "Only the first alarm counts. Hits fall in the closed 0–2 s interval after onset. Premature alarms consume the opportunity. "
        "Both rates divide by all positives. FPR divides by negatives. Median latency includes timely hits only. Its interval omits draws with no hits, especially relevant to zero-shot with only one holdout hit. "
        "Timely BA averages hit rate and specificity.",
        '',f"S09 Motion and Compact CLIP counts, point metrics and interval endpoints reproduced with maximum absolute error "
        f"{checks['max_abs_err']:.3g}. All intervals start from 5,000 paired source-cluster draws with seed 1227. "
        "Source multiplicities are shared across arms and all replays. Intervals condition on fitted heads and orders, "
        "without multiplicity adjustment. Rate differences are percentage points. AUC and seconds retain native units.",''])
    keys=['auc','ba','hit2','timely_ba','fpr','early','median_s']
    names=['AUC','Clip BA','Hit ≤2s','Timely BA','FPR','Premature','Median s']
    for title,sec in v1.items():
        lines.extend([f"## {title} · {sec['n']} clips, {sec['sources']} sources",''])
        table(['Method',*names,'Hits / P','FP / N'],[[k]+[point(model,v) for v in keys]+
            [f"{model['hits']}/{sec['positive']}",f"{model['fp']}/{sec['negative']}"] for k,model in sec['models'].items()])
        pairs(sec,keys,names)
    lines.extend(['## V2 · 129 held-out clips, five orders, two disjoint visits','',
        "S09 schedules use seeds 1227–1231 and disjoint source halves per domain. All 645 exposures share 126 test sources. "
        "Visit 2 pools both complete return blocks. Return-15 pools their first 15 clips. Macro weights the two domain BAs equally. "
        "Static is the pooled dev probe. The S08 centered router uses the first decision state and completed clip history. "
        "Only the oracle uses source domain for routing. The purity of a single global slot is the majority share.",
        '',"The S16b residual uses dev-standardized hidden states and threshold-centered probe logits. Feedback follows all predictions. "
        "Flat learns from local records alone. Hierarchical arms fall back to the same matched global learner. "
        "Each policy retains each labeled turn once, at most 129 records, with integer slot and tick references. "
        "Safe specialists use the S20b 65/35 chronological shadow split, 0.005 risk-BA margin, "
        "shadow FPR ≤ max(baseline FPR, 10%) and final rank min(n, ceil(0.9(n+1))) on completed negatives. "
        "The guard gives no future FPR guarantee. Sparse feedback uses the S08 seed/position hash.",
        '',"All 40 suffix shuffles changed the first shuffled label and preserved predictions and routes through that exposure "
        "for every method (320 method checks). No train/test or visit source overlap.",''])
    cols=['macro','timely_ba','visit1','visit2','return15','ego4d','youtube','hit2','fpr','early']
    header=['Macro','Pooled','Visit 1','Visit 2','Return-15','Ego4D','YouTube','Hit ≤2s','FPR','Premature']
    table(['Method',*header,'Purity','NMI','Feedback','Specialist uses'],[[k]+[point(row,c) for c in cols]+
        [f"{row['router']['purity_pct']:.2f}",f"{row['router']['nmi']:.3f}",str(row['feedback']),str(row['specialized'])]
        for k,row in v2['models'].items()])
    pairs(v2,cols,header)
    lines.extend(['## Differences with intervals entirely in the favorable direction',''])
    for name,tests in verdict['v1_positive_vs_both'].items():
        for model,passed in tests.items():
            lines.append(f"- {name}, {model} vs both controls — {', '.join(passed) or 'none'}")
    for pair,passed in verdict['v2_favorable'].items():
        lines.append(f"- {pair} — {', '.join(passed) or 'none'}")
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    main()

