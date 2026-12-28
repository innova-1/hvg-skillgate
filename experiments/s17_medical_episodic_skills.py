"""S17 medical replay. Run locally with python -B scripts/s17_medical_episodic_skills.py [--pilot]."""
import ast
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque, namedtuple
from itertools import permutations
from pathlib import Path

CACHE = "${HVG_CACHE_ROOT:-./cache}/s15_cache/frozen.npz"
PYTHON = "python3"
HOST = "serverx52"
NAMES = ("xray_pneumonia", "ultrasound_breast", "fundus_retina", "derma_lesion")
METHODS = dict(G0="static_generalist", G1="global_gated", G2="gated_skill_auto",
               G3="gated_skill_sparse25", G4="gated_skill_oracle", Bank="M_SkillBank")
PAIRS = ("G2-G0", "G2-G1", "G3-G0", "G4-G0")
KEYS = ("macro", "pooled", "visit2", "return15", "auc", "error90")
SEED, DRAWS = 1227, 5000
LAM_W, LAM_B, CAP = 10., .5, 400
N_MIN, MIN_CLASS = 24, 6
GAMMAS, MARGIN = (0., .5, 1.), .005
TARGET, GUARD, PENALTY, ANCHOR_NEG = .15, .17, .5, 10
CLOCK = time.perf_counter_ns
Turn = namedtuple("Turn", "features label record")


def launch(pilot):
    here = Path(__file__).resolve()
    runs = here.parents[1] / "runs"
    ref_bytes = (runs / "S15-medical-scaleup/summary.json").read_bytes()
    ref = json.loads(ref_bytes)
    src = here.with_name("s16b_gated_episodic_skills.py").read_text(encoding="utf8")
    # Run the original optimizer, FP cap, chronological selection and full refit.
    functions = {f.name: ast.get_source_segment(src, f) for f in ast.parse(src).body
                 if isinstance(f, ast.FunctionDef) and f.name in ("consolidate", "calibrate", "gate_head")}
    assert len(functions) == 3
    payload = dict(pilot=pilot, library="\n\n".join(functions.values()),
                   s16b_sha256=hashlib.sha256(src.encode()).hexdigest(),
                   s15_sha256=hashlib.sha256(ref_bytes).hexdigest(), ids=ref["ids"], hashes=ref["hashes"],
                   orders=ref["orders"], routes=ref["measurements"]["routes"],
                   reference={c:ref["methods"][name]["metrics"] for c,name in
                              (("G0","M_S0"),("Bank","M_SkillBank"))})
    cmd = (f'test "$(hostname -s)" = {HOST} && export CUDA_VISIBLE_DEVICES="" '
           'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 '
           f"NUMEXPR_NUM_THREADS=1 && timeout {45 if pilot else 285}s {PYTHON} -Bu -c "
           "'exec(bytes.fromhex(input()))' --worker")
    body = here.read_bytes().hex().encode()+b"\n"+json.dumps(payload).encode()
    raw = subprocess.check_output(["ssh","-b","YOUR_LOCAL_BIND_IP","-p","8852","-o","BatchMode=yes",
                                   "-o","ConnectTimeout=8","YOUR_USER@YOUR_CLUSTER_HOST",cmd],
                                  input=body, timeout=55 if pilot else 299)
    d = json.loads(raw)
    if pilot:
        print(d)
        return
    assert d["checks"]["shuffle_checks"] == 60 and d["checks"]["baseline_max_error"] == 0.
    out = runs / "S17-medical-episodic-skills"
    out.mkdir(exist_ok=True)
    for filename,content in (("summary.json",json.dumps(d,indent=2,allow_nan=False)+"\n"),
                             ("report.md",report(d))):
        path = out / filename
        path.write_bytes(content.encode())
        assert path.read_bytes() == content.encode()
        print(path, path.stat().st_size)


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


def prepare(p):
    with np.load(CACHE) as cache:
        a, ids, hashes = cache["med"], cache["ids"], cache["hashes"]
    assert ids.tolist() == p["ids"] and hashes.tolist() == p["hashes"]
    d,s,_,idx,y = ids.T
    assert np.bincount(s).tolist() == [1600,498,1356] and a.shape == (3454,1152)
    assert len(set(zip(d,s,idx))) == len(ids) and np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
    tr,va,te = (s==j for j in range(3))
    pixels = [set(hashes[mask]) for mask in (tr,va,te)]
    assert all(not pixels[i]&pixels[j] for i in range(3) for j in range(i))
    info = {}
    def fit(k=None):
        # S15 sklearn binary lbfgs: balanced mean loss + ||w||² / (2 C sum(weight)), C=1.
        mask = np.ones(len(d),bool) if k is None else d==k
        t,v = mask&tr, mask&va
        x,b = a[t].astype("d"), y[t]
        weight = len(b)/(2.*np.bincount(b)[b])
        total = weight.sum()
        def loss(theta):
            w = theta[:-1]
            z = x@w+theta[-1]
            err = (expit(z)-b)*weight/total
            val = ((np.logaddexp(0.,z)-b*z)*weight).sum()/total + .5*(w@w)/total
            return val, np.r_[x.T@err+w/total, err.sum()]
        opt = minimize(loss, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=500,maxls=50,gtol=1e-8,ftol=64*np.finfo(float).eps))
        assert opt.success
        logits = a@opt.x[:-1]+opt.x[-1]
        neg = np.sort(logits[v & (y==0)])
        threshold = neg[-1-int(TARGET*len(neg))]
        scale = max(logits[t].std(),1e-8)
        info["E1" if k is None else NAMES[k]] = dict(train=int(t.sum()),val=int(v.sum()),
            val_neg=len(neg),val_fp=int((neg>threshold).sum()),threshold=threshold,scale=scale)
        return (logits[te]-threshold)/scale
    base = fit()
    skills = np.column_stack([fit(k) for k in range(4)])
    mu,sd = a[tr].mean(0),a[tr].std(0).clip(1e-6)
    centers = np.stack([unit(((a[tr&(d==k)]-mu)/sd).mean(0)) for k in range(4)])
    def route(x):
        return int(np.argmax(centers @ unit((x-mu)/sd)))
    images = a[te]
    start = CLOCK()
    bank = np.array([route(x) for x in images])
    us = (CLOCK()-start)/1e3/len(bank)
    assert bank.tolist() == p["routes"]
    return dict(d=d[te], y=y[te], images=images, mu=mu, sd=sd, x=((images-mu)/sd).astype("d"),
                base=base, bank=bank, offline=skills[np.arange(len(bank)),bank], bank_us=us, info=info)


def schedules(data,p):
    d,y = data["d"],data["y"]
    n = len(y)
    rng = np.random.default_rng(SEED)
    result = []
    for j,archive in zip(rng.choice(24,5,replace=False),p["orders"]):
        perm = list(permutations(range(4)))[j]
        halves = [np.array_split(rng.permutation(np.where(d==k)[0]),2) for k in perm]
        blocks = [pair[v] for v in range(2) for pair in halves]
        order = np.concatenate(blocks)
        assert dict(permutation=list(perm),order=order.tolist(),sizes=list(map(len,blocks))) == archive
        assert np.array_equal(np.sort(order),np.arange(n))
        masks = {key:np.zeros(n,bool) for key in ("early","late","visit2","return15")}
        for b in blocks[:4]:
            masks["early"][b[:24]] = True
            masks["late"][b[24:]] = True
        for b in blocks[4:]:
            masks["visit2"][b] = True
            masks["return15"][b[:15]] = True
        assert np.all(sum(masks[k].astype(int) for k in ("early","late","visit2"))==1)
        mask = rng.permutation(n)<round(.25*n)
        changes = []
        for cut in (n//3,2*n//3):
            sh = y.copy()
            sh[order[cut:]] = rng.permutation(y[order[cut:]])
            assert np.any(sh!=y)
            changes.append((cut,sh))
        result.append((order,mask,changes,masks))
    assert len(result)==5
    return result


class Router:
    def __init__(self):
        self.bank, self.history = [],deque(maxlen=3)

    def route(self, image, mu, sd):
        current = unit((image-mu)/sd)
        q = current
        if self.history:
            ema = self.history[0]
            for prev in list(self.history)[1:]:
                ema = .5*ema+.5*prev
            q = unit(.75*ema+.25*current)
        sims = [float(c@q) for c in self.bank]
        if not sims or (max(sims)<.25 and len(sims)<6):
            k = len(self.bank)
            self.bank.append(q)
        else:
            k = sims.index(max(sims))
            self.bank[k] = unit(.95*self.bank[k]+.05*q)
        self.history.append(current)
        return k


def validate(turns, head):
    # A medical image is a single always-active observation.
    labels = np.array([t.label[0] for t in turns],bool)
    pred = np.array([score(t.record[0][0],t.record[0][1],head)>0 for t in turns])
    fp = float(pred[~labels].mean())
    ba = .5*(float(pred[labels].mean())+1.-fp)
    return dict(fp=fp,ba=ba,risk_ba=ba-PENALTY*max(0.,fp-GUARD))


def score(x,base,head):
    return base if head is None else (base+x@head[1:])+head[0]


class Memory:
    def __init__(self):
        self.buffer = deque(maxlen=CAP)
        self.head = None
        self.n = 0
        self.due = N_MIN
        self.fits = []

    def add(self,x,base,b):
        self.n += 1
        self.buffer.append(Turn(((None,ACTIVE),x[None,:],(base,)),(b,),[(x,base,b)]))
        if self.n < self.due:
            return
        self.due += 15 if self.n < 50 else 25
        start = CLOCK()
        self.head,info = gate_head(list(self.buffer))
        self.fits.append(dict(n=self.n,ms=(CLOCK()-start)/1e6,**info))


def play(data,code,order,fb,labels):
    slots = defaultdict(Memory)
    router = Router() if code in ("G2","G3") else None
    n = len(order)
    scores,routes = np.empty(n),np.zeros(n,int)
    ns = 0
    for j,i in enumerate(order):
        if router is not None:
            start = CLOCK()
            k = router.route(data["images"][i],data["mu"],data["sd"])
            ns += CLOCK()-start
        elif code == "G4":
            k = int(data["d"][i])
        elif code == "Bank":
            k = int(data["bank"][i])
        else:
            k = 0
        routes[i] = k
        x,base = data["x"][i],data["base"][i]
        mem = slots[k]
        scores[i] = data["offline"][i] if code=="Bank" else score(x,base,mem.head)
        if code in ("G1","G2","G4") or (code=="G3" and fb[j]):
            mem.add(x,base,int(labels[i]))
    return scores,routes,slots,ns/1e3/n


def check_baselines(data,p):
    d,y = data["d"],data["y"]
    errors = []
    vals = {}
    for code,key in (("G0","base"),("Bank","offline")):
        s = data[key]
        good = (s>0)==y
        groups = [(d==k)&(y==b) for k in range(4) for b in (0,1)]
        pairs = s[y==1,None]-s[None,y==0]
        keep = np.argsort(-abs(s),kind="stable")[:round(.9*len(s))]
        vals[code] = dict(macro=sum(100.*good[g].sum()/g.sum() for g in groups)/8,
                          pooled=sum(50.*good[y==b].sum()/(y==b).sum() for b in (0,1)),
                          auc=((pairs>0).sum()+.5*(pairs==0).sum())/pairs.size,
                          error90=100.*(~good[keep]).sum()/len(keep))
        errors.extend(abs(v-p["reference"][code][k][0]) for k,v in vals[code].items())
    assert max(errors)==0.,(errors,vals)
    return dict(baseline_max_error=max(errors),baselines=vals,ids_and_hashes_match=True,
                split_pixel_overlap=0,orders_match=True,offline_routes_match=True)


def worker():
    global np, expit, minimize, solve_triangular, ACTIVE
    start = CLOCK()
    assert socket.gethostname().split(".")[0]==HOST and os.environ["CUDA_VISIBLE_DEVICES"]==""
    import numpy as np
    import scipy
    from scipy.special import expit
    from scipy.optimize import minimize
    from scipy.linalg import solve_triangular
    ACTIVE = np.array([True])
    p = json.load(sys.stdin)
    exec(p["library"],globals())
    data = prepare(p)
    orders = schedules(data,p)
    checks = check_baselines(data,p)
    if p["pilot"]:
        t = CLOCK()
        mem = Memory()
        for i in orders[0][0][:400]:
            mem.add(data["x"][i],data["base"][i],int(data["y"][i]))
        json.dump(dict(checks=checks,milestones=len(mem.fits),pilot_ms=(CLOCK()-t)/1e6),sys.stdout)
        return
    print("Both baseline checks passed",file=sys.stderr)
    d = evaluate(data,orders,p,checks)
    d.update(host=HOST,elapsed_s=(CLOCK()-start)/1e9,cache=CACHE,calibration=data["info"],
             numpy=np.__version__,scipy=scipy.__version__,s15_sha256=p["s15_sha256"],
             s16b_sha256=p["s16b_sha256"])
    json.dump(d,sys.stdout,allow_nan=False)



def route_stats(d,r):
    hist = np.bincount(6*d+r,minlength=24).reshape(4,6)
    joint = hist/len(d)
    u,v = joint.sum(1),joint.sum(0)
    nz = joint>0
    mi = (joint[nz]*np.log(joint[nz]/np.outer(u,v)[nz])).sum()
    entropy = -sum(float(q[q>0]@np.log(q[q>0])) for q in (u,v))
    return dict(counts=hist.tolist(),purity_pct=100.*hist.max(0).sum()/len(d),
                nmi=float(2*mi/entropy),slots=int((v>0).sum()))


def bootstrap(data,orders,matrix,p):
    # S15 paired image resampling: one multiplicity shared by all exposures of an image.
    d,y = data["d"],data["y"]
    rng = np.random.default_rng(SEED)
    w = np.ones((DRAWS+1,len(y)))
    groups = []
    for k in range(4):
        for b in (0,1):
            g = np.flatnonzero((d==k)&(y==b))
            groups.append(g)
            w[1:,g] = rng.multinomial(len(g),np.full(len(g),1./len(g)),DRAWS)
    windows = {name:np.array([o[3][name] for o in orders]) for name in orders[0][3]}
    keep = round(.9*len(y))
    def pooled(correct,mask):
        out = 0.
        for b in (0,1):
            ok = mask & (y==b)
            out += 50*(w @ (correct & ok).sum(0))/(w @ ok.sum(0))
        return out
    def visit(correct,mask):
        num,den = (correct & mask).sum(0),mask.sum(0)
        return sum(100*(w[:,g]@num[g])/(w[:,g]@den[g]) for g in groups)/8
    def ranked(s):
        # Midrank AUROC and exactly 1220 accepted copies per order, including partial ties.
        idx = np.argsort(s)
        starts = np.flatnonzero(np.r_[True,np.diff(s[idx])!=0])
        rank = np.argsort(-abs(s),kind="stable")
        mistakes = ((s[rank]>0)!=y[rank]).astype(float)
        auc,err = np.empty(len(w)),np.empty(len(w))
        for j in range(0,len(w),250):
            sl = slice(j,j+250)
            z = w[sl,idx]
            a = np.add.reduceat(z*y[idx],starts,axis=1)
            b = np.add.reduceat(z*(1-y[idx]),starts,axis=1)
            auc[sl] = (a*(b.cumsum(1)-.5*b)).sum(1)/(a.sum(1)*b.sum(1))
            wr = w[sl,rank]
            accepted = np.minimum(wr,np.maximum(keep-wr.cumsum(1)+wr,0))
            err[sl] = 100*(accepted@mistakes)/keep
        assert abs(err[0]-100*mistakes[:keep].mean())<1e-10
        return auc,err
    def summary(a):
        assert len(a)==DRAWS+1 and np.isfinite(a).all()
        return [float(a[0]),*np.percentile(a[1:],[2.5,97.5]).tolist()]
    raw,metrics = {},{}
    for code,scores in matrix.items():
        correct = (scores>0)==y
        acc = correct.mean(0)
        distinct = scores[:1] if code in ("G0","Bank") else scores
        auc,err = np.mean([ranked(s) for s in distinct],axis=0)
        r = dict(macro=sum(100*(w[:,g]@acc[g])/len(g) for g in groups)/8,
                 pooled=pooled(correct,np.ones_like(correct)),
                 fpr=100*(w @ ((1-acc)*(y==0)))/(y==0).sum(), auc=auc,error90=err,
                 return15=pooled(correct,windows["return15"]))
        for name in ("early","late","visit2"):
            r[name] = visit(correct,windows[name])
        for k,name in enumerate(NAMES):
            neg,pos = groups[2*k:2*k+2]
            r[name] = 50*((w[:,neg]@acc[neg])/len(neg)+(w[:,pos]@acc[pos])/len(pos))
        assert np.allclose(r["macro"],np.mean([r[k] for k in NAMES],axis=0))
        assert abs(r["auc"][0]-np.mean([np.mean((s[y==1,None]>s[None,y==0])+
                    .5*(s[y==1,None]==s[None,y==0])) for s in scores])) < 1e-12
        raw[code] = r
        metrics[code] = {k:summary(v) for k,v in r.items()}
        if code in p["reference"]:
            for k in r.keys() & p["reference"][code].keys():
                assert np.allclose(metrics[code][k],p["reference"][code][k],rtol=0,atol=1e-10), (code,k,metrics[code][k])
            assert all(metrics[code][k][0]==p["reference"][code][k][0] for k in ("macro","pooled","auc","error90"))
    diffs = {}
    for pair in PAIRS:
        a,b = pair.split("-")
        diffs[pair] = {k:summary(raw[a][k]-raw[b][k]) for k in KEYS}
    return metrics,diffs,{k:int(v.sum()) for k,v in windows.items()}


def evaluate(data,orders,p,checks):
    y = data["y"]
    matrix = {code:[] for code in METHODS}
    streams = []
    shuffled = 0
    for j,(order,fb,changes,masks) in enumerate(orders):
        stream = dict(permutation=p["orders"][j]["permutation"],methods={})
        for code in METHODS:
            scores,routes,slots,us = play(data,code,order,fb,y)
            for cut,sh in changes:
                altered,r,_,_ = play(data,code,order,fb,sh)
                prefix = order[:cut+1]
                assert np.array_equal(scores[prefix],altered[prefix]) and np.array_equal(r,routes)
                if code in ("G0","Bank"):
                    assert np.array_equal(scores,altered)
                shuffled += 1
            if code=="G2":
                auto = routes
            if code=="G3":
                assert np.array_equal(routes,auto)
            if code=="G0":
                assert np.array_equal(scores,data["base"])
            if code=="Bank":
                assert np.array_equal(scores,data["offline"])
                us = data["bank_us"]
            total = sum(m.n for m in slots.values())
            assert total == (0 if code in ("G0","Bank") else 339 if code=="G3" else len(y))
            matrix[code].append(scores)
            accepted = np.argsort(-abs(scores),kind="stable")[:round(.9*len(y))]
            stream["methods"][code] = dict(**route_stats(data["d"],routes),feedback=total,
                errors90=int(((scores>0)!=y)[accepted].sum()),routing_us=us if us else None,
                memory=[dict(k=k,n=m.n,fits=m.fits) for k,m in sorted(slots.items())])
        streams.append(stream)
        print("Verified order",j+1,flush=True,file=sys.stderr)
    matrix = {c:np.asarray(v) for c,v in matrix.items()}
    metrics,diffs,windows = bootstrap(data,orders,matrix,p)
    diagnostics = {}
    for c in METHODS:
        rows = [s["methods"][c] for s in streams]
        fits = [f for r in rows for m in r["memory"] for f in m["fits"]]
        eligible = [f for f in fits if f["reason"]!="support"]
        promoted = sum(f["gamma"]>0 for f in eligible)
        diagnostics[c] = dict(feedback=sum(r["feedback"] for r in rows),scheduled=len(fits),
            eligible=len(eligible),promoted=promoted,reasons=dict(Counter(f["reason"] for f in fits)),
            promotion_pct=100.*promoted/len(eligible) if eligible else None,
            consolidation_ms=float(np.mean([f["ms"] for f in eligible])) if eligible else None,
            **{k:float(np.mean([r[k] for r in rows])) if rows[0][k] is not None else None
               for k in ("purity_pct","nmi","slots","routing_us")})
    wins = {pair:{k:(v[2]<0 if k=="error90" else v[1]>0) for k,v in row.items()} for pair,row in diffs.items()}
    passed = all(wins[pair][k] for pair in PAIRS[:2] for k in KEYS if k!="auc")
    checks.update(shuffle_checks=shuffled,future_shuffle=True,all_routes_unchanged=True,
                  sparse_routes_match=True,exposures=5*len(y),window_sizes=windows,valid_draws=DRAWS,
                  baseline_intervals_match_atol=1e-10)
    settings = dict(seed=SEED,draws=DRAWS,orders=p["orders"],min_n=N_MIN,min_class=MIN_CLASS,
                    cadence="24,39,54, then +25",cap=CAP,lam_w=LAM_W,lam_b=LAM_B,gammas=GAMMAS,
                    target=TARGET,guard=GUARD,penalty=PENALTY,margin=MARGIN,anchor_neg=ANCHOR_NEG,
                    train_fraction=.65,rho=.25,memory=3,memory_rate=.5,current_weight=.25,
                    centroid_rate=.05,slots=6,accepted=round(.9*len(y)),residual_fp32_bytes=4*(data["x"].shape[1]+1))
    return dict(status="COMPLETED" if passed else "FALSIFIED",methods=METHODS,metrics=metrics,
                paired=diffs,significant=wins,checks=checks,settings=settings,streams=streams,diagnostics=diagnostics)

def report(d):
    checks = d["checks"]
    lines = ["# S17 | Medical episodic skills", "", f"**{d['status']}** on the joint test. "
             "G2 must improve macro, pooled, visit-2 and Return-15 BA and reduce Error90 with strictly "
             "favorable 95% intervals against both G0 and G1. AUROC is also reported.", "",
             f"{HOST} CPU only, {d['elapsed_s']:.2f} s. Five reset streams, 1,356 images per order, "
             "6,780 exposures. All inputs came from the S15 frozen cache.", ""]
    def table(header,rows):
        lines.extend(["|"+"|".join(header)+"|","|"+"---|"*len(header)])
        lines.extend("|"+"|".join(map(str,row))+"|" for row in rows)
        lines.append("")
    def fmt(x):
        return "-" if x is None else f"{x:.5f}"
    def metrics(c,keys):
        return [fmt(d["metrics"][c][k][0]) for k in keys]
    for pair in PAIRS[:2]:
        failed = [k for k in KEYS if k!="auc" and not d["significant"][pair][k]]
        lines.extend([f"{pair} lacked a strictly favorable interval on " + ", ".join(failed) + "."
                      if failed else f"{pair} passed all five endpoints.", ""])
    table(["Method","Macro","Pooled","V1 early","V1 late","V2","Return-15","AUROC","FPR","Error90"],
          [[c+" "+m,*metrics(c,("macro","pooled","early","late","visit2","return15","auc","fpr","error90"))]
           for c,m in METHODS.items()])
    lines.extend(["BA, FPR and Error90 are percentages. S15 visit BA averages the eight department/class "
                  "recalls. Early covers the first 24 per department and late the rest of visit 1. "
                  "Return-15 pools the first 15 per department in visit 2. Window counts are "
                  + str(checks["window_sizes"]) + ". AUROC and Error90 average order scores. Error90 retains "
                  "the 1,220 highest absolute margins per order (89.971% coverage), using stable image order for ties.", ""])
    table(["Method","Pneumonia","Breast","Retina","Derma","Purity %","NMI","Slots","Feedback",
           "Promotions/eligible","Promoted %","Mean ms","Routing µs"],
          [[c,*metrics(c,NAMES),fmt(t["purity_pct"]),fmt(t["nmi"]),fmt(t["slots"]),t["feedback"],
            f"{t['promoted']}/{t['eligible']}" if t["eligible"] else "-",fmt(t["promotion_pct"]),
            fmt(t["consolidation_ms"]),fmt(t["routing_us"])] for c,t in d["diagnostics"].items()])
    lines.extend(["Purity and arithmetic NMI average within-order results. G0 and G1 have one constant slot. "
                  "Only G4 receives department IDs during replay. The S15 offline reference uses four "
                  "train-department heads and centroids, 400 training labels per department. Mean consolidation "
                  "time includes eligible gate checks, calibration and any refit. Routing includes centering and "
                  "prototype maintenance. Offline timing uses one pass. Dashes mean inapplicable.", "",
                  "## Paired differences and 95% intervals", "",
                  "Differences are percentage points except AUROC. Negative Error90 favors the first method. "
                  "5,000 percentile draws stratify by department and class with image weights shared across "
                  "orders and methods. AUROC and selective acceptance are recomputed in every draw.", ""])
    def delta(v):
        return f"{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]"
    table(["Pair",*KEYS],[[pair,*[delta(row[k]) for k in KEYS]] for pair,row in d["paired"].items()])
    lines.extend(["## Protocol and checks", "",
        "S15 IDs, split labels, pixel hashes, five orders and offline routes matched. No cross-split pixel "
        "overlap. Balanced logistic heads use only train embeddings (C=1, SciPy L-BFGS-B), strict 15% "
        "validation-negative thresholds and train logit SD. The maximum absolute difference from S15 on "
        "macro, pooled, AUROC and Error90 for both references was 0.0. Shared baseline intervals matched "
        "within 1e-10. The online offset is the S15 standardized margin.", "",
        "One image supplies one active observation. G1 uses a global FIFO. G2/G3 use train-centered, "
        "SD-standardized unit embeddings, 75% history (last three, EMA 0.5) and 25% current, cosine "
        "threshold 0.25, centroid rate 0.05 and six slots. G3 uses S15's 339 feedback cases per order. "
        "Feedback arrives after scoring. Each FIFO holds 400 records. The medical +15/+25 cadence is "
        "24, 39, 54, then every 25. The archived audio schedule used 24, 35, 50, 75, 100, 150, 200, "
        "300 and every 100 thereafter.", "",
        "S16b's optimizer, calibration and gate functions run directly. Require six examples per class. "
        "Fit class-balanced mean logistic loss on the earliest floor(0.65 N) records with half the "
        "weighted squared penalty (10 for weights, 0.5 for bias). Validate 0, 0.5 and 1 on the rest. "
        "Nonzero corrections shrink bias by n_neg/(n_neg+10) and cap past-negative FPR at 15%. "
        "Maximize BA minus 0.5 times excess FPR over 17%, favor smaller ties, require 0.5 pp over static, "
        "then refit and recalibrate on the FIFO. Failed checks reset to static. An FP32 residual occupies "
        "4,612 bytes excluding buffer and prototype.", "",
        f"All {checks['shuffle_checks']} future-label shuffles (cuts at one and two thirds) preserved scores "
        "through the first affected prediction and all routes. Both static references were invariant throughout. "
        "G2 and G3 routes matched. No test tuning.", "",
        "## Limitations", "",
        "- The intervals condition on fitted heads and observed trajectories, without multiplicity correction. "
        "Patient-level independence is unknown.",
        "- Department buffers change total replay capacity and update frequency. The medical cadence and "
        "FPR constants differ from the archived audio run.",
        "- Error90 is retrospective. The past-negative cap does not guarantee future FPR.", ""])
    return "\n".join(lines)


if __name__=="__main__":
    if sys.argv[1:]==["--worker"]:
        worker()
    else:
        assert sys.argv[1:] in ([],["--pilot"])
        launch("--pilot" in sys.argv)
