#!/usr/bin/env python3
"""Development-only donor robustness experiment. See README.md."""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if not __debug__:
    sys.exit("The study scripts require assertions. Run Python without -O.")
if sys.version_info < (3,9):
    sys.exit("Use Python 3.9 or newer.")
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/"experiments"))
AUDIT=Path(os.environ.get("PAIRWISE_AUDIT_ROOT",str(Path.cwd()/"audit"))).expanduser().resolve()
OUT=Path(os.environ.get("DONOR_RESULTS",str(HERE/"results_v1"))).expanduser().resolve()
DATA=AUDIT/"primary_cohort_v1_20261204_154801"
CACHE=AUDIT/"embedding_cache_fold0_v1_20261204_161409"
ARMS=AUDIT/"controlled_leakage_pilot_20261205_200453"
GRAPH=AUDIT/"structural_cache_fold0_20261205_191304"
MODELS=("M1","XTrue","G-AST","G-Seq")
SEEDS=(42,123,456)
ARMLIST=("exact","nearest","draw17","draw97")
KSET=(2,3,5)
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

def require(flag,message):
    if not flag:
        raise ValueError(message)

def digest(file):
    h=hashlib.sha256()
    with file.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def read(file):
    return json.loads(file.read_text(encoding="utf-8"))

def save(file,x):
    file.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile("w",dir=file.parent,delete=False,encoding="utf-8") as f:
        json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    os.replace(f.name,file)

def fixed(file,x):
    if file.exists():
        require(read(file)==x,f"{file} differs. Set DONOR_RESULTS to a fresh folder before rerunning.")
    else:
        save(file,x)

def locate():
    candidates=[]
    if os.environ.get("CODENET_ROOT"):
        candidates=[Path(os.environ["CODENET_ROOT"]).expanduser()]
    else:
        for d in (AUDIT.parent,Path.home(),AUDIT.parent/"datasets"):
            for name in ("Project_CodeNet","CodeNet","Project_CodeNet/Project_CodeNet","codenet","Project_CodeNet/Project_CodeNet_LangClass"):
                candidates.append(d/name)
    manifest=CACHE/"manifest_0.json"
    sample=None
    if manifest.exists():
        sample=next((i["aliases"][0]["source_path"] for i in read(manifest) if i["kind"]=="code"),None)
    for d in candidates:
        if d.name=="data" and not (d/"data").is_dir():
            d=d.parent
        if (d/"data").is_dir() and (not sample or (d/"data"/sample).is_file()):
            return d.resolve()
    return None

def verify_code():
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        sha,name=line.split("  ",1)
        require(digest(REPO/name)==sha,"Experiment file changed: "+name)

def environment():
    root=locate()
    os.environ["PAIRWISE_AUDIT_ROOT"]=str(AUDIT)
    os.environ["CODENET_ROOT"]=str(root or (HERE/"no_source_needed"))
    return root

def check():
    print("Python",sys.executable,platform.python_version())
    print("Audit root",AUDIT,"\nOutput",OUT)
    for name in ("numpy","sklearn","torch","torch_geometric"):
        print(name, "found" if importlib.util.find_spec(name) else "unavailable")
    base=[DATA/"summary.json"]+[DATA/f"pairs_k{k}.jsonl" for k in (1,2,3,5)]
    base+=[ARMS/f"k{k}_exposure100"/name for k in KSET for name in ("summary.json","arm_manifest.json","predictions.jsonl")]
    stages={"All experiments":base, "TF-IDF and M1/XTrue cache":[CACHE/i for i in ("summary.json","plan.json","manifest_0.json","manifest_1.json")],
            "M1/XTrue feature shards":[CACHE/f"shard_{i}/windows.npy" for i in (0,1)],
            "G-AST/G-Seq cache":[GRAPH/"summary.json"]}
    for name,paths in stages.items():
        missing=[str(f) for f in paths if not f.is_file()]
        print(name, "found" if not missing else "missing:\n  "+"\n  ".join(missing))
    print("CodeNet root for TF-IDF:",locate() or "not found. Set CODENET_ROOT to the parent of the CodeNet data folder.")
    if shutil.which('nvidia-smi'):
        subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.free,utilization.gpu","--format=csv"],check=False)
    print("File presence only. The plan stage checks membership and manifest hashes.")
    if any(not f.is_file() for f in base):
        sys.exit("Required experiment inputs are missing. The separate recount.py can still run.")

def lock_protocol():
    sources=[DATA/"summary.json"]+[ARMS/f"k{k}_exposure100/summary.json" for k in KSET]
    fixed(OUT/"design.json",dict(version=2,kit=digest(HERE/"SHA256SUMS"),limits=list(KSET),arms=list(ARMLIST),
        neural_seeds=list(SEEDS),draw_seeds=[17,97],selection="per group, uniform hash choice among two closest eligible solutions; singleton fallback",
        samples=2000,bootstrap_seed=2026,epochs=10,role="exploratory development only",test_evaluated=False,
        inputs={str(i.relative_to(AUDIT)):digest(i) for i in sources}))

def choose(k,candidates,seed):
    """First two by absolute log length ratio and the original hash tie-break."""
    train,targets,manifest,_=c.ORIGINAL_LOAD_ARM(k,100)
    excluded={h for r in targets for h in L.hashes(r)}
    ids=set(manifest["donor_pair_ids"])
    chosen={}
    second=single=0
    for donor in train:
        if donor["pair_id"] not in ids:
            continue
        group=c.group(donor)
        pool=[alt for h,alt in candidates[group].items() if h not in excluded and h!=c.wrong_hash(donor)]
        require(pool,"No alternative for a donor")
        pool.sort(key=lambda x:(abs(math.log(c.accepted_tokens(x)/c.accepted_tokens(donor))), L.rank(c.accepted_hash(x))))
        # Key omits k and training seed: the same group uses the same draw across fits.
        u=hashlib.sha256(json.dumps(["donor-v1",seed,*group],separators=(",",":")).encode()).digest()[0]
        index=(u%2 if len(pool)>1 else 0)
        second+=index
        single+=int(len(pool)==1)
        alt=pool[index]
        chosen[group]={c.accepted_hash(alt):alt}
    require(len(chosen)==1250,"Donor groups are incomplete")
    print("draw",seed,"second nearest",second,"singleton",single)
    return chosen,second,single

def design(k,inventory):
    first=c.load_arm(k,100)
    c.ORIGINAL_LOAD_ARM=lambda kk,r: first if (kk,r)==(k,100) else c.load_arm(kk,r)
    designs={"exact":first}
    info={}
    try:
        for name in ARMLIST[1:]:
            pool=inventory
            second=single=None
            if name.startswith("draw"):
                pool,second,single=choose(k,inventory,int(name[4:]))
            tr,t,m,report=c.construct(k,pool)
            require(t==first[1] and not report["test_evaluated"],"Targets changed")
            directory=OUT/"manifests"/f"k{k}"/name
            if directory.exists():
                require(read(directory/"arm_manifest.json")==m,"Changed alternative manifest")
            else:
                directory.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
                    p=Path(tmp)/"manifest"
                    p.mkdir()
                    L.save(p/"arm_manifest.json",m)
                    p.rename(directory)
            report["arm_manifest_sha256"]=digest(directory/"arm_manifest.json")
            designs[name]=(tr,t,m,report)
            info[name]=dict(second_choices=second,one_candidate=single,log_ratio=report["absolute_log_length_ratio"],
                            sha256=report["arm_manifest_sha256"],exposure=report["observed_exposure"])
        def ids(name):
            return [row["distinct_accepted_sha256"] for row in designs[name][2]["replacements"]]
        for x,y in (("nearest","draw17"),("nearest","draw97"),("draw17","draw97")):
            changes=sum(a!=b for a,b in zip(ids(x),ids(y)))
            require(changes>0,"Two donor constructions are identical")
            info[x+"_vs_"+y]=changes
        fixed(OUT/"manifests"/f"k{k}"/"audit.json",info)
        print(f"PASS k={k}: 24,895 training pairs, 1,250 fixed targets, no exact overlap in alternatives.")
        return designs
    finally:
        c.ORIGINAL_LOAD_ARM=c.load_arm

def check_prediction(p,model,seed,k,design):
    q=read(p/"summary.json")
    for key,expected in (("model",model),("training_seed",seed),("reuse_limit",k),
                         ("arm_manifest_sha256",design[3]["arm_manifest_sha256"]),("test_evaluated",False),
                         ("evaluation_used_for_selection",False),("training_pairs",24895),("evaluation_pairs",1250)):
        require(q[key]==expected,f"{p}: mismatch in {key}")
    if model!="TF-IDF":
        require(q["fixed_epochs"]==10 and q["exposure_percentage"]==100,"Wrong training settings")
    require("predictions.jsonl" in q["file_hashes"],"Missing prediction hash")
    for file,h in q["file_hashes"].items():
        require(digest(p/file)==h,"Hash mismatch "+str(p/file))
    return c.read_probabilities(p/"predictions.jsonl","probability_right_accepted",design[1])

def path_for(model,seed,k,arm):
    return OUT/"runs"/model/str(seed)/f"k{k}"/arm

def fit(model,seed,k,arm,design,trainer):
    dest=path_for(model,seed,k,arm)
    if dest.exists():
        print("Checking cached",model,k,seed,arm)
        return check_prediction(dest,model,seed,k,design)
    print("Fitting",model,"k",k,"seed",seed,arm,flush=True)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix=".working-",dir=dest.parent) as tmp:
        root=Path(tmp)
        sub=root/model/f"k{k}_exposure100"
        trainer(root,sub,model,seed,k,design)
        v=check_prediction(sub,model,seed,k,design)
        sub.rename(dest)
    return v

def lexical():
    sources,roles=L.load_source_inventory()
    def train(root,p,model,seed,k,d):
        tr,t,m,report=d
        donors=set(m["donor_pair_ids"])
        for r in tr:
            expected="validation" if r["pair_id"] in donors else "train"
            require(all(roles[h]==expected for h in L.hashes(r)),"Unexpected source role")
        v=L.train_tfidf(tr,t,sources)
        p.mkdir(parents=True)
        with (p/"predictions.jsonl").open("w") as f:
            for r,a in zip(t,v):
                record={key:r[key] for key in ("pair_id","problem_id","component_id","language","label")}
                record["probability_right_accepted"]=float(a)
                f.write(json.dumps(record,sort_keys=True)+"\n")
        save(p/"summary.json",dict(model=model,training_seed=seed,reuse_limit=k,arm_manifest_sha256=report["arm_manifest_sha256"],
            test_evaluated=False,evaluation_used_for_selection=False,training_pairs=len(tr),evaluation_pairs=len(t),
            file_hashes={"predictions.jsonl":digest(p/"predictions.jsonl")}))
    return train

def gpu_trainer(model):
    import torch
    import neural_leakage_pilot as neural
    require(torch.cuda.is_available(),"CUDA is unavailable in this environment")
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda:0")
    if model in ("M1","XTrue"):
        data=neural.load_inventory(device)
        module=neural
    else:
        import graph_leakage_pilot as module
        import train_structural_pilot as graph
        data=(graph.GraphStore(graph.GRAPH,device),)
    def train(root,p,model,seed,k,d):
        def loader(kk,rate):
            require(kk==k and rate==100,"Unexpected training request")
            return d
        old=neural.load_arm
        previous=module.SEED
        try:
            neural.load_arm=loader
            module.SEED=seed
            module.train_arm(root,model,k,100,*data,device)
        finally:
            neural.load_arm=old
            module.SEED=previous
    return train

def results(model,k,designs,trainer=None):
    targets=designs["exact"][1]
    y=np.array([r["label"] for r in targets])
    comp=np.array([r["component_id"] for r in targets])
    seeds=(42,) if model=="TF-IDF" else SEEDS
    preds={}
    for seed in seeds:
        for arm,d in designs.items():
            if trainer is None:
                p=path_for(model,seed,k,arm)
                preds[seed,arm]=check_prediction(p,model,seed,k,d)
            else:
                preds[seed,arm]=fit(model,seed,k,arm,d,trainer)
    draws,n=c.component_bootstrap(y,preds,comp)
    scores={a:L.metrics(y,v)["macro_f1"] for a,v in preds.items()}
    rows=[]
    with (REPO/"results/solution_reuse/matched_donor.csv").open() as f:
        ref=next(r for r in csv.DictReader(f) if r["model"]==model and int(r["reuse"])==k)
    for arm in ARMLIST[1:]:
        for label,selected in [(str(s),[s]) for s in seeds]+([("mean",seeds)] if len(seeds)>1 else []):
            exact=np.mean([scores[s,"exact"] for s in selected])
            alt=np.mean([scores[s,arm] for s in selected])
            delta=100*(exact-alt)
            dist=np.mean([draws[s,"exact"]-draws[s,arm] for s in selected],axis=0)
            low,high=np.quantile(100*dist,[.025,.975])
            reference=float(ref["delta_pp"]) if label=="42" and arm=="nearest" else None
            drift=delta-reference if reference is not None else None
            if drift is not None and abs(drift)>.005001:
                print("REVIEW: seed 42 nearest contrast differs from rounded manuscript value:",model,k,delta,reference)
            rows.append(dict(model=model,k=k,donors=arm,seed=label,components=n,exact_f1=exact,
                alternative_f1=alt,delta_pp=delta,lo95_pp=low,hi95_pp=high,
                reference_pp=reference,drift_pp=drift))
            if label=="mean" or model=="TF-IDF":
                print(f"{model} k={k} {arm} {label}: {delta:+.3f} pp [{low:+.3f}, {high:+.3f}]",flush=True)
    save(OUT/"summaries"/f"{model}_k{k}.json",rows)

def report():
    rows=[]
    missing=[]
    for model in ("TF-IDF",)+MODELS:
        for k in KSET:
            f=OUT/"summaries"/f"{model}_k{k}.json"
            if f.exists():
                rows+=read(f)
            else:
                missing.append(model+" k="+str(k))
    require(rows,"No completed comparisons yet.")
    with tempfile.NamedTemporaryFile("w",newline="",dir=OUT,delete=False) as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(f.name,OUT/"contrasts.csv")
    txt=["Donor robustness / development only", "Missing: "+(", ".join(missing) if missing else "none"),
         "Exact minus alternative macro-F1, percentage points. Nominal component intervals condition on the fits.",
         "An asterisk flags seed-42 deviations exceeding rounding tolerance. Inspect contrasts.csv."]
    for r in rows:
        if r["model"]!="TF-IDF" and r["seed"]!="mean":
            continue
        warn=any(row["model"]==r["model"] and row["k"]==r["k"] and row["donors"]==r["donors"]
                 and row["drift_pp"] is not None and abs(row["drift_pp"])>.005001 for row in rows)
        txt.append("{model:7} k={k} {donors:7} {delta_pp:+7.3f} [{lo95_pp:+7.3f}, {hi95_pp:+7.3f}]".format(**r)+(" *" if warn else ""))
    (OUT/"summary.txt").write_text("\n".join(txt)+"\n")
    print("\n".join(txt))
    print("Results:",OUT)

def execute(stage,model,limits):
    global c,L,np
    root=environment()
    import numpy as np
    import common as c
    import controlled_leakage_pilot as L
    if stage=="cpu":
        require(root is not None,"Cannot locate CodeNet. Set CODENET_ROOT to the directory containing data/ and rerun.")
    lock_protocol()
    inv=c.candidate_inventory()
    if stage=="plan":
        for k in limits:
            design(k,inv)
        return
    import sklearn
    cache=GRAPH if model.startswith("G-") else CACHE
    versions=dict(model=model,python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
                  cache_sha256=digest(cache/"summary.json"))
    if stage=="gpu":
        import torch
        versions.update(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        if model.startswith("G-"):
            import torch_geometric
            versions.update(pyg=str(torch_geometric.__version__))
    fixed(OUT/"environment"/(model+".json"),versions)
    trainer=None
    for k in limits:
        ds=design(k,inv)
        if not all(path_for(model,s,k,a).exists() for a in ARMLIST for s in ((42,) if stage=="cpu" else SEEDS)):
            if trainer is None:
                trainer=lexical() if stage=="cpu" else gpu_trainer(model)
        results(model,k,ds,trainer)
        del ds
    report()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["check","plan","cpu","gpu","report"])
    p.add_argument("--model",choices=MODELS+("all",),default="all")
    p.add_argument("--k",type=int,choices=KSET,help="Optional single reuse limit")
    args=p.parse_args()
    if args.stage in ("plan", "cpu", "gpu") and not os.environ.get("PAIRWISE_AUDIT_ROOT"):
        p.error("Set PAIRWISE_AUDIT_ROOT to the existing study input folder.")
    verify_code()
    if args.stage=="check":
        return check()
    if args.stage=="gpu" and args.model=="all":
        for model in MODELS:
            cmd=[sys.executable,"-u",str(HERE/"run.py"),"gpu","--model",model]
            if args.k:
                cmd.extend(["--k",str(args.k)])
            subprocess.run(cmd,check=True)
        return
    require(not any(OUT==p or p in OUT.parents for p in (DATA,CACHE,GRAPH,ARMS)), "Choose a new output directory outside study inputs")
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("An experiment is already using this result directory.")
        if args.stage=="report":
            return report()
        execute(args.stage,"TF-IDF" if args.stage=="cpu" else args.model,(args.k,) if args.k else KSET)

if __name__=="__main__":
    main()
