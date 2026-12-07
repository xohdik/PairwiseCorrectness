"""CPU-only external matched-repair development evaluation."""

import hashlib
import json
import math
import re
import sys

from collections import Counter
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(sys.argv[1])
AUDIT = ROOT.parent

SCRATCH = (
    AUDIT /
    "scratch_embedding_pilot_20261206_172603"
)

RANKER = (
    AUDIT /
    "coderanker_binary_pilot_20261206_173427"
)

LLM = (
    AUDIT /
    "llm_multimodel_pilot_20261206_232518"
)

REPO = "bigcode/humanevalpack"

REVISION = (
    "d8fe1056edad58d1bdbfedc8640d0985e8e44b85"
)

LANGUAGES = {
    "python": "python",
    "cpp": "cpp",
    "java": "java",
    "js": "javascript"
}

SEEDS = [42,123,456,789,2026]

TOKEN = re.compile(
    r"\w+|[^\w\s]",re.UNICODE
)

N = 656


def digest(data):

    return hashlib.sha256(data).hexdigest()


def file_sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda:f.read(1048576),b""
        ):

            h.update(block)

    return h.hexdigest()


def load(path):

    return json.loads(path.read_text())


def save(path,value):

    path.write_text(
        json.dumps(
            value,indent=2,
            sort_keys=True,
            allow_nan=False
        )+"\n"
    )


def rows(path):

    with path.open() as f:

        for line in f:

            yield json.loads(line)


def write_rows(path,records):

    with path.open("w") as f:

        for r in records:

            f.write(json.dumps(
                r,
                ensure_ascii=False,
                allow_nan=False
            )+"\n")


def llm_diagnostics():

    print("===== LLM ANSWER-TOKEN DIAGNOSTICS =====")

    amendment = load(
        LLM/"model_exclusion_amendment.json"
    )

    report = {}

    for name,info in (
        amendment["preserved_results"].items()
    ):

        path = LLM/"results"/f"{name}.jsonl"

        assert file_sha(path) == (
            info["results_sha256"]
        )

        observations = list(rows(path))

        assert len(observations) == 271

        report[name] = {}

        for condition in ("code","spec"):

            ab = np.asarray([
                r["observations"][
                    condition+"_AB"
                ]["margin"]
                for r in observations
            ])

            ba = np.asarray([
                r["observations"][
                    condition+"_BA"
                ]["margin"]
                for r in observations
            ])

            mass = np.asarray([
                r["observations"][key][
                    "answer_token_mass"
                ]
                for r in observations
                for key in (
                    condition+"_AB",
                    condition+"_BA"
                )
            ])

            assert np.isfinite(mass).all()
            assert np.isfinite(ab).all()
            assert np.isfinite(ba).all()

            non_ties = (ab!=0)&(ba!=0)

            same_slot = (
                (np.sign(ab)==np.sign(ba))
                & non_ties
            )

            result = {
                "answer_token_mass_mean":
                    float(mass.mean()),
                "answer_token_mass_quantiles":
                    np.quantile(
                        mass,[0,.1,.25,.5,.75,.9,1]
                    ).tolist(),
                "answer_mass_below_0_01":
                    float((mass<.01).mean()),
                "answer_mass_below_0_10":
                    float((mass<.10).mean()),
                "AB_prefers_A":int((ab<0).sum()),
                "AB_prefers_B":int((ab>0).sum()),
                "BA_prefers_A":int((ba<0).sum()),
                "BA_prefers_B":int((ba>0).sum()),
                "AB_ties":int((ab==0).sum()),
                "BA_ties":int((ba==0).sum()),
                "same_slot_non_tied":
                    int(same_slot.sum()),
                "non_tied_pairs":
                    int(non_ties.sum()),
                "same_slot_rate":(
                    float(
                        same_slot.sum()
                        / non_ties.sum()
                    )
                    if non_ties.any()
                    else None
                ),
                "mean_raw_position_margin":
                    float(((ab+ba)/2).mean())
            }

            report[name][condition] = result

            print(
                name,condition,
                json.dumps(result)
            )

    save(
        ROOT/"llm_answer_diagnostics.json",
        report
    )

    print("[PASS] Saved LLM observations inspected")


def edit_distance(a,b):

    if len(a)>len(b):

        a,b=b,a

    m=len(a)

    if not m:

        return len(b)

    masks={}

    for i,t in enumerate(a):

        masks[t]=masks.get(t,0)|(1<<i)

    full=(1<<m)-1
    top=1<<(m-1)

    pv=full
    mv=0
    score=m

    for t in b:

        eq=masks.get(t,0)

        xv=eq|mv

        xh=(((eq&pv)+pv)^pv)|eq

        ph=mv|~(xh|pv)
        mh=pv&xh

        if ph&top:

            score+=1

        elif mh&top:

            score-=1

        ph=(ph<<1)|1
        mh<<=1

        pv=(mh|~(xv|ph))&full
        mv=(ph&xv)&full

    return score


assert edit_distance(
    ["a","b"],["a","c"]
)==1

assert edit_distance(
    ["a","b"],["b","a"]
)==2


def prepare():

    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq

    allowed = ["README.md"] + [
        f"{lang}/test-*.parquet"
        for lang in LANGUAGES
    ]

    def complete(path):

        return all(
            list(
                (Path(path)/lang).glob(
                    "test-*.parquet"
                )
            )
            for lang in LANGUAGES
        )

    try:

        snapshot = snapshot_download(
            repo_id=REPO,
            repo_type="dataset",
            revision=REVISION,
            local_files_only=True,
            allow_patterns=allowed
        )

        if not complete(snapshot):

            raise FileNotFoundError(
                "Cached dataset incomplete"
            )

    except Exception:

        snapshot = snapshot_download(
            repo_id=REPO,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=allowed
        )

    snapshot=Path(snapshot)

    assert snapshot.name==REVISION
    assert complete(snapshot)

    source_files={}

    result=[]
    references=[]

    scratch_cache=SCRATCH/"cache"

    info=load(
        scratch_cache/"summary.json"
    )

    path=scratch_cache/"documents.json"

    assert file_sha(path)==(
        info["file_hashes"]["documents.json"]
    )

    development_hashes=set(load(path))

    assert len(development_hashes)==62263

    overlaps=[]

    print("===== RECONSTRUCT EXTERNAL PAIRS =====")

    for config,language in LANGUAGES.items():

        records=[]

        paths=sorted(
            (snapshot/config).glob(
                "test-*.parquet"
            )
        )

        for path in paths:

            source_files[str(
                path.relative_to(snapshot)
            )]=file_sha(path)

            records.extend(
                pq.read_table(path).to_pylist()
            )

        assert len(records)==164

        numbers=set()

        for r in records:

            task_id=r["task_id"]

            number=int(
                task_id.rsplit("/",1)[-1]
            )

            assert number not in numbers

            numbers.add(number)

            # The official harness combines the prompt
            # prefix with a solution body.

            correct=(
                r["prompt"]+
                r["canonical_solution"]
            ).strip()

            buggy=(
                r["prompt"]+
                r["buggy_solution"]
            ).strip()

            assert correct and buggy
            assert correct!=buggy

            specification=r["instruction"].strip()

            assert specification

            correct_sha=digest(
                correct.encode()
            )

            buggy_sha=digest(
                buggy.encode()
            )

            pair_id=digest(
                f"{REVISION}:{task_id}".encode()
            )

            right_correct=(
                int(digest(
                    ("2026:orientation:"+pair_id)
                    .encode()
                ),16)%2
            )

            a,b=(
                (buggy,correct)
                if right_correct
                else (correct,buggy)
            )

            ta=TOKEN.findall(a)
            tb=TOKEN.findall(b)

            dist=edit_distance(ta,tb)

            normalized=(
                dist/max(len(ta),len(tb))
                if max(len(ta),len(tb))
                else 0.0
            )

            exact_overlap=(
                correct_sha in development_hashes
                or buggy_sha in development_hashes
            )

            if exact_overlap:

                overlaps.append(pair_id)

            result.append({
                "pair_id":pair_id,
                "task_id":task_id,
                "component_id":
                    f"HumanEval/{number}",
                "language":language,
                "specification":specification,
                "left":a,
                "right":b,
                "normalized_edit_distance":
                    normalized
            })

            references.append({
                "pair_id":pair_id,
                "task_id":task_id,
                "component_id":
                    f"HumanEval/{number}",
                "language":language,
                "label":right_correct,
                "bug_type":r["bug_type"],
                "left_sha256":digest(a.encode()),
                "right_sha256":digest(b.encode()),
                "test_sha256":digest(
                    r["test"].encode()
                ),
                "exact_development_code_overlap":
                    exact_overlap
            })

        assert numbers==set(range(164))

        print(
            "[PASS]",language,
            "164 source-defined pairs"
        )

    assert len(result)==N

    assert len({
        r["pair_id"] for r in result
    })==N

    result.sort(key=lambda r:r["pair_id"])

    references.sort(
        key=lambda r:r["pair_id"]
    )

    write_rows(
        ROOT/"external_inputs.jsonl",result
    )

    write_rows(
        ROOT/"external_reference.jsonl",
        references
    )

    report={
        "repository":REPO,
        "revision":REVISION,
        "pairs":N,
        "task_families":164,
        "languages":LANGUAGES,
        "source_files":source_files,
        "candidate_construction":
            "prompt_plus_solution_body",
        "specification_field":"instruction",
        "orientation":
            "deterministic_hash_seed_2026",
        "primary_population":
            "all_source_defined_pairs",
        "exact_CodeNet_development_overlap":
            overlaps,
        "external_labels":
            "dataset_supplied_not_reexecuted",
        "external_benchmark_previously_used":
            True,
        "inputs_sha256":file_sha(
            ROOT/"external_inputs.jsonl"
        ),
        "reference_sha256":file_sha(
            ROOT/"external_reference.jsonl"
        ),
        "external_tests_executed":False,
        "codenet_held_out_test_evaluated":
            False
    }

    save(
        ROOT/"external_protocol.json",
        report
    )

    print(json.dumps(report,indent=2))

    print("[PASS] External population frozen")

    return result,references


def lexical_scores(records):

    result={
        "TF-LexCos":[],
        "TF-Jaccard":[]
    }

    def count(text):

        return Counter(
            TOKEN.findall(text.casefold())
        )

    def cos(a,b):

        numerator=sum(
            v*b.get(k,0)
            for k,v in a.items()
        )

        denominator=math.sqrt(
            sum(v*v for v in a.values())
            *sum(v*v for v in b.values())
        )

        return (
            numerator/denominator
            if denominator
            else 0.
        )

    def jac(a,b):

        a,b=set(a),set(b)

        return (
            len(a&b)/len(a|b)
            if a|b
            else 0.
        )

    for r in records:

        a=count(r["left"])
        b=count(r["right"])
        s=count(r["specification"])

        result["TF-LexCos"].append(
            cos(b,s)-cos(a,s)
        )

        result["TF-Jaccard"].append(
            jac(b,s)-jac(a,s)
        )

    return {
        name:np.asarray(values)
        for name,values in result.items()
    }


def scratch_scores(records):

    import torch

    from train_scratch_embeddings import (
        ScratchModel,tokenize
    )

    cache=SCRATCH/"cache"

    info=load(cache/"summary.json")

    vocab_path=cache/"vocab.json"

    assert file_sha(vocab_path)==(
        info["file_hashes"]["vocab.json"]
    )

    vocab=load(vocab_path)

    pieces=[]

    unknown=0
    tokens_total=0
    truncated=0

    for r in records:

        for side in ("left","right"):

            tokens,cut=tokenize(r[side])

            ids=[
                vocab.get(t,0)
                for t in tokens
            ] or [0]

            unknown+=ids.count(0)
            tokens_total+=len(ids)
            truncated+=int(cut)

            pieces.append(
                np.asarray(
                    ids,dtype=np.int64
                )
            )

    out={}

    for seed in SEEDS:

        for mode in (
            "S-Frozen","S-Learned"
        ):

            directory=(
                SCRATCH/"models"
                /f"seed_{seed}"/mode
            )

            report=load(
                directory/"summary.json"
            )

            assert report["test_evaluated"] is False

            checkpoint=(
                directory/"best_model.pt"
            )

            assert file_sha(checkpoint)==(
                report["checkpoint_sha256"]
            )

            model=ScratchModel(
                info["vocabulary_size"],
                learned=(mode=="S-Learned")
            )

            model.load_state_dict(
                torch.load(
                    checkpoint,
                    map_location="cpu",
                    weights_only=True
                )
            )

            model.eval()

            scores=[]

            with torch.inference_mode():

                for start in range(
                    0,len(pieces),256
                ):

                    batch=pieces[
                        start:start+256
                    ]

                    offsets=np.concatenate([
                        np.zeros(
                            1,dtype=np.int64
                        ),
                        np.cumsum([
                            len(x)
                            for x in batch
                        ])
                    ])

                    x=torch.from_numpy(
                        np.concatenate(batch)
                    )

                    o=torch.from_numpy(
                        offsets
                    )

                    scores.extend(
                        model(x,o).numpy()
                    )

            name=f"{mode}-{seed}"

            out[name]=np.asarray(
                scores,dtype=np.float64
            )

            assert out[name].shape==(N,)

            assert np.isfinite(
                out[name]
            ).all()

            print(
                "[PASS]",name,
                "external inference completed",
                flush=True
            )

    save(
        ROOT/"scratch_input_statistics.json",
        {
            "unknown_tokens":unknown,
            "total_tokens":tokens_total,
            "unknown_fraction":
                unknown/tokens_total,
            "truncated_contexts":truncated,
            "contexts":len(pieces)
        }
    )

    return out


def ranker_scores(records):

    import torch

    from transformers import AutoTokenizer

    from train_coderanker_binary import (
        CodeRankerBinary
    )

    cache=RANKER/"cache"

    info=load(cache/"summary.json")

    assert file_sha(
        cache/"checkpoint.json"
    )==info["file_hashes"]["checkpoint.json"]

    checkpoint=load(
        cache/"checkpoint.json"
    )

    model_path=Path(
        checkpoint["snapshot"]
    )

    for name,h in (
        checkpoint["file_hashes"].items()
    ):

        assert file_sha(model_path/name)==h

    tokenizer=AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=False,
        local_files_only=True
    )

    budget=512-(
        tokenizer.num_special_tokens_to_add(
            pair=True
        )
    )

    ids=[]
    statistics=Counter()

    for r in records:

        s=tokenizer.encode(
            r["specification"],
            add_special_tokens=False,
            truncation=False
        )

        for side in ("left","right"):

            c=tokenizer.encode(
                r[side],
                add_special_tokens=False,
                truncation=False
            )

            a,b=len(s),len(c)

            while a+b>budget:

                if a>b:

                    a-=1

                else:

                    b-=1

            statistics["contexts"]+=1

            statistics[
                "specification_truncated"
            ]+=int(a<len(s))

            statistics[
                "code_truncated"
            ]+=int(b<len(c))

            x=(
                tokenizer
                .build_inputs_with_special_tokens(
                    s[:a],c[:b]
                )
            )

            assert 0<len(x)<=512

            ids.append(x)

    save(
        ROOT/"ranker_input_statistics.json",
        dict(statistics)
    )

    out={}

    for seed in (42,123):

        directory=(
            RANKER/"models"
            /f"seed_{seed}"
        )

        report=load(
            directory/"summary.json"
        )

        checkpoint_path=(
            directory/"best_model.pt"
        )

        assert file_sha(checkpoint_path)==(
            report["checkpoint_sha256"]
        )

        assert report["test_evaluated"] is False

        model=CodeRankerBinary(
            str(model_path)
        )

        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True
            )
        )

        model.eval()

        margins=[]

        with torch.inference_mode():

            for start in range(
                0,len(ids),8
            ):

                selected=ids[start:start+8]

                width=max(
                    len(x)
                    for x in selected
                )

                x=torch.full(
                    (len(selected),width),
                    tokenizer.pad_token_id,
                    dtype=torch.long
                )

                mask=torch.zeros_like(x)

                for i,row in enumerate(
                    selected
                ):

                    x[i,:len(row)]=(
                        torch.tensor(row)
                    )

                    mask[i,:len(row)]=1

                logits=model(x,mask)

                assert torch.isfinite(
                    logits
                ).all()

                margins.extend(
                    (
                        logits[:,1]
                        -logits[:,0]
                    ).numpy()
                )

                if start%256==0:

                    print(
                        f"CodeRanker seed={seed}: "
                        f"{start}/{len(ids)}",
                        flush=True
                    )

        pair=np.asarray(
            margins,dtype=np.float64
        ).reshape(-1,2)

        out[f"CodeRanker-{seed}"]=(
            pair[:,1]-pair[:,0]
        )

        del model

        print(
            f"[PASS] CodeRanker-{seed} "
            "external inference completed"
        )

    return out


def metrics(y,s):

    prediction=(s>0).astype(int)

    return {
        "pairs":len(y),
        "accuracy":float(
            accuracy_score(y,prediction)
        ),
        "tie_neutral_accuracy":float(
            np.where(
                s==0,
                0.5,
                prediction==y
            ).mean()
        ),
        "macro_f1":float(
            f1_score(
                y,prediction,
                labels=[0,1],
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc":(
            float(roc_auc_score(y,s))
            if len(np.unique(y))==2
            else None
        ),
        "ties":int((s==0).sum())
    }


def evaluate(records,references,scores):

    assert len(scores)==14

    assert [
        r["pair_id"] for r in records
    ]==[
        r["pair_id"] for r in references
    ]

    Y=np.asarray([
        r["label"] for r in references
    ])

    LANG=np.asarray([
        r["language"] for r in references
    ])

    COMP=np.asarray([
        r["component_id"]
        for r in references
    ])

    assert len(set(COMP))==164

    clean=np.asarray([
        not r["exact_development_code_overlap"]
        for r in references
    ])

    results={}

    print("\n===== EXTERNAL MATCHED-REPAIR RESULTS =====")

    print(
        f"{'Model':22s}"
        f"{'F1':>10s}"
        f"{'AUC':>10s}"
        f"{'Tie Acc':>10s}"
    )

    for name,s in scores.items():

        assert s.shape==(N,)
        assert np.isfinite(s).all()

        result=metrics(Y,s)

        result["by_language"]={
            l:metrics(
                Y[LANG==l],
                s[LANG==l]
            )
            for l in sorted(set(LANG))
        }

        result["exact_overlap_excluded"]=(
            metrics(Y[clean],s[clean])
            if clean.any()
            else None
        )

        results[name]=result

        write_rows(
            ROOT/"predictions"/f"{name}.jsonl",
            [
                {
                    **references[i],
                    "right_preference_score":
                        float(s[i]),
                    "prediction":
                        int(s[i]>0)
                }
                for i in range(N)
            ]
        )

        print(
            f"{name:22s}"
            f"{result['macro_f1']:10.4f}"
            f"{result['roc_auc']:10.4f}"
            f"{result['tie_neutral_accuracy']:10.4f}"
        )

    grouped={}

    print("\n===== SEED-AVERAGED RESULTS =====")

    for prefix in (
        "S-Frozen",
        "S-Learned",
        "CodeRanker"
    ):

        group=[
            r for name,r in results.items()
            if name.startswith(prefix+"-")
        ]

        grouped[prefix]={}

        for metric in (
            "macro_f1",
            "roc_auc",
            "tie_neutral_accuracy"
        ):

            x=np.asarray([
                r[metric]
                for r in group
            ])

            grouped[prefix][metric]={
                "mean":float(x.mean()),
                "sample_sd":float(x.std(ddof=1)),
                "values":x.tolist()
            }

        print(
            prefix,
            json.dumps(grouped[prefix])
        )

    print("\n===== EXTERNAL EDIT DISTANCE =====")

    distances=np.asarray([
        r["normalized_edit_distance"]
        for r in records
    ])

    bounds=[.01,.05,.10,.20,.50]

    names=[
        "[0,.01)",
        "[.01,.05)",
        "[.05,.10)",
        "[.10,.20)",
        "[.20,.50)",
        "[.50,1]"
    ]

    bins=np.searchsorted(
        bounds,distances,side="right"
    )

    edit_summary={}

    for i,name in enumerate(names):

        mask=bins==i

        n=int(mask.sum())

        edit_summary[name]={
            "pairs":n,
            "fraction":n/N
        }

        if n:

            edit_summary[name]["models"]={
                m:metrics(
                    Y[mask],s[mask]
                )
                for m,s in scores.items()
            }

        print(
            name,n,
            f"{100*n/N:.2f}%"
        )

    assert sum(
        v["pairs"]
        for v in edit_summary.values()
    )==N

    save(
        ROOT/"summary.json",
        {
            "dataset":REPO,
            "dataset_revision":REVISION,
            "external_pairs":N,
            "task_families":164,
            "methods":results,
            "seed_averages":grouped,
            "edit_distance":edit_summary,
            "near_repair_pairs_below_0_10":
                int((distances<.10).sum()),
            "exact_development_overlap_pairs":
                int((~clean).sum()),
            "new_training_runs":0,
            "new_gpu_inferences":0,
            "external_tests_executed":False,
            "pretraining_contamination_excluded":
                False,
            "codenet_held_out_test_evaluated":
                False,
            "external_development_evaluation":
                True
        }
    )

    print("[PASS] All 14 external method runs completed")
    print("[PASS] All 656 external pairs reconciled")
    print("[PASS] No GPU use")
    print("[PASS] No new model training")
    print("[PASS] CodeNet held-out partition untouched")


if __name__=="__main__":

    import torch

    torch.set_num_threads(12)

    llm_diagnostics()

    records,references=prepare()

    scores=lexical_scores(records)

    scores.update(
        scratch_scores(records)
    )

    scores.update(
        ranker_scores(records)
    )

    evaluate(
        records,references,scores
    )

    print("Output:",ROOT)

