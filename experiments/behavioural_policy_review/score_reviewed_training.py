#!/usr/bin/env python3
"""Training-only reference matching sensitivity analysis."""

import argparse
import base64
import csv
import hashlib
import json
import re

from collections import Counter, defaultdict
from decimal import Decimal, DecimalException
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(p):

    h=hashlib.sha256()

    with p.open('rb') as f:

        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)

    return h.hexdigest()


def load(p):
    return json.loads(p.read_text())


def rows(p):

    with p.open('rb') as f:

        for line in f:
            yield json.loads(line)


def integer(token):

    if len(token)>30 or not re.fullmatch(
        rb'[+-]?[0-9]+',token
    ):
        raise ValueError('not integer')

    return int(token)


def sample_rule(policy,observed,expected,inp):

    tokens=observed.split()

    if policy=='abstain':
        return None

    if policy=='token_reference_proxy':
        return tokens==expected.split()

    try:

        if policy=='sample_hourglass':

            assert inp.split()==[
                b'2',b'10',b'2',b'3',b'4'
            ]

            assert expected.split()==[b'2']

            return (
                len(tokens)==1
                and integer(tokens[0]) in (1,2)
            )

        if policy=='sample_grid_coloring':

            assert inp.split()==[b'2']

            assert expected.split()==[
                b'3',b'1',b'1',b'1',
                b'1',b'1',b'1',
                b'2',b'2',b'2'
            ]

            if not tokens:
                return False

            n=integer(tokens[0])
            k=2

            if not 1<=n<=500:
                return False

            if len(tokens)!=1+n*n:
                return False

            lines=observed.strip().splitlines()

            if (
                len(lines)!=n+1
                or len(lines[0].split())!=1
                or any(
                    len(l.split())!=n
                    for l in lines[1:]
                )
            ):
                return False

            a=[integer(x) for x in tokens[1:]]

            if set(a)!=set(range(1,k+1)):
                return False

            signature={}

            for r in range(n):

                for c in range(n):

                    color=a[r*n+c]

                    neighbors=[
                        a[((r-1)%n)*n+c],
                        a[((r+1)%n)*n+c],
                        a[r*n+(c-1)%n],
                        a[r*n+(c+1)%n]
                    ]

                    counts=tuple(
                        neighbors.count(x)
                        for x in range(1,k+1)
                    )

                    if (
                        color in signature
                        and signature[color]!=counts
                    ):
                        return False

                    signature[color]=counts

            return True

        if policy=='sample_mixed_float_count':

            assert inp.split()==[
                b'5',b'2',b'2',b'1',
                b'2',b'3',b'4',b'5'
            ]

            assert expected.split()==[
                b'4.500000',b'1'
            ]

            if len(tokens)!=2 or len(tokens[0])>100:
                return False

            lines=observed.strip().splitlines()

            if (
                len(lines)!=2
                or any(
                    len(l.split())!=1
                    for l in lines
                )
            ):
                return False

            if not re.fullmatch(
                rb'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,4})?',
                tokens[0]
            ):
                return False

            x=Decimal(tokens[0].decode('ascii'))
            y=Decimal('4.500000')
            tol=Decimal('0.000001')

            return (
                x.is_finite()
                and abs(x-y)<=max(tol,tol*abs(y))
                and integer(tokens[1])==1
            )

    except (ValueError,DecimalException,UnicodeError):
        return False

    raise ValueError('Unknown policy: '+policy)


def classify(a,b,label):

    if a is None or b is None:
        return 'abstain',None

    if a==b:
        return (
            'both_match' if a else 'neither_matches'
        ),None

    pred=int(b)

    return (
        'agreement' if pred==label else 'contradiction'
    ),pred


def main():

    ap=argparse.ArgumentParser()

    ap.add_argument(
        '--full',type=Path,required=True
    )

    ap.add_argument(
        '--out',type=Path,required=True
    )

    ap.add_argument(
        '--policy-dir',type=Path,
        default=Path(__file__).resolve().parent
    )

    args=ap.parse_args()

    full=args.full
    out=args.out
    pol=args.policy_dir

    out.mkdir(parents=True,exist_ok=False)

    prep=load(full/'preparation.json')
    summary=load(full/'execution_summary.json')
    review=load(pol/'review_summary.json')

    assert summary['verified_programs']==60355
    assert summary['verified_batches']==51
    assert not summary['test_evaluated']

    assert file_sha(
        pol/'policy_manifest.tsv'
    )==review['manifest_sha256']

    with (pol/'policy_manifest.tsv').open(
        newline='',encoding='utf-8'
    ) as f:

        policies={
            r['problem_id']:r
            for r in csv.DictReader(f,delimiter='\t')
        }

    assert len(policies)==1772

    inventory=(
        full.parent
        /'execution_feasibility_20261205_233307'
        /'sample_inventory.json'
    )

    assert file_sha(inventory)==(
        prep['sample_inventory_sha256']
    )

    samples=load(inventory)

    reference=(
        full/'private_reference/references.jsonl'
    )

    assert file_sha(reference)==prep['reference_sha256']

    refs=list(rows(reference))

    train=[
        r for r in refs
        if r['role']=='train'
    ]

    assert Counter(r['role'] for r in refs)=={
        'train':24895,'validation':6250
    }

    assert set(policies)=={
        r['problem_id'] for r in refs
        if r['sample_available']
    }

    inputs={}
    expecteds={}

    print("===== VERIFY SAMPLE POLICIES =====")

    for pid,p in policies.items():

        s=samples[pid]

        assert s['input']['sha256']==(
            p['sample_input_sha256']
        )

        assert s['expected_output']['sha256']==(
            p['sample_expected_sha256']
        )

        inp=Path(s['input']['path']).read_bytes()

        exp=(
            full/'private_reference'
            /f'{pid}.expected.txt'
        ).read_bytes()

        assert digest(inp)==p['sample_input_sha256']
        assert digest(exp)==p['sample_expected_sha256']

        inputs[pid]=inp
        expecteds[pid]=exp

    print("[PASS] All 1772 sample policies verified")

    wanted={
        p['program_id']:(r['problem_id'],r['language'])
        for r in train
        for p in r['programs']
        if p['execution_eligible']
    }

    all_ids={
        p['program_id']
        for r in refs
        for p in r['programs']
        if p['execution_eligible']
    }

    assert len(all_ids)==60355

    seen=set()
    scores={}
    statuses=Counter()
    infra=[]

    print("===== PROCESS VERIFIED EXECUTION RECORDS =====")

    for item in prep['batch_inventory']:

        b=(
            full/'batches'
            /f"batch_{item['batch']:03d}"
        )

        m=load(b/'batch.json')
        v=load(b/'verification.json')
        p=b/'results.jsonl'

        assert file_sha(p)==v['results_sha256']

        assert v['record_checksums_verified']

        assert m['bundle_sha256']==(
            item['bundle_sha256']
        )==v['bundle_sha256']

        local=set()

        for r in rows(p):

            claimed=r.pop('record_sha256')

            assert digest(json.dumps(
                r,
                sort_keys=True,
                separators=(',',':')
            ).encode())==claimed

            if r['type']!='result':
                continue

            pid=r['program_id']

            assert pid in m['programs']
            assert r['language']==m['programs'][pid]
            assert pid not in seen

            seen.add(pid)
            local.add(pid)

            statuses[r['status']]+=1

            # Validation records are not scored.

            if pid not in wanted:
                continue

            problem,lang=wanted[pid]

            assert lang==r['language']

            status=r['status']
            raw=restricted=None

            if status=='infrastructure_error':

                infra.append({
                    'program_id':pid,
                    'problem_id':problem,
                    'batch':item['batch'],
                    'status':status,
                    'error':r.get('error','')
                })

            if status=='executed':

                e=r['execution']

                assert e['exit_code']==0
                assert e['termination']=='completed'

                obs=base64.b64decode(
                    e['stdout_base64'],
                    validate=True
                )

                assert len(obs)<=65536

                exp=expecteds[problem]

                raw=obs.split()==exp.split()

                restricted=sample_rule(
                    policies[problem]['comparison_policy'],
                    obs,
                    exp,
                    inputs[problem]
                )

            scores[pid]=(status,raw,restricted)

        assert local==set(m['programs'])

        if (item['batch']+1)%10==0:

            print(
                f"Verified {item['batch']+1}/51 batches",
                flush=True
            )

    assert seen==all_ids
    assert set(scores)==set(wanted)

    assert dict(statuses)==(
        summary['execution_statuses']
    )

    print("[PASS] All 60355 records verified")

    totals=defaultdict(Counter)

    langcounts=defaultdict(
        lambda:defaultdict(Counter)
    )

    policy_counts=Counter()
    cases=[]

    with (
        out/'training_policy_predictions.jsonl'
    ).open('w') as f:

        for r in train:

            pid=r['problem_id']

            policy=(
                policies[pid]['comparison_policy']
                if r['sample_available']
                else 'missing_sample'
            )

            policy_counts[policy]+=1

            side={}

            for p in r['programs']:

                side[p['side']]=(
                    scores[p['program_id']]
                    if p['execution_eligible']
                    else (p['runtime_policy'],None,None)
                )

            result={
                'pair_id':r['pair_id'],
                'problem_id':pid,
                'component_id':r['component_id'],
                'language':r['language'],
                'role':'train',
                'label':r['label'],
                'policy':policy,
                'statuses':{
                    k:v[0] for k,v in side.items()
                }
            }

            for i,name in (
                (1,'unrestricted_token_proxy'),
                (2,'restricted_sample_proxy')
            ):

                cat,pred=classify(
                    side['left'][i],
                    side['right'][i],
                    r['label']
                )

                totals[name][cat]+=1

                langcounts[name][r['language']][cat]+=1

                result[name]={
                    'outcome':cat,
                    'prediction':pred
                }

            if result[
                'restricted_sample_proxy'
            ]['outcome']=='contradiction':

                cases.append({
                    'pair_id':r['pair_id'],
                    'problem_id':pid,
                    'policy':policy,
                    'language':r['language']
                })

            f.write(
                json.dumps(result,sort_keys=True)+'\n'
            )

    def metrics(c):

        n=sum(c.values())

        resolved=(
            c['agreement']+c['contradiction']
        )

        assert n==24895

        return {
            'counts':dict(c),
            'coverage':resolved/n,
            'conditional_agreement':
                c['agreement']/resolved
                if resolved else None,
            'correct_resolution':c['agreement']/n
        }

    report={
        'training_pairs':len(train),
        'policy_manifest_sha256':
            review['manifest_sha256'],
        'policies_by_pair':dict(policy_counts),
        'comparisons':{
            k:metrics(v) for k,v in totals.items()
        },
        'by_language':{
            k:{
                l:dict(c) for l,c in v.items()
            }
            for k,v in langcounts.items()
        },
        'training_infrastructure_errors':infra,
        'remaining_contradictions':len(cases),
        'official_judge_verified':False,
        'human_review_complete':False,
        'validation_scored':False,
        'test_evaluated':False
    }

    (out/'summary.json').write_text(
        json.dumps(report,indent=2)+'\n'
    )

    (out/'remaining_contradictions.json').write_text(
        json.dumps(cases,indent=2)+'\n'
    )

    print("\n===== POLICY-AWARE TRAINING RESULTS =====")

    print(json.dumps(report,indent=2))

    print("[PASS] All 24895 training pairs reconciled")
    print("[PASS] No additional program execution")
    print("[PASS] No validation scoring")
    print("[PASS] No held-out test evaluation")
    print("Output:",out)


if __name__=='__main__':
    main()
