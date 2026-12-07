"""Deterministic problem- and exact-code-disjoint evaluation."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rank(seed, *values):
    return sha(json.dumps(
        [seed, *values], separators=(',', ':')
    ).encode())


def read_rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def components(groups):

    parent = {
        r['problem_id']: r['problem_id']
        for r in groups
    }

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    owner = {}

    for r in groups:
        p = r['problem_id']
        for h in r['all_candidate_hashes']:
            union(p, owner.setdefault(h, p))

    return {
        p: find(p) for p in sorted(parent)
    }


def partition(vectors, n, seed):

    if len(vectors) < n:
        raise ValueError('Not enough components')

    totals = Counter()

    for v in vectors.values():
        totals.update(v)

    target = {
        k: max(v / n, 1.0)
        for k, v in totals.items()
    }

    loads = [Counter() for _ in range(n)]
    used = [0] * n

    order = sorted(vectors, key=lambda c: (
        -sum(
            (v / target[k]) ** 2
            for k, v in sorted(vectors[c].items())
        ),
        rank(seed, c),
        c
    ))

    result = {}

    for c in order:

        v = vectors[c]

        def cost(i):
            return sum(
                (2 * loads[i][k] * x + x*x)
                / target[k]**2
                for k, x in sorted(v.items())
            )

        i = min(
            range(n),
            key=lambda i: (
                cost(i), used[i],
                rank(seed, c, i), i
            )
        )

        result[c] = i
        loads[i].update(v)
        used[i] += 1

    assert all(used), used

    return result


def make_plan(groups, seed):

    comp = components(groups)
    vectors = defaultdict(Counter)

    for r in groups:

        v = vectors[comp[r['problem_id']]]
        lang = r['language']

        for cohort in r['cohorts']:
            v[(lang, cohort)] += 1

        if (
            'B_text_candidate' in r['cohorts']
            and max(
                r['max_code_tokens'],
                r['specification_tokens']
            ) <= 8192
        ):
            v[(lang, 'B_budget8192')] += 1

    outer = partition(vectors, 5, seed)

    inner = {
        i: partition(
            {
                c: v for c, v in vectors.items()
                if outer[c] != i
            },
            5, seed + i + 1
        )
        for i in range(5)
    }

    plan = {}

    for p, c in comp.items():

        roles = [
            'test' if outer[c] == i else
            'validation' if inner[i][c] == 0 else
            'train'
            for i in range(5)
        ]

        plan[p] = {
            'problem_id': p,
            'component_id': c,
            'outer_fold': outer[c],
            'roles': roles
        }

    return plan


def verify(groups, plan):

    owners = {}

    counts = [
        defaultdict(Counter) for _ in range(5)
    ]

    for r in groups:

        a = plan[r['problem_id']]
        roles = tuple(a['roles'])

        assert roles.count('test') == 1

        for h in r['all_candidate_hashes']:
            assert owners.setdefault(h, roles) == roles, h

        cohorts = list(r['cohorts'])

        if (
            'B_text_candidate' in cohorts
            and max(
                r['max_code_tokens'],
                r['specification_tokens']
            ) <= 8192
        ):
            cohorts.append('B_budget8192')

        for i, role in enumerate(roles):

            for c in cohorts:

                counts[i][c][role] += 5

                counts[i][
                    c + '/' + r['language']
                ][role] += 5

    return [
        {k: dict(v) for k, v in sorted(c.items())}
        for c in counts
    ]


def build(matched, output, seed):

    s = json.loads(
        (matched / 'summary.json').read_text()
    )

    for name, expected in s['file_hashes'].items():
        assert sha(
            (matched / name).read_bytes()
        ) == expected, name

    groups = list(
        read_rows(matched / 'matched_groups.jsonl')
    )

    lookup = {
        (r['problem_id'], r['language']):
            set(r['all_candidate_hashes'])
        for r in groups
    }

    assert (
        len(lookup) == len(groups)
        == s['group_counts']['A_all_complete']
    )

    assert all(len(h) == 10 for h in lookup.values())

    plan = make_plan(groups, seed)
    counts = verify(groups, plan)

    for k in (1, 2, 3, 5):

        slots = set()

        for r in read_rows(
            matched / f'pairs_k{k}.jsonl'
        ):

            key = (r['problem_id'], r['language'])

            assert {
                r['left_sha256'], r['right_sha256']
            } <= lookup[key]

            slot = (*key, r['slot'])

            assert slot not in slots
            assert 0 <= r['slot'] < 5

            slots.add(slot)

        assert (
            len(slots) == 5 * len(groups)
            == s['group_counts'][f'pairs_k{k}']
        )

    output.mkdir(parents=True, exist_ok=False)

    path = output / 'problem_splits.jsonl'

    with path.open('w', encoding='utf-8') as f:
        for p in sorted(plan):
            f.write(
                json.dumps(plan[p], sort_keys=True) + '\n'
            )

    sizes = Counter(
        r['component_id'] for r in plan.values()
    )

    report = {
        'split_seed': seed,
        'outer_folds': 5,
        'inner_validation_bins': 5,
        'problems': len(plan),
        'components': len(sizes),
        'largest_component_problems': max(sizes.values()),
        'matched_summary_sha256': sha(
            (matched / 'summary.json').read_bytes()
        ),
        'split_sha256': sha(path.read_bytes()),
        'per_fold_pair_counts': counts,
        'exact_hash_split_pass': True,
        'status': 'provisional_exact_hash_disjoint'
    }

    (output / 'summary.json').write_text(
        json.dumps(report, indent=2, sort_keys=True) + '\n'
    )

    print(json.dumps({
        k: v for k, v in report.items()
        if k != 'per_fold_pair_counts'
    }, indent=2))

    for i, c in enumerate(counts):

        print('Fold', i, {
            k: c[k] for k in (
                'A_all_complete',
                'B_text_candidate',
                'B_budget8192',
                'D_code_spec512'
            )
        })

    print('[PASS] All four pair manifests reconciled')
    print('[PASS] No exact-code hash crosses roles within any fold')
    print('[PASS] All problem IDs have one test fold')
    print('[PENDING] Near-duplicate and semantic eligibility checks')
    print('Output:', output)


def self_test():

    groups = []

    for i in range(30):

        groups.append({
            'problem_id': f'p{i:02}',
            'language': 'python',
            'cohorts': [
                'A_all_complete',
                'B_text_candidate',
                'D_code_spec512'
            ],
            'max_code_tokens': 10,
            'specification_tokens': 20,
            'all_candidate_hashes': [f'h{i}']
        })

    groups[1]['all_candidate_hashes'].append('h0')
    groups[2]['all_candidate_hashes'].append('h1')

    plan = make_plan(groups, 2026)

    assert plan == make_plan(
        list(reversed(groups)), 2026
    )

    assert plan['p00']['roles'] == plan['p02']['roles']

    verify(groups, plan)

    for i in range(5):
        assert {
            p['roles'][i] for p in plan.values()
        } == {'train', 'validation', 'test'}

    print('[PASS] Synthetic determinism, transitive overlap, and role checks')


if __name__ == '__main__':

    p = argparse.ArgumentParser()

    p.add_argument('--matched', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--self-test', action='store_true')

    a = p.parse_args()

    if a.self_test:
        self_test()
    else:
        if a.matched is None or a.output is None:
            p.error('--matched and --output required')

        build(a.matched, a.output, a.seed)
