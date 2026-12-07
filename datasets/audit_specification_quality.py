"""Build a deterministic specification-review queue without certifying semantics.

Reads a Phase 02 inventory; verifies text hashes and totals; writes a new output
folder. Does not edit original descriptions, execute code or approve any record.
Python 3.9+, standard library only.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stable_rank(pid, seed):
    return sha(f'{seed}:{pid}'.encode('utf-8'))


def audit(inventory, output, seed=2026, per_flag=10, unflagged_sample=50):
    summary_path = inventory / 'summary.json'
    source_path = inventory / 'specifications.jsonl'
    prior = json.loads(summary_path.read_text(encoding='utf-8'))
    rows = {}
    statuses, pairs, flags, flag_pairs = Counter(), Counter(), Counter(), Counter()
    groups = defaultdict(list)
    language_status = defaultdict(Counter)
    flagged = set()
    for line in source_path.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        pid = r['problem_id']
        if pid in rows:
            raise ValueError(f'Duplicate problem ID: {pid}')
        counts = r['pair_counts']
        if not counts or any(type(n) is not int or n <= 0 for n in counts.values()):
            raise ValueError(f'Invalid pair counts: {pid}')
        n = sum(counts.values())
        status = r['status']
        if status == 'candidate_text':
            if not r['text'] or sha(r['text'].encode('utf-8')) != r['text_sha256']:
                raise ValueError(f'Text hash mismatch: {pid}')
        statuses[status] += 1
        pairs[status] += n
        for lang, count in counts.items():
            language_status[lang][status] += count
        ff = sorted(set(r['flags']))
        if ff:
            flagged.add(pid)
            for f in ff:
                flags[f] += 1
                flag_pairs[f] += n
                if status == 'candidate_text':
                    groups[f].append(pid)
        elif status == 'candidate_text':
            groups['unflagged'].append(pid)
        rows[pid] = r
    if len(rows) != prior['total_problems'] or sum(pairs.values()) != prior['total_pairs']:
        raise ValueError('Inventory totals do not match summary')
    for status, n in statuses.items():
        if n != prior['problem_counts'].get(status) or pairs[status] != prior['pair_counts_by_status'].get(status):
            raise ValueError(f'Status totals differ: {status}')
    if flagged != set(prior['flagged_review_ids']):
        raise ValueError('Flagged IDs differ from summary')
    selected = defaultdict(list)
    for group, ids in sorted(groups.items()):
        cap = unflagged_sample if group == 'unflagged' else per_flag
        for pid in sorted(ids, key=lambda p: stable_rank(p, seed))[:cap]:
            selected[pid].append(group)
    output.mkdir(parents=True, exist_ok=False)
    fields = ['problem_id','status','flags','pairs','languages','sample_groups','text_sha256','description_sha256','review_decision','reviewer','evidence','notes']
    with (output / 'review_queue.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        # Selected samples first; all remaining records retained, not auto-approved.
        for pid in sorted(rows, key=lambda p: (p not in selected, p not in flagged, p)):
            r = rows[pid]
            w.writerow(dict(problem_id=pid, status=r['status'], flags=';'.join(r['flags']),
                pairs=sum(r['pair_counts'].values()), languages=';'.join(sorted(r['pair_counts'])),
                sample_groups=';'.join(selected.get(pid, [])), text_sha256=r['text_sha256'],
                description_sha256=r['description_sha256'], review_decision='', reviewer='', evidence='', notes=''))
    with (output / 'review_sample.jsonl').open('w', encoding='utf-8') as f:
        for pid in sorted(selected):
            f.write(json.dumps(dict(rows[pid], sample_groups=selected[pid]), ensure_ascii=False, sort_keys=True)+'\n')
    report = dict(inventory_sha256=sha(source_path.read_bytes()), summary_sha256=sha(summary_path.read_bytes()),
        problems=len(rows), pairs=sum(pairs.values()), status_problems=dict(statuses), status_pairs=dict(pairs),
        flag_problem_counts=dict(flags), flag_pair_counts=dict(flag_pairs),
        flagged_problems=len(flagged), flagged_pairs=sum(sum(rows[p]['pair_counts'].values()) for p in flagged),
        language_status={k:dict(v) for k,v in sorted(language_status.items())},
        sampling=dict(seed=seed, per_flag=per_flag, unflagged_sample=unflagged_sample, distinct_selected=len(selected),
                      selected_by_group={g:sum(g in ss for ss in selected.values()) for g in sorted(groups)}),
        sample_preview_ids={g:sorted((p for p in selected if g in selected[p]), key=lambda p:stable_rank(p,seed))[:2] for g in sorted(groups)},
        semantic_validation='pending', auto_approved=0,
        note='Flag counts may overlap. Missing descriptions remain unresolved. Sample is diagnostic, not a certification.')
    (output/'summary.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--per-flag', type=int, default=10)
    p.add_argument('--unflagged-sample', type=int, default=50)
    a = p.parse_args()
    if min(a.per_flag, a.unflagged_sample) < 0:
        p.error('Sample counts must be nonnegative')
    audit(**vars(a))

if __name__ == '__main__':
    main()
