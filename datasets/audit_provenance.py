"""Audit CodeNet pair provenance without modifying any source data."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def digest(text):
    return hashlib.sha256(text.strip().encode('utf-8')).hexdigest()


def audit(manifests, metadata, sources, descriptions, samples, output):
    expected = {'c': 11028, 'cpp': 17890, 'java': 12010,
                'javascript': 4958, 'python': 10386, 'ruby': 8002}
    wanted = defaultdict(set)
    pair_counts = Counter()
    counts = {}
    errors = Counter()
    pair_ids = set()
    files = sorted(manifests.glob('pairs_codenet_*.json'))
    if not files:
        raise ValueError('No CodeNet manifests found')
    for f in files:
        lang = f.stem.removeprefix('pairs_codenet_')
        rows = json.loads(f.read_text(encoding='utf-8'))
        counts[lang] = len(rows)
        for r in rows:
            pid = r['problem_id']
            pair_counts[pid] += 1
            if r['pair_id'] in pair_ids:
                errors['duplicate_pair_id'] += 1
            pair_ids.add(r['pair_id'])
            for id_key, code_key, verdict in [
                ('correct_sub_id', 'correct_code', 'Accepted'),
                ('buggy_sub_id', 'buggy_code', 'Wrong Answer')
            ]:
                wanted[pid].add((r[id_key], verdict, digest(r[code_key]), lang))
        del rows
    if counts != expected:
        errors['legacy_count_mismatch'] += 1
    stats = Counter()
    spec_missing = []
    sample_missing = []
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'submission_audit.jsonl').open('w', encoding='utf-8') as evidence:
        for i, (pid, entries) in enumerate(sorted(wanted.items()), 1):
            spec = descriptions / (pid + '.html')
            if spec.is_file() and spec.stat().st_size > 0:
                stats['description_problems'] += 1
                stats['description_pairs'] += pair_counts[pid]
            else:
                spec_missing.append(pid)
            if all((samples / pid / name).is_file() for name in ('input.txt', 'output.txt')):
                stats['sample_io_problems'] += 1
                stats['sample_io_pairs'] += pair_counts[pid]
            else:
                sample_missing.append(pid)
            found = defaultdict(list)
            path = metadata / (pid + '.csv')
            ids = {e[0] for e in entries}
            if path.is_file():
                with path.open(encoding='utf-8-sig', newline='') as handle:
                    for row in csv.DictReader(handle):
                        if row.get('submission_id') in ids:
                            found[row['submission_id']].append(row)
            for sid, verdict, code_hash, lang in sorted(entries):
                stats['submission_records'] += 1
                issues = []
                rows = found.get(sid, [])
                actual_hash = None
                actual_verdict = None
                source = None
                if not path.is_file():
                    issues.append('missing_metadata_file')
                elif len(rows) != 1:
                    issues.append('missing_submission' if not rows else 'ambiguous_submission')
                else:
                    row = rows[0]
                    actual_verdict = row.get('status', '').strip()
                    if actual_verdict != verdict:
                        issues.append('verdict_mismatch')
                    raw_lang = row.get('language', '').strip()
                    normalized = raw_lang.lower().replace('+', 'p').replace('#', 'sharp')
                    if normalized != lang:
                        issues.append('language_mismatch')
                    ext = row.get('filename_ext', '').strip()
                    source = sources / pid / raw_lang / (sid + '.' + ext)
                    if not source.is_file():
                        issues.append('missing_source')
                    else:
                        actual_hash = digest(source.read_text(encoding='utf-8', errors='ignore'))
                        if actual_hash != code_hash:
                            issues.append('source_hash_mismatch')
                errors.update(issues)
                stats['verified_records' if not issues else 'failed_records'] += 1
                record = dict(problem_id=pid, submission_id=sid, language=lang,
                              expected_verdict=verdict, actual_verdict=actual_verdict,
                              expected_hash=code_hash, actual_hash=actual_hash,
                              source_path=str(source.relative_to(sources)) if source else None,
                              issues=issues)
                evidence.write(json.dumps(record, sort_keys=True) + '\n')
            if i % 250 == 0:
                print(f'Checked {i}/{len(wanted)} problems', flush=True)
    report = dict(pair_counts=counts, total_pairs=sum(counts.values()),
                  unique_problems=len(wanted), stats=dict(stats), errors=dict(errors),
                  missing_description_ids=spec_missing, missing_sample_io_ids=sample_missing,
                  hash_policy='SHA-256 of stripped UTF-8 decoded source; invalid bytes ignored',
                  provenance_pass=not errors)
    (output / 'summary.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in report.items() if not k.startswith('missing_')}, indent=2))
    return 0 if report['provenance_pass'] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'metadata', 'sources', 'descriptions', 'samples', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    return audit(**vars(p.parse_args()))


if __name__ == '__main__':
    raise SystemExit(main())
