"""Inventory CodeNet descriptions and sample I/O; never execute submissions.

Text extraction is a candidate representation, not a semantic-completeness check.
Original inputs remain read-only. Recovered HTML is saved in the output directory.
"""
import argparse
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path

BLOCKS = set('p div section article h1 h2 h3 h4 h5 h6 li ul ol br tr table blockquote pre hr'.split())
SKIP = {'head', 'script', 'style', 'noscript', 'template'}

class DescriptionParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = []
        self.pre = 0
        self.flags = set()
        self.media = []
        self.math_stack = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.hidden.append(tag)
        if self.hidden:
            return
        if tag in {'img', 'svg', 'math', 'iframe', 'object'}:
            self.flags.add('nontext_' + tag)
        if tag in {'img', 'object', 'svg', 'math', 'iframe'}:
            a = dict(attrs)
            self.media.append({'tag': tag, 'reference': a.get('src') or a.get('data'),
                               'alt': a.get('alt')})
            self.parts.append(' [MEDIA:' + tag + ':' + str(len(self.media)) + '] ')
            if tag == 'img' and a.get('alt'):
                self.parts.append(' ' + a['alt'] + ' ')
        if tag in {'sup', 'sub'}:
            self.flags.add('math_' + tag)
            self.math_stack.append(tag)
            self.parts.append('^{' if tag == 'sup' else '_{')
        if tag in BLOCKS:
            self.parts.append('\n')
        if tag in {'td', 'th'}:
            self.parts.append('\t')
        if tag == 'pre':
            self.pre += 1

    def handle_endtag(self, tag):
        if self.hidden:
            if self.hidden[-1] == tag:
                self.hidden.pop()
            return
        if tag in {'sup', 'sub'}:
            if self.math_stack and self.math_stack[-1] == tag:
                self.math_stack.pop()
                self.parts.append('}')
            else:
                self.flags.add('math_unbalanced_review')
        if tag == 'pre':
            self.pre = max(0, self.pre - 1)
        if tag in BLOCKS:
            self.parts.append('\n')

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data if self.pre else re.sub(r'\s+', ' ', data))

    def result(self):
        if self.math_stack:
            self.flags.add('math_unbalanced_review')
        return ''.join(self.parts).strip(), sorted(self.flags)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def recover(archive, missing, target):
    """Read only expected regular members; do not extract archive paths."""
    recovered, duplicates = {}, set()
    if not missing or archive is None:
        return recovered, duplicates
    target.mkdir()
    prefix = 'Project_CodeNet/problem_descriptions/'
    with tarfile.open(archive, mode='r|*') as tar:
        for member in tar:
            name = member.name.removeprefix('./')
            if not name.startswith(prefix):
                continue
            pid = name[len(prefix):].removesuffix('.html')
            if pid not in missing or name != prefix + pid + '.html' or not member.isfile():
                continue
            if pid in recovered:
                duplicates.add(pid)
                continue
            if member.size == 0 or member.size > 8 * 1024 * 1024:
                continue
            with tar.extractfile(member) as f:
                raw = f.read()
            path = target / (pid + '.html')
            path.write_bytes(raw)
            recovered[pid] = path
            print('Recovered archive description:', pid, flush=True)
    return recovered, duplicates


def build(manifests, descriptions, samples, provenance, archive, output):
    prior = json.loads(provenance.read_text(encoding='utf-8'))
    if not prior.get('provenance_pass'):
        raise ValueError('A passing provenance report is required')
    counts = defaultdict(Counter)
    for f in sorted(manifests.glob('pairs_codenet_*.json')):
        lang = f.stem.removeprefix('pairs_codenet_')
        for row in json.loads(f.read_text(encoding='utf-8')):
            pid = row['problem_id']
            if not re.fullmatch(r'p\d{5}', pid):
                raise ValueError('Unexpected problem ID: ' + str(pid))
            counts[pid][lang] += 1
    by_language = Counter()
    for c in counts.values():
        by_language.update(c)
    if dict(by_language) != prior['pair_counts'] or len(counts) != prior['unique_problems']:
        raise ValueError('Manifest counts differ from provenance report')
    output.mkdir(parents=True, exist_ok=False)
    missing = {pid for pid in counts if not (descriptions / (pid + '.html')).is_file()
               or (descriptions / (pid + '.html')).stat().st_size == 0}
    print(f'{len(missing)} missing local descriptions; checking archive if supplied.', flush=True)
    recovered, ambiguous = recover(archive, missing, output / 'recovered_html')
    stats, pair_stats = Counter(), Counter()
    unresolved, review = [], []
    with (output / 'specifications.jsonl').open('w', encoding='utf-8') as handle:
        for pid, languages in sorted(counts.items()):
            n = sum(languages.values())
            local = descriptions / (pid + '.html')
            path = recovered.get(pid, local)
            origin = 'archive' if pid in recovered else 'local'
            record = {'problem_id': pid, 'pair_counts': dict(sorted(languages.items())),
                      'description_origin': None, 'description_sha256': None,
                      'text': None, 'text_sha256': None, 'flags': [], 'media': [],
                      'contains_japanese_kana': None, 'sample_io': {}}
            status = 'missing'
            if pid in ambiguous:
                status = 'ambiguous_archive_member'
            elif path.is_file() and path.stat().st_size:
                raw = path.read_bytes()
                record.update(description_origin=origin, description_sha256=sha(raw))
                try:
                    parser = DescriptionParser()
                    parser.feed(raw.decode('utf-8-sig', errors='strict'))
                    parser.close()
                    candidate, flags = parser.result()
                    record['flags'] = flags
                    record['media'] = parser.media
                    record['contains_japanese_kana'] = bool(re.search(r'[\u3040-\u30ff]', candidate))
                    if candidate:
                        record['text'] = candidate
                        record['text_sha256'] = sha(candidate.encode('utf-8'))
                        status = 'candidate_text'
                        if len(candidate) < 100:
                            record['flags'].append('short_text_review')
                    else:
                        status = 'empty_extracted_text'
                except (UnicodeError, ValueError) as exc:
                    status = 'parse_failure'
                    record['flags'].append(type(exc).__name__)
            record['status'] = status
            if status != 'candidate_text':
                unresolved.append(pid)
            if record['flags']:
                review.append(pid)
            for name in ('input.txt', 'output.txt'):
                path = samples / pid / name
                if path.is_file():
                    raw = path.read_bytes()
                    record['sample_io'][name] = {'sha256': sha(raw), 'bytes': len(raw)}
                else:
                    record['sample_io'][name] = None
            has_io = all(v is not None for v in record['sample_io'].values())
            record['sample_io_files_present'] = has_io
            stats[status] += 1
            pair_stats[status] += n
            if has_io:
                stats['sample_io_files_present'] += 1
                pair_stats['sample_io_files_present'] += n
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
    report = dict(total_problems=len(counts), total_pairs=sum(by_language.values()),
                  problem_counts=dict(stats), pair_counts_by_status=dict(pair_stats),
                  archive_recovered_count=len(recovered), ambiguous_archive_ids=sorted(ambiguous),
                  unresolved_description_ids=unresolved, flagged_review_ids=review,
                  extractor_version='2.0.0',
                  extractor_sha256=sha(Path(__file__).read_bytes()),
                  text_policy='UTF-8 HTML; explicit ^{...} and _{...}; media markers and references, no image content; semantic review pending',
                  io_policy='File presence and byte hashes only; test validity not certified',
                  provenance_report_sha256=sha(provenance.read_bytes()))
    (output / 'summary.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if not k.endswith('_ids')}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('manifests', 'descriptions', 'samples', 'provenance', 'output'):
        p.add_argument('--' + key, required=True, type=Path)
    p.add_argument('--archive', type=Path)
    build(**vars(p.parse_args()))

if __name__ == '__main__':
    main()
