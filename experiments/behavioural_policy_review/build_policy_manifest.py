import tarfile,json,re,hashlib,collections,csv,io,pathlib
import sys

P=pathlib.Path(sys.argv[1])
O=pathlib.Path(sys.argv[2])
O.mkdir(parents=True,exist_ok=True)

sha=lambda b:hashlib.sha256(b).hexdigest()

with tarfile.open(P) as t:
    d={m.name:t.extractfile(m).read()
       for m in t.getmembers() if m.isfile()}

root='sample_policy_review/'

original=list(csv.DictReader(
    io.StringIO(d[root+'review_decisions.tsv'].decode()),
    delimiter='\t'
))

assert len(original)==1772
assert len({r['problem_id'] for r in original})==1772

header=re.compile(
    r'^\s*(?:(?P<in>sample\s+input|入力例)\s*|'
    r'(?P<out>sample\s+output(?:\s+for\s+input)?|'
    r'output\s+for\s+(?:the\s+)?sample\s+input|出力例)\s*)'
    r'(?P<num>\d*)\s*[:：]?\s*$',
    re.I
)

patterns={
 'alternative_or_constructive':
 r'any\s+(?:valid|correct|possible|one|order|solution|answer|such|of\s+the)|'
 r'(?:multiple|several|more than one)\s+(?:valid\s+|correct\s+|possible\s+)?(?:answers?|solutions?|outputs?)|'
 r'(?:print|output|choose|select)\s+any\b|'
 r'(?:arbitrary|freely)\b|\bconstruct\b|'
 r'(?:one of|either of)\s+(?:the\s+)?(?:solutions|answers|valid)|'
 r'複数.{0,40}(?:出力|正解|答え|解)|'
 r'(?:どれか|いずれか|任意|どのような|自由に).{0,40}(?:出力|正解|答え|選)|'
 r'(?:出力|正解|答え).{0,40}(?:どれか|いずれか|任意|どれでも|複数)|'
 r'一つを出力|1\s*つを出力|ひとつを出力',

 'numerical_or_rounding':
 r'absolute\s+(?:or\s+relative\s+)?error|'
 r'relative\s+(?:or\s+absolute\s+)?error|'
 r'floating[ -]point|decimal\s+(?:places?|digits?)|'
 r'places?\s+of\s+decimals?|round(?:ing|ed|\s+off)|'
 r'precision|tolerance|絶対誤差|相対誤差|小数点|小数第|'
 r'誤差.{0,30}(?:以下|以内|許容)|四捨五入|有効数字',

 'format_or_checker':
 r'special\s+judge|custom\s+checker|output\s+checker|'
 r'interactive\s+problem|flush\s+(?:your|the)\s+output|'
 r'case[ -]sensitive|blank\s+line|leading\s+zero|'
 r'trailing\s+space|exactly\s+one\s+space|'
 r'大文字.{0,20}小文字|空行|末尾.{0,20}空白|'
 r'先頭.{0,20}ゼロ|インタラクティブ|特殊ジャッジ'
}

rows=[]
decisions=[]
cnt=collections.Counter()

for old in sorted(original,key=lambda x:x['problem_id']):

    pid=old['problem_id']
    prefix=root+pid+'/'

    meta=json.loads(d[prefix+'metadata.json'])
    text=d[prefix+'description.txt'].decode('utf-8')
    inp=d[prefix+'input.txt']
    exp=d[prefix+'expected.txt']

    assert meta['problem_id']==pid
    assert sha(inp)==meta['input_sha256']
    assert sha(exp)==meta['expected_sha256']
    assert meta['review_status']=='pending'

    lines=text.splitlines()
    heads=[]

    for n,line in enumerate(lines):
        m=header.fullmatch(line)
        if m:
            heads.append((
                n,
                'input' if m['in'] else 'output',
                m['num']
            ))

    aligned=[]
    it=inp.decode('utf-8').split()
    et=exp.decode('utf-8').split()

    for j,(n,kind,num) in enumerate(heads[:-1]):

        m,kind2,num2=heads[j+1]

        if kind!='input' or kind2!='output':
            continue

        if num and num2 and num!=num2:
            continue

        end=heads[j+2][0] if j+2<len(heads) else len(lines)

        ib='\n'.join(lines[n+1:m]).split()
        ob='\n'.join(lines[m+1:end]).split()

        if ib==it and et and ob[:len(et)]==et:

            aligned.append({
                'input_heading_line':n+1,
                'output_heading_line':m+1,
                'sample_number':num or num2 or 'unspecified'
            })

    flags=set(meta['automatic_flags'])
    signals={}

    for name,pat in patterns.items():

        m=re.search(pat,text,re.I)

        if m:
            flags.add(name)
            signals[name]=text[
                max(0,m.start()-60):m.end()+80
            ].replace('\n',' ')

    if not aligned:
        flags.add('sample_pair_not_confirmed')

    if not text.strip() or not meta['description_sha256']:
        flags.add('description_unavailable')

    if pid in ('p01520','p03188','p03776'):

        rule={
            'p01520':'sample_hourglass',
            'p03188':'sample_grid_coloring',
            'p03776':'sample_mixed_float_count'
        }[pid]

        state='source_reviewed_sample_rule'

        note={
            'p01520':
            'Output section and sample explanation explicitly allow index 1 or 2.',

            'p03188':
            'Output section defines n, colors, full color use and equal neighbor-count vectors for each color.',

            'p03776':
            'Output section allows absolute or relative error <=1e-6 for first value; second is exact integer count.'
        }[pid]

        assert aligned

    elif flags:

        rule='abstain'
        state='needs_semantic_review'
        note='Conservative hold: automated signal or paired-sample alignment unresolved.'

    else:

        rule='token_reference_proxy'
        state='automated_screen_only'
        note='Paired sample text aligned, no detected risk signal; not judge-verified or human-approved.'

    r={
        'problem_id':pid,
        'review_status':state,
        'comparison_policy':rule,
        'automatic_flags':';'.join(sorted(flags)),
        'paired_sample_alignment':bool(aligned),
        'sample_input_sha256':sha(inp),
        'sample_expected_sha256':sha(exp),
        'description_text_sha256':sha(d[prefix+'description.txt']),
        'original_description_sha256':meta['description_sha256'],
        'absolute_tolerance':'1e-6' if pid=='p03776' else '',
        'relative_tolerance':'1e-6' if pid=='p03776' else '',
        'review_notes':note
    }

    rows.append(r)

    decisions.append({
        **r,
        'sample_heading_evidence':aligned,
        'signal_contexts':signals
    })

    cnt[state]+=1
    cnt['paired_sample_alignment']+=bool(aligned)
    cnt['japanese_text']+=bool(
        re.search('[\u3040-\u30ff]',text)
    )

    if not meta['automatic_flags'] and flags:
        cnt['previously_unflagged_now_flagged']+=1

    for flag in flags:
        cnt['flag:'+flag]+=1

with (O/'policy_manifest.tsv').open(
    'w',newline='',encoding='utf-8'
) as f:

    w=csv.DictWriter(
        f,fieldnames=list(rows[0]),delimiter='\t'
    )
    w.writeheader()
    w.writerows(rows)

(O/'policy_evidence.jsonl').write_text(
    ''.join(
        json.dumps(r,ensure_ascii=False)+'\n'
        for r in decisions
    ),
    encoding='utf-8'
)

report={
    'archive_sha256':sha(P.read_bytes()),
    'problems':len(rows),
    'sample_input_and_expected_hashes_verified':len(rows),
    'counts':dict(cnt),
    'human_approved':0,
    'official_judge_verified':0,
    'scope':'Automated conservative screening plus three source-reviewed sample-specific policies. Not a completed independent human or official-judge audit.',
    'manifest_sha256':sha(
        (O/'policy_manifest.tsv').read_bytes()
    )
}

(O/'review_summary.json').write_text(
    json.dumps(report,indent=2)+'\n'
)

assert cnt['automated_screen_only']==1417
assert cnt['needs_semantic_review']==352
assert cnt['source_reviewed_sample_rule']==3

print(json.dumps(report,indent=2))

print("[PASS] All 1772 sample policies reconstructed")
