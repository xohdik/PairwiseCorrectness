"""Read-only cross-check of the two December 3 lexical review outputs."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

AUDIT=Path(os.environ.get("PAIRWISE_AUDIT_ROOT",str(Path.cwd()/"audit"))).expanduser()
ISSUES=AUDIT/"normalized_overlap_20261203_195840/lexical_issues.jsonl"
GROUPS=AUDIT/"clone_controlled_splits_20261203_220928/lexical_review_groups.json"

def check(ok,why):
    if not ok:
        raise ValueError(why)

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--issues",type=Path,default=ISSUES)
    p.add_argument("--groups",type=Path,default=GROUPS)
    args=p.parse_args()
    issues,groups=args.issues,args.groups
    for f in (issues,groups):
        print("Reading",f)
        if not f.is_file():
            for hit in sorted(AUDIT.glob("*/"+f.name)):
                print("Possible file (not automatically substituted):",hit)
            raise FileNotFoundError(str(f))
    keys=set()
    ids=set()
    counts=Counter()
    records=0
    with issues.open(encoding="utf-8") as stream:
        for line_no,line in enumerate(stream,1):
            if not line.strip():
                continue
            r=json.loads(line)
            n,e,complete=r["lexical_tokens"],r["lexer_errors"],r["complete_lexing"]
            check(type(n) is int and type(e) is int and n>=0 and e>=0 and type(complete) is bool,
                  "Invalid flags on line "+str(line_no))
            key=(r["problem_id"],r["language"])
            check(all(isinstance(x,str) and x for x in key),"Invalid key")
            reasons=(not complete,e>0,n==0)
            check(any(reasons),"Unflagged issue on line "+str(line_no))
            for cause,flag in zip(("incomplete","lexer_error","zero_tokens"),reasons):
                counts[cause]+=int(flag)
            uid=key+(r["submission_id"],)
            check(uid not in ids,"Duplicate submission on line "+str(line_no))
            ids.add(uid)
            keys.add(key)
            records+=1
    raw=load(groups)
    check(isinstance(raw,list) and all(isinstance(x,list) and len(x)==2 and
          all(isinstance(y,str) and y for y in x) for x in raw),"Unexpected group file format")
    saved=set(map(tuple,raw))
    print("Flagged records:",records)
    print("Reason counts (may overlap):",dict(counts))
    print("Unique problem-language groups from issues:",len(keys))
    print("Saved entries / unique groups:",len(raw),"/",len(saved))
    print("Issue groups missing from list:",len(keys-saved))
    print("Extra groups in list:",len(saved-keys))
    check(len(raw)==len(saved),"Duplicate saved groups")
    check(keys==saved,"Group membership mismatch")
    check((records,len(keys))==(129,99),"Counts differ from the reported 129 and 99")
    for f in (issues,groups):
        summary=f.parent/"summary.json"
        expected=None
        if summary.is_file():
            info=load(summary)
            expected=(info.get("output_hashes",{}).get(f.name) if f==issues
                      else info.get("lexical_review_groups_sha256"))
            if f==groups:
                for field,n in (("unresolved_lexical_records",records),("unresolved_lexical_groups",len(saved))):
                    if field in info:
                        check(info[field]==n,"Summary count mismatch for "+field)
        print(f.name,"SHA-256",digest(f))
        if expected:
            check(expected==digest(f),"Summary hash mismatch for "+f.name)
            print("Saved checksum matches")
        else:
            print("No recorded checksum available for",f.name)
    left=10904-len(saved)
    print("Using the reported 10,904 starting groups:",left,"retained,",5*left,"pairs per limit")
    print("PASS: every issue satisfies the rule and both group sets agree.")
    print("This recount checks the saved audit outputs. It does not re-lex the whole corpus.")

if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,TypeError,OSError) as exc:
        sys.exit("CHECK STOPPED: "+str(exc))
