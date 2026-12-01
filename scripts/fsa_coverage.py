"""FSA gold coverage (Sec. IV-B): which gold linearizations the per-sentence automaton cannot
produce, and why. Reproduces 99.81% (Rest15 test) and 99.82% (Rest16 test).
usage: python fsa_coverage.py [data_dir] [out.json]      (needs transformers + sentencepiece)"""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'src'))
import absa_core as A
from transformers import T5Tokenizer
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', 'data')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, '..', 'results', 'fsa_coverage.json')
tok = T5Tokenizer.from_pretrained('t5-small')

def reachable(con, ids):
    prefix = []
    for t in ids:
        if t not in con.allowed(prefix):
            return False
        prefix.append(t)
    return True

def target(s, qs):
    return tok(A.linearize(s, qs), add_special_tokens=False).input_ids + [tok.eos_token_id]

report = {}
for ds in ['rest15', 'rest16']:
    cats = A.dataset_categories(A.load_split(f'{DATA}/{ds}/train.txt'))
    for sp in ['dev', 'test']:
        rows = A.load_split(f'{DATA}/{ds}/{sp}.txt')
        bad = []
        for s, qs in rows:
            con = A.QuadConstraint(tok, s, cats)
            if reachable(con, target(s, qs)):
                continue
            bad.append({'sentence': s, 'gold': qs,
                        'unreachable_quads': [q for q in qs if not reachable(con, target(s, [q]))]})
        nq = sum(len(q) for _, q in rows); nb = sum(len(b['unreachable_quads']) for b in bad)
        report[f'{ds}/{sp}'] = {'sentences': len(rows), 'gold_quads': nq,
                                'sentence_coverage_pct': round(100 * (1 - len(bad) / len(rows)), 2),
                                'unreachable_quads': nb, 'cases': bad}
        print(f'{ds} {sp}: {100 * (1 - len(bad) / len(rows)):.2f}% of sentences, '
              f'{nb}/{nq} gold quads unreachable')
json.dump(report, open(OUT, 'w'), indent=1, ensure_ascii=False)
