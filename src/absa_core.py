"""Core module for Constraint-Aware ASQP experiments.

Task: aspect sentiment quad prediction (ASQP), tuples (aspect, category, polarity, opinion).
Data format per line: sentence####[('a','c','p','o'), ...] with 'NULL' for implicit aspect.
Model: T5 seq2seq with marker-based linearization using <extra_id_*> tokens.
Constraints (derived from the TRAIN split only):
  C1 format/grammar: output follows the 4-field marker template.
  C2 schema: category in train categories; polarity in {positive, negative, neutral}.
  C3 span: non-NULL aspect/opinion is a substring of the input sentence.
  C4 consistency: opinion is never NULL; no duplicate quads.
"""
import ast
import collections
import itertools
import random
import re
import time

import numpy as np

# ---------------- data ----------------

def load_split(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sent, _, quads = line.partition('####')
            rows.append((sent.strip(), [tuple(q) for q in ast.literal_eval(quads)]))
    return rows


def norm_text(s):
    return re.sub(r'\s+', ' ', s).strip()


# Contraction-aware canonicalization (Sec. VII-C). The corpus is PTB-tokenized ("did n't")
# while SentencePiece detokenization joins contraction pieces ("didn't"), so the string-level
# checker can flag a token-exact copied span. All logged results in results/ were produced with
# this switch OFF (the scorer the paper reports); set it to True for the corrected scorer.
CANON_CONTRACTIONS = False


def canon(s, lower=False):
    """Canonical form for comparison: whitespace collapsed, spaces before punctuation
    removed (detokenization artifact), optionally lowercased. With CANON_CONTRACTIONS,
    PTB contraction spacing is also joined ("did n't" -> "didn't")."""
    s = norm_text(s)
    if CANON_CONTRACTIONS:
        s = re.sub(r"\s+n't\b", "n't", s)
    s = re.sub(r'\s+([,.!?;:])', r'\1', s)
    s = s.replace(" '", "'")
    return s.lower() if lower else s


def dataset_categories(rows):
    cats = sorted({norm_text(c) for _, qs in rows for _, c, _, _ in qs})
    return cats


POLARITIES = ['positive', 'negative', 'neutral']

# ---------------- linearization ----------------
# target: <extra_id_1> a <extra_id_2> c <extra_id_3> p <extra_id_4> o [<extra_id_0> next quad ...] </s>
M_QUAD, M_A, M_C, M_P, M_O = '<extra_id_0>', '<extra_id_1>', '<extra_id_2>', '<extra_id_3>', '<extra_id_4>'


def sort_quads(sentence, quads):
    def key(q):
        a = q[0]
        idx = sentence.lower().find(a.lower()) if a.upper() != 'NULL' else 10 ** 6
        return (idx if idx >= 0 else 10 ** 6)
    return sorted(quads, key=key)


def linearize(sentence, quads):
    parts = []
    for a, c, p, o in sort_quads(sentence, quads):
        parts.append(f'{M_A} {norm_text(a)} {M_C} {norm_text(c)} {M_P} {norm_text(p)} {M_O} {norm_text(o)}')
    return f' {M_QUAD} '.join(parts) if parts else f'{M_A} NULL {M_C} none {M_P} neutral {M_O} NULL'


def parse_output(text):
    """Parse generated text into (quads, n_bad_segments). None quads entry impossible."""
    text = text.split('</s>')[0]
    segs = [s for s in text.split(M_QUAD)]
    quads, bad = [], 0
    for seg in segs:
        seg = seg.strip()
        if not seg:
            continue
        try:
            ia, ic, ip, io = seg.index(M_A), seg.index(M_C), seg.index(M_P), seg.index(M_O)
            assert ia < ic < ip < io
            a = norm_text(seg[ia + len(M_A):ic])
            c = norm_text(seg[ic + len(M_C):ip])
            p = norm_text(seg[ip + len(M_P):io])
            o = norm_text(seg[io + len(M_O):])
            if not a or not c or not p or not o:
                bad += 1
                continue
            quads.append((a, c, p, o))
        except (ValueError, AssertionError):
            bad += 1
    return quads, bad

# ---------------- violations ----------------

def check_violations(quads, sentence, categories, n_bad_segments=0):
    """Return Counter of violation types (quad-level; format counted per bad segment)."""
    v = collections.Counter()
    v['format'] += n_bad_segments
    seen = set()
    catset = set(categories)
    for a, c, p, o in quads:
        if c not in catset:
            v['schema_category'] += 1
        if p not in POLARITIES:
            v['schema_polarity'] += 1
        if a.upper() != 'NULL' and canon(a, lower=True) not in canon(sentence, lower=True):
            v['span_aspect'] += 1
        if o.upper() != 'NULL' and canon(o, lower=True) not in canon(sentence, lower=True):
            v['span_opinion'] += 1
        if o.upper() == 'NULL':
            v['consistency_null_opinion'] += 1
        if (a, c, p, o) in seen:
            v['duplicate'] += 1
        seen.add((a, c, p, o))
    return v


def any_violation(v):
    return sum(v.values()) > 0

# ---------------- metrics ----------------

def quad_prf(pred_list, gold_list):
    """Exact tuple match (strip + whitespace collapsed, case-sensitive), micro P/R/F1."""
    tp = fp = fn = 0
    for pred, gold in zip(pred_list, gold_list):
        ps = [(canon(a), canon(c), canon(p), canon(o)) for a, c, p, o in pred]
        gs = [(canon(a), canon(c), canon(p), canon(o)) for a, c, p, o in gold]
        for t in ps:
            if t in gs:
                tp += 1
            else:
                fp += 1
        for t in gs:
            if t not in ps:
                fn += 1
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    return {'P': 100 * P, 'R': 100 * R, 'F1': 100 * F1, 'tp': tp, 'fp': fp, 'fn': fn}


# ---------------- constrained decoding (FSA over token ids) ----------------

class Trie:
    def __init__(self):
        self.root = {}
        self.TERM = '$'

    def add(self, ids):
        node = self.root
        for t in ids:
            node = node.setdefault(t, {})
        node[self.TERM] = True

    def step(self, node, tok):
        return node.get(tok)

    def terminal(self, node):
        return self.TERM in node


class QuadConstraint:
    """Per-sentence finite-state constraint:
    (M_A span M_C cat M_P pol M_O) (M_QUAD (M_A span M_C cat M_P pol M_O))* EOS
    span: any contiguous slice of the input token ids (plus leading-space retokenization) or 'NULL'.
    """

    def __init__(self, tokenizer, sentence, categories, max_span_tokens=24,
                 use_schema=True, use_span=True, use_consistency=True):
        self.tok = tokenizer
        self.mq = tokenizer.convert_tokens_to_ids(M_QUAD)
        self.ma = tokenizer.convert_tokens_to_ids(M_A)
        self.mc = tokenizer.convert_tokens_to_ids(M_C)
        self.mp = tokenizer.convert_tokens_to_ids(M_P)
        self.mo = tokenizer.convert_tokens_to_ids(M_O)
        self.eos = tokenizer.eos_token_id
        self.ANY = object()  # wildcard field sentinel
        # span tries (aspect allows NULL; opinion allows NULL only without consistency)
        if use_span or use_consistency:
            aspect_trie = Trie()
            aspect_trie.add(tokenizer(' NULL', add_special_tokens=False).input_ids)
            opinion_trie = Trie()
            if not use_consistency:
                opinion_trie.add(tokenizer(' NULL', add_special_tokens=False).input_ids)
            if use_span:
                for t in self._input_spans(tokenizer, sentence, max_span_tokens):
                    aspect_trie.add(t)
                    opinion_trie.add(t)
            self.span_a = aspect_trie
            self.span_o = opinion_trie
        else:
            self.span_a = self.span_o = None
        # category / polarity tries
        if use_schema:
            self.cat = Trie()
            for c in categories:
                self.cat.add(tokenizer(' ' + c, add_special_tokens=False).input_ids)
            self.pol = Trie()
            for p in POLARITIES:
                self.pol.add(tokenizer(' ' + p, add_special_tokens=False).input_ids)
        else:
            self.cat = self.pol = None

    @staticmethod
    def _input_spans(tokenizer, sentence, max_span_tokens):
        spans = set()
        ids = tokenizer(sentence, add_special_tokens=False).input_ids
        n = len(ids)
        for i in range(n):
            for j in range(i + 1, min(n, i + max_span_tokens) + 1):
                sl = ids[i:j]
                spans.add(tuple(sl))
                if i == 0:
                    txt = tokenizer.decode(sl, skip_special_tokens=True)
                    v2 = tokenizer(' ' + txt, add_special_tokens=False).input_ids
                    spans.add(tuple(v2))
        PUNCT = ' \t.,!?;:"\'`()[]{}<>/\\|-_@#$%^&*+=~'
        words = sentence.split(' ')
        variants = []
        for w in words:
            vs = {w, w.strip(PUNCT)}
            variants.append([v for v in vs if v])
        for i in range(len(variants)):
            for j in range(i + 1, len(variants) + 1):
                for combo in itertools.product(*variants[i:j]):
                    txt = ' '.join(combo)
                    spans.add(tuple(tokenizer(' ' + txt, add_special_tokens=False).input_ids))
                    spans.add(tuple(tokenizer(txt, add_special_tokens=False).input_ids))
        return spans

    def _walk(self, prefix):
        """Return (state, node) after consuming prefix (excluding BOS).
        States: A_MARK, plus field states SPAN_A/CAT/POL/OPIN.
        node is a trie node, or self.ANY for an unconstrained field."""
        state, node = 'A_MARK', None
        for t in prefix:
            if state == 'A_MARK':
                if t != self.ma:
                    return None, None
                state = 'SPAN_A'
                node = self.span_a.root if self.span_a is not None else self.ANY
            elif state == 'SPAN_A':
                node, done = self._field_step(self.span_a, node, t, self.mc)
                if done:
                    state = 'CAT'
                    node = self.cat.root if self.cat is not None else self.ANY
                elif node is None:
                    return None, None
            elif state == 'CAT':
                node, done = self._field_step(self.cat, node, t, self.mp)
                if done:
                    state = 'POL'
                    node = self.pol.root if self.pol is not None else self.ANY
                elif node is None:
                    return None, None
            elif state == 'POL':
                node, done = self._field_step(self.pol, node, t, self.mo)
                if done:
                    state = 'OPIN'
                    node = self.span_o.root if self.span_o is not None else self.ANY
                elif node is None:
                    return None, None
            elif state == 'OPIN':
                node, done = self._field_step(self.span_o, node, t, self.mq)
                if done:
                    state, node = 'A_MARK', None
                elif node is None:
                    return None, None
        return state, node

    def _field_step(self, trie, node, t, terminator):
        """Returns (node, done). done=True when the terminator ends the field."""
        if trie is None:  # wildcard field: only the terminator ends it
            return (self.ANY, t == terminator)
        if t == terminator and trie.terminal(node):
            return None, True
        return trie.step(node, t), False

    @staticmethod
    def _children(trie, node):
        return [k for k in node.keys() if k != trie.TERM]

    def _field_allowed(self, trie, node, terminators):
        """Allowed ids inside a field; None means unrestricted."""
        if trie is None:
            return None
        out = self._children(trie, node)
        if trie.terminal(node):
            out.extend(terminators)
        return out or [self.eos]

    def allowed(self, prefix):
        """Allowed next token ids given generated prefix (excluding BOS);
        None means no restriction (all fields unconstrained so far)."""
        state, node = self._walk(prefix)
        if state is None:
            return [self.eos]
        if state == 'A_MARK':
            return [self.ma]
        if state == 'SPAN_A':
            return self._field_allowed(self.span_a, node, [self.mc])
        if state == 'CAT':
            return self._field_allowed(self.cat, node, [self.mp])
        if state == 'POL':
            return self._field_allowed(self.pol, node, [self.mo])
        if state == 'OPIN':
            return self._field_allowed(self.span_o, node, [self.mq, self.eos])
        return [self.eos]


def make_prefix_fn(constraint):
    def fn(batch_id, input_ids):
        return constraint.allowed(list(input_ids)[1:])  # drop BOS
    return fn


# ---------------- training / evaluation ----------------
import torch
from torch.utils.data import DataLoader, Dataset

MAX_IN, MAX_TG = 128, 192


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class S2SDataset(Dataset):
    def __init__(self, rows, tokenizer):
        self.rows = rows
        self.tok = tokenizer

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        s, qs = self.rows[i]
        src = self.tok(s, max_length=MAX_IN, truncation=True, add_special_tokens=True)
        tgt_text = linearize(s, qs)
        tgt = self.tok(tgt_text, max_length=MAX_TG, truncation=True, add_special_tokens=False)
        labels = tgt.input_ids + [self.tok.eos_token_id]
        return {'input_ids': src.input_ids, 'attention_mask': src.attention_mask, 'labels': labels}


def collate(batch, pad_id):
    mx = max(len(b['input_ids']) for b in batch)
    ml = max(len(b['labels']) for b in batch)
    input_ids, attn, labels = [], [], []
    for b in batch:
        input_ids.append(b['input_ids'] + [pad_id] * (mx - len(b['input_ids'])))
        attn.append(b['attention_mask'] + [0] * (mx - len(b['attention_mask'])))
        labels.append(b['labels'] + [-100] * (ml - len(b['labels'])))
    return {'input_ids': torch.tensor(input_ids), 'attention_mask': torch.tensor(attn),
            'labels': torch.tensor(labels)}


@torch.no_grad()
def greedy_decode(model, tokenizer, sentences, constraints=None, max_new_tokens=None,
                  device='cpu'):
    """Batched greedy decoding. constraints: None or list of QuadConstraint (one per
    sentence). When constraint.allowed(prefix) returns None, no mask is applied."""
    max_new_tokens = max_new_tokens or MAX_TG
    model.eval()
    enc = tokenizer(list(sentences), return_tensors='pt', padding=True,
                    truncation=True, max_length=MAX_IN).to(device)
    B = enc['input_ids'].shape[0]
    dec = torch.full((B, 1), tokenizer.pad_token_id, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    eos = tokenizer.eos_token_id
    for _ in range(max_new_tokens):
        out = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                    decoder_input_ids=dec)
        logits = out.logits[:, -1, :].clone()  # B x V
        for b in range(B):
            if finished[b]:
                logits[b, :] = -float('inf')
                logits[b, eos] = 0.0
                continue
            if constraints is not None and constraints[b] is not None:
                allow = constraints[b].allowed(dec[b, 1:].tolist())
                if allow is not None:
                    mask = torch.full_like(logits[b], -float('inf'))
                    mask[allow] = 0.0
                    logits[b] = logits[b] + mask
        nxt = logits.argmax(-1)
        dec = torch.cat([dec, nxt.unsqueeze(1)], dim=1)
        finished |= (nxt == eos)
        if bool(finished.all()):
            break
    return [tokenizer.decode(dec[b, 1:], skip_special_tokens=False) for b in range(B)]


@torch.no_grad()
def generate(model, tokenizer, rows, categories, constrained=False, batch_size=16, device='cpu',
             con_flags=None):
    outs = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        if constrained:
            flags = con_flags or {}
            cons = [QuadConstraint(tokenizer, s, categories, **flags) for s, _ in chunk]
        else:
            cons = None
        outs.extend(greedy_decode(model, tokenizer, [s for s, _ in chunk], cons, device=device))
    return outs


def evaluate(model, tokenizer, rows, categories, constrained=False, batch_size=16, device='cpu',
             collect=None, con_flags=None):
    outs = generate(model, tokenizer, rows, categories, constrained, batch_size, device,
                    con_flags=con_flags)
    pred_quads, viol_tot = [], collections.Counter()
    n_parse_bad = 0
    for (s, gold), text in zip(rows, outs):
        pq, bad = parse_output(text)
        pred_quads.append(pq)
        n_parse_bad += bad
        viol_tot.update(check_violations(pq, s, categories, bad))
    m = quad_prf(pred_quads, [qs for _, qs in rows])
    m['viol'] = dict(viol_tot)
    m['viol_total'] = sum(viol_tot.values())
    m['n_pred_quads'] = sum(len(p) for p in pred_quads)
    m['n_gold_quads'] = sum(len(qs) for _, qs in rows)
    if collect is not None:
        collect['outputs'] = outs
        collect['pred_quads'] = pred_quads
    return m


def fsa_coverage(tokenizer, rows, categories):
    """Fraction of gold targets fully reachable under the FSA."""
    ok = tot = 0
    bad_example = None
    for s, qs in rows:
        con = QuadConstraint(tokenizer, s, categories)
        gold = tokenizer(linearize(s, qs), add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
        prefix, good = [], True
        for t in gold:
            if t not in con.allowed(prefix):
                good = False
                if bad_example is None:
                    bad_example = (s, qs, prefix[-6:], t)
                break
            prefix.append(t)
        ok += good
        tot += 1
    return ok / max(tot, 1), bad_example


def ul_penalty(model, tokenizer, src_texts, categories, device, max_penalize=8):
    """Sample greedy outputs, find violating sequences, return unlikelihood loss over their tokens.
    Sampling and penalty forward run in eval mode (dropout off); gradients flow for the penalty."""
    was_training = model.training
    model.eval()
    enc = tokenizer(src_texts, return_tensors='pt', padding=True, truncation=True,
                    max_length=MAX_IN).to(device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=MAX_TG, num_beams=1, do_sample=False)
    texts = [tokenizer.decode(g, skip_special_tokens=False) for g in gen]
    pen_ids = []
    for g, text, s in zip(gen, texts, src_texts):
        pq, bad = parse_output(text)
        v = check_violations(pq, s, categories, bad)
        if any_violation(v):
            ids = [t for t in g.tolist()[1:] if t != tokenizer.eos_token_id]  # drop BOS
            if ids:
                pen_ids.append(ids)
    if not pen_ids:
        if was_training:
            model.train()
        return None
    pen_ids = pen_ids[:max_penalize]
    total, cnt = 0.0, 0
    with torch.enable_grad():
        for k, ids in enumerate(pen_ids):
            inp = {'input_ids': enc['input_ids'][k:k + 1], 'attention_mask': enc['attention_mask'][k:k + 1]}
            labels = torch.tensor([ids + [tokenizer.eos_token_id]], device=device)
            out = model(**inp, labels=labels)
            logits = out.logits[0]  # positions predict labels[1:]
            lp = torch.log_softmax(logits, dim=-1)
            tgt = labels[0, 1:]
            lp_tok = lp[:tgt.shape[0]].gather(1, tgt.unsqueeze(1)).squeeze(1)
            prob = lp_tok.exp().clamp(max=1.0 - 1e-6)
            total = total + (-torch.log1p(-prob)).mean()
            cnt += 1
    if was_training:
        model.train()
    return total / cnt if cnt else None


def train_model(model, tokenizer, train_rows, dev_rows, categories, device,
                mode='plain', lam=0.5, ul_every=5, epochs=10, batch_size=16, lr=3e-4,
                patience=2, seed=0, log=None):
    """mode: 'plain' (NLL only) or 'ul' (NLL + lambda * unlikelihood on violating samples).
    Early stop on dev quad F1 (free decoding). Returns (model, history)."""
    set_seed(seed)
    model.to(device)
    model.train()
    ds = S2SDataset(train_rows, tokenizer)
    pad_id = tokenizer.pad_token_id
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    collate_fn=lambda b: collate(b, pad_id))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_total = max(1, len(dl) * epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_total,
                                                pct_start=0.1)
    history = []
    best_f1, best_state, bad_epochs = -1.0, None, 0
    step = 0
    for ep in range(epochs):
        model.train()
        ep_nll = ep_ul = 0.0
        n_b = 0
        for batch in dl:
            step += 1
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            ul_val = 0.0
            if mode == 'ul' and step % ul_every == 0:
                src_texts = [train_rows[i][0] for i in
                             random.sample(range(len(train_rows)), min(batch_size, len(train_rows)))]
                ul = ul_penalty(model, tokenizer, src_texts, categories, device)
                if ul is not None:
                    loss = loss + lam * ul
                    ul_val = float(ul.detach().cpu())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_nll += float(out.loss.detach().cpu())
            ep_ul += ul_val
            n_b += 1
        dev_m = evaluate(model, tokenizer, dev_rows, categories, constrained=False,
                         batch_size=batch_size, device=device)
        history.append({'epoch': ep, 'nll': ep_nll / n_b, 'ul': ep_ul / n_b,
                        'dev_f1': dev_m['F1'], 'dev_viol': dev_m['viol_total']})
        if log:
            log(history[-1])
        if dev_m['F1'] > best_f1:
            best_f1, best_state, bad_epochs = dev_m['F1'], {k: v.detach().cpu().clone() for k, v in
                                                            model.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
