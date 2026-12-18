"""Section-aware chunking for policy documents.

Idea: split at clause headings (5.1.1., Def. 17., 12), Code-ExclNN, SECTION X), keep each heading
together with its body, drop repeated header/footer lines, and prefix every chunk with the document
title and the section label so a chunk is understandable on its own.
"""
import re
from collections import Counter

MAX_CHARS = 1200
MIN_UNIT_CHARS = 100

NUM_ID = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,3})\.\s*(.*)$")
DEF_ID = re.compile(r"^\s*(Def\.\s*\d{1,2})\.\s*(.*)$")
PAREN_ID = re.compile(r"^\s*(\d{1,2}\))\s+(\S.*)$")
SECTION = re.compile(r"^\s*(SECTION\s+[A-Z]\.?)\s*(.*)$")
CODE_HEAD = re.compile(r"^\s*(?:[a-z]\.\s*)?(\S.{0,100}?Code\s*[\u2013-]?\s*Excl\d{2}.{0,20})$")
CODE_WRAP = re.compile(r"^\s*(?:[a-z]\.\s*)?(\S.{0,100}?Code\s*[\u2013-]?)\s*$")
_KEY = r"(?:Exclusions?|Waiting Periods?|Coverage|Covers|Definitions|Terms and Clauses|Terms|Clauses|Claims|Conditions|Benefits)"
SINGLE_HEAD = re.compile(r"^\s*(\d{1,2})\.\s+((?:(?:[A-Z][A-Za-z&/-]*|and|of|&)\s+){0,4}" + _KEY + r")\s*:?\s*$")
TITLE_LINE = re.compile(r"^([A-Z][A-Za-z/&-]*(?:\s+(?:of|and|the|for|to|in|[A-Z][A-Za-z/&-]*)){1,4}):?$")
LIST_START = re.compile(r"^(?:[a-z]|[ivx]{1,4}|\d{1,2})[.)]\s+\S")
SUB_ITEM_SPLIT = re.compile(r"(?<=\s)(?=(?:[a-h]|[ivx]{1,4})\.\s+[A-Z(])")


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip()))


def find_boilerplate(pages: list[list[str]]) -> set[str]:
    """Lines (length >= 25) that repeat on at least 30% of pages: running headers and footers."""
    counts: Counter = Counter()
    for lines in pages:
        for n in {_norm(l) for l in lines if len(l.strip()) >= 25}:
            counts[n] += 1
    threshold = max(3, int(0.3 * len(pages)))
    return {n for n, c in counts.items() if c >= threshold}


def clean_lines(lines: list[str], boilerplate: set[str]) -> list[str]:
    out = []
    for l in lines:
        s = l.strip()
        if not s or re.fullmatch(r"\d{1,3}", s) or re.fullmatch(r"Page\s+\d+\s+of\s+\d+", s, re.I):
            continue
        if len(s) >= 25 and _norm(s) in boilerplate:
            continue
        out.append(s)
    return out


def _short_title(text: str) -> str:
    text = re.split(r"\s+means\b|:", text)[0].strip()
    return text[:70].strip()


MARKER_ONLY = re.compile(r"^(?:[a-z]|[ivx]{1,4}|\d{1,2})[.)]$")


def heading_label(lines: list[str], i: int):
    """If lines[i] starts a clause, return (label, used_next_line, depth); else None.
    depth = number of numeric components for ids like 5.1.1 (0 for other heading kinds)."""
    line = lines[i]
    for rx in (NUM_ID, DEF_ID, PAREN_ID):
        m = rx.match(line)
        if m:
            ident, rest = m.group(1), m.group(2).strip()
            used = False
            if not rest:
                for j in (i + 1, i + 2, i + 3):
                    if j >= len(lines):
                        break
                    cand = lines[j]
                    if MARKER_ONLY.match(cand):
                        continue
                    if not NUM_ID.match(cand) and len(cand) < 80 and cand[:1].isupper():
                        rest, used = cand, (j == i + 1)
                    break
            depth = ident.count(".") + 1 if rx is NUM_ID else 0
            return f"{ident} {_short_title(rest)}".strip(), used, depth
    m = SINGLE_HEAD.match(line)
    if m:
        return f"{m.group(1)}. {m.group(2)}", False, 1
    m = SECTION.match(line)
    if m:
        return f"{m.group(1)} {m.group(2)}".strip()[:90], False, 0
    if len(line) <= 130:
        m = CODE_HEAD.match(line)
        if m:
            return m.group(1).strip()[:90], False, 0
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        m = TITLE_LINE.match(line)
        if m and len(line) <= 50 and LIST_START.match(nxt):
            return m.group(1), False, 0
        m = CODE_WRAP.match(line)
        if m and re.match(r"^Excl\d{2}\b", nxt):
            return f"{m.group(1).strip()} {nxt.split()[0]}"[:90], True, 0
    return None


def _join_labels(carry: list[str], label: str, continued: bool) -> str:
    parts = []
    for chunk in carry + ([] if (continued and carry) else [label]):
        for tok in re.split(r" / | > ", chunk):
            tok = tok.strip()
            if tok and tok not in parts:
                parts.append(tok)
    return " > ".join(parts)


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces = [p.strip() for p in SUB_ITEM_SPLIT.split(text) if p.strip()]
    chunks, cur = [], ""
    for p in pieces:
        if len(p) > max_chars:  # one huge item: break at sentence ends, then at words
            if cur:
                chunks.append(cur)
                cur = ""
            sent, buf = re.split(r"(?<=[.;])\s+", p), ""
            for s in sent:
                if len(s) > max_chars:
                    words, w = s.split(), ""
                    for word in words:
                        if len(w) + len(word) + 1 > max_chars:
                            chunks.append(w)
                            w = ""
                        w = f"{w} {word}".strip()
                    s = w
                if len(buf) + len(s) + 1 > max_chars and buf:
                    chunks.append(buf)
                    buf = ""
                buf = f"{buf} {s}".strip()
            if buf:
                chunks.append(buf)
        elif len(cur) + len(p) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def section_chunks(doc_title: str, pages: list[tuple[int, list[str]]], max_chars: int = MAX_CHARS):
    """pages: [(page_no, raw_lines)] -> [{'page','section','text'}]"""
    boiler = find_boilerplate([lines for _, lines in pages])
    stack: dict[int, str] = {}      # depth -> label, for ids like 4.2 > 4.2.1
    current_label = ""
    results = []

    def full_label(label: str, depth: int) -> str:
        nonlocal stack
        if depth:
            stack = {d: l for d, l in stack.items() if d < depth}
            stack[depth] = label
            return " > ".join(stack[d] for d in sorted(stack))[:220]
        if label.startswith("SECTION"):
            stack = {0: label}
            return label[:220]
        prefix = " > ".join(stack[d] for d in sorted(stack))
        return (f"{prefix} > {label}" if prefix else label)[:220]

    for page_no, raw in pages:
        lines = clean_lines(raw, boiler)
        units: list[dict] = []
        cur = {"label": current_label, "lines": [], "continued": True}
        skip = False
        for i, line in enumerate(lines):
            if skip:                      # this line was already used as the title of the previous id
                skip = False
                cur["lines"].append(line)
                continue
            h = heading_label(lines, i)
            if h:
                label, used_next, depth = h
                if cur["lines"]:
                    units.append(cur)
                current_label = full_label(label, depth)
                cur = {"label": current_label, "lines": [], "continued": False}
                skip = used_next
            cur["lines"].append(line)
        if cur["lines"]:
            units.append(cur)

        # merge tiny units (bare headings) into the following unit, keeping both labels
        merged: list[dict] = []
        carry_lines: list[str] = []
        carry_labels: list[str] = []
        for idx, u in enumerate(units):
            text = " ".join(carry_lines + u["lines"])
            if len(text) < MIN_UNIT_CHARS and idx != len(units) - 1:
                carry_lines += u["lines"]
                if u["label"] and not u.get("continued"):
                    carry_labels.append(u["label"].split(" > ")[-1])
                continue
            label = _join_labels(carry_labels, u["label"], u.get("continued", False))
            merged.append({"label": label[:240], "text": text})
            carry_lines, carry_labels = [], []
        if carry_lines:
            merged.append({"label": current_label, "text": " ".join(carry_lines)})

        for u in merged:
            body = re.sub(r"\s+", " ", u["text"]).strip()
            if len(body) < 20:
                continue
            for part in _split_long(body, max_chars):
                prefix = f"{doc_title} | {u['label']}".strip(" |")
                results.append({"page": page_no, "section": u["label"], "text": f"{prefix}\n{part}"})
    return results