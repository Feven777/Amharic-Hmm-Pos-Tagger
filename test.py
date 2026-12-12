python -c '
import gzip
from collections import Counter

tags = Counter()
two_col, utf8_err, empty_lines = [], [], []
sent_punc = Counter()

with gzip.open("data/raw/wic.vert.gz", "rt", encoding="utf-8", errors="replace") as f:
    for i, raw in enumerate(f, 1):
        line = raw.rstrip("\r\n")
        if "\ufffd" in raw:
            utf8_err.append((i, line))
        if "\t" not in line:
            continue
        parts = line.split("\t")
        if len(parts) == 2:
            two_col.append((i, line))
        elif len(parts) == 3:
            w, t, tr = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if not w or not t:
                empty_lines.append((i, line))
            else:
                tags[t] += 1
                if w in {"።", "፧", "?", "!", "::"}:
                    sent_punc[(w, t)] += 1

print("=== ALL 16 TWO-COLUMN LINES ===")
for x in two_col: print(" ", x)
print("\n=== ALL 8 UTF-8 ERROR LINES ===")
for x in utf8_err: print(" ", x)
print(f"\n=== EMPTY WORD/TAG 3-COL LINES: {len(empty_lines)} ===")
for x in empty_lines[:10]: print(" ", x)
print("\n=== SENTENCE-END PUNCTUATION COUNTS ===")
for k, v in sent_punc.most_common(): print(f"  {k}: {v}")
print(f"\n=== ALL UNIQUE POS TAGS ({len(tags)}) ===")
for t, c in tags.most_common(): print(f"  {t:<12} {c:>8,}")
'