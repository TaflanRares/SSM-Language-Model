# Useful script for language stats
import argparse
import re
import sys
from collections import Counter
import numpy as np

FOLD = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\xa0": " ",
}
WORD = re.compile(r"[A-Za-z']+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
WINDOWS = 200


def load_ref(path, n):
    raw = open(path, encoding="utf-8", errors="replace").read(n)
    for a, b in FOLD.items():
        raw = raw.replace(a, b)
    raw = raw.replace("<|endoftext|>", "\n")
    return raw.encode("ascii", "ignore").decode()


def words(t):
    w = [x.lower() for x in WORD.findall(t)]
    if w and (t[-1].isalpha() or t[-1] == "'"):
        w = w[:-1]
    return w


def js_bits(p, q):
    m = 0.5 * (p + q)

    def kl(a, b):
        k = a > 0
        return float(np.sum(a[k] * np.log2(a[k] / b[k])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def char_js(t, ref_counts):
    c = Counter(t)
    keys = sorted(set(ref_counts) | set(c))
    p = np.array([c[k] + 0.5 for k in keys], dtype=float)
    q = np.array([ref_counts[k] + 0.5 for k in keys], dtype=float)
    return js_bits(p / p.sum(), q / q.sum())


def zipf_slope(w):
    f = np.array(sorted(Counter(w).values(), reverse=True), dtype=float)
    k = min(100, len(f))
    if len(w) < 300 or k < 20:
        return float("nan")
    return float(np.polyfit(np.log(np.arange(1, k + 1)), np.log(f[:k]), 1)[0])


def stats(t, vocab, bigrams, ref_counts):
    nan = float("nan")
    w = words(t)
    wb = list(zip(w, w[1:]))
    cb = [t[i : i + 2] for i in range(len(t) - 1)]
    sents = [s for s in SENT_SPLIT.split(t.strip()) if s]
    firsts = [re.search(r"[A-Za-z]", s) for s in sents[1:]]
    firsts = [m.group(0) for m in firsts if m]
    return {
        "char_js_bits": char_js(t, ref_counts),
        "char_bigram_seen": float(np.mean([b in bigrams for b in cb])) if cb else nan,
        "oov_rate": float(np.mean([x not in vocab for x in w])) if w else nan,
        "word_len": float(np.mean([len(x) for x in w])) if w else nan,
        "ttr": len(set(w)) / len(w) if w else nan,
        "distinct_2": len(set(wb)) / len(wb) if wb else nan,
        "adj_repeat": float(np.mean([a == b for a, b in wb])) if wb else nan,
        "words_per_sent": float(np.mean([len(WORD.findall(s)) for s in sents]))
        if sents
        else nan,
        "cap_starts": float(np.mean([c.isupper() for c in firsts])) if firsts else nan,
        "zipf": zipf_slope(w),
    }


LABELS = [
    ("char_js_bits", "char unigram JS divergence (bits)"),
    ("char_bigram_seen", "char bigrams seen in real text"),
    ("oov_rate", "words not in real vocab"),
    ("word_len", "mean word length"),
    ("ttr", "type/token ratio"),
    ("distinct_2", "distinct word bigrams"),
    ("adj_repeat", "adjacent repeated words"),
    ("words_per_sent", "words per sentence"),
    ("cap_starts", "sentences starting capitalised"),
    ("zipf", "Zipf slope (needs >=300 words)"),
]


def show(c):
    return {" ": "' '", "\n": "\\n"}.get(c, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="data/TinyStories-valid.txt")
    ap.add_argument("--ref-chars", type=int, default=5_000_000)
    a = ap.parse_args()

    gen = sys.stdin.read().replace("<EOS>", "\n").strip()
    if len(gen) < 200:
        raise SystemExit(f"only {len(gen)} chars on stdin; need more")
    ref = load_ref(a.ref, a.ref_chars)
    cut = int(0.8 * len(ref))
    fit, held = ref[:cut], ref[cut:]
    n = len(gen)
    if n > len(held) - 1000:
        raise SystemExit("sample longer than held-out reference; raise --ref-chars")

    vocab = set(words(fit))
    ref_counts = Counter(fit)
    bigrams = {fit[i : i + 2] for i in range(len(fit) - 1)}

    rng = np.random.default_rng(0)
    base = []
    for _ in range(WINDOWS):
        s = int(rng.integers(0, len(held) - n - 100))
        s = held.index(" ", s) + 1  # boundary
        base.append(stats(held[s : s + n], vocab, bigrams, ref_counts))
    g = stats(gen, vocab, bigrams, ref_counts)

    print(
        f"sample: {n} chars, {len(words(gen))} words | real baseline: {WINDOWS} held-out windows of {n} chars\n"
    )
    print(f"{'metric':38s} {'generated':>10s} {'real mean':>10s}   real 5-95%")
    for key, label in LABELS:
        vals = np.array([b[key] for b in base], dtype=float)
        if np.isnan(g[key]) or np.all(np.isnan(vals)):
            print(f"{label:38s} {'n/a':>10s}")
            continue
        lo, hi = np.nanpercentile(vals, [5, 95])
        flag = "  !" if (g[key] < lo or g[key] > hi) else ""
        print(
            f"{label:38s} {g[key]:10.4f} {np.nanmean(vals):10.4f}   [{lo:.4f}, {hi:.4f}]{flag}"
        )

    gc, tot = Counter(gen), len(gen)
    print(f"\n{'char':>6s} {'generated %':>12s} {'real %':>9s}")
    for ch, cnt in ref_counts.most_common(15):
        print(f"{show(ch):>6s} {100 * gc[ch] / tot:12.2f} {100 * cnt / len(fit):9.2f}")


if __name__ == "__main__":
    main()
