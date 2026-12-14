from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

from src.hmm.train_hmm import load_model
from src.preprocessing.tokenizer import split_sentences, tokenize
from src.viterbi_decoder import ViterbiDecoder

DEFAULT_MODEL = "models/hmm_model.json"
TaggedToken = Tuple[str, str, str, bool]  # word, tag, observation symbol, is_unknown


class AmharicTagger:
    """Loads the saved HMM once and tags raw Amharic text."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}. Train it first with `python run_all.py` "
                "or `python -m src.hmm.train_hmm`."
            )
        self.model = load_model(path)
        self.decoder = ViterbiDecoder(self.model)

    def tag_tokens(self, words: List[str]) -> List[TaggedToken]:
        mapped, unknown = self.decoder.map_words(words)
        tags = self.decoder.decode(words)
        return list(zip(words, tags, mapped, unknown))

    def tag_sentence(self, text: str) -> List[TaggedToken]:
        return self.tag_tokens(tokenize(text))

    def tag_text(self, text: str) -> List[List[TaggedToken]]:
        """Split raw text into sentences (Task 1 rules), then tag each one."""
        return [self.tag_sentence(s) for s in split_sentences(text) if tokenize(s)]


def format_tagged(tagged: List[TaggedToken]) -> str:
    if not tagged:
        return "(no tokens)"
    width = max(len(w) for w, *_ in tagged)
    lines = [f"{'WORD':<{width}}  TAG     NOTE", f"{'-' * width}  ------  ----------------"]
    for word, tag, symbol, unk in tagged:
        note = f"mapped to {symbol}" if unk else ""
        lines.append(f"{word:<{width}}  {tag:<6}  {note}")
    n_unk = sum(1 for *_, u in tagged if u)
    lines.append(f"[{len(tagged)} tokens, {n_unk} mapped to <UNK>]")
    return "\n".join(lines)


def run_gui(tagger: AmharicTagger) -> None:
    try:
        import tkinter as tk
        from tkinter import scrolledtext, ttk
    except ImportError:
        sys.exit("tkinter is not installed. Install it (e.g. `sudo apt install python3-tk`) "
                 "or use the command-line mode.")

    root = tk.Tk()
    root.title("Amharic POS Tagger (HMM + Viterbi)")
    root.geometry("760x520")
    ttk.Label(root, text="Enter an Amharic sentence:").pack(anchor="w", padx=10, pady=(10, 0))
    box = scrolledtext.ScrolledText(root, height=4, font=("Nyala", 16))
    box.pack(fill="x", padx=10, pady=5)

    cols = ("word", "tag", "note")
    table = ttk.Treeview(root, columns=cols, show="headings", height=14)
    for c, w in zip(cols, (300, 120, 220)):
        table.heading(c, text=c.upper())
        table.column(c, width=w)
    table.tag_configure("unk", background="#ffe9b3")
    table.pack(fill="both", expand=True, padx=10, pady=5)

    def tag_it(_event=None):
        table.delete(*table.get_children())
        for sent in tagger.tag_text(box.get("1.0", "end")):
            for word, tag, symbol, unk in sent:
                table.insert("", "end", values=(word, tag, f"mapped to {symbol}" if unk else ""),
                             tags=("unk",) if unk else ())
            table.insert("", "end", values=("", "", ""))
        return "break"

    ttk.Button(root, text="Tag (Ctrl+Enter)", command=tag_it).pack(pady=(0, 10))
    box.bind("<Control-Return>", tag_it)
    root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(description="Amharic POS tagger (HMM + Viterbi)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="saved parameters (JSON)")
    ap.add_argument("--sentence", help="tag this one sentence")
    ap.add_argument("--file", help="tag every sentence in this UTF-8 text file")
    ap.add_argument("--gui", action="store_true", help="open the Tkinter GUI")
    args = ap.parse_args()

    tagger = AmharicTagger(args.model)
    m = tagger.model
    print(f"Loaded model: {len(m.tags)} tags, |V|={len(m.vocabulary):,}, alpha={m.alpha}, "
          f"k={m.rare_word_threshold}, unknown-word mode={getattr(m, 'unk_mode', 'plain')}\n", file=sys.stderr)

    if args.gui:
        run_gui(tagger)
    elif args.sentence:
        print(format_tagged(tagger.tag_sentence(args.sentence)))
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8")
        for i, sent in enumerate(tagger.tag_text(text), 1):
            print(f"# Sentence {i}\n{format_tagged(sent)}\n")
    else:
        print("Enter an Amharic sentence (empty line to quit):")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                break
            for sent in tagger.tag_text(line):
                print(format_tagged(sent) + "\n")


if __name__ == "__main__":
    main()
