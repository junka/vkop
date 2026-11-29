"""Pick the draft vocabulary for a Qwen3.5 MTP head (hf_builders/qwen3_5.py,
VKOP_MTP_VOCAB).

The MTP head only proposes a draft token, so it needs an argmax, not a full
distribution -- over a subset of the vocabulary that covers what the model
actually writes. On Qwen3.5-0.8B the tied lm_head is 248320 x 1024 (508 MB,
a third of the weights); a 32k subset is 64 MB. Verification still uses the
full lm_head, so the subset can only change the acceptance rate, never the
output. No training: the subset is the N most frequent token ids over a
calibration corpus (text files tokenized with the checkpoint's tokenizer,
and/or token-id files from the model's own generations), plus every special
token and the 256 byte-level tokens so any text stays representable; the
rest is filled by ascending token id (BPE merge order, a frequency prior).

    python mtp_vocab.py --checkpoint ~/.cache/modelscope/models/Qwen--Qwen3.5-0.8B \
        --text a.md b.txt --ids gen1.txt gen2.txt --size 32768 --out vocab.txt
    python mtp_vocab.py --checkpoint ... --vocab vocab.txt --eval held_out_ids.txt

Output: one token id per line, ascending.
"""
import argparse
import collections
import json
import os
import sys


def load_tokenizer(ckpt):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(ckpt, "tokenizer.json"))


def special_ids(ckpt, tok):
    out = set()
    path = os.path.join(ckpt, "tokenizer_config.json")
    if os.path.exists(path):
        cfg = json.load(open(path))
        for k, v in (cfg.get("added_tokens_decoder") or {}).items():
            out.add(int(k))
    for t in ("<think>", "</think>", "<|im_start|>", "<|im_end|>",
              "<|endoftext|>"):
        i = tok.token_to_id(t)
        if i is not None:
            out.add(i)
    return out


def byte_ids(tok):
    """The byte-level BPE's single-byte tokens (GPT-2 byte-to-unicode)."""
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    out = set()
    for c in cs:
        i = tok.token_to_id(chr(c))
        if i is not None:
            out.add(i)
    return out


def read_ids(path):
    with open(path) as f:
        return [int(x) for x in f.read().split()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--ids", nargs="*", default=[],
                    help="token-id files (whitespace separated)")
    ap.add_argument("--ids-weight", type=int, default=8,
                    help="count each generated token this many times")
    ap.add_argument("--size", type=int, default=32768)
    ap.add_argument("--out")
    ap.add_argument("--vocab", help="evaluate an existing vocab file")
    ap.add_argument("--eval", nargs="*", default=[],
                    help="held-out token-id files: report coverage")
    a = ap.parse_args()
    tok = load_tokenizer(a.checkpoint)

    if a.vocab:
        vocab = set(read_ids(a.vocab))
    else:
        cnt = collections.Counter()
        chars = 0
        for p in a.text:
            try:
                s = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            chars += len(s)
            for i in range(0, len(s), 1 << 16):   # bounded batches
                cnt.update(tok.encode(s[i:i + (1 << 16)],
                                      add_special_tokens=False).ids)
        for p in a.ids:
            for i in read_ids(p):
                cnt[i] += a.ids_weight
        must = special_ids(a.checkpoint, tok) | byte_ids(tok)
        vocab = set(must)
        for i, _ in cnt.most_common():
            if len(vocab) >= a.size:
                break
            vocab.add(i)
        # A corpus rarely holds N distinct tokens (this repo's 11 MB: ~30k).
        # Fill the rest by ascending id: byte-level BPE assigns ids in merge
        # order, so a low id is a merge the tokenizer's own training corpus
        # made early, i.e. a frequent one -- a free frequency prior. Held-out
        # Qwen3.5 generations: 64k corpus+id fill covers 97.6 %, id order
        # alone 96.7 %, the corpus alone (30k) 88.8 %.
        fill = 0
        while len(vocab) < a.size and fill < tok.get_vocab_size():
            vocab.add(fill)
            fill += 1
        print(f"[mtp_vocab] {chars} chars, {sum(cnt.values())} weighted "
              f"tokens, {len(cnt)} distinct; kept {len(vocab)} "
              f"({len(must)} forced)", file=sys.stderr)
        if a.out:
            with open(a.out, "w") as f:
                for i in sorted(vocab):
                    f.write(f"{i}\n")

    for p in a.eval:
        ids = read_ids(p)
        hit = sum(1 for i in ids if i in vocab)
        print(f"[mtp_vocab] coverage {p}: {hit}/{len(ids)} = "
              f"{100.0 * hit / max(1, len(ids)):.2f}%", file=sys.stderr)


if __name__ == "__main__":
    main()
