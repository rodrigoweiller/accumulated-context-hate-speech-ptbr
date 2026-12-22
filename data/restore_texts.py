"""Fill in the texts that are withheld from data/corpus.csv (text_released == 0).

The non-TuPyE texts are not redistributed here (see DATA_LICENSES.md). Each withheld row keeps the
SHA-256 of its exact UTF-8 text, so the texts can be restored from copies of the original datasets:

    python data/restore_texts.py SOURCE.csv [SOURCE2.csv ...] --column text --out data/corpus_full.csv

Every SOURCE file is hashed text by text; a withheld row is filled when its hash matches exactly.
The script reports how many rows were restored and how many are still missing. Rows can fail to match
if a source was later edited, or if its texts differ in whitespace or mention anonymization (@user).
"""
import argparse
import hashlib
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(t):
    return hashlib.sha256(str(t).encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="CSV files holding candidate texts")
    ap.add_argument("--column", default="text", help="name of the text column in the source files")
    ap.add_argument("--corpus", default=os.path.join(HERE, "corpus.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "corpus_full.csv"))
    a = ap.parse_args()

    corpus = pd.read_csv(a.corpus, keep_default_na=False)
    lookup = {}
    for f in a.sources:
        s = pd.read_csv(f, usecols=[a.column], keep_default_na=False)[a.column]
        lookup.update({sha(t): t for t in s})
    missing = corpus.text_released == 0
    found = corpus.loc[missing, "text_sha256"].map(lookup)
    corpus.loc[missing, "texto"] = found.fillna("")
    still = int((corpus.texto == "").sum())
    corpus.to_csv(a.out, index=False)
    print(f"restored {int(found.notna().sum())} of {int(missing.sum())} withheld texts; {still} still missing -> {a.out}")


if __name__ == "__main__":
    main()
