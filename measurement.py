"""Corpus preparation and dictionary measurement adapted from the study pipeline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import pandas as pd


def prepare(chunk):
    def column(name):
        return chunk.get(name, pd.Series("", index=chunk.index)).fillna("").astype(str)

    def cleaned(values):
        return values.str.strip().mask(
            values.str.strip().str.lower().isin({"", "nan", "none", "null", "[deleted]", "[removed]"}), ""
        )

    post = cleaned(column("title")) + " " + cleaned(column("selftext"))
    text = cleaned(column("body")).where(cleaned(column("body")).ne(""), post)
    text = (text.str.lower().str.replace(r"http\S+|www\S+", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())
    year = pd.to_datetime(chunk["created_utc"], unit="s", errors="coerce", utc=True).dt.year
    kind = column("source_type").where(column("source_type").ne(""),
                                       cleaned(column("body")).ne("").map({True: "comment", False: "post"}))
    rows = pd.DataFrame({"year": year, "text": text, "source_type": kind})
    if "id" in chunk:
        known = column("id").ne("")
        duplicates = pd.DataFrame({"id": column("id"), "kind": kind}).duplicated()
        rows = rows.loc[~(known & duplicates)]
    return rows.loc[rows.year.notna() & rows.text.str.split().str.len().ge(5)]


def compile_dictionary(dictionary):
    patterns = {}
    for category, terms in dictionary.items():
        phrases = {term.strip().lower() for term in terms if term.strip()}
        if not phrases:
            raise ValueError(f"No terms for {category}")
        escaped = map(re.escape, sorted(phrases, key=lambda x: (-len(x), x)))
        patterns[category] = re.compile(r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)")
    if not patterns:
        raise ValueError("Provide at least one category")
    return patterns


def trends(chunks, dictionary):
    patterns = compile_dictionary(dictionary)
    totals, counts = Counter(), Counter()
    for chunk in chunks:
        rows = prepare(chunk)
        totals.update(rows.year.astype(int))
        for category, pattern in patterns.items():
            years = rows.loc[rows.text.str.contains(pattern), "year"].astype(int)
            counts.update((year, category) for year in years)
    return pd.DataFrame([
        {"year": year, "theme": key, "matched_documents": counts[year, key],
         "documents": n, "share": counts[year, key] / n}
        for year, n in sorted(totals.items()) for key in patterns
    ])


def positive_precision(annotations):
    """The review set contains predicted positives sampled for manual coding."""
    needed = ["round", "theme", "manual_target_category"]
    scored = annotations[needed].copy()
    scored[needed[-1]] = pd.to_numeric(scored[needed[-1]], errors="coerce")
    scored = scored.loc[scored[needed[-1]].isin([0, 1])]
    grouped = scored.groupby(needed[:2])[needed[-1]].agg(reviewed="size", positive_precision="mean")
    overall = scored.groupby("round")[needed[-1]].agg(reviewed="size", positive_precision="mean")
    return grouped, overall


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path, help="Permitted, local JSONL; no downloading is performed")
    cli.add_argument("dictionary", type=Path, help="JSON mapping labels to phrases")
    cli.add_argument("--chunk-size", type=int, default=50_000)
    cli.add_argument("--annotations", type=Path)
    args = cli.parse_args()
    dictionary = json.loads(args.dictionary.read_text())
    chunks = pd.read_json(args.corpus, lines=True, chunksize=args.chunk_size)
    print(trends(chunks, dictionary).to_csv(index=False), end="")
    if args.annotations:
        group, overall = positive_precision(pd.read_csv(args.annotations))
        print(group.to_string(), overall.to_string(), sep="\n\n")
