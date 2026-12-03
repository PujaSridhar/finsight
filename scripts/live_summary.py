#!/usr/bin/env python3
"""Summarize a live/ log as a short Markdown table, with companies the model trained on kept apart.

    python scripts/live_summary.py results/live_a100 --train data/earnings/train.jsonl data/earnings/val.jsonl

A backfill or a live session answers releases from every company that files, including the 150 whose earlier
releases were in the training data. Their rows are reported separately, so the headline number is for companies
the model has never seen. Numbers come from finsight.dashboard.compute, the same code that builds the live page.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finsight.dashboard import compute  # noqa: E402
from finsight.earnings import FIELDS  # noqa: E402
from finsight.live import Store  # noqa: E402


def training_ciks(paths: list[Path]) -> set[int]:
    ciks = set()
    for p in paths:
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    cik = json.loads(line).get("cik")
                    if cik is not None:
                        ciks.add(int(cik))
    return ciks


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _row(name: str, stats: dict) -> str:
    a = stats["accuracy_all_scored"]
    v = stats["accuracy_verified"]
    if not a.get("n"):
        return f"| {name} | {stats['counts']['answered']} | 0 | n/a | n/a | n/a | n/a | n/a | n/a |"
    fields = " | ".join(_pct(a[f]) for f in FIELDS)
    return (f"| {name} | {stats['counts']['answered']} | {a['n']} | {_pct(a['all_correct'])} | {fields} | "
            f"{_pct(v['all_correct']) if v.get('n') else 'n/a'} (n={v.get('n', 0)}) |")


def banks_line(scores: list[dict]) -> str:
    """Companies that file no total revenue (most banks): did the model leave revenue null, as it should?"""
    rows = [s for s in scores if s.get("status") == "scored" and s.get("label", {}).get("revenue", 0) is None]
    if not rows:
        return "Companies that file no total revenue (most banks): none scored yet."
    n = len(rows)
    made_up = sum(s.get("revenue_error") == "should_be_null" for s in rows)
    return (f"Companies that file no total revenue (most banks): {n} scored; revenue correctly left null in "
            f"{_pct((n - made_up) / n)}, made up in {made_up}; all four right {_pct(sum(s['all_correct'] for s in rows) / n)}.")


def summarize(live_dir: Path, train_files: list[Path]) -> str:
    store = Store(live_dir)
    seen = training_ciks(train_files)
    releases, scores = store.releases, store.scores

    def part(keep):
        rs = [r for r in releases if keep(r)]
        accs = {r["accession"] for r in rs}
        return compute(rs, [s for s in scores if s["accession"] in accs])

    new = part(lambda r: int(r["cik"]) not in seen)
    old = part(lambda r: int(r["cik"]) in seen)
    every = compute(releases, scores)
    c, lat = every["counts"], every["latency"]
    lines = [
        "# FinSight live run",
        "",
        f"Releases answered: {c['answered']}; scored against the companies' later XBRL figures: {c['scored']}; "
        f"can't be scored: {c['unscorable']}; still waiting for a 10-Q: {c['waiting']}. "
        f"Valid JSON: {_pct(c['valid_json'])}.",
        "",
        "| Companies | Answered | Scored | All four right | " + " | ".join(FIELDS) + " | All four right, figures in text |",
        "|---|---|---|---|" + "---|" * len(FIELDS) + "---|",
        _row("Not in training", new),
        _row("In training (earlier releases)", old),
        "",
        "Model time per release: p50 "
        + ("n/a" if lat["model_ms_p50"] is None else f"{lat['model_ms_p50'] / 1000:.2f} s")
        + ", p95 " + ("n/a" if lat["model_ms_p95"] is None else f"{lat['model_ms_p95'] / 1000:.2f} s") + ".",
        "",
        banks_line(scores),
        "",
        "Wrong fields by cause (figures in text): "
        + (", ".join(f"{k} {v}" for k, v in every["errors"].items()) or "none") + ".",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("live_dir", type=Path)
    ap.add_argument("--train", type=Path, nargs="*", default=[], help="jsonl files whose companies count as seen")
    args = ap.parse_args()
    print(summarize(args.live_dir, args.train), end="")


if __name__ == "__main__":
    main()
