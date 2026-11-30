"""Build the analysis from sources acquired by the person running the analysis."""
import argparse
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from bayes_feasibility import run as run_bayes
from src.comparison import CALIPER, CALIPERS, Q, balance_table, make_design, pairs_table
from src.estimates import draw_regression, estimates, returns_by_win_probability
from src.events import PROBS, SOURCE_COLS, Y, attach_windows, check, fixtures, price_crosschecks, price_panel
from src.figures import draw_plot, ecdf_table, overlap_plot
from src.injuries import injury_audit
from src.inputs import LOCAL_RESULTS, ROOT, checked_archive, digest, fetch
from src.notes import distribution_notes, notes, win_probability_notes

RAW = Path("data/raw/snapshot.zip")


def counts(matches):
    result = []
    for season, g in [("ALL", matches), *matches.groupby("season", sort=True)]:
        candidate = g.eligible & g.result.isin(["D", "L"])
        paired = g.comparison_status == "matched"
        result.append(dict(season=season, total=len(g), wins=g.result.eq("W").sum(), draws=g.result.eq("D").sum(),
                           losses=g.result.eq("L").sum(), valid_window=g.window_status.eq("ok").sum(),
                           valid_odds=g.p_win.notna().sum(), eligible=g.eligible.sum(),
                           draw_regression=(candidate & g.result.eq("D")).sum(), draw_loss_candidates=candidate.sum(),
                           within_common_q=(candidate & g.comparison_status.ne("outside_common_q")).sum(),
                           paired_draw=(paired & g.result.eq("D")).sum(), paired_loss=(paired & g.result.eq("L")).sum()))
    return pd.DataFrame(result)


def build(staging, snapshot):
    data, manifest = checked_archive(snapshot)
    prices = price_panel(data)
    matches = attach_windows(fixtures(data), prices)
    facts, timeline = injury_audit(matches, data)
    reviews = timeline.groupby("match_id")["review_type"].agg("+".join)
    matches["injury_review"] = matches.match_id.map(reviews).fillna("unknown")
    sample = matches[matches.eligible & matches.result.isin(["D", "L"])]
    draw = sample[sample.result == "D"]
    dots, coefficients, fit = draw_regression(draw)
    ecdf = ecdf_table(sample)

    paired, audits, exclusions = {}, {}, []
    detail = [*SOURCE_COLS, *PROBS, Q, "pre_session", "post_session", Y]
    for c in CALIPERS:
        audit, pairs = make_design(sample, c)
        paired[c] = pairs_table(sample, pairs).assign(caliper=c)
        audits[c] = audit
        outside = sample[detail].join(audit)
        exclusions.append(outside[outside.comparison_status != "matched"].assign(caliper=c))
    main = paired[CALIPER]
    check(main.draw_match_id.is_unique and main.loss_match_id.is_unique and
          (main.max_abs_prob_diff <= CALIPER + 1e-12).all(), "Invalid primary pairs")
    matches = matches.join(audits[CALIPER])
    unused = ~matches.eligible
    matches.loc[unused, "comparison_status"] = np.where(matches.loc[unused, "window_status"].eq("ok"),
                                                         "invalid_odds", matches.loc[unused, "window_status"])
    matches.loc[matches.eligible & matches.result.eq("W"), "comparison_status"] = "win_outside_contrast"
    matches["eligible_partners"] = matches["eligible_partners"].astype("Int64")
    general = matches.loc[~matches.index.isin(sample.index), [*detail, *audits[CALIPER].columns]]
    exclusions.append(general.assign(caliper=np.nan))
    balance = balance_table(sample, audits[CALIPER])
    results = estimates(sample, coefficients, paired)
    win_groups = returns_by_win_probability(matches)
    issuer_file = ROOT / "data/issuer_closes.csv"
    spot = pd.DataFrame()
    if issuer_file.is_file():
        spot = price_crosschecks(prices, issuer_file)
        check(spot.within_rounding.all(), "Issuer and Yahoo unadjusted closes disagree beyond cent rounding")
    flow = counts(matches)
    check((flow.paired_draw == flow.paired_loss).all() and matches.comparison_status.notna().all(),
          "Incomplete or inconsistent comparison audit")

    tables = {"data/matches": matches, "data/prices": prices.reset_index(), "tables/sources": pd.DataFrame(manifest),
              "tables/sample_flow": flow, "tables/estimates": results,
              "tables/returns_by_win_probability": win_groups,
              "tables/draw_regression": coefficients, "tables/draw_scatter": dots, "tables/draw_fit": fit,
              "tables/matched_pairs": pd.concat(paired.values(), ignore_index=True),
              "tables/excluded_matches": pd.concat(exclusions, ignore_index=True),
              "tables/balance": balance, "tables/overlap_ecdf": ecdf}
    if not spot.empty:
        tables["tables/price_crosschecks"] = spot
    if not facts.empty:
        tables["tables/injury_evidence"] = facts
        tables["tables/injury_timeline"] = timeline
    for name, table in tables.items():
        path = staging / (name + ".csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    figdir = staging / "figures"
    figdir.mkdir()
    draw_plot(dots, fit, figdir / "draw_surprise.png")
    overlap_plot(sample, main, ecdf, figdir / "odds_overlap.png")
    memo = notes(matches, audits[CALIPER], results, balance, timeline, coefficients, dots, prices, len(spot),
                 digest(snapshot.read_bytes()))
    diagnostics, likelihoods, seasons = run_bayes(staging / "data/matches.csv", staging / "bayes")
    memo += "\n" + distribution_notes(diagnostics, likelihoods, seasons)
    memo += "\n" + win_probability_notes(win_groups)
    (staging / "analysis_notes.md").write_text(memo, encoding="utf-8")
    return len(matches), len(draw), len(main)


def run(out, live):
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with TemporaryDirectory(dir=out, prefix=".dortmund-build-") as tmp:
            stage = Path(tmp)
            snapshot = out / RAW
            if live:
                snapshot = stage / RAW
                fetch(snapshot)
            elif not snapshot.exists():
                raise SystemExit(f"No local snapshot at {snapshot}. Run python run.py --fetch "
                                 "with the same output directory first.")
            sizes = build(stage, snapshot)
            products = sorted((p for p in stage.rglob("*") if p.is_file()),
                              key=lambda p: (p.name == "analysis_notes.md", p))
            for source in products:
                target = out / source.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
    finally:
        os.close(fd)
    print(f"{sizes[0]} matches, {sizes[1]} draws, {sizes[2]} primary pairs. Output: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download a fresh source snapshot before analysis")
    parser.add_argument("--out", type=Path, default=LOCAL_RESULTS, help="Output directory (default: local-results/)")
    args = parser.parse_args()
    run(args.out.resolve(), args.fetch)
