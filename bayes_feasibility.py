"""Season-level Bayesian estimates for matched win/loss and draw/loss contrasts."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import t

from src.comparison import make_design
from src.distributions import distribution_tables, student_posterior
from src.events import PRE_Y, PROBS, SOURCE_COLS, Y
from src.figures import normal_qq_plot
from src.inputs import LOCAL_RESULTS

SCORE = "p_focal_given_focal_or_loss"


def matched_contrast(games, focal, probability):
    candidate = games.eligible & games.result.isin([focal, "L"])
    sample = games.loc[candidate].copy()
    sample[SCORE] = sample[probability] / (sample[probability] + sample.p_loss)
    assignment, pairs = make_design(sample, focal=focal, score=SCORE)

    audit = games[[*SOURCE_COLS, *PROBS, "eligible", "window_status", Y, PRE_Y]].copy()
    audit[SCORE] = sample[SCORE]
    audit = audit.join(assignment)
    audit.loc[~games.result.isin([focal, "L"]), "comparison_status"] = "result_outside_contrast"
    audit.loc[games.result.isin([focal, "L"]) & ~games.eligible, "comparison_status"] = "ineligible_event"
    audit["eligible_partners"] = audit.eligible_partners.astype("Int64")
    if not pairs:
        raise ValueError(f"No pairs for {focal} vs L")
    left, right = np.asarray(pairs).T
    a, b = sample.loc[left], sample.loc[right]
    differences = pd.DataFrame({
        "season": a.season.to_numpy(),
        "post_diff_pp": a[Y].to_numpy() - b[Y].to_numpy(),
        "pre_diff_pp": a[PRE_Y].to_numpy() - b[PRE_Y].to_numpy(),
    })
    seasons = differences.groupby("season", as_index=False).agg(
        pairs=("post_diff_pp", "size"), post_mean_pp=("post_diff_pp", "mean"),
        pre_mean_pp=("pre_diff_pp", "mean"))
    return audit, seasons


def posterior(values, prior_weight, prior_scale):
    # Each observation is an entire season's matched mean difference, in pp.
    # var ~ InverseGamma(shape=2, scale=prior_scale**2).
    # mean | var ~ Normal(0, var/prior_weight). Integrate both unknowns analytically.
    season_mean = np.mean(values)
    n = len(values)
    weight = n + prior_weight
    location = n * season_mean / weight
    shape = 2 + n / 2
    scale = (prior_scale**2 + np.square(values - season_mean).sum() / 2
             + prior_weight * n * season_mean**2 / (2 * weight))
    posterior_scale = np.sqrt(scale / (shape * weight))
    dist = t(df=2*shape, loc=location, scale=posterior_scale)
    low, high = dist.ppf([.025, .975])
    return dict(posterior_mean_pp=location, credible_low_pp=low, credible_high_pp=high,
                probability_mean_above_zero=dist.sf(0))


def run(panel, out):
    games = pd.read_csv(panel)
    audit_tables, season_tables, estimates, likelihoods = [], [], [], []
    priors = [("main", 1., 3.), ("lower_mean_weight", .25, 3.), ("higher_mean_weight", 4., 3.),
              ("smaller_season_spread", 1., 1.5), ("larger_season_spread", 1., 6.)]
    for focal, prob in [("W", "p_win"), ("D", "p_draw")]:
        contrast = f"{focal}-L"
        audit, seasons = matched_contrast(games, focal, prob)
        audit_tables.append(audit.assign(contrast=contrast))
        season_tables.append(seasons.assign(contrast=contrast))
        values = seasons.post_mean_pp.to_numpy()
        for label, weight, spread in priors:
            fit = posterior(values, weight, spread)
            estimates.append(dict(
                contrast=contrast, specification=label, pairs=seasons.pairs.sum(), seasons=len(seasons),
                observed_pair_mean_pp=np.average(seasons.post_mean_pp, weights=seasons.pairs),
                observed_prior_pair_mean_pp=np.average(seasons.pre_mean_pp, weights=seasons.pairs),
                observed_equal_season_mean_pp=seasons.post_mean_pp.mean(),
                prior_mean_pp=0., prior_weight_seasons=weight, prior_scale_pp=spread,
                **fit))
            if label == "main":
                common = dict(contrast=contrast, seasons=len(values), pairs=seasons.pairs.sum(),
                              prior_weight_seasons=weight, prior_scale_pp=spread)
                likelihoods.append(dict(**common, likelihood="normal", df=np.nan, **fit))
                likelihoods.append(dict(**common, likelihood="student_t", df=4,
                                        **student_posterior(values, weight, spread, df=4)))

    season_table = pd.concat(season_tables, ignore_index=True)
    diagnostics, points = distribution_tables(games, season_table)
    sensitivity = pd.DataFrame(likelihoods)
    products = {"match_audit.csv": pd.concat(audit_tables, ignore_index=True),
                "season_differences.csv": season_table, "posterior.csv": pd.DataFrame(estimates),
                "normality.csv": diagnostics, "normal_qq_points.csv": points,
                "likelihood_sensitivity.csv": sensitivity}
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        for name, table in products.items():
            table.to_csv(Path(temp) / name, index=False, float_format="%.10g")
        normal_qq_plot(points, Path(temp) / "normal_qq.png")
        for name in [*products, "normal_qq.png"]:
            (Path(temp) / name).replace(out / name)
    return diagnostics, sensitivity, season_table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, default=LOCAL_RESULTS / "data/matches.csv")
    parser.add_argument("--out", type=Path, default=LOCAL_RESULTS / "bayes")
    args = parser.parse_args()
    run(args.matches, args.out)
