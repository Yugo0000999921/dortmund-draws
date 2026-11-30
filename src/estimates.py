"""OLS and whole-season bootstrap inference. Returns are in percentage points."""
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

from .comparison import CALIPER, CALIPERS, common_support, match_season
from .events import PRE_Y, SOURCE_COLS, Y

BOOT_REPS = 10000
SEED = 20261128
X = "surprise_points"


def draw_regression(draws):
    obs = draws[[*SOURCE_COLS, "expected_points", X, Y]].copy()
    model = OLS(obs[Y], add_constant(obs[X])).fit(cov_type="HC3", use_t=True)
    coef = pd.DataFrame({"estimate": model.params, "se_HC3": model.bse,
                         "ci_low": model.conf_int()[0], "ci_high": model.conf_int()[1]})
    coef.index.name = "term"
    coef = coef.reset_index().assign(n=len(obs), df_resid=model.df_resid, r_squared=model.rsquared,
                                     ci_method="HC3 t(n-2) 95%")
    grid = pd.DataFrame({X: np.linspace(obs[X].min(), obs[X].max(), 120)})
    fit = model.get_prediction(add_constant(grid)).summary_frame(alpha=.05)
    for col in ["mean", "mean_ci_lower", "mean_ci_upper"]:
        grid[col] = fit[col]
    # Leave each draw out once, without selecting particular fixtures for the report.
    obs["slope_omitting_row"] = [
        np.polyfit(obs.loc[obs.index != i, X], obs.loc[obs.index != i, Y], 1)[0] for i in obs.index]
    return obs, coef, grid


def season_weights(n):
    rng = np.random.default_rng(SEED)
    copies = rng.integers(0, n, size=(BOOT_REPS, n))
    return np.stack([(copies == i).sum(axis=1) for i in range(n)], axis=1)


def safe_ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def returns_by_win_probability(matches):
    """Summarize W/D/L and combined non-wins; each match has equal weight."""
    valid = matches.loc[matches.eligible]
    seasons = sorted(valid.season.unique())
    weights = season_weights(len(seasons))
    rows = []
    for band, mask in [("above_50", valid.p_win > .5), ("at_or_below_50", valid.p_win <= .5)]:
        group = valid.loc[mask]
        for outcome, codes in [("D_or_L", ["D", "L"]), ("D", ["D"]), ("L", ["L"]), ("W", ["W"])]:
            games = group.loc[group.result.isin(codes)]
            # Keep all sampled seasons, including those with no games in this cell.
            sums = games.groupby("season")[Y].agg(["sum", "size"]).reindex(seasons, fill_value=0)
            boot = safe_ratio(weights @ sums["sum"].to_numpy(), weights @ sums["size"].to_numpy())
            valid_means = boot[np.isfinite(boot)]
            lo, hi = np.quantile(valid_means, [.025, .975]) if len(valid_means) else (np.nan, np.nan)
            rows.append(dict(
                win_probability_group=band, outcome=outcome, matches=len(games),
                seasons_with_matches=games.season.nunique(), stock_down=(games.bvb_return_pct < 0).sum(),
                below_dax=(games[Y] < 0).sum(), mean_bvb_return_pct=games.bvb_return_pct.mean(),
                mean_adjusted_return_pp=games[Y].mean(), median_adjusted_return_pp=games[Y].median(),
                adjusted_mean_ci_low_pp=lo, adjusted_mean_ci_high_pp=hi,
                bootstrap_seasons=len(seasons), bootstrap_reps=BOOT_REPS, valid_reps=len(valid_means), seed=SEED))
    return pd.DataFrame(rows)


def seasonal_statistics(sample, seasons, weights):
    # Sufficient statistics give the identical OLS refit for each resampled season multiset.
    stats = []
    for season in seasons:
        g = sample[sample.season == season]
        d, l = g[g.result == "D"], g[g.result == "L"]
        x, y = d[X].to_numpy(), d[Y].to_numpy()
        stats.append([len(d), x.sum(), y.sum(), x @ x, x @ y, len(l), l[Y].sum()])
    count, sx, sy, sxx, sxy, nl, yl = (weights @ np.array(stats)).T
    slope = safe_ratio(count*sxy - sx*sy, count*sxx - sx*sx)
    raw_gap = safe_ratio(sy, count) - safe_ratio(yl, nl)
    return slope, raw_gap


def paired_bootstrap(sample, seasons, weights, caliper):
    # Recompute empirical support per resample. Within-season pairs only depend on bounds;
    # repeated copies of a season are matched separately and thus have identical pairs.
    blocks = [sample[sample.season == s] for s in seasons]
    season_sets, inverse = np.unique(weights > 0, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    cached = {}
    boot_gap = np.full(len(weights), np.nan)
    boot_prior = np.full(len(weights), np.nan)
    for number, present in enumerate(season_sets):
        bounds = common_support(sample[sample.season.isin(seasons[present])])
        sums = np.zeros((len(seasons), 4))
        for i in np.flatnonzero(present):
            key = (i, *bounds)
            if key not in cached:
                _, pairs = match_season(blocks[i], bounds, caliper)
                if pairs:
                    left, right = np.array(pairs).T
                    delta = sample.loc[left, [Y, PRE_Y]].to_numpy() - sample.loc[right, [Y, PRE_Y]].to_numpy()
                    cached[key] = [len(delta), delta[:, 0].sum(), np.isfinite(delta[:, 1]).sum(),
                                   np.nansum(delta[:, 1])]
                else:
                    cached[key] = [0, 0, 0, 0]
            sums[i] = cached[key]
        rows = inverse == number
        n, total, n_prior, total_prior = (weights[rows] @ sums).T
        boot_gap[rows] = safe_ratio(total, n)
        boot_prior[rows] = safe_ratio(total_prior, n_prior)
    return boot_gap, boot_prior


def estimates(sample, coefs, paired_by_caliper):
    seasons = np.array(sorted(sample.season.unique()))
    weights = season_weights(len(seasons))
    slope, raw_gap = seasonal_statistics(sample, seasons, weights)
    d, l = sample[sample.result == "D"], sample[sample.result == "L"]
    rows = []

    def add(label, estimate, nd, nl, draws, season_count, unit="pp", caliper=np.nan):
        valid = draws[np.isfinite(draws)]
        lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
        rows.append(dict(analysis=label, caliper=caliper, n_draw=nd, n_loss=nl, n_contributing_seasons=season_count,
                         estimate=estimate, ci_low=lo, ci_high=hi, unit=unit,
                         ci_method="season bootstrap percentile", seed=SEED, reps=BOOT_REPS, valid_reps=len(valid)))

    b = coefs[coefs.term == X].iloc[0]
    add("draw_ols_slope", b.estimate, len(d), 0, slope, d.season.nunique(), "pp per point")
    rows.insert(0, dict(rows[-1], ci_method="HC3 t", ci_low=b.ci_low, ci_high=b.ci_high,
                        seed=np.nan, reps=0, valid_reps=0))
    add("raw_draw_minus_loss", d[Y].mean()-l[Y].mean(), len(d), len(l), raw_gap, len(seasons))
    for limit in CALIPERS:
        pairs = paired_by_caliper[limit]
        gap, prior = paired_bootstrap(sample, seasons, weights, limit)
        n = len(pairs)
        add("matched_draw_minus_loss", pairs.return_diff_pp.mean(), n, n, gap, pairs.season.nunique(), caliper=limit)
        if limit == CALIPER:
            ok = pairs.dropna(subset=["prior_diff_pp"])
            add("matched_prior_draw_minus_loss", ok.prior_diff_pp.mean(), len(ok), len(ok), prior,
                ok.season.nunique(), caliper=limit)
    return pd.DataFrame(rows)
