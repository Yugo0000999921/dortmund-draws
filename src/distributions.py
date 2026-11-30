"""Check the observed return distributions and the seasonal likelihood."""
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_genlaguerre
from scipy.stats import norm, probplot, shapiro

from .events import SOURCE_COLS, Y


def distribution_tables(games, seasons):
    diagnostics, qq_points = [], []

    def summarize(frame, variable, unit, group, plot=False, test=True):
        values = frame[variable].to_numpy()
        if len(values) == 0 or not np.isfinite(values).all():
            raise ValueError(f"Missing observations for {variable}, {group}")
        low, q1, median, q3, high = np.quantile(values, [0, .25, .5, .75, 1])
        w, p = shapiro(values) if test and len(values) >= 3 and high > low else (np.nan, np.nan)
        diagnostics.append(dict(variable=variable, unit=unit, group=group, n=len(values),
                                minimum=low, q25=q1, median=median, q75=q3, maximum=high,
                                shapiro_w=w, shapiro_p=p))
        if plot:
            ordered = frame.sort_values(variable, kind="stable")
            z, observed = probplot(ordered[variable], fit=False)
            z1, z3 = norm.ppf([.25, .75])
            reference = q1 + (z - z1) * (q3 - q1) / (z3 - z1)
            # Keep the season or the original match identifiers beside every dot.
            ids = ordered[[col for col in SOURCE_COLS if col in ordered]].reset_index(drop=True)
            qq_points.append(ids.assign(variable=variable, group=group, normal_quantile=z,
                                        observed_pp=observed, quartile_line_pp=reference))

    valid = games.loc[games.eligible]
    # Levels in one stock's time series are summarized descriptively.
    summarize(valid, "post_bvb_adj_close", "EUR", "all", test=False)
    for group, frame in [("all", valid), *valid.groupby("result", sort=True)]:
        summarize(frame, "bvb_return_pct", "%", group)
        summarize(frame, Y, "pp", group, plot=group in ("all", "D"))
    for contrast, frame in seasons.groupby("contrast", sort=True):
        summarize(frame, "post_mean_pp", "pp", contrast, plot=True)
    return pd.DataFrame(diagnostics), pd.concat(qq_points, ignore_index=True)


def student_posterior(values, prior_weight, prior_scale, df):
    """Use a Student-t likelihood with variance v and the same prior on (mu, v)."""
    if df <= 2:
        raise ValueError("The variance-matched t likelihood requires df > 2")
    values = np.asarray(values, dtype=float)
    shape = 2 + (len(values) + 1) / 2
    nodes, weights = roots_genlaguerre(224, shape - 1)
    weights /= weights.sum()
    prior_rate = prior_scale**2

    def marginal(mu):
        # With precision 1/v, the inverse-gamma prior and the normal prior on mu
        # give exp(-rate/v). Each t density contributes another factor 1/sqrt(v).
        # Substitution u = rate/v gives a Gamma(shape, 1) quadrature weight.
        rate = prior_rate + prior_weight * mu**2 / 2
        ratios = (values - mu)**2 / ((df - 2) * rate)
        log_factors = np.log1p(nodes[:, None] * ratios).sum(axis=1)
        return (prior_rate / rate)**shape * (weights @ np.exp(-.5 * (df + 1) * log_factors))

    def integral(function, left, right):
        return quad(function, left, right, epsabs=1e-13, epsrel=1e-9)[0]

    left_mass = integral(marginal, -np.inf, 0.)
    right_mass = integral(marginal, 0., np.inf)
    total = left_mass + right_mass
    mean = integral(lambda mu: mu * marginal(mu), -np.inf, np.inf) / total

    def lower_tail(mu):
        return integral(marginal, -np.inf, mu) / total

    def upper_tail(mu):
        return integral(marginal, mu, np.inf) / total

    bound = max(prior_scale, np.abs(values).max())
    while lower_tail(-bound) > .025 or upper_tail(bound) > .025:
        bound *= 2
    low = brentq(lambda mu: lower_tail(mu) - .025, -bound, bound)
    high = brentq(lambda mu: upper_tail(mu) - .025, -bound, bound)
    return dict(posterior_mean_pp=mean, credible_low_pp=low, credible_high_pp=high,
                probability_mean_above_zero=right_mass / total)
