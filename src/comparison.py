"""Match a selected football result to losses without using share returns."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .events import PRE_Y, PROBS, SOURCE_COLS, Y

Q = "q_draw_given_nonwin"
CALIPER = .10
CALIPERS = (CALIPER, .05, .15)


def common_support(sample, focal="D", score=Q):
    ranges = sample.groupby("result")[score].agg(["min", "max"])
    if not {focal, "L"}.issubset(ranges.index):
        return np.inf, -np.inf
    groups = ranges.loc[[focal, "L"]]
    return groups["min"].max(), groups["max"].min()


def match_season(games, bounds, caliper, focal="D", score=Q):
    """Maximize number of admissible pairs, then minimize total 1X2 Euclidean distance."""
    audit = pd.DataFrame(index=games.index)
    audit["common_q_low"], audit["common_q_high"] = bounds
    audit["comparison_status"] = "outside_common_q"
    audit["eligible_partners"] = 0
    audit["nearest_max_prob_diff"] = np.nan
    audit["partner_id"] = ""
    pairs = []
    inside = games[games[score].between(*bounds)]
    for _, stratum in inside.groupby("venue"):
        treated = stratum[stratum.result.eq(focal)].sort_values("match_id")
        loss = stratum[stratum.result.eq("L")].sort_values("match_id")
        if treated.empty or loss.empty:
            audit.loc[stratum.index, "comparison_status"] = "no_opposite_in_stratum"
            continue
        cols = [*PROBS, score]
        largest = cdist(treated[cols], loss[cols], metric="chebyshev")
        eligible = largest <= caliper + 1e-12
        for group, count, nearest in ((treated, eligible.sum(axis=1), largest.min(axis=1)),
                                      (loss, eligible.sum(axis=0), largest.min(axis=0))):
            audit.loc[group.index, "eligible_partners"] = count
            audit.loc[group.index, "nearest_max_prob_diff"] = nearest
            audit.loc[group.index, "comparison_status"] = np.where(count, "unused_1to1", "outside_caliper")
        distance = cdist(treated[PROBS], loss[PROBS])
        # One dummy per focal match. Its cost exceeds the largest possible sum of all valid costs.
        penalty = 2 * (len(treated) + 1)
        costs = np.full((len(treated), len(loss) + len(treated)), float(penalty))
        costs[:, :len(loss)] = np.where(eligible, distance, 2 * penalty)
        row, col = linear_sum_assignment(costs)
        for i, j in zip(row, col):
            if j >= len(loss):
                continue
            d, l = treated.index[i], loss.index[j]
            audit.loc[[d, l], "comparison_status"] = "matched"
            audit.loc[d, "partner_id"] = games.at[l, "match_id"]
            audit.loc[l, "partner_id"] = games.at[d, "match_id"]
            pairs.append((d, l))
    return audit, pairs


def make_design(sample, caliper=CALIPER, *, focal="D", score=Q):
    bounds = common_support(sample, focal, score)
    blocks = [match_season(g, bounds, caliper, focal, score) for _, g in sample.groupby("season", sort=True)]
    audit = pd.concat([a for a, _ in blocks]).sort_index()
    pairs = [pair for _, part in blocks for pair in part]
    return audit, pairs


def pairs_table(sample, pairs):
    fields = [col for col in [*SOURCE_COLS, *PROBS, Q, "pre_session", "post_session", Y, PRE_Y]
              if col not in ("result", "season", "venue")]
    columns = ["pair_id", "season", "venue"]
    columns += [f"{side}_{col}" for side in ("draw", "loss") for col in fields]
    columns += ["max_abs_prob_diff", "return_diff_pp", "prior_diff_pp"]
    records = []
    for d, l in pairs:
        draw, loss = sample.loc[d], sample.loc[l]
        row = {"pair_id": draw.match_id + "__" + loss.match_id, "season": draw.season, "venue": draw.venue}
        for side, m in (("draw", draw), ("loss", loss)):
            for col in fields:
                row[f"{side}_{col}"] = m[col]
        deltas = np.abs(draw[[*PROBS, Q]].astype(float) - loss[[*PROBS, Q]].astype(float))
        row.update(max_abs_prob_diff=deltas.max(), return_diff_pp=draw[Y]-loss[Y],
                   prior_diff_pp=draw[PRE_Y]-loss[PRE_Y])
        records.append(row)
    return pd.DataFrame.from_records(records, columns=columns)


def balance_table(sample, audit):
    sample = sample.assign(home=(sample.venue == "H").astype(float))
    cols = [*PROBS, Q, "expected_points", "home", PRE_Y]
    var = sample.groupby("result")[cols].var()
    scale = ((var.loc["D"] + var.loc["L"]) / 2)**.5
    output = []
    for stage, subset in [("all_nonwins", sample), ("common_q", sample[audit.comparison_status != "outside_common_q"]),
                          ("matched", sample[audit.comparison_status == "matched"])]:
        for col in cols:
            draw = subset.loc[subset.result.eq("D"), col].dropna()
            loss = subset.loc[subset.result.eq("L"), col].dropna()
            output.append(dict(stage=stage, variable=col, n_draw=len(draw), n_loss=len(loss),
                               draw_mean=draw.mean(), loss_mean=loss.mean(), draw_min=draw.min(), draw_max=draw.max(),
                               loss_min=loss.min(), loss_max=loss.max(), pooled_sd_before=scale[col],
                               smd=(draw.mean()-loss.mean())/scale[col] if scale[col] > 0 else np.nan))
    return pd.DataFrame(output)
