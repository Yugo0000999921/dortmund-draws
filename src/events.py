"""Construct a Dortmund-perspective panel, retaining rows that fail eligibility."""
import csv
import io
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
from dateutil.easter import easter

from .inputs import BERLIN, PRICE_START, PRICE_STOP, SEASONS, fixtures_url

PROBS = ["p_win", "p_draw", "p_loss"]
Y = "market_adjusted_return_pp"
PRE_Y = "prior_market_adjusted_return_pp"
SOURCE_COLS = ["match_id", "match_csv_line", "match_date", "opponent", "venue", "result",
               "season", "fixture_url", "fixture_csv_line", "openliga_url"]
ALIASES = {"Bayern Munich": "Bayern", "Ein Frankfurt": "Frankfurt", "FC Koln": "Köln",
           "Fortuna Dusseldorf": "Düsseldorf", "Greuther Furth": "Fürth", "Hamburg": "HSV",
           "Holstein Kiel": "Kiel", "M'gladbach": "Gladbach", "RB Leipzig": "Leipzig",
           "Schalke 04": "S04", "St Pauli": "St. Pauli", "Werder Bremen": "Bremen"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def xetra_sessions():
    # Weekday exceptions from the Deutsche Börse annual calendars (2019 to May 2026).
    holidays = set()
    for year in range(2019, 2027):
        holidays.update(date(year, m, d) for m, d in [(1, 1), (5, 1), (12, 24), (12, 25), (12, 26), (12, 31)])
        holidays.update(easter(year) + timedelta(days=n) for n in [-2, 1])
        if year <= 2021:
            holidays.add(easter(year) + timedelta(days=50))  # Whit Monday
    holidays.add(date(2019, 10, 3))
    days = pd.bdate_range(PRICE_START, PRICE_STOP, inclusive="left")
    return days[~np.isin(days.date, list(holidays))]


def price_panel(data):
    calendar = xetra_sessions()
    prices = pd.DataFrame(index=calendar)
    for name, symbol in [("bvb", "BVB.DE"), ("dax", "^GDAXI")]:
        chart, = json.loads(data[f"prices/{name}.json"])["chart"]["result"]
        meta = chart["meta"]
        check((meta["symbol"], meta["exchangeTimezoneName"], meta["fullExchangeName"], meta["currency"])
              == (symbol, BERLIN, "XETRA", "EUR"), f"Unexpected price series: {meta['symbol']}")
        days = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert(BERLIN).tz_localize(None).normalize()
        check(days.is_unique and days.is_monotonic_increasing and days.isin(calendar).all(),
              f"Invalid or off-calendar {symbol} date")
        bars = chart["indicators"]["quote"][0]
        values = pd.DataFrame({f"{name}_close": bars["close"]}, index=days)
        if name == "bvb":
            values["bvb_adj_close"] = chart["indicators"]["adjclose"][0]["adjclose"]
            values["bvb_volume"] = bars["volume"]
        prices = prices.join(values)
    prices.index.name = "session"
    return prices


def fixtures(data):
    all_rows = []
    for year in SEASONS:
        season = f"{year}/{str(year + 1)[2:]}"
        raw = csv.DictReader(io.StringIO(data[f"football/{year}.csv"].decode("utf-8-sig")))
        api = json.loads(data[f"openliga/{year}.json"])
        bvb = [m for m in api if 7 in (m["team1"]["teamId"], m["team2"]["teamId"])]
        by_date = {pd.Timestamp(m["matchDateTimeUTC"]).tz_convert(BERLIN).date(): m for m in bvb}
        check(len(bvb) == len(by_date) == 34, f"OpenLigaDB season coverage: {season}")
        season_rows = []
        for r in raw:
            if "Dortmund" not in (r["HomeTeam"], r["AwayTeam"]):
                continue
            home = r["HomeTeam"] == "Dortmund"
            opponent = r["AwayTeam" if home else "HomeTeam"]
            scheduled = pd.to_datetime(f"{r['Date']} {r['Time']}", format="%d/%m/%Y %H:%M")
            ko = scheduled.tz_localize("Europe/London").tz_convert(BERLIN)
            m = by_date[ko.date()]
            g1, g2 = int(r["FTHG"]), int(r["FTAG"])
            ft, = [v for v in m["matchResults"] if v["resultTypeID"] == 2]
            check(r["Div"] == "D1" and m["matchIsFinished"] and
                  pd.Timestamp(m["matchDateTimeUTC"]) == ko and
                  m["team1" if home else "team2"]["teamId"] == 7 and
                  m["team2" if home else "team1"]["shortName"] == ALIASES.get(opponent, opponent) and
                  (ft["pointsTeam1"], ft["pointsTeam2"]) == (g1, g2) and
                  r["FTR"] == ("H" if g1 > g2 else "A" if g1 < g2 else "D"),
                  f"Fixture cross-check failed: {ko.date()} {opponent}")
            gf, ga = (g1, g2) if home else (g2, g1)
            result = "W" if gf > ga else "L" if gf < ga else "D"
            odds = np.array([float(r[k] or "nan") for k in ("B365CH", "B365CD", "B365CA")])
            if not home:
                odds = odds[::-1]
            total, probs = np.nan, np.full(3, np.nan)
            if np.isfinite(odds).all() and (odds > 1).all():
                total = (1 / odds).sum()
                probs = (1 / odds) / total
                check(np.isclose(probs.sum(), 1), "Probability normalization")
            expected = 3 * probs[0] + probs[1]
            points = {"W": 3, "D": 1, "L": 0}[result]
            season_rows.append(dict(
                match_id=f"BVB-{ko.date()}", match_date=ko.date().isoformat(), season=season,
                opponent=opponent, venue="H" if home else "A", result=result, goals_for=gf, goals_against=ga,
                kickoff_berlin=ko.isoformat(), odds_source="Bet365 closing 1X2", odds_recorded_at=None,
                odds_win=odds[0], odds_draw=odds[1], odds_loss=odds[2], inverse_odds_sum=total,
                p_win=probs[0], p_draw=probs[1], p_loss=probs[2], q_draw_given_nonwin=probs[1]/(probs[1]+probs[2]),
                expected_points=expected, points=points, surprise_points=points-expected,
                fixture_url=fixtures_url(year), fixture_csv_line=raw.line_num,
                openliga_url=f"https://api.openligadb.de/getmatchdata/{m['matchID']}"))
        check(len(season_rows) == 34 and len({r["match_id"] for r in season_rows}) == 34 and
              sum(r["venue"] == "H" for r in season_rows) == 17, f"Incomplete season: {season}")
        all_rows.extend(season_rows)
    frame = pd.DataFrame(all_rows).sort_values("match_date").reset_index(drop=True)
    frame.insert(1, "match_csv_line", np.arange(len(frame)) + 2)
    return frame


def attach_windows(matches, prices):
    closes = prices.index
    windows = []
    for m in matches.itertuples():
        day = pd.Timestamp(m.match_date)
        ko = pd.Timestamp(m.kickoff_berlin)
        in_session = day in closes
        w = dict(window_status="ok", match_on_trading_day=in_session)
        # 18:00 is a conservative buffer after the ordinary 17:30 closing auction.
        if in_session and ko.hour < 18:
            w["window_status"] = "daytime_kickoff_on_session"
            windows.append(w)
            continue
        after = closes.searchsorted(day, side="right")
        check(2 <= after < len(closes), f"Price range does not bracket {m.match_id}")
        prior, pre, post = closes[after-2:after+1]
        w.update(prior_session=prior.date().isoformat(), pre_session=pre.date().isoformat(),
                 post_session=post.date().isoformat(), window_calendar_days=(post-pre).days)
        for side, key in (("pre", pre), ("post", post)):
            for col in ("bvb_adj_close", "dax_close"):
                w[f"{side}_{col}"] = prices.at[key, col]
        cols = ["bvb_adj_close", "dax_close"]
        bars = prices.loc[[pre, post], cols].to_numpy()
        if not np.isfinite(bars).all() or (bars <= 0).any() or not (prices.loc[[pre, post], "bvb_volume"] > 0).all():
            w["window_status"] = "missing_or_invalid_close"
        else:
            stock, market = 100 * (bars[1] / bars[0] - 1)
            w.update(bvb_return_pct=stock, dax_return_pct=market, market_adjusted_return_pp=stock-market)
            earlier = prices.loc[prior, cols].to_numpy()
            if np.isfinite(earlier).all() and (earlier > 0).all() and prices.at[prior, "bvb_volume"] > 0:
                prev_stock, prev_market = 100 * (bars[0] / earlier - 1)
                w[PRE_Y] = prev_stock - prev_market
        windows.append(w)
    frame = matches.join(pd.DataFrame(windows))
    shared = frame["post_session"].notna() & frame["post_session"].duplicated(keep=False)
    frame.loc[shared & frame["window_status"].eq("ok"), "window_status"] = "shared_league_window"
    frame["eligible"] = frame["window_status"].eq("ok") & frame[PROBS].notna().all(axis=1)
    return frame


def price_crosschecks(prices, issuer_file):
    """Compare local issuer close references (session, issuer_eur, source_url) to Xetra closes."""
    reference = pd.read_csv(issuer_file, dtype={"session": str})
    if reference.empty or not reference["session"].is_unique:
        raise ValueError("Expected one or more distinct issuer reference dates")
    records = []
    for r in reference.itertuples():
        price = prices.at[pd.Timestamp(r.session), "bvb_close"]
        error = abs(r.issuer_eur - price)
        records.append(dict(session=r.session, yahoo_unadjusted_eur=price, issuer_eur=r.issuer_eur,
                            absolute_error_eur=error, within_rounding=error <= .005001, source_url=r.source_url))
    return pd.DataFrame(records)
