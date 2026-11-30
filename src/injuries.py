"""Link limited manual injury coding to dated primary sources and market windows."""
import json

import pandas as pd

from .events import SOURCE_COLS, check
from .inputs import BERLIN, EVIDENCE


def relative_to_window(published, game):
    # Daily bars have dates only. Leave an auction-time ambiguity band.
    for name, col in (("pre_close", "pre_session"), ("post_close", "post_session")):
        day = pd.Timestamp(game[col], tz=BERLIN)
        if published < day + pd.Timedelta(hours=17, minutes=30):
            return "before_pre_close" if name == "pre_close" else "between_closes"
        if published <= day + pd.Timedelta(hours=18):
            return f"uncertain_at_{name}"
    return "after_post_close"


def injury_audit(matches, data):
    if not EVIDENCE.is_file():
        return pd.DataFrame(), pd.DataFrame(columns=["match_id", "player", "review_type"])
    facts = pd.read_csv(EVIDENCE, dtype={"value": str}).rename(columns={"fixture_date": "match_date"})
    metadata = [json.loads(data[f"club/{i:02d}.json"]) for i in facts.index]
    facts["published_berlin"] = [pd.Timestamp(m["datePublished"]).tz_convert(BERLIN).isoformat() for m in metadata]
    facts["article_title"] = [m["title"] for m in metadata]
    keys = ["match_date", "opponent", "match_id", "match_csv_line"]
    facts = facts.merge(matches[SOURCE_COLS], on=keys, how="left", validate="many_to_one")
    check(facts.fixture_url.notna().all(), "Injury citation does not match its analysis row")
    lookup = matches.set_index("match_date", drop=False)
    rows = []
    for player, player_facts in facts.groupby("player"):
        def one(kind):
            row, = player_facts[player_facts.kind.eq(kind)].itertuples()
            return row

        incident = one("injury_substitution_minute")
        severity = one("severity")
        starts = player_facts[player_facts.kind.eq("prior_start")]
        before = matches[matches.match_date < incident.match_date].tail(3)
        check(set(starts.match_date) == set(before.match_date) and starts.value.isin(["0", "1"]).all() and
              (pd.to_datetime(starts.published_berlin, utc=True, format="ISO8601") <
               pd.Timestamp(lookup.at[incident.match_date, "kickoff_berlin"])).all(),
              f"Pre-injury starting record: {player}")
        appearances = int(starts.value.astype(int).sum())
        for r in player_facts[player_facts.kind.isin(["injury_substitution_minute", "documented_absence"])].itertuples():
            g = lookup.loc[r.match_date]
            new_injury = r.kind == "injury_substitution_minute"
            # A match report documents the event. A pre-match roster update is stronger
            # evidence for the information available about the later fixture.
            known = incident if new_injury else one("pregame_absence")
            severity_at = pd.Timestamp(severity.published_berlin)
            known_at = pd.Timestamp(known.published_berlin)
            if not new_injury:
                check(incident.match_date < r.match_date and known_at < pd.Timestamp(g.kickoff_berlin),
                      "Absence was not documented before kickoff")
            rows.append(dict(
                **g[SOURCE_COLS].to_dict(), player=player, incident_date=incident.match_date,
                incident_opponent=incident.opponent, incident_id=incident.match_id,
                incident_csv_line=incident.match_csv_line, substitution_minute=int(incident.value),
                prior_starts=appearances, prior_league_games=len(starts), regular_by_rule=appearances >= 2,
                review_type="in_game_injury" if new_injury else "known_absence",
                kickoff_berlin=g.kickoff_berlin, pre_session=g.pre_session, post_session=g.post_session,
                fact_published_berlin=known.published_berlin, fact_vs_closes=relative_to_window(known_at, g),
                severity=severity.value, severity_published_berlin=severity.published_berlin,
                severity_vs_closes=relative_to_window(severity_at, g),
                closing_quote_timestamp="unknown",
                news_vs_odds=("after_prematch_odds" if new_injury else "before_kickoff_exact_quote_order_unknown"),
                fact_url=known.url, severity_url=severity.url, incident_url=incident.url, target_report_url=r.url))
    return facts, pd.DataFrame(rows).sort_values("match_date")
