"""Generate the Japanese audit memo from the same rows and estimates as the figures."""
from .comparison import CALIPER, Q
from .estimates import BOOT_REPS, SEED
from .events import Y

STATUS = {"outside_common_q": "条件付き引き分け確率が両群の共通範囲外",
          "no_opposite_in_stratum": "共通範囲内の同季・同会場区分に反対群がない",
          "outside_caliper": "同じ区分に反対群はあるが確率差が上限を超える",
          "unused_1to1": "許容範囲内に候補があるが重複なしの割当で組にならない"}

WHEN = {"before_pre_close": "基準終値より前", "between_closes": "基準終値から反応終値の間",
        "after_post_close": "反応終値より後", "uncertain_at_pre_close": "基準終値との前後は不明",
        "uncertain_at_post_close": "反応終値との前後は不明"}


def stamp(iso):
    return iso[:16].replace("T", " ")


def injury_notes(timeline):
    sections = []
    for t in timeline.itertuples():
        role = f"負傷前のリーグ直近{t.prior_league_games}試合で{t.prior_starts}先発"
        row = f"[試合CSV {t.match_csv_line}行](data/matches.csv#L{t.match_csv_line})"
        lead = f"- **{t.match_date} 対 {t.opponent}**（{t.match_id}、{role}）。終値は {t.pre_session} → {t.post_session}。"
        if t.review_type == "in_game_injury":
            body = (f"{t.player} は試合中に負傷し{t.substitution_minute}分に交代。締切オッズの後に発生した。"
                    f"試合記事は {stamp(t.fact_published_berlin)}。{t.severity}を伝えたクラブ記事は "
                    f"{stamp(t.severity_published_berlin)} で、{WHEN[t.severity_vs_closes]}。")
            urls = f"{row}・[試合記事]({t.fact_url})・[離脱見込み]({t.severity_url})"
        else:
            body = (f"{t.player} の離脱見込みは {stamp(t.severity_published_berlin)}、この試合の負傷欠場予告は "
                    f"{stamp(t.fact_published_berlin)}（{WHEN[t.fact_vs_closes]}）。締切オッズは試合前だが、"
                    "個別の記録時刻が欠けるため、欠場予告との厳密な先後と価格への織り込みは不明。")
            urls = f"{row}・[離脱見込み]({t.severity_url})・[試合前会見]({t.fact_url})・[当日の欠場確認]({t.target_report_url})"
        sections.append(lead + body + " " + urls)
    return "\n".join(sections)


def distribution_notes(diagnostics, likelihoods, seasons):
    rows = diagnostics.set_index(["variable", "group"])
    fits = likelihoods.set_index(["contrast", "likelihood"])
    returns = rows.loc[(Y, "all")]
    prices = rows.loc[("post_bvb_adj_close", "all")]
    draws = seasons[seasons.contrast == "D-L"].sort_values("post_mean_pp")
    lowest, others = draws.iloc[0], draws.iloc[1:]
    lines = []
    for contrast, label in [("D-L", "引き分け − 敗戦"), ("W-L", "勝利 − 敗戦")]:
        diag = rows.loc[("post_mean_pp", contrast)]
        cells = []
        for model in ("normal", "student_t"):
            fit = fits.loc[(contrast, model)]
            cells.append(f"{fit.posterior_mean_pp:+.2f} [{fit.credible_low_pp:+.2f}, {fit.credible_high_pp:+.2f}]")
        lines.append(f"| {label} | {int(diag.n)} | {diag.shapiro_p:.4g} | " + " | ".join(cells) + " |")
    estimates = "\n".join(lines)
    return f"""## 値の分布とベイズ尤度の点検

試合後のBVB調整後終値の中央値は {prices['median']:.2f} ユーロ（範囲 {prices.minimum:.2f}〜{prices.maximum:.2f}）。同じ銘柄の価格水準を時系列で観測しているため、水準には独立標本の正規性検定を適用しなかった。{int(returns.n)}試合のDAX調整後リターンは中央50%が {returns.q25:+.2f}〜{returns.q75:+.2f} pp、全範囲が {returns.minimum:+.2f}〜{returns.maximum:+.2f} pp。正規Q–Q図の両端で点が四分位基準線から離れる。勝敗の混在や同じ銘柄内での時系列依存もあり、試合単位のShapiro–Wilk検定（全試合 p = {returns.shapiro_p:.2g}）は探索用とした。個別銘柄の日々の対数価格変化で極端な値を調べた先行例はFamaの30銘柄分析にある。[価格・リターン別の分位点と検定値](bayes/normality.csv)・[正規Q–Q図](bayes/normal_qq.png)・[各点の値と元行](bayes/normal_qq_points.csv)・[Fama (1965)](https://extranet.parisschoolofeconomics.eu/docs/ferriere-nathalie/fama1965.pdf)

ベイズ尤度の観測単位は、オッズで対応させた試合のリターン差を**各季で平均した値**。引き分け対敗戦で最も低い {lowest.season} 季は {lowest.post_mean_pp:+.2f} pp（{int(lowest.pairs)}組）、ほかの{len(others)}季は {others.post_mean_pp.min():+.2f}〜{others.post_mean_pp.max():+.2f} pp。Q–Q図では正規分布に近いほど点が直線に沿う。検定のp値は独立・共通分布を仮定したときの指標で、7季から分布の形や季同士の独立性まで確定することは難しい。[各季の観測値と組数](bayes/season_differences.csv)・[NISTの正規Q–Q図](https://www.itl.nist.gov/div898/handbook/eda/section3/normprpl.htm)・[NISTのShapiro–Wilk検定](https://www.itl.nist.gov/div898/handbook/prc/section2/prc213.htm)

| 季別平均の比較 | 季数 | Shapiro–Wilk p値 | 正規尤度、事後平均 [95%信用区間]（pp） | t尤度、事後平均 [95%信用区間]（pp） |
|---|---:|---:|---:|---:|
{estimates}

両モデルは全ての対応組を使い、季に同じ重みを付け、季別平均を独立と仮定した。共通の平均差を `mu`、季別平均の分散を `v` として、両方で `v ~ InverseGamma(shape=2, scale=9)`、`mu | v ~ Normal(0, variance=v)` を使った。正規尤度の標準偏差は `sqrt(v)`。極端な値に対する感度を見るt尤度は、7季から裾の厚さを推定せず、有限分散の自由度4に固定した。尺度を `sqrt(v/2)` にすると両尤度の分散が同じ `v` になる。区間は等裾95%。採用組の変更、各季の組数による精度差、未観測の交絡はこの比較に含めていない。[尤度別の事後推定値と正の確率](bayes/likelihood_sensitivity.csv)・[Stanのt尤度の解説](https://mc-stan.org/docs/stan-users-guide/regression.html#robust-noise-models)
"""


def win_probability_notes(summary):
    high = summary.loc[summary.win_probability_group == "above_50"].set_index("outcome")
    low = summary.loc[summary.win_probability_group == "at_or_below_50"].set_index("outcome")
    missed = high.loc["D_or_L"]
    total = int(missed.matches + high.loc["W", "matches"])
    return f"""## 勝ちを見込まれた試合で勝てなかった場合

Bet365締切オッズを控除分で補正したドルトムントの勝率が50%を超えると、勝利の確率が引き分けと敗戦の確率の合計を上回る。この基準を満たす{total}試合のうち、引き分けは{int(high.loc['D', 'matches'])}試合、敗戦は{int(high.loc['L', 'matches'])}試合。両者を合わせた{int(missed.matches)}試合では、試合前の終値から試合後の最初の終値までに株価が下がったのは{int(missed.stock_down)}試合、株価の平均変化率は{missed.mean_bvb_return_pct:+.2f}%。DAX調整後リターンは平均{missed.mean_adjusted_return_pp:+.2f} pp（95%信頼区間 {missed.adjusted_mean_ci_low_pp:+.2f}〜{missed.adjusted_mean_ci_high_pp:+.2f}）、中央値{missed.median_adjusted_return_pp:+.2f} pp。勝率50%以下で勝てなかった{int(low.loc['D_or_L', 'matches'])}試合の調整後平均は{low.loc['D_or_L', 'mean_adjusted_return_pp']:+.2f} pp。[勝率・結果別の集計](tables/returns_by_win_probability.csv)・[元の試合行](data/matches.csv)

各試合を等しく数えた。95%信頼区間は全{int(missed.bootstrap_seasons)}季からシーズン単位で復元抽出し、平均を{BOOT_REPS:,}回再計算したときの2.5・97.5百分位とした（乱数種{SEED}）。季を独立に再標本化できると仮定しており、季数が少ないため区間の精度には限りがある。50%はオッズから決めた区分で、投資家の個別予想は不明。この集計では対戦相手、会場、同時ニュースを揃えておらず、群の平均は観察された関連を示す。
"""


def notes(matches, audit, estimates, balance, timeline, regression, dots, prices, n_price_checks, snapshot_hash):
    issuer_check = (f"手元で用意した発行体の公表値{n_price_checks}日分と未調整終値を照合した。"
                    "[照合値](tables/price_crosschecks.csv)" if n_price_checks else "")

    valid = matches[matches.eligible]
    nonwins = valid[valid.result != "W"]
    ds, ls = nonwins[nonwins.result == "D"], nonwins[nonwins.result == "L"]
    n_draw, n_loss = len(ds), len(ls)
    pairs = int((audit.comparison_status == "matched").sum() // 2)
    coef = regression[regression.term == "surprise_points"].iloc[0]
    counts = audit.join(nonwins[["result"]]).groupby(["comparison_status", "result"]).size()
    removals = "\n".join(f"| {desc} | {counts.get((s,'D'), 0)} | {counts.get((s,'L'), 0)} |"
                         for s, desc in STATUS.items())
    labels = {"draw_ols_slope": "引き分け内のOLS傾き（pp/勝ち点）",
              "raw_draw_minus_loss": "全引き分け平均 − 全敗戦平均（pp）",
              "matched_draw_minus_loss": "組内の引き分け − 敗戦（pp）",
              "matched_prior_draw_minus_loss": "同じ組の事前1取引日の差（pp）"}
    evidence = []
    for r in estimates.itertuples():
        label = labels[r.analysis]
        if r.analysis.startswith("matched"):
            label += f"、上限 {r.caliper:.2f}"
        method = "HC3・t" if r.ci_method == "HC3 t" else "季別再標本化"
        evidence.append(f"| {label} | {r.n_draw}/{r.n_loss} | {r.estimate:+.2f} | "
                        f"[{r.ci_low:+.2f}, {r.ci_high:+.2f}] | {method} |")
    def smd(variable, stage):
        return balance.loc[(balance.variable == variable) & (balance.stage == stage), "smd"].item()
    ranges = nonwins.groupby("result")[Q].agg(["min", "max"])
    tight = estimates[(estimates.analysis == "matched_draw_minus_loss") & (estimates.caliper == .05)].iloc[0]
    eligible_before = int((audit.comparison_status != "outside_common_q").sum())
    n_invalid_odds = int(matches.p_win.isna().sum())
    n_invalid_window = int(matches.window_status.ne("ok").sum())
    injury_section = ""
    if not timeline.empty:
        injury_section = f"""## 主力負傷の公表時点

主力の作業定義は負傷**前**のリーグ直近3試合で2先発以上。記事の公式先発表を照合し、交代出場は先発0とした。以下は公表順を確認した事例。時刻はクラブ原文HTMLの `datePublished` をベルリン時刻で表示。負傷の瞬間の時計時刻、最初の報道・市場の認知時刻は不明。[先発を確認した日付・相手・データ行と原文](tables/injury_evidence.csv)

{injury_notes(timeline)}

{len(timeline)}件は{timeline.player.nunique()}選手の経過で、負傷件数の悉皆集計には使えない。例を点検していない{matches.injury_review.eq('unknown').sum()}試合の負傷・欠場理由は不明。試合中の負傷や試合後発表を事前の調整変数に含めず、オッズや終値に反映済みとは仮定しなかった。[公表順とオッズ・両終値の対応](tables/injury_timeline.csv)
"""
    return f"""# 分析メモ

## 標本とデータの照合

- 2019/20〜2025/26のドイツ1部リーグ、ドルトムント全{len(matches)}試合。各季34試合、ホーム17・アウェー17。締切オッズと開始時刻が揃う完結シーズンを単位に選んだ。国内カップ・欧州大会は対象外。試合日・予定開始時刻・会場区分・相手・最終スコアがOpenLigaDBと一致すること、ホーム視点の勝敗記号が得点と整合することを全行で点検した。[Football-Data ドイツ](https://www.football-data.co.uk/germanym.php)・[OpenLigaDB API](https://api.openligadb.de/index.html)
- 勝利 {(matches.result == 'W').sum()}、引き分け {(matches.result == 'D').sum()}、敗戦 {(matches.result == 'L').sum()}。無効なオッズ {n_invalid_odds}、終値対応の対象外 {n_invalid_window}、両条件を満たす試合 {len(valid)}。引き分け内回帰 {n_draw}、引き分け対敗戦の設計開始 {len(nonwins)}。取得したURL・UTC取得時刻・ハッシュを保存。取得スナップショットのSHA-256は `{snapshot_hash}`。[季別の件数](tables/sample_flow.csv)・[取得記録](tables/sources.csv)
- 欧州式10進オッズはBet365の締切3列 `B365CH`、`B365CD`、`B365CA`。アウェーなら勝・敗を入れ替え、各逆数を3逆数の合計で割る比例補正を使った。期待勝ち点は `3 p_win + p_draw`、期待との差は `points − expected_points`。個別オッズの取得時刻・投資家自身の確率は不明。確率の較正は未検証。[オッズの収集方法](https://www.football-data.co.uk/downloadm.php)・[列の定義](https://www.football-data.co.uk/notes.txt)

## 株価と試合の対応

- 入力はXetraのBVB株（EUR、Yahoo調整後終値）とDAXパフォーマンス指数（^GDAXI、終値）。取引所暦の{len(prices):,}営業日で両系列を照合。欠損はBVB調整後終値 {prices.bvb_adj_close.isna().sum()}、DAX終値 {prices.dax_close.isna().sum()}。{issuer_check}[BVB株](https://finance.yahoo.com/quote/BVB.DE/history/)・[DAX](https://finance.yahoo.com/quote/%5EGDAXI/history/)
- 現地時間（Europe/Berlin）で開始前の直近通常終値から、試合後の最初の通常終値まで。非取引日の試合は直前・直後の営業日を使う。取引日開催の{int(matches.match_on_trading_day.sum())}試合中、18時以降開始の{int((matches.match_on_trading_day & matches.kickoff_berlin.str.slice(11, 13).astype(int).ge(18)).sum())}試合には当日終値を使った。18時より早い取引日開催は日足だけでは識別が難しいため対象外とする。通常の引けオークションは17時30分開始。Yahoo日足を通常取引の終値として扱った。延長リテール取引の導入後も、各日足の実際の約定時刻は未確認。休日を挟むと保有暦日が延びる。価格補間は行わず、同一反応日にリーグ戦が重なる場合は除外する。[過年度の取引所暦](https://www.cashmarket.deutsche-boerse.com/cash-de/Handel/handelskalender-und-zeiten/archiv-handelskalender)・[2025年暦](https://www.cashmarket.deutsche-boerse.com/resource/blob/4064968/4079a2d5a9fec324905942b807b398ed/data/xetra-trading-calendar-2025.pdf)・[取引時間・2026年暦](https://www.cashmarket.deutsche-boerse.com/cash-en/trading/trading-calendar-and-trading-hours)
- 目的変数は `100 × [(BVB_post / BVB_pre − 1) − (DAX_post / DAX_pre − 1)]`、単位はパーセントポイント（pp）。同じ日のドイツ株式市場全体の動きを差し引くため、市場感応度を1、定数を0と置いた。個社・業種ニュースが残り得る。締切オッズと基準終値の情報集合にも時差がある。[日次価格](data/prices.csv)・[1試合1行のデータ](data/matches.csv)

## 比較と95%信頼区間

| 推定対象 | 引き分け/敗戦 | 推定値 | 95%信頼区間 | 区間の方法 |
|---|---:|---:|---:|---|
{chr(10).join(evidence)}

- **引き分け内の関連**。引き分けだけで期待との差が1勝ち点異なる試合を比べる。切片付きOLSの線形な傾き。観測範囲は {ds.surprise_points.min():.2f}〜{ds.surprise_points.max():.2f}勝ち点、正の差は {(ds.surprise_points > 0).sum()}/{n_draw}試合。R²は {coef.r_squared:.3f}、1試合ずつ外した傾きは {dots.slope_omitting_row.min():.2f}〜{dots.slope_omitting_row.max():.2f}。回帰の主区間には異分散と高レバレッジに対応するHC3と自由度{coef.df_resid:.0f}のt近似を使った。図の帯は点ごとの平均応答の95%区間。試合間独立の近似を置く。敗戦時の反実仮想はこの回帰に含まれない。[散布図](figures/draw_surprise.png)・[回帰係数](tables/draw_regression.csv)・[点と1試合除外値](tables/draw_scatter.csv)
- **引き分け対敗戦**。未調整差は両群の単純平均差。主比較の対象は、比較可能な敗戦と組になった{pairs}の引き分け。それぞれについて、引き分けた場合と、仮に敗れていた場合とのリターン差を求めたい。各組の差を等重みで平均した。境界や組の割当にはリターンを使わない。上限0.05・0.15は感度分析で、対象試合自体が変わる。[対応した両試合と差](tables/matched_pairs.csv)
- **季別ブートストラップ**。同じクラブを繰り返し観測するため、7季からシーズン単位で7回復元抽出し、各季の試合をまとめてOLS・平均差を再計算。対応比較は共通範囲も再計算し、繰り返し選ばれた季を別々の組として再マッチする。乱数種 {SEED}、{BOOT_REPS:,}反復の2.5・97.5百分位。推定不能の反復は分位計算から除き、上限0.05の有効回数は {int(tight.valid_reps):,}。独立に交換可能な季が7個しかなく、特に裾の推定は粗い。区間は各標本化仮定での不確実性を示す。[全推定値・有効反復数](tables/estimates.csv)

## オッズの重なりと除外

`q = p_draw / (p_draw + p_loss)` は非勝利を条件としたオッズ由来の確率。引き分け群 {ranges.loc['D','min']:.3f}〜{ranges.loc['D','max']:.3f}、敗戦群 {ranges.loc['L','min']:.3f}〜{ranges.loc['L','max']:.3f}。実測共通範囲 [{audit.common_q_low.iloc[0]:.3f}, {audit.common_q_high.iloc[0]:.3f}] に {eligible_before}/{len(nonwins)}試合。シーズン間のチーム構成の差とホーム優位を揃えるため、同季・同じホーム／アウェーに限定。期待が大きく異なる試合への外挿を抑えるため、勝・分・敗の各確率とqの4差がすべて{CALIPER:.2f}以下の組を候補にした。上限は確率で10パーセントポイント。1対1・非復元で組数を最大化し、その中で3結果確率のユークリッド距離の総和を最小化した。[分布図](figures/odds_overlap.png)・[分布の数値](tables/overlap_ecdf.csv)

| 主比較から外れた理由（勝利を除く） | 引き分け | 敗戦 |
|---|---:|---:|
{removals}
| 対応に使用 | {pairs} | {pairs} |

勝利は全て結果の定義による対象外。各試合の除外理由と相手候補数を保存した。標準化平均差（引き分け − 敗戦、分母は対応前2群の分散の平均の平方根）は、勝利確率 {smd('p_win','all_nonwins'):.3f} → {smd('p_win','matched'):.3f}、q {smd(Q,'all_nonwins'):.3f} → {smd(Q,'matched'):.3f}。周辺分布の重なりに加え、各組でも4確率差を点検できる。[除外試合](tables/excluded_matches.csv)・[対応前後のバランス](tables/balance.csv)

**因果解釈に必要な仮定と点検の限界**。条件付き交換可能性（同じ条件なら両潜在リターンと結果に共通する未調整要因が残らない）、両結果が起こり得ること、同じ結果の生じ方の違いを無視できること、他試合からの干渉や同時ニュースが比較を系統的にずらさないことが必要。確率・会場・季のバランスは観測できる。事前1取引日の同じ市場調整リターンも、今回の結果がまだ決まっていない時点の診断用に比較した（表の事前差）。事前差には既報のニュースや群の違いも入り得る。負傷・順位争いの重要度・得点経過・同時の企業開示や他大会との重複は全件を照合できていない。対応差を因果効果と認定するための交換可能性は確立していない。推定対象を全引き分けや勝利まで拡張する根拠も得られていない。

{injury_section}
"""
