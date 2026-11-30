# ドルトムントの引き分けと株価反応

ドルトムントが引き分けたとき、試合前に勝利を期待されていたほどクラブ株の反応は弱くなるか。2019/20〜2025/26のブンデスリーガ7シーズン、全238試合を対象に、試合前オッズと試合前後のXetra終値を対応させた。

## 何を比較したか

- **引き分けた40試合の比較**。Bet365の勝ち・引き分け・負けのオッズから各結果の確率を求め、期待勝ち点を「3 × 勝利確率 ＋ 引き分け確率」とした。実際に得た1点が期待を1点上回るごとに、DAX調整後リターンが何ポイント違うかを回帰分析で調べた。傾きは **+3.33ポイント**（HC3標準誤差による95%信頼区間 −1.15〜+7.81）。[回帰係数](tables/draw_regression.csv)
- **引き分けと敗戦の比較**。同じシーズン・同じホーム／アウェー区分から、試合前の見込みが近い引き分けと敗戦を1対1で対応付けた。25組での試合後の平均差は **+0.71ポイント**（シーズン単位のブートストラップ95%信頼区間 −0.65〜+1.72）。同じ組には試合前の1取引日にも+0.80ポイントの差があり、条件をそろえても、試合結果だけが差を生んだとは特定できない。[推定値と感度分析](tables/estimates.csv)・[対応前後のバランス](tables/balance.csv)

| 引き分け時の期待との差と株価反応 | 引き分け群と敗戦群の平均差 |
|---|---|
| ![期待との差に対する回帰直線と95%信頼帯](figures/draw_expectation_fit.png) | ![DAX調整後リターンの平均差と95%信頼区間](figures/draw_loss_estimates.png) |

## 公開ファイル

| 場所 | 内容 |
|---|---|
| [run.py](run.py)・[src/](src/) | 公開元からの取得、試合と取引日の照合、期待勝ち点・リターンの計算、回帰、マッチングとブートストラップ |
| [tables/](tables/) | シーズン別の対象件数、勝利見込み・結果別の集計、回帰係数、対応比較の推定値と区間 |
| [bayes_feasibility.py](bayes_feasibility.py)・[bayes/](bayes/) | 季ごとの平均差を使ったベイズ推定、95%信用区間、正規尤度・t尤度の比較 |
| [public_figures.py](public_figures.py)・[figures/](figures/) | 公開されている集計CSVだけから描ける図 |

試合日・スコア・オッズはFootball-Data、日程の照合にはOpenLigaDBを使用した。株価反応はBVB株の調整後終値の変化率から、同期間のDAXの変化率を引いた値。原本、日次株価、試合別の分析データは、以下の取得手順で実行者の手元に作成する。[Football-Data](https://www.football-data.co.uk/germanym.php)・[OpenLigaDB](https://www.openligadb.de/)・[BVB株](https://finance.yahoo.com/quote/BVB.DE/history/)・[DAX](https://finance.yahoo.com/quote/%5EGDAXI/history/)

## 再現

リポジトリ直下で実行する。Kaggle公式CPUイメージのダイジェストを固定している。初回はインターネット接続が必要。取得したスナップショット、試合別のデータ、図表、分析メモは `local-results/` に保存する。公開元が履歴を改定すると、再取得した値は掲載時の値から変わり得る。

```bash
KAGGLE_CPU_IMAGE=gcr.io/kaggle-images/python@sha256:221c8b519c4f2efa4e712ac0f2e85878a403ea4d523a2cedf8ebf60cf1136c45
docker run --rm -e OPENBLAS_NUM_THREADS=1 -v "$PWD":/work -w /work "$KAGGLE_CPU_IMAGE" python run.py --fetch
```

2回目からは取得済みのスナップショットを使ってオフラインで再計算できる。

```bash
docker run --rm --network none -e OPENBLAS_NUM_THREADS=1 -v "$PWD":/work -w /work "$KAGGLE_CPU_IMAGE" python run.py
```

KaggleのCPU環境内では、初回に `python run.py --fetch`、再計算には `python run.py` を実行する。READMEの2点の図だけなら `python public_figures.py` で再生成できる。
