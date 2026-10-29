"""Feature selection inside each training window (no peeking at test years).

    python ml_select.py        (about 30-60 minutes; run after ml_study.py)

For each test year 2015-2026:
  1. Split the training weeks: the last 104 weeks are validation, the rest fit.
  2. Greedy forward selection over the 6 feature groups of ml_study.py,
     starting from the 13 base features: try adding each remaining group,
     keep the one that raises the validation rank IC the most, repeat; stop
     when no group raises it. (Boosted trees with default settings.)
  3. Tune the boosted trees on the chosen features (same 4-setting grid,
     same validation weeks).
  4. Refit on the whole training window and predict the test year.
Then the same evaluation as ml_study.py: rank IC and the 20-stock portfolio,
next to the all-features tuned model.
"""
import numpy as np
import pandas as pd

import ml_model as mm
import ml_study as st

OUT = st.OUT


def val_ic(df, fit_part, val_part, feats, **params) -> float:
    cols = feats + ["sector"]
    m = st.gbrt(len(feats), **params).fit(df.loc[fit_part, cols], df.loc[fit_part, "target"])
    return st.weekly_ic(df.loc[val_part, "date"], m.predict(df.loc[val_part, cols]),
                        df.loc[val_part, "fwd_ret"]).mean()


def main():
    df = st.build()
    pred = pd.Series(np.nan, index=df.index)
    log = []
    for year in range(mm.FIRST_TEST_YEAR, df["date"].dt.year.max() + 1):
        test = df["date"].dt.year == year
        first = df.loc[test, "date"].min()
        train = df["date"] < first
        cut = sorted(df.loc[train, "date"].unique())[-st.VALID_WEEKS]
        fit_part, val_part = train & (df["date"] < cut), train & (df["date"] >= cut)

        chosen, feats = [], list(st.BASE)
        best = val_ic(df, fit_part, val_part, feats)
        while True:
            trials = {g: val_ic(df, fit_part, val_part, feats + st.GROUPS[g])
                      for g in st.GROUPS if g not in chosen}
            if not trials:
                break
            g, ic = max(trials.items(), key=lambda kv: kv[1])
            if ic <= best:
                break
            chosen.append(g)
            feats += st.GROUPS[g]
            best = ic

        tuned = max(st.GRID, key=lambda p: val_ic(df, fit_part, val_part, feats, **p))
        cols = feats + ["sector"]
        model = st.gbrt(len(feats), **tuned).fit(df.loc[train, cols], df.loc[train, "target"])
        pred[test] = model.predict(df.loc[test, cols])
        log.append({"year": year, "groups": " + ".join(chosen) or "(base only)", "n_features": len(feats),
                    "validation_ic": best, **tuned})
        print(f"  {year}: {log[-1]['groups']} ({len(feats)} features), validation IC {best:+.4f}, {tuned}")
    pd.DataFrame(log).to_csv(OUT / "study_e_selection.csv", index=False)

    preds = pd.read_csv(OUT / "study_b_predictions.csv", parse_dates=["date"])
    sel = df.loc[df["date"].dt.year >= mm.FIRST_TEST_YEAR, ["date", "ticker"]].assign(
        selected=pred[df["date"].dt.year >= mm.FIRST_TEST_YEAR].values)
    preds = preds.merge(sel, on=["date", "ticker"], how="left")

    preds.to_csv(OUT / "study_e_predictions.csv", index=False)

    print("\nPrediction quality, out of sample")
    rows = []
    for m in ["reversal", "gbrt_tuned", "selected"]:
        q = st.quality(preds, preds[m])
        rows.append({"model": m, **q})
        print(f"  {m:12} IC {q['IC']:+.4f} (t {q['t']:4.1f})  2015-20 {q['ic_2015_20']:+.4f}  "
              f"2021-26 {q['ic_2021_26']:+.4f}  spread {q['spread/yr']:+6.1%}/yr")
    pd.DataFrame(rows).to_csv(OUT / "study_e_quality.csv", index=False)

    print("\nPortfolios: 20 stocks, sell outside top 100, equal weight")
    st.stage_d(preds, models=["reversal", "gbrt_tuned", "selected"], out_file="study_e_portfolios.csv")


if __name__ == "__main__":
    main()
