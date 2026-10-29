"""Chart-image CNN (after Jiang, Kelly & Xiu, "(Re-)Imag(in)ing Price Trends", 2023).

    python ml_cnn.py            (about 30-60 minutes on a laptop CPU)

Each sample is a picture of a stock's last 20 trading days, like a printed
price chart, and a convolutional neural network learns which shapes come
before a rising week. No features are hand-made: the network finds its own.

Images, 64 x 60 pixels, black and white (paper's 20-day format):
    each day 3 pixels wide: open tick (left), high-low bar (middle), close tick (right)
    a 20-day moving-average line
    volume bars in the bottom 12 rows
    prices scaled to the window's own range, so only the SHAPE matters
Samples: the same stock-weeks as ml_study.py (S&P 500, point-in-time members).
Label: 1 if the stock's next-week return is positive (paper's setup).

Network (laptop-sized version of the paper's: channels 16/32/64 instead of
64/128/256): 3 blocks of [5x3 convolution, batch norm, leaky ReLU, 2x1 max
pool], dropout 0.5, linear layer to 2 classes. Adam, learning rate 1e-3,
batch 256, early stopping on validation loss (patience 2, at most 8 epochs).
Average of 3 seeds.

Training as in the paper: one fit, no retraining.
    train 2012-06 .. 2016-12, validation 2017 (early stopping only),
    test 2018-01 .. 2026 (never seen in training or stopping)
For a fair comparison, boosted trees on the 35 ml_study features are also
trained once on the same window (tuned on 2017), next to the walk-forward
models from ml_study.py, simple reversal, and a CNN + trees average.
All of these settings were fixed before the first run.
"""
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import config
import ml_study as st

OUT = config.DATA_DIR / "ml"
H, W, PRICE_ROWS, VOL_ROWS = 64, 60, 51, 12
TRAIN_END, VALID_END = "2016-12-31", "2017-12-31"
SEEDS, MAX_EPOCHS, PATIENCE, BATCH = 3, 8, 2, 256


def load_ohlcv():
    sp = pd.read_csv(config.DATA_DIR / "sp500.csv")
    tickers = sp["Symbol"].str.replace(".", "-", regex=False).tolist()
    out = {}
    for t in tickers:
        f = config.DATA_DIR / "prices" / f"{t}.csv"
        if f.exists():
            out[t] = pd.read_csv(f, index_col=0, parse_dates=True).loc["2010-06-01":]
    return out


def draw(o, h, l, c, ma, v) -> np.ndarray:
    """Images for n windows at once. Inputs have shape (n, 20). Returns (n, 64, 60) uint8."""
    n = o.shape[0]
    img = np.zeros((n, H, W), dtype=np.uint8)
    lo = np.minimum(l.min(1), np.nanmin(ma, 1))[:, None]
    hi = np.maximum(h.max(1), np.nanmax(ma, 1))[:, None]
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    row = lambda x: np.clip(np.rint((hi - x) / span * (PRICE_ROWS - 1)), 0, PRICE_ROWS - 1).astype(int)
    ro, rh, rl, rc, rm = row(o), row(h), row(l), row(c), row(ma)
    vmax = np.where(v.max(1, keepdims=True) > 0, v.max(1, keepdims=True), 1.0)
    vh = np.rint(v / vmax * VOL_ROWS).astype(int)
    idx = np.arange(n)
    rows = np.arange(PRICE_ROWS)[None, :, None]
    bar = (rows >= rh[:, None, :]) & (rows <= rl[:, None, :])          # (n, 51, 20)
    vrows = np.arange(VOL_ROWS)[None, :, None]
    vbar = vrows >= (VOL_ROWS - vh[:, None, :])                          # (n, 12, 20)
    for d in range(20):
        x = 3 * d
        img[idx, ro[:, d], x] = 1
        img[:, :PRICE_ROWS, x + 1] |= bar[:, :, d]
        img[idx, rc[:, d], x + 2] = 1
        ok = ~np.isnan(ma[:, d])
        for dx in range(3):
            img[idx[ok], rm[ok, d], x + dx] = 1
        img[:, H - VOL_ROWS:, x + 1] |= vbar[:, :, d]
    return img


def build_images(samples: pd.DataFrame) -> np.ndarray:
    cache = OUT / "cnn_images.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    data = load_ohlcv()
    imgs = np.zeros((len(samples), H, W), dtype=np.uint8)
    for k, (t, g) in enumerate(samples.groupby("ticker")):
        d = data.get(t)
        if d is None:
            continue
        ma = d["Close"].rolling(20).mean().values
        pos = d.index.get_indexer(g["date"])
        ok = pos >= 19
        if not ok.any():
            continue
        p = pos[ok]
        win = p[:, None] + np.arange(-19, 1)[None, :]
        get = lambda col: d[col].values[win]
        imgs[g.index[ok]] = draw(get("Open"), get("High"), get("Low"), get("Close"), ma[win], get("Volume"))
        if k % 100 == 0:
            print(f"    images: {k} stocks")
    np.save(cache, imgs)
    return imgs


class ChartCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, ch = [], 1
        for out_ch in (16, 32, 64):
            layers += [nn.Conv2d(ch, out_ch, (5, 3), padding=(2, 1)), nn.BatchNorm2d(out_ch),
                       nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1))]
            ch = out_ch
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(64 * (H // 8) * W, 2))

    def forward(self, x):
        return self.head(self.features(x))


def batches(imgs, y, idx, shuffle, rng):
    order = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(order), BATCH):
        b = np.sort(order[i:i + BATCH])
        xb = torch.from_numpy(np.asarray(imgs[b], dtype=np.float32)[:, None])
        yield xb, (torch.from_numpy(y[b]) if y is not None else None), b


def train_one(imgs, y, tr, va, seed) -> nn.Module:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, lossf = ChartCNN(), nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state, bad = np.inf, None, 0
    for epoch in range(MAX_EPOCHS):
        t0 = time.time()
        model.train()
        for xb, yb, _ in batches(imgs, y, tr, True, rng):
            opt.zero_grad()
            lossf(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([lossf(model(xb), yb).item() for xb, yb, _ in batches(imgs, y, va, False, rng)])
        print(f"    seed {seed} epoch {epoch + 1}: validation loss {vl:.4f} [{time.time() - t0:.0f}s]")
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model.eval()


def predict(model, imgs, idx) -> np.ndarray:
    out = np.empty(len(idx), dtype=np.float32)
    rng = np.random.default_rng(0)
    pos = 0
    with torch.no_grad():
        for xb, _, b in batches(imgs, None, idx, False, rng):
            out[pos:pos + len(b)] = torch.softmax(model(xb), 1)[:, 1].numpy()
            pos += len(b)
    return out


def main():
    torch.set_num_threads(16)
    df = st.build().reset_index(drop=True)
    print(f"{len(df)} stock-weeks")
    print("Drawing chart images (cached after the first run)...")
    imgs = build_images(df[["date", "ticker"]])
    blank = np.asarray(imgs[:, :PRICE_ROWS].reshape(len(df), -1).max(1)) == 0  # no price history
    y = (df["fwd_ret"] > 0).astype(np.int64).values
    has_y = df["fwd_ret"].notna().values & ~blank
    tr = np.where((df["date"] <= TRAIN_END) & has_y)[0]
    va = np.where((df["date"] > TRAIN_END) & (df["date"] <= VALID_END) & has_y)[0]
    te = np.where((df["date"] > VALID_END) & ~blank)[0]
    print(f"train {len(tr)}, validation {len(va)}, test {len(te)} images")

    preds = df.loc[te, ["date", "ticker", "fwd_ret"]].copy()
    probs = []
    for seed in range(SEEDS):
        print(f"  training CNN seed {seed}...")
        model = train_one(imgs, y, tr, va, seed)
        probs.append(predict(model, imgs, te))
        torch.save(model.state_dict(), OUT / f"cnn_seed{seed}.pt")
    preds["cnn"] = np.mean(probs, axis=0)

    print("  boosted trees, trained once on the same window...")
    cols = st.ALL + ["sector"]
    fit, val = df.index[df["date"] <= TRAIN_END], df.index[(df["date"] > TRAIN_END) & (df["date"] <= VALID_END)]
    best = max(st.GRID, key=lambda p: st.weekly_ic(
        df.loc[val, "date"], st.gbrt(len(st.ALL), **p).fit(df.loc[fit, cols], df.loc[fit, "target"])
        .predict(df.loc[val, cols]), df.loc[val, "fwd_ret"]).mean())
    trees = st.gbrt(len(st.ALL), **best).fit(df.loc[df["date"] <= VALID_END, cols],
                                            df.loc[df["date"] <= VALID_END, "target"])
    preds["gbrt_once"] = trees.predict(df.loc[te, cols])

    wf = pd.read_csv(OUT / "study_b_predictions.csv", parse_dates=["date"])[
        ["date", "ticker", "reversal", "gbrt_tuned"]]
    preds = preds.merge(wf, on=["date", "ticker"], how="left")
    rank = lambda c: preds.groupby("date")[c].rank(pct=True)
    preds["cnn+trees"] = (rank("cnn") + rank("gbrt_once")) / 2
    preds.to_csv(OUT / "cnn_predictions.csv", index=False)

    print("\nPrediction quality, test 2018-2026")
    models = ["reversal", "gbrt_tuned", "gbrt_once", "cnn", "cnn+trees"]
    rows = []
    for m in models:
        q = st.quality(preds, preds[m])
        ic = st.weekly_ic(preds["date"], preds[m], preds["fwd_ret"])
        h1, h2 = ic.loc[:"2021-12-31"].mean(), ic.loc["2022-01-01":].mean()
        rows.append({"model": m, **q, "ic_2018_21": h1, "ic_2022_26": h2})
        print(f"  {m:11} IC {q['IC']:+.4f} (t {q['t']:4.1f})  2018-21 {h1:+.4f}  2022-26 {h2:+.4f}  "
              f"spread {q['spread/yr']:+6.1%}/yr")
    pd.DataFrame(rows).to_csv(OUT / "cnn_quality.csv", index=False)

    print("\nPortfolios 2018-2026: 20 stocks, sell outside top 100, equal weight")
    st.stage_d(preds, models=models, out_file="cnn_portfolios.csv")


if __name__ == "__main__":
    main()
