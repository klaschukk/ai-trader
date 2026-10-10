"""Download and cache candles for the research backtests (no AI, public Binance data only).

  .venv/bin/python research/fetch_data.py            # 1h x 730 days, 15m x 90 days, top-28 USDT pairs + the live 7
  .venv/bin/python research/fetch_data.py live7 15m 730   # only the live 7, one interval, N days (rotate baseline)
  .venv/bin/python research/fetch_data.py daily           # 1d since 2018 for EVERY USDT pair, delisted ones too
Writes data/research/<SYMBOL>_<interval>.csv.gz and data/research/universe.json.
"""
import csv
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import trader  # noqa: E402

OUT = trader.ROOT / "data" / "research"
PLAN = {"1h": 730, "15m": 90}          # interval -> days of history
STEP_MS = {"1h": 3_600_000, "15m": 900_000, "1d": 86_400_000}
DAILY_FROM_MS = 1_514_764_800_000      # 2018-01-01
TOP_N = 28
# not tradable alpha: stablecoins, wrapped/pegged assets, fiat and gold tokens
SKIP = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "USD1", "USDE", "XUSD", "BFUSD", "PYUSD", "RLUSD",
        "EUR", "EURI", "AEUR", "GBP", "TRY", "BRL", "WBTC", "WBETH", "WETH", "BNSOL", "PAXG", "XAUT", "USTC"}
COLS = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"]


def universe():
    """The live 7 first, then the most liquid other USDT pairs by 24h quote volume, picked today.
    Picking by today's volume is a look-ahead on the universe (survivors only); results on the live 7 are
    reported separately for that reason."""
    tickers = trader.get("ticker/24hr")
    rows = sorted(((float(t["quoteVolume"]), t["symbol"]) for t in tickers
                   if t["symbol"].endswith("USDT") and t["symbol"][:-4] not in SKIP
                   and not t["symbol"][:-4].endswith(("UP", "DOWN", "BULL", "BEAR"))), reverse=True)
    picked = list(trader.COINS)
    for vol, sym in rows:
        if len(picked) >= TOP_N:
            break
        if sym not in picked:
            picked.append(sym)
    return picked, {sym: vol for vol, sym in rows if sym in picked}


def download(symbol, interval, days, now_ms):
    step = STEP_MS[interval]
    end = now_ms // step * step            # open time of the candle still forming: excluded
    start = end - days * 86_400_000
    out = []
    while start < end:
        chunk = trader.get("klines", symbol=symbol, interval=interval, startTime=start, endTime=end - 1, limit=1000)
        if not chunk:
            break
        out += [[k[0], k[1], k[2], k[3], k[4], k[5], k[7], k[8], k[9]] for k in chunk if k[0] < end]
        start = chunk[-1][0] + step
        time.sleep(0.05)
    return out


def daily(now_ms):
    """Daily candles of every USDT spot pair Binance ever listed (status BREAK = delisted, still served):
    a universe without survivorship bias. 8 download threads."""
    from concurrent.futures import ThreadPoolExecutor
    out = OUT / "daily"
    out.mkdir(parents=True, exist_ok=True)
    info = trader.get("exchangeInfo")["symbols"]
    syms = {x["symbol"]: x["status"] for x in info if x["quoteAsset"] == "USDT" and x["baseAsset"] not in SKIP
            and not x["baseAsset"].endswith(("UP", "DOWN", "BULL", "BEAR"))}
    days = (now_ms - DAILY_FROM_MS) // 86_400_000

    def one(sym):
        for attempt in range(3):
            try:
                rows = download(sym, "1d", days, now_ms)
                break
            except Exception as e:      # noqa: BLE001 - a failed pair is reported, not silently dropped
                rows, err = None, str(e)[:80]
                time.sleep(2)
        if rows is None:
            return sym, -1, err
        with gzip.open(out / f"{sym}_1d.csv.gz", "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            w.writerows(rows)
        return sym, len(rows), ""

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, sorted(syms)))
    failed = {s: e for s, n, e in res if n < 0}
    meta = {"fetched_ms": now_ms, "status": syms, "rows": {s: n for s, n, _ in res if n >= 0}, "failed": failed}
    (out / "universe.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(meta['rows'])} pairs saved, {len(failed)} failed: {failed}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    if sys.argv[1:2] == ["daily"]:
        return daily(now_ms)
    meta_path = OUT / "universe.json"
    if sys.argv[1:2] == ["live7"]:          # extend one interval for the live coins, keep the rest of the cache
        meta = json.loads(meta_path.read_text())
        symbols, plan = trader.COINS, {sys.argv[2]: int(sys.argv[3])}
    else:
        symbols, vols = universe()
        meta = {"fetched_ms": now_ms, "live7": trader.COINS, "symbols": symbols, "quote_volume_24h": vols,
                "rows": {}}
        plan = PLAN
    for sym in symbols:
        for interval, days in plan.items():
            rows = download(sym, interval, days, now_ms)
            with gzip.open(OUT / f"{sym}_{interval}.csv.gz", "wt", newline="") as f:
                w = csv.writer(f)
                w.writerow(COLS)
                w.writerows(rows)
            meta["rows"][f"{sym}_{interval}"] = len(rows)
            print(f"{sym:12s} {interval:4s} {len(rows):6d} candles", flush=True)
    meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
