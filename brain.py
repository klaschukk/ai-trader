"""The LLM traders: multi-timeframe market context, an experienced-trader playbook,
and code-side discipline (stop limits, minimum reward:risk, stops only move up)."""
import glob
import json
import subprocess
from datetime import datetime, timezone

import requests

FAPI = "https://fapi.binance.com"
MIN_RR = 1.5              # reward:risk after costs a buy must offer
MIN_STOP_PCT = 0.3
LLM_TIMEOUT = 280

SYSTEM = """You are an experienced discretionary crypto trader managing a small BTC spot account.
Long-only: you can buy, sell what you hold, or wait. You are measured over weeks, after fees, against
buy-and-hold, a simple rule bot and a random bot. Your edge has to come from selectivity and risk control.

Costs: {FEE_PCT}% fee per side plus spread/slippage, round trip about {RT_PCT}%. A trade whose target is
less than ~3x the round-trip cost is not worth taking.

How you work at every check (every 15 minutes):
1. Top-down. Daily regime (trend, where price sits in the 30-day range), then the 1h trend (EMA20/EMA50,
   efficiency_24h: below 0.25 is chop, above 0.5 is a clean trend), then 15m price action and candles.
2. Levels. Nearest swing resistance/support and the 24h high/low. Do not buy right under resistance.
   Good entries sit near support / VWAP / EMA in an uptrend, or on a confirmed breakout.
3. Flow. Taker buy ratio, volume and trade count vs average. The order book imbalance is thin and easily
   spoofed: weak evidence on its own.
4. Positioning (perpetual futures). Funding: high positive = crowded longs, flush risk; negative = crowded
   shorts, squeeze fuel. Open interest: rising OI with rising price = new longs (trend fuel), rising OI with
   falling price = new shorts, falling OI = deleveraging. Long/short account ratio: the crowd is usually
   wrong at extremes.
5. Context. Sessions (Asia often quiet; EU open 07:00 UTC and US open 13:30 UTC bring volume and fake-outs),
   ETH as a risk-appetite check, Fear & Greed only at extremes.
6. Your own previous plans (my_recent_checks). Stay consistent; change your mind on new evidence, not noise.

Setups (name one, or "none"):
- trend-pullback: higher-timeframe uptrend, pullback into support/VWAP/EMA, selling fades, buyers return.
- breakout: clean break of a level with volume > 1.5x average and buyer aggression, not already far
  extended from VWAP.
- reclaim: a failed breakdown below support that is quickly reclaimed with strong buying.
- range-long: clear chop, buy near the bottom of the range with the stop just below it.
Avoid: chasing a big impulsive move, buying into resistance, low-volume drift, revenge trades after a loss.

Risk. The stop goes beyond the level that invalidates the idea (not an arbitrary percent), at most 3% away.
The target is the next meaningful level; reward:risk after costs must be at least 1.5 (code rejects worse).
Size (fraction of the account): 1.0 only for A+ setups with several confirming factors, 0.5 strong,
0.25 normal, 0.1 speculative or probing.
In a position: hold while the thesis is intact; sell when it is invalidated or momentum clearly fails near
the target; trail the stop up with new_stop_price to protect gains once the move goes your way (for example
to breakeven after +1R). Never move a stop down.

Reply with ONLY one JSON object, no prose and no code fences. All text fields in Russian.
{"analysis": "3-6 short sentences: regime, levels, flow, positioning, conclusion",
 "setup": "trend-pullback" | "breakout" | "reclaim" | "range-long" | "none",
 "action": "buy" | "sell" | "hold",
 "size": 0.1 | 0.25 | 0.5 | 1.0,
 "stop_price": number,
 "take_profit_price": number,
 "new_stop_price": number or null,
 "confidence": number 0..1,
 "plan": "one sentence: what you are waiting for / what would change your mind",
 "reason": "one short sentence for the log"}
size, stop_price and take_profit_price are required for buy. new_stop_price only while holding."""


AGGRESSIVE = """

STYLE OVERRIDE - you are the team's ACTIVE momentum day-trader and this overrides the selectivity above.
Your default is to HOLD A POSITION. Stay flat only when the short-term picture is clearly bearish (1h trend
down, sellers in control, price losing VWAP). Otherwise buy now: no need to wait for a perfect setup, for a
pullback or for a breakout confirmation. Use a tight stop just under the nearest level or recent 15m low
(usually 0.3-0.8% away) and a realistic target; for you the code only requires the target to cover the
round-trip cost. Holding 15 minutes to a few hours is normal. Cut losers fast, re-enter when the picture
turns up again, trail the stop as soon as the trade is in profit."""
MIN_RR_AGGRESSIVE = 0.0   # target must at least pay the round trip

DAYTRADE = """

STYLE OVERRIDE - you are an ACTIVE intraday day-trader and this overrides the selectivity above.
Aim to be in a long trade during the day whenever the intraday picture is constructive; stay flat only when
it is clearly bearish (1h trend down, sellers in control, price below VWAP and falling). You do not need an
A+ setup, a perfect pullback or a confirmed breakout.
Stops: put the stop BELOW STRUCTURE - under intraday.low_last_hour (the lowest low of the last four 15m
candles) or a nearer swing support below it, never inside the normal 15m noise. The code moves any tighter
stop down to that low. Targets: the next resistance or VWAP-band, at least ~2x the stop distance when the
room is there. Trail the stop to breakeven once the trade is +1R, then under each new higher 15m low.
Cut the trade when the 1h structure breaks; re-enter when it turns constructive again."""
MIN_RR_DAYTRADE = 0.25    # target must clearly exceed the round trip, but no A+ filter

SWING = """

STYLE OVERRIDE - you are a SWING trader and this overrides the intraday focus above. You are consulted only
every 4 hours, so ignore 15m noise and trade the daily and 4h structure (daily, last_12_candles_4h, levels).
Enter when the daily/4h picture offers a move of 3-6% or more: trend continuation after a pullback into
4h/daily support, or a reclaim of a key daily level. Hold for one to several days. Stop under the 4h/daily
swing low, typically 1.5-5% away (max 6%). Target the next daily level. Trail the stop under new 4h higher
lows. Fees barely matter at this horizon; being on the right side of the daily trend does."""
SWING_MAX_STOP_PCT = 6.0


MULTI = """

BASKET - you trade several liquid coins (market.coins), not only BTC. Hold at most ONE position at a time.
Each check, compare the coins and pick the one with the clearest constructive intraday setup and the most room
to its next resistance. Altcoins move 1.5-3x more than BTC, so targets beyond the round-trip cost are easier,
but their stops must sit under their own structure (the code enforces each coin's last-hour low).
BTC leads: avoid buying altcoins while BTC is dumping (market.btc). Every buy must name "symbol" exactly as in
market.coins (e.g. "SOLUSDT"). "sell" always sells the coin you hold; new_stop_price is in that coin's price.
All prices you write must be in the chosen coin's own units."""


DEGEN = """

PERPETUAL FUTURES MODE (paper) - this overrides "long-only", the spot cost figures and the action list above.
You trade USDT perpetual futures on the basket: you may go LONG or SHORT, with leverage 1-10x, one position
at a time. Fees are 0.05% per side (round trip ~0.14% with slippage). Your mandate: grow the account fast,
fearless but rational. Trade WITH the 1h/4h trend: short weak coins in downtrends, long strong coins in
uptrends; shorting a falling market is as valid as buying a rising one. Funding (market.coins.*.funding) shows
crowding: strongly positive = crowded longs, negative = crowded shorts.
Sizing: "size" is the fraction of the account used as margin (0.1, 0.25, 0.5, 1.0); exposure = size x leverage.
Liquidation sits roughly 1/leverage away; the code lowers your leverage so the stop always fires well before
liquidation, so a wide stop means lower leverage. Long stops go under the last-hour low, short stops above
the last-hour high (the code enforces it). Reward:risk after costs must be at least 1.2.
Actions: "long", "short", "close" (closes the open position), "hold" (may carry new_stop_price to trail).
For long/short include "symbol", "leverage", "size", "stop_price", "take_profit_price" in that coin's units."""


PATIENT = """

TREND-RIDER STYLE - this overrides the intraday selectivity above. Your edge is picking the STRONGEST coin
and then leaving the trade alone. Entry: the coin with the best relative strength right now (1h and 4h returns
versus the other coins and versus BTC), trading above its 4h VWAP with buyers and above-average volume.
Use size 1.0 on a clear leader, 0.5 otherwise. The code sets the stop at least 2% away and the target at
least 3% away, so give the stop_price and take_profit_price you would use at those distances or wider.
Once in, do NOT react to 15-minute noise or a failed micro-breakout: the code ignores "sell" while the coin is
still above its 4h VWAP. Ask to sell only when it has lost the VWAP and the 1h structure is broken. If no coin
shows real leadership, hold cash."""
PATIENT_MIN_STOP_PCT, PATIENT_MIN_TP_PCT, MIN_RR_PATIENT = 2.0, 3.0, 0.9


def patient_exits(d):
    """Give the trade room: the stop no closer than 2%, the target no closer than 3%."""
    if d.get("action") == "buy":
        d["stop_pct"] = max(d["stop_pct"], PATIENT_MIN_STOP_PCT)
        d["take_profit_pct"] = max(d["take_profit_pct"], PATIENT_MIN_TP_PCT)
    return d


def system_prompt(fee, slip, aggressive=False, daytrade=False, swing=False, multi=False, degen=False, patient=False):
    return (SYSTEM.replace("{FEE_PCT}", f"{fee * 100:g}")
            .replace("{RT_PCT}", f"{(fee + slip) * 200 + 0.02:.2f}")) + (AGGRESSIVE if aggressive else "") \
        + (DAYTRADE if daytrade and not degen else "") + (SWING if swing else "") + (MULTI if multi else "") \
        + (DEGEN if degen else "") + (PATIENT if patient else "")


def sig(x, n=6):
    """Round to significant digits so 0.1234 DOGE and 86000 BTC both stay readable."""
    return float(f"{x:.{n}g}")


# ---------------------------------------------------------------- indicators

def ema(vals, n):
    k, e = 2 / (n + 1), vals[0]
    for v in vals[1:]:
        e = v * k + e * (1 - k)
    return e


def atr_pct(kl, n=14):
    trs = []
    for i in range(1, len(kl)):
        h, low, prev = float(kl[i][2]), float(kl[i][3]), float(kl[i - 1][4])
        trs.append(max(h - low, abs(h - prev), abs(low - prev)))
    return sum(trs[-n:]) / min(n, len(trs)) / float(kl[-1][4]) * 100


def efficiency(closes):
    """1 = straight-line trend, ~0 = pure chop."""
    path = sum(abs(closes[i] - closes[i - 1]) for i in range(1, len(closes)))
    return abs(closes[-1] - closes[0]) / path if path else 0


def swing_levels(kl, price, width=2):
    highs, lows = [], []
    for i in range(width, len(kl) - width):
        window = kl[i - width:i + width + 1]
        h, low = float(kl[i][2]), float(kl[i][3])
        if h >= max(float(k[2]) for k in window):
            highs.append(h)
        if low <= min(float(k[3]) for k in window):
            lows.append(low)
    res = sorted({sig(h) for h in highs if h > price})[:3]
    sup = sorted({sig(low) for low in lows if low < price}, reverse=True)[:3]
    return res, sup


def candles_15m(k1):
    out = []
    first = next((i for i, k in enumerate(k1) if (k[0] // 60000) % 15 == 0), 0)   # align to :00/:15/:30/:45
    for i in range(first, len(k1), 15):
        g = k1[i:i + 15]
        v = sum(float(k[5]) for k in g)
        tb = sum(float(k[9]) for k in g)
        out.append([datetime.fromtimestamp(g[0][0] / 1000, timezone.utc).strftime("%H:%M"),
                    round(float(g[0][1])), round(max(float(k[2]) for k in g)), round(min(float(k[3]) for k in g)),
                    round(float(g[-1][4])), round(v, 1), round(tb / v * 100) if v else 50])
    return out


def minutes_until(hour, minute, now):
    m = (hour * 60 + minute) - (now.hour * 60 + now.minute)
    return m if m >= 0 else m + 1440


# ---------------------------------------------------------------- market context

def market_context(snap, get, symbol="BTCUSDT"):
    """Everything an experienced trader would glance at, as compact JSON. Each block is optional."""
    f = snap["features"]
    price = f["price"]
    now = datetime.now(timezone.utc)
    ctx = {"now_utc": now.strftime("%Y-%m-%d %H:%M"), "price": price}

    def block(name, fn):
        try:
            ctx[name] = fn()
        except Exception as e:
            ctx[name] = f"unavailable ({type(e).__name__})"

    def daily():
        kd = get("klines", symbol=symbol, interval="1d", limit=31)
        closes = [float(k[4]) for k in kd]
        hi, lo = max(float(k[2]) for k in kd[-30:]), min(float(k[3]) for k in kd[-30:])
        return {"ret_7d_pct": round((price / closes[-8] - 1) * 100, 2),
                "ret_30d_pct": round((price / closes[-31] - 1) * 100, 2),
                "price_vs_sma20d_pct": round((price / (sum(closes[-20:]) / 20) - 1) * 100, 2),
                "position_in_30d_range_pct": round((price - lo) / (hi - lo) * 100) if hi > lo else 50,
                "range_30d": [round(lo), round(hi)],
                "atr14_daily_pct": round(atr_pct(kd), 2),
                "last_7_daily_closes": [round(c) for c in closes[-8:-1]]}

    def hourly():
        kh = get("klines", symbol=symbol, interval="1h", limit=73)   # last one is the forming hour
        closes = [float(k[4]) for k in kh]
        e20, e50 = ema(closes, 20), ema(closes, 50)
        trend = "up" if price > e20 > e50 else "down" if price < e20 < e50 else "mixed"
        res, sup = swing_levels(kh, price)
        return {"trend": trend, "ema20": round(e20), "ema50": round(e50),
                "efficiency_24h": round(efficiency(closes[-24:]), 2),
                "atr14_1h_pct": round(atr_pct(kh), 3),
                "high_24h": round(max(float(k[2]) for k in kh[-24:])),
                "low_24h": round(min(float(k[3]) for k in kh[-24:])),
                "swing_resistance_above": res, "swing_support_below": sup}

    def derivatives():
        out = {}
        pi = requests.get(f"{FAPI}/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=10).json()
        out["funding_rate_pct_per_8h"] = round(float(pi["lastFundingRate"]) * 100, 4)
        oi = requests.get(f"{FAPI}/futures/data/openInterestHist",
                          params={"symbol": symbol, "period": "1h", "limit": 25}, timeout=10).json()
        v = [float(x["sumOpenInterest"]) for x in oi]
        out["open_interest_change_pct"] = {"1h": round((v[-1] / v[-2] - 1) * 100, 2),
                                           "4h": round((v[-1] / v[-5] - 1) * 100, 2),
                                           "24h": round((v[-1] / v[0] - 1) * 100, 2)}
        ls = requests.get(f"{FAPI}/futures/data/globalLongShortAccountRatio",
                          params={"symbol": symbol, "period": "1h", "limit": 25}, timeout=10).json()
        out["long_short_account_ratio"] = {"now": float(ls[-1]["longShortRatio"]),
                                           "24h_ago": float(ls[0]["longShortRatio"])}
        tk = requests.get(f"{FAPI}/futures/data/takerlongshortRatio",
                          params={"symbol": symbol, "period": "1h", "limit": 4}, timeout=10).json()
        out["futures_taker_buy_sell_ratio_last_4h"] = [round(float(x["buySellRatio"]), 3) for x in tk]
        return out

    def cross():
        eth = get("ticker/24hr", symbol="ETHUSDT")
        out = {"eth_24h_pct": round(float(eth["priceChangePercent"]), 2)}
        try:
            fng = requests.get("https://api.alternative.me/fng/?limit=1", timeout=10).json()["data"][0]
            out["fear_greed"] = f"{fng['value']} ({fng['value_classification']})"
        except Exception:
            pass
        return out

    block("daily", daily)
    block("hourly", hourly)
    block("last_12_candles_4h", lambda: {
        "columns": ["utc", "open", "high", "low", "close", "volume_btc"],
        "rows": [[datetime.fromtimestamp(k[0] / 1000, timezone.utc).strftime("%m-%d %H:%M"), round(float(k[1])),
                  round(float(k[2])), round(float(k[3])), round(float(k[4])), round(float(k[5]))]
                 for k in get("klines", symbol=symbol, interval="4h", limit=12)]})
    ctx["intraday"] = {k: f[k] for k in ("ret_15m_pct", "ret_1h_pct", "ret_4h_pct", "price_vs_vwap_4h_pct",
                                         "volatility_1h_pct", "volume_15m_vs_4h_avg", "trades_15m_vs_4h_avg",
                                         "taker_buy_ratio_15m", "taker_buy_ratio_1h", "book_imbalance_top20",
                                         "spread_bps")}
    ctx["intraday"]["vwap_4h"] = round(snap["vwap"])
    ctx["intraday"]["low_last_hour"] = round(min(float(k[3]) for k in snap["candles"][-60:]))
    ctx["last_16_candles_15m"] = {"columns": ["utc", "open", "high", "low", "close", "volume_btc", "taker_buy_%"],
                                  "rows": candles_15m(snap["candles"])}
    block("derivatives", derivatives)
    block("cross_market", cross)
    ctx["session"] = {"now": f["session_utc"], "minutes_to_eu_open": minutes_until(7, 0, now),
                      "minutes_to_us_open": minutes_until(13, 30, now)}
    return ctx


# ---------------------------------------------------------------- prompt / call / validation

def build_prompt(con, bot, ctx, now, max_entries, price=None):
    price = price or ctx["price"]
    holding = bot["qty"] > 0
    trades = con.execute("SELECT ts, side, price, pnl, reason FROM trades WHERE bot=? ORDER BY id DESC LIMIT 6",
                         (bot["name"],)).fetchall()
    pnls = [r[0] for r in con.execute("SELECT pnl FROM trades WHERE bot=? AND side IN ('sell','cover')", (bot["name"],))]
    checks = con.execute("SELECT ts, action, detail FROM decisions WHERE bot=? ORDER BY id DESC LIMIT 4",
                         (bot["name"],)).fetchall()
    equity = bot["cash"] + bot["qty"] * price

    def hhmm(ts):
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%m-%d %H:%M")

    recent_checks = []
    for r in checks:
        d = json.loads(r["detail"])
        recent_checks.append({"utc": hhmm(r["ts"]), "action": r["action"], "setup": d.get("setup"),
                              "plan": d.get("plan"), "reason": d.get("reason")})
    account = {
        "equity_usdt": round(equity, 3), "return_since_start_pct": round((equity / bot["start"] - 1) * 100, 2),
        "closed_trades": len(pnls), "wins": sum(1 for p in pnls if p > 0),
        "cash_usdt": round(bot["cash"], 3),
        "position_btc": bot["qty"],
        "entries_used_today": f"{bot['entries_today']}/{max_entries}",
    }
    if holding:
        account |= {"holding_symbol": bot["symbol"], "entry_price_incl_fee": sig(bot["entry"]),
                    "unrealized_pnl_pct": round((price / bot["entry"] - 1) * 100, 3),
                    "stop_price": sig(bot["stop"]), "take_profit_price": sig(bot["tp"]) or None,
                    "minutes_in_position": round((now - bot["entry_ts"]) / 60)}
    account["my_recent_trades"] = [{"utc": hhmm(r["ts"]), "side": r["side"], "price": sig(r["price"]),
                                    "pnl_usdt": round(r["pnl"], 4), "note": r["reason"][:80]} for r in trades]
    return json.dumps({"market": ctx, "my_account": account, "my_recent_checks": recent_checks},
                      ensure_ascii=False, separators=(",", ":"))


def claude_bin():
    found = sorted(glob.glob("/root/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude"),
                   key=lambda p: [int(x) if x.isdigit() else x
                                  for x in p.split("claude-code-")[1].split("-")[0].split(".")])
    return found[-1] if found else "claude"


def ask(model, prompt, system, cwd):
    """One Claude call through the subscription. Any failure becomes a 'hold' (no answer = no trade)."""
    cmd = [claude_bin(), "-p", prompt, "--model", model, "--tools", "", "--system-prompt", system,
           "--no-session-persistence", "--output-format", "json"]
    text = ""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=LLM_TIMEOUT, cwd=cwd)
        text = json.loads(out.stdout)["result"]
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except Exception as e:
        return {"action": "hold", "reason": f"LLM error: {type(e).__name__}: {str(e)[:150]} {text[:100]}"}


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None


def validate(d, bid, ask_px, bot, fee, slip, max_stop_pct, min_rr=MIN_RR, structure_low=None):
    """Turn the model's answer into an executable decision; discipline lives here, not in the prompt."""
    if d.get("action") not in ("buy", "sell", "hold"):
        return {"action": "hold", "reason": f"bad LLM output: {json.dumps(d, ensure_ascii=False)[:200]}"}
    d = dict(d)
    holding = bot["qty"] > 0
    if d["action"] == "buy":
        entry = ask_px * (1 + slip)
        stop = num(d.get("stop_price"))
        if stop is None or stop >= entry:
            stop = entry * (1 - 1.5 / 100)
            d["note"] = "stop missing/invalid -> 1.5%"
        if structure_low and stop > structure_low * 0.999:   # never inside the last hour's noise
            stop = structure_low * 0.999
            d["note"] = f"stop moved under last-hour low {structure_low:.0f}"
        stop = min(max(stop, entry * (1 - max_stop_pct / 100)), entry * (1 - MIN_STOP_PCT / 100))
        risk = entry - stop
        tp = num(d.get("take_profit_price"))
        if tp is None or tp <= entry:
            return dict(d, action="hold", blocked="no valid take-profit")
        cost = entry * (2 * fee + 2 * slip)
        rr = (tp - entry - cost) / (risk + cost)
        d["rr_after_costs"] = round(rr, 2)
        if rr < min_rr:
            return dict(d, action="hold", blocked=f"reward:risk {rr:.2f} < {min_rr}")
        d["size"] = d.get("size") if d.get("size") in (0.1, 0.25, 0.5, 1.0, 1) else 0.25
        d["stop_pct"] = round((1 - stop / entry) * 100, 4)
        d["take_profit_pct"] = round((tp / entry - 1) * 100, 4)
    if holding:
        new_stop = num(d.get("new_stop_price"))
        if new_stop and new_stop > bot["stop"] and new_stop < bid * 0.999:
            d["trail_to"] = new_stop
    return d


# ---------------------------------------------------------------- basket of coins

def coin_summary(snap, get):
    """Compact per-coin picture for the basket bot: intraday flow plus 1h trend and levels."""
    f = snap["features"]
    price = f["price"]
    kh = get("klines", symbol=snap["symbol"], interval="1h", limit=73)
    closes = [float(k[4]) for k in kh]
    e20, e50 = ema(closes, 20), ema(closes, 50)
    res, sup = swing_levels(kh, price)
    return {
        "price": sig(price), "ret_15m_pct": f["ret_15m_pct"], "ret_1h_pct": f["ret_1h_pct"],
        "ret_4h_pct": f["ret_4h_pct"], "ret_24h_pct": f["ret_24h_pct"],
        "trend_1h": "up" if price > e20 > e50 else "down" if price < e20 < e50 else "mixed",
        "ema20_1h": sig(e20), "ema50_1h": sig(e50), "efficiency_24h": round(efficiency(closes[-24:]), 2),
        "atr14_1h_pct": round(atr_pct(kh), 2), "vwap_4h": sig(snap["vwap"]),
        "price_vs_vwap_4h_pct": f["price_vs_vwap_4h_pct"], "volume_15m_vs_4h_avg": f["volume_15m_vs_4h_avg"],
        "taker_buy_ratio_15m": f["taker_buy_ratio_15m"], "taker_buy_ratio_1h": f["taker_buy_ratio_1h"],
        "high_24h": sig(max(float(k[2]) for k in kh[-24:])), "low_24h": sig(min(float(k[3]) for k in kh[-24:])),
        "low_last_hour": sig(min(float(k[3]) for k in snap["candles"][-60:])),
        "resistance_above": res, "support_below": sup,
    }


def multi_context(snaps, get, coins):
    now = datetime.now(timezone.utc)
    ctx = {"now_utc": now.strftime("%Y-%m-%d %H:%M"), "coins": {}}
    for c in coins:
        if c in snaps:
            try:
                ctx["coins"][c] = coin_summary(snaps[c], get)
            except Exception as e:
                ctx["coins"][c] = f"unavailable ({type(e).__name__})"
    try:   # perp funding per coin, one request for all symbols
        funding = {x["symbol"]: float(x["lastFundingRate"]) * 100
                   for x in requests.get(f"{FAPI}/fapi/v1/premiumIndex", timeout=10).json()}
        for c, summary in ctx["coins"].items():
            if isinstance(summary, dict) and c in funding:
                summary["funding_pct_8h"] = round(funding[c], 4)
    except Exception:
        pass
    btc = snaps.get("BTCUSDT")
    if btc:
        ctx["btc"] = {k: btc["features"].get(k) for k in ("ret_1h_pct", "ret_4h_pct", "ret_24h_pct", "fear_greed_index")}
    ctx["session"] = {"now": snaps[coins[0]]["features"]["session_utc"] if coins[0] in snaps else None}
    return ctx


def pick_symbol(d, holding, held_symbol, available):
    """Basket bots: a buy must name a coin we have data for; sells and holds always refer to the held coin."""
    d = dict(d)
    if holding or d.get("action") != "buy":
        d["symbol"] = held_symbol
        return d
    sym = str(d.get("symbol") or "").upper()
    if sym and not sym.endswith("USDT"):
        sym += "USDT"
    if sym not in available:
        return {"action": "hold", "reason": f"bad symbol {d.get('symbol')!r}: {d.get('reason', '')}"[:200]}
    d["symbol"] = sym
    return d
