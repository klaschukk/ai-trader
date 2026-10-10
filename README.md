# ai-trader

A paper-trading lab that asks one question and answers it with data: **can an LLM, or a simple rule, make money
trading crypto on a small account after real fees?**

Short answer after 6 days of live paper trading and a walk-forward study on up to 8 years of history: **no.**
Nothing tested survives a 0.54% round-trip cost. The only thing that made money historically was Bitcoin itself
going up. The value of this repository is the system and the method that produced that answer.

No real money was ever traded. All balances are simulated against live Binance prices.

## What is in here

```
cron (every 15 min)
   └─ trader.py tick ──► market snapshot (7 coins: 1m/1h candles, order book, taker flow)
                         ├─ AI bots:   brain.py builds the context, Claude answers with JSON,
                         │             code validates it (stops, reward:risk, position limits)
                         ├─ rule bots: momentum rotation, mean reversion, grid, trend filter
                         ├─ baselines: buy-and-hold, random
                         └─ paper broker ──► SQLite (trades, decisions, equity curve)

dashboard.py   live terminal UI: overview, analysis, closed trades, AI reasoning
analysis.py    where each result comes from: edge before fees vs fees, win/loss sizes, exits
live.py        real-exchange mirror via ccxt (built and tested on a fake exchange, never switched on)
research/      backtest engine, strategy families, walk-forward validation, report
```

| File | Role |
|---|---|
| `trader.py` | Tick loop, paper broker (fees, slippage, pessimistic stop fills on 1m candles), rule strategies, report |
| `brain.py` | LLM traders: multi-timeframe context, futures positioning data, prompts, code-side discipline |
| `perp.py` | Paper perpetual futures: long/short, leverage, liquidation-aware stops |
| `grid.py` | Grid bot with resting-limit-order fill logic |
| `live.py` | Mirrors one paper bot to a real account: exchange-side stop or immediate close, size cap, kill switch |
| `dashboard.py` | `rich` TUI with four views, braille equity curves, coin switcher |
| `research/` | `backtest.py`, `strategies.py`, `walkforward.py`, `daily.py`, `REPORT.md` (in Russian) |

About 3,100 lines of Python, 71 unit tests.

## The live experiment

Fifteen bots were run on paper over 5.7 days (91 closed trades, about 1,100 LLM decisions). Fees are 0.25% per
side plus slippage, the level available on EU-licensed spot exchanges. Bitcoin fell about 4% over the period.
Two bots are left out of the table: `haiku` (retired on day 2 with no trades) and `unproven` (started on the
last day).

| Bot | Type | Net | Before fees | Fees | Closed trades |
|---|---|---|---|---|---|
| swing | AI (Claude Opus, 4h) | 0.00% | 0.00% | 0.00% | 0 |
| sonnet | AI (Claude Sonnet) | −0.47% | +0.15% | 0.62% | 2 |
| opus | AI (Claude Opus) | −0.64% | −0.14% | 0.50% | 4 |
| multi | AI, picks 1 of 7 coins | −0.79% | −0.24% | 0.55% | 5 |
| range | rule, mean reversion | −1.71% | −1.22% | 0.50% | 1 |
| grid | rule, 1% grid | −1.81% | −1.56% | 0.25% | 0 (lots open) |
| rotate | rule, momentum rotation | −2.35% | +2.13% | 4.48% | 9 |
| degen | AI, paper futures up to 10x | −2.54% | −2.17% | 0.37% | 4 |
| patient | AI pick + rule exits | −3.41% | −2.68% | 0.74% | 2 |
| **hold** | **baseline: buy BTC once** | **−4.34%** | | 0.25% | 0 |
| aggro | AI, always in the market | −7.27% | | | 14 |
| rule | baseline, volume breakout | −9.35% | −2.93% | 6.42% | 13 |
| random | baseline, coin flips | −19.43% | −3.05% | 16.38% | 36 |

What the live run showed:

- **Fees decide the outcome.** `rotate` was right before fees (+2.1%) and wrong after (−2.4%). `random` lost 3%
  on direction and 16% on fees.
- **The AI bots lost less than the market, and made nothing.** Stops and selectivity worked as risk control.
  No prompt style (cautious, active, multi-coin, leveraged, patient) produced a profit.
- **A three-trade winner is luck.** `rotate` led at +2.4% on a single good trade. The backtest reproduced its
  three live trades to within 0.07 percentage points each, then showed the same rule losing in every one of
  21 monthly windows.

## The research

After the live run, the leading rule and its alternatives were tested properly (`research/REPORT.md`).

**Method**

- Walk-forward only: parameters are fitted on one window and scored on the next, which the fit never saw.
- Parameter grids were written down before the first run and not changed afterwards.
- 0.54% round-trip cost everywhere; fills are pessimistic (stop before target inside a candle, gaps fill at the open).
- The daily dataset includes 199 delisted pairs, so dead coins are in the sample.
- The number of variants tried is reported: 646 across 9 rule families, plus 230 scalping variants.

**Results on unseen data**

| Tested | Result |
|---|---|
| Scalping, 230 variants, 30 days of 1m candles | 0 profitable at spot fees, even in-sample |
| 5 hourly families (rotation, momentum, breakouts, dip buying), 2 years, 21 folds | all negative: −13% to −94% |
| The live `rotate` rule, 630 days | −100%, negative in 21 of 21 folds |
| Momentum rotation on the top 20 coins, daily, 7 years | −96.5% |
| Donchian breakout on the top 20 coins, daily, 7 years | −42.9% |
| Hold BTC above its N-day average, daily, 7 years | +315% to +1951% depending on N; hold BTC: +709% |

The trend filter is the only family that stayed positive, and it still failed the acceptance gate: it does not
beat buy-and-hold under walk-forward selection, it is positive in only 13 of 29 folds, its drawdown is 33–69%,
and all of its profit comes from 5 trades out of 47. It reduces the worst year (−40% against −76%); it does not
create returns. It runs here as a bot named `unproven`, as a yardstick only.

## Running it

```bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install rich ccxt numpy requests

.venv/bin/python trader.py tick        # one decision round (cron runs this every 15 minutes)
.venv/bin/python trader.py report      # standings and the go/no-go gate
.venv/bin/python trader.py analyze     # edge vs fees, win/loss sizes, how trades ended
./watch                                # live dashboard: 1-4 switch views, c next coin, q quit

.venv/bin/python -m unittest test_brain test_live test_perp test_strategies research.test_backtest
```

Cron entry used in the experiment:

```
*/15 * * * * cd /path/to/ai-trader && flock -n data/tick.lock .venv/bin/python trader.py tick >> data/tick.log 2>&1
```

Market data comes from the public Binance API and needs no account. The AI bots call the Claude Code CLI
(`claude -p`) and are switched off in `PAUSED_BOTS`; the rule bots need no LLM. To reproduce the research, see
the last section of `research/REPORT.md`.

## Engineering notes

- **Model output is never trusted.** The LLM proposes; code enforces stop distance, minimum reward:risk after
  costs, one position per bot, daily entry and loss limits, and stops that only move in the trade's favour.
  A failed or malformed answer means no trade.
- **The paper broker is pessimistic on purpose.** Entry fees are part of the cost basis, stops are checked
  against every 1m candle between ticks, and a stop wins a tie with a target.
- **Real-money code is guarded in layers:** off by default, demo mode first, size cap, exchange-side stop or
  immediate close, drawdown kill switch, a `STOP` file, and a refusal to mirror the leveraged paper bot.
  It is tested against a fake exchange that models fees, locked balances and stop fills.
- **Concurrency:** SQLite in WAL mode, a read-only dashboard connection, and `flock` around ticks, after an
  early bug where a write lock held across a slow LLM call crashed the dashboard.
- **Every change to a bot was tested on a copy of the live database with a mocked model** before it touched
  the running experiment.

## Limits of the conclusion

- Six days of live trading is a short sample; the historical study is what carries the conclusion.
- Everything tested is long-only spot and looks only at price and volume. Shorts, cheap derivative fees,
  funding-rate or cross-exchange strategies were out of scope.
- Seven years of daily data contain two large Bitcoin rallies. Five trades producing all of a rule's profit
  is close to no statistical evidence.

Nothing here is financial advice. It is a record of an experiment that found no edge and says so.
