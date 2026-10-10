# ai-trader

A small pet project: I wanted to see whether an AI could trade crypto better than a coin flip. So I let a few
bots trade on paper for a week and kept score.

**Spoiler: it could not.** Nobody made money, and the bot that flipped coins lost the most. No real money was
involved at any point.

## The idea

Every 15 minutes a script pulls live prices for 7 coins from Binance and asks each bot what it wants to do.
Some bots are Claude reading the market and answering "buy, sell or wait". Others are plain rules. Two are
there only for comparison: one buys Bitcoin once and holds it, one trades at random.

Everything is simulated, but with real prices and real exchange fees (0.25% per trade), so the score is honest.

## Who played

| Bot | What it does | Result |
|---|---|---|
| sonnet, opus | Claude as a careful day trader | −0.5%, −0.6% |
| multi | Claude picks the best of 7 coins | −0.8% |
| patient | Claude picks a coin, then is not allowed to panic-sell | −3.4% |
| degen | Claude with leverage and shorts (paper only) | −2.5% |
| aggro | Claude told to always be in a trade | −7.3% |
| rotate | rule: buy the coin that is rising fastest | −2.4% |
| range, grid | rules: buy dips, sell bounces | −1.7%, −1.8% |
| **hold** | **just holds Bitcoin** | **−4.3%** |
| random | flips a coin | −19.4% |

About 6 days, 91 trades, around 1,100 decisions by Claude.

## What I learned

- **Fees eat everything.** The random bot lost 3% from bad guesses and 16% from fees. The best rule bot was
  in profit before fees and in the red after them.
- **Trading more means losing faster.** The bots that barely traded finished near zero. The busy ones did not.
- **Claude is a decent risk manager and not a money printer.** It lost less than Bitcoin itself did that week,
  and still never made a profit, whatever style I gave it.
- **A lucky streak looks exactly like skill.** `rotate` was the leader for a day thanks to one good trade.
  When I ran the same rule over two years of history, it lost everything.
- **I then tested 646 other rule variations on up to 8 years of data.** Not one beat simply holding Bitcoin
  after fees. Details are in `research/REPORT.md` (in Russian).

## What is in the repo

- `trader.py` runs the bots and keeps the paper accounts in SQLite
- `brain.py` builds the market picture for Claude and checks its answers before any trade happens
- `dashboard.py` is a live terminal dashboard (the fun part)
- `research/` has the backtests that killed my hopes
- 71 tests, because fake money still deserves correct math

## Try it

```bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install rich ccxt numpy requests
.venv/bin/python trader.py tick       # one round of decisions
.venv/bin/python trader.py analyze    # the scoreboard
./watch                               # the dashboard: keys 1-4 switch screens, q quits
```

Prices come from the public Binance API, so no account is needed. The Claude bots are switched off by default;
the rule bots run without any AI.

Not financial advice. If anything, it is the opposite.
