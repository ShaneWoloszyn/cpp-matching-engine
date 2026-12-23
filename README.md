# C++ Matching Engine + RL Market Maker

A limit order book matching engine written in C++, exposed to Python with pybind11, and used as the market for a reinforcement learning market-making agent.

- **Engine:** limit, market, IOC and FOK orders, partial fills, cancellation, and price-time priority (better price wins; same price goes to whoever arrived first). **2.43M orders/sec** on a single thread (p50 latency 300ns).
- **RL agent:** a PPO agent trained on a simulated market running on the engine. It matches the Avellaneda-Stoikov optimal quoting strategy (+4% risk-adjusted reward) and learned inventory-based quote skewing on its own.

---

## How the engine works

The book is two sorted maps — one for bids (descending), one for asks (ascending). Each price level holds a FIFO queue of resting orders. A separate hashmap stores an iterator into that queue for every live order, which is what makes cancellation O(1) instead of O(N).

When an order comes in, it walks the opposite side of the book level by level, consuming resting orders until it's filled or there's nothing left to match against. Whatever's left either rests on the book (GTC), gets cancelled (IOC), or rejects the whole thing (FOK).

---

## Build

Requires a C++17 compiler (MSVC 2022, GCC 11+ or Clang 13+), CMake 3.20+ and Python 3.9+. pybind11 is fetched automatically.

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cmake --install build --config Release
```

The install step copies the Python module (`orderbook`) into `tests/` and `rl/`.

---

## Tests

```bash
pytest tests/ -v
```

29 tests covering resting orders, full/partial fills, price-time priority, IOC/FOK/Market, cancellation, duplicate IDs, validation, and a 5000-op stress test with invariant checks.

---

## Benchmark

```bash
./build/bench
```

Mix of 60% passive limits, 20% aggressive limits, 10% market orders, 10% cancels.

```
Elapsed:     411 ms
Throughput:  2.43 M ops/sec

Latency:
  p50  : 300 ns
  p99  : 900 ns
  p99.9: 1700 ns
```

---

## RL market maker

A market maker posts a buy and a sell order around the current price and profits from the gap (the spread) when both get filled. The risk is **inventory**: if it keeps getting filled on one side, it builds up a position that loses money when the price moves. The agent's job is to choose its quotes so it collects the spread while keeping inventory under control.

### Pipeline

1. **Simulated market** (`rl/random_market.py`) — random traders send orders to the engine: 10% market orders, the rest limit orders priced around the current mid with a Gaussian offset, so some cross the spread and move the price. The oldest orders are cancelled once more than 200 are resting.
2. **Fixed-spread baseline** (`rl/fixed_spread_mm.py`) — re-quotes at mid ± N ticks every 100 steps and tracks cash, inventory and mark-to-market PnL from its own fills.
3. **Gymnasium environment** (`rl/mm_env.py`):
   - **Action:** bid and ask distance from mid, 1–5 ticks each (continuous).
   - **Observation:** inventory, time left, spread, recent mid change, scaled to about [-1, 1].
   - **Reward:** change in PnL − 0.003 × inventory².
   - **Episode:** 200 decisions × 100 market steps.
4. **PPO agent** (`rl/train_ppo.py`) — Stable-Baselines3 PPO with default settings, 100k steps (about 5 minutes on a laptop CPU).
5. **Avellaneda-Stoikov baseline** (`rl/avellaneda_stoikov.py`) — the classic closed-form strategy, using volatility σ and fill-rate decay κ measured from the market (`rl/measure_params.py`), with risk aversion γ tuned on separate seeds.
6. **Evaluation** (`rl/evaluate.py`) — every policy plays the same 50 unseen markets, with PPO's exploration turned off.

### Results

| Policy | Mean reward | Std | Worst | PnL | \|Inventory\| end | \|Inventory\| max |
|---|---|---|---|---|---|---|
| **PPO** | **640.7** | **75.9** | **435.9** | 692.2 | **7.3** | **21.0** |
| Avellaneda-Stoikov (γ = 0.001) | 614.4 | 82.5 | 388.3 | 657.6 | 16.1 | 26.8 |
| Fixed 1 tick | -487.0 | 1419.9 | -5518.0 | 767.7 | 52.2 | 74.8 |
| Fixed 2 ticks | 19.5 | 272.5 | -799.8 | 310.0 | 24.6 | 38.0 |
| Random | -57.0 | 201.9 | -611.5 | 140.5 | 18.5 | 28.9 |

- **PPO matches Avellaneda-Stoikov, with a small edge:** +26.4 reward per episode (standard error 11.6), better in 31 of 50 markets. It holds about half the inventory.
- **Quoting tight earns the most PnL but is not safe.** Fixed 1 tick has the highest PnL but lost 5518 in one market when inventory ran away. PPO gives up about 10% of that PnL for far lower risk.
- **PPO learned to skew its quotes against inventory**, the same idea behind Avellaneda-Stoikov, purely from the reward:

  | Inventory | Bid distance | Ask distance |
  |---|---|---|
  | Short (< -10) | 1.00 | 1.63 |
  | Flat | 1.14 | 1.00 |
  | Long (> 10) | 2.37 | 1.00 |

  When long, it quotes a wider bid and a tight ask to sell off inventory. When short, it does the reverse.

### Limitations

- **The simulated market is calm:** the mid drifts only about 10 ticks per episode, and the traders are random and don't react to the agent.
- **Avellaneda-Stoikov assumes fill rates fall off exponentially with distance.** Here they fall off more sharply beyond 2 ticks, where the traders' own orders sit, which is likely part of PPO's edge.
- One training run with one random seed and default PPO settings.

### Run it

```bash
pip install gymnasium stable-baselines3

python rl/random_market.py        # simulated market on its own
python rl/fixed_spread_mm.py      # fixed-spread baseline at 1, 2 and 5 ticks
python rl/mm_env.py               # env check + fixed and random baselines
python rl/train_ppo.py            # train PPO, saves rl/models/ppo_mm.zip
python rl/measure_params.py       # measure sigma and kappa
python rl/avellaneda_stoikov.py   # tune gamma
python rl/evaluate.py             # results table
```

---

## Engine: what's slow and what comes next

The two main bottlenecks in v1:

**std::map pointer chasing** — a red-black tree means every price level lookup is walking pointers across cache lines. Replacing it with a flat array indexed by price tick would cut this significantly for instruments with a bounded price range.

**Per-order heap allocation** — std::list allocates each node individually. Pre-allocating a pool of order structs and handing them out from a free list would eliminate most of that overhead.

---

## API

```cpp
engine.submit(order)   // returns vector of events (Ack, Fill, Cancel, Reject)
engine.cancel(id, ts)  // cancel a resting order by ID
engine.best_bid()      // top bid level
engine.best_ask()      // top ask level
engine.bid_depth(n)    // top N bid levels
engine.ask_depth(n)    // top N ask levels
```
