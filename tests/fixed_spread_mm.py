"""
Fixed-spread market maker on top of the random-trader market.

Every REQUOTE_EVERY steps: cancel our quotes, post a bid at mid - HALF_SPREAD
and an ask at mid + HALF_SPREAD. Cash and inventory come only from our fills.

Run from the repo root:  python tests/fixed_spread_mm.py
"""
import math
import random

import orderbook as ob
from random_market import (N_ORDERS, SEED, MM_ID_START, START_PRICE,
                           get_mid, seed_book, make_order, maybe_cancel, track_traders)

HALF_SPREAD = 2      # ticks from mid
QUOTE_QTY = 5
REQUOTE_EVERY = 100  # steps


class Quoter:
    def __init__(self, half_spread=HALF_SPREAD, qty=QUOTE_QTY):
        self.half_spread = half_spread
        self.qty = qty
        self.cash = 0
        self.inventory = 0
        self.next_id = MM_ID_START
        self.live = {}       # our order ID -> [side, remaining qty]
        self.fills = []      # (signed qty, price), + = we bought

    def on_events(self, evts):
        """Apply our fills from any submit()/cancel() result."""
        for e in evts:
            if e.type != ob.EventType.Fill or e.order_id not in self.live:
                continue
            side, _ = self.live[e.order_id]
            signed = e.quantity if side == ob.Side.Buy else -e.quantity
            self.inventory += signed
            self.cash -= signed * e.price
            self.fills.append((signed, e.price))
            self.live[e.order_id][1] -= e.quantity
            if self.live[e.order_id][1] == 0:
                del self.live[e.order_id]

    def requote(self, engine, mid, t, bid_dist=None, ask_dist=None):
        """Cancel live quotes and post new ones around `mid`. Returns all events.
        Distances default to half_spread; they may be fractional (env actions)."""
        evts = []
        for oid in list(self.live):
            out = engine.cancel(oid, t)
            assert out[0].type == ob.EventType.Cancel, out  # we track remaining exactly
            evts += out
        self.live.clear()

        bid = math.floor(mid - (bid_dist or self.half_spread))
        ask = math.ceil(mid + (ask_dist or self.half_spread))
        for side, price in ((ob.Side.Buy, bid), (ob.Side.Sell, ask)):
            oid = self.next_id
            self.next_id += 1
            self.live[oid] = [side, self.qty]   # register first: we can fill on entry
            out = engine.submit(ob.NewOrder(id=oid, side=side, price=price,
                                            quantity=self.qty, timestamp=t))
            self.on_events(out)
            evts += out
        return evts

    def pnl(self, mid):
        """Mark-to-market: cash plus inventory valued at mid."""
        return self.cash + self.inventory * mid


def main(half_spread=HALF_SPREAD):
    rng = random.Random(SEED)
    engine = ob.Engine()
    resting = {}
    counts = {k: 0 for k in ("Ack", "Fill", "Cancel", "Reject")}
    mm = Quoter(half_spread)
    log = {"mid": [], "inventory": [], "pnl": []}

    next_id, t = seed_book(engine, rng, resting, 1, 0)
    last_mid = START_PRICE

    for step in range(N_ORDERS):
        t += 1
        mid = get_mid(engine)
        if mid is not None:
            last_mid = mid

        if step % REQUOTE_EVERY == 0:
            # our quote can hit a resting trader order, so traders see these events too
            track_traders(mm.requote(engine, last_mid, t), resting, counts)

        evts = engine.submit(make_order(rng, last_mid, next_id, t))
        next_id += 1
        mm.on_events(evts)
        track_traders(evts, resting, counts)
        counts["Cancel"] += maybe_cancel(engine, rng, resting, t)

        mid = get_mid(engine) or last_mid
        log["mid"].append(mid)
        log["inventory"].append(mm.inventory)
        log["pnl"].append(mm.pnl(mid))

    # self-checks: accounting rebuilt from the fill log, book matches our records
    assert mm.inventory == sum(q for q, _ in mm.fills)
    assert mm.cash == -sum(q * p for q, p in mm.fills)
    engine.assert_invariants()
    book_qty = sum(l.quantity for l in engine.bid_depth(10**6) + engine.ask_depth(10**6))
    assert book_qty == sum(resting.values()) + sum(r for _, r in mm.live.values())

    inv = log["inventory"]
    print(f"half spread {half_spread}: fills {len(mm.fills)}, "
          f"volume {sum(abs(q) for q, _ in mm.fills)}")
    print(f"  final inventory {mm.inventory} (min {min(inv)}, max {max(inv)})")
    print(f"  final PnL {log['pnl'][-1]:.1f} ticks, cash {mm.cash}")
    return log


if __name__ == "__main__":
    for hs in (1, 2, 5):
        main(hs)
