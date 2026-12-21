"""
Random-trader market simulation on the orderbook engine.

Run from the repo root:  python tests/random_market.py
(the compiled orderbook .pyd sits next to this file, so the import just works)
"""
import random

import orderbook as ob

N_ORDERS = 20_000
SEED = 42
MM_ID_START = 1_000_000  # trader IDs must stay below this

START_PRICE = 10_000     # ticks
SEED_LEVELS = 10         # initial levels per side
MAX_QTY = 10
P_MARKET = 0.10          # share of orders that are market orders
OFFSET_MEAN = 2.0        # limit price distance from mid, in ticks...
OFFSET_STD = 3.0         # ...negative draws cross the spread (aggressive limits)
MAX_RESTING = 200        # cancel oldest trader orders beyond this


def get_mid(engine):
    """Mid price in ticks, or None if either side of the book is empty."""
    bid, ask = engine.best_bid(), engine.best_ask()
    if bid is None or ask is None:
        return None
    return (bid.price + ask.price) / 2


def seed_book(engine, rng, resting, next_id, t):
    """Put SEED_LEVELS of liquidity on each side of START_PRICE. Returns (next_id, t)."""
    for i in range(1, SEED_LEVELS + 1):
        for side, price in ((ob.Side.Buy, START_PRICE - i), (ob.Side.Sell, START_PRICE + i)):
            t += 1
            qty = rng.randint(1, MAX_QTY)
            engine.submit(ob.NewOrder(id=next_id, side=side, price=price,
                                      quantity=qty, timestamp=t))
            resting[next_id] = qty
            next_id += 1
    return next_id, t


def make_order(rng, mid, order_id, t):
    """Return one random trader ob.NewOrder around `mid`."""
    side = rng.choice((ob.Side.Buy, ob.Side.Sell))
    qty = rng.randint(1, MAX_QTY)

    if rng.random() < P_MARKET:
        return ob.NewOrder(id=order_id, side=side, type=ob.OrderType.Market,
                           tif=ob.TimeInForce.IOC, quantity=qty, timestamp=t)

    offset = rng.gauss(OFFSET_MEAN, OFFSET_STD)
    price = round(mid - offset) if side == ob.Side.Buy else round(mid + offset)
    return ob.NewOrder(id=order_id, side=side, price=max(price, 1),
                       quantity=qty, timestamp=t)


def maybe_cancel(engine, rng, resting, t):
    """Cancel the oldest trader orders while more than MAX_RESTING are on the book.
    Returns how many were cancelled."""
    n = 0
    while len(resting) > MAX_RESTING:
        oldest = next(iter(resting))  # dicts keep insertion order
        evts = engine.cancel(oldest, t)
        assert evts[0].type == ob.EventType.Cancel, evts
        del resting[oldest]
        n += 1
    return n


def track_traders(evts, resting, counts, ids=range(MM_ID_START)):
    """Update `resting` and `counts` from one submit()'s events (trader IDs only)."""
    for e in evts:
        counts[e.type.name] += 1
        if e.order_id not in ids:
            continue
        if e.type == ob.EventType.Ack:        # quantity = what's left resting
            resting[e.order_id] = e.quantity
        elif e.type == ob.EventType.Fill and e.order_id in resting:
            resting[e.order_id] -= e.quantity
            if resting[e.order_id] == 0:
                del resting[e.order_id]


def main():
    rng = random.Random(SEED)
    engine = ob.Engine()
    resting = {}             # trader order ID -> remaining qty on the book
    counts = {k: 0 for k in ("Ack", "Fill", "Cancel", "Reject")}
    mids = []

    next_id, t = seed_book(engine, rng, resting, 1, 0)
    last_mid = START_PRICE

    for _ in range(N_ORDERS):
        assert next_id < MM_ID_START, "trader IDs ran into the MM ID range"
        t += 1

        mid = get_mid(engine)
        if mid is not None:
            last_mid = mid
        order = make_order(rng, last_mid, next_id, t)
        next_id += 1

        track_traders(engine.submit(order), resting, counts)
        counts["Cancel"] += maybe_cancel(engine, rng, resting, t)
        mids.append(get_mid(engine))

    engine.assert_invariants()
    book_qty = sum(l.quantity for l in engine.bid_depth(10**6) + engine.ask_depth(10**6))
    assert book_qty == sum(resting.values()), "resting dict out of sync with the book"
    valid = [m for m in mids if m is not None]
    print("events:", counts, "(each trade = 2 Fill events)")
    print(f"mid: start {START_PRICE}, end {valid[-1]}, min {min(valid)}, max {max(valid)}")
    print("steps with one-sided book:", len(mids) - len(valid))
    print("resting trader orders:", len(resting))
    print("bid depth:", [(l.price, l.quantity) for l in engine.bid_depth(5)])
    print("ask depth:", [(l.price, l.quantity) for l in engine.ask_depth(5)])
    return mids


if __name__ == "__main__":
    main()
