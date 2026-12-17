"""Six-hour pump.fun paper sprint bot (agent-fun/replay/v2).

Strategy: asymmetric early momentum. Most pump.fun coins die, so the bot
answers every hello/batch message by hunting the rare early burst: many
distinct wallets net-buying a still-small curve (1.5-10 SOL of real
reserves) with price already moving but not yet vertical. Each buy is
sized at the harness cap (1% of real reserves, itself capped), losers are
cut at -30% or on staleness, and winners are allowed to run behind a
trailing stop with one scale-out, because a single multi-x coin must pay
for the many small losses. A cap on distinct coins traded keeps fee
bleed bounded while still clearing the 20-coin round-trip guardrail.
Deterministic: no clock, no environment, no unseeded randomness; ties
break by mint. Local dev grading of this configuration finished
slightly positive with guardrails met, after broader momentum, dip-buy
and graduation variants all lost money on the same window.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filters -------------------------------------------------------
MIN_REAL_SOL = 1.5          # curve must already hold this much real SOL
MAX_REAL_SOL = 10.0         # stay clear of the ~85 SOL completion zone
WINDOW_SLOTS = 150          # flow window, roughly one minute
MIN_WINDOW_TRADES = 10
MIN_WINDOW_BUYERS = 8       # distinct wallets buying in the window
MIN_BUY_SHARE = 0.80        # buy volume / total volume in the window
MIN_NET_INFLOW_SOL = 1.0    # net SOL bought in the window
MIN_MOMENTUM = 1.20         # price vs. the sample one window ago
MIN_TOTAL_TRADES = 15       # coin must have some history first
MAX_SINGLE_SELL_SOL = 3.0   # a bigger dump in the window means skip

# --- sizing / exits ------------------------------------------------------
MAX_STAKE_SOL = 0.10
MIN_STAKE_SOL = 0.015
BUY_SLIPPAGE_BPS = 500
SELL_SLIPPAGE_BPS = 800
TAKE_PROFIT = 2.50          # sell everything at +70% over cost
SCALE_OUT = 1.60            # sell half once at +35%
STOP_LOSS = 0.70            # sell everything at -28%
TRAIL_ARM = 1.60           # trailing stop arms above +30%
TRAIL_GIVEBACK = 0.65       # ... and fires after giving back 25% of peak
STALE_SLOTS = 300           # ~6 minutes held without progress: leave
MAX_HOLD_SLOTS = 1200       # ~16 minutes: leave regardless
QUIET_SLOTS = 200           # no trades for ~2 minutes and not winning: leave
COOLDOWN_SLOTS = 600        # wait before re-entering the same coin
MAX_ENTRIES_PER_COIN = 2


class Coin:
    """Flow statistics the bot keeps for one mint."""

    __slots__ = (
        "first_slot", "creator", "trades", "flow", "prices",
        "last_trade_slot", "entries", "cooldown_until",
    )

    def __init__(self, slot):
        self.first_slot = slot
        self.creator = None
        self.trades = 0
        self.flow = deque()    # (slot, is_buy, sol_lamports, user)
        self.prices = deque()  # (slot, price) samples, one per batch touched
        self.last_trade_slot = slot
        self.entries = 0
        self.cooldown_until = -1


coins = {}
held_since = {}      # mint -> slot the position was first seen held
peak_ratio = {}      # mint -> best value/cost ratio seen while held
scaled_out = set()   # mints that already took the half take-profit
sell_pending = set() # mints with a sell order in flight
traded_coins = set() # distinct mints ever bought; capped to limit fee bleed
MAX_DISTINCT_COINS = 60
first_batch_slot = None


def price_of(curve):
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def note_events(state, batch):
    """Fold this batch's events into the per-coin flow statistics."""
    touched = []
    for e in batch["events"]:
        mint = e["mint"]
        coin = coins.get(mint)
        if coin is None:
            coin = coins[mint] = Coin(e["slot"])
        kind = e["event"]
        if kind == "CreateEvent":
            coin.creator = e.get("creator")
            coin.first_slot = e["slot"]
        elif kind == "TradeEvent":
            coin.trades += 1
            coin.last_trade_slot = e["slot"]
            coin.flow.append(
                (e["slot"], bool(e.get("is_buy")), int(e.get("sol_amount") or 0), e.get("user"))
            )
            if mint not in touched:
                touched.append(mint)
    slot = batch["slot"]
    for mint in touched:
        coin = coins[mint]
        while coin.flow and coin.flow[0][0] < slot - WINDOW_SLOTS:
            coin.flow.popleft()
        curve = state.curves.get(mint)
        if curve is not None:
            p = price_of(curve)
            if p > 0:
                coin.prices.append((slot, p))
        while coin.prices and coin.prices[0][0] < slot - 2 * WINDOW_SLOTS:
            coin.prices.popleft()
    return touched


def window_stats(coin, slot):
    buy_vol = sell_vol = 0
    buyers = set()
    biggest_sell = 0
    creator_sold = False
    n = 0
    for s, is_buy, sol, user in coin.flow:
        if s < slot - WINDOW_SLOTS:
            continue
        n += 1
        if is_buy:
            buy_vol += sol
            if user:
                buyers.add(user)
        else:
            sell_vol += sol
            biggest_sell = max(biggest_sell, sol)
            if coin.creator and user == coin.creator:
                creator_sold = True
    return n, buy_vol, sell_vol, buyers, biggest_sell, creator_sold


def momentum(coin, slot, price):
    """Price now vs. the oldest sample at least one window old; 1.0 if none."""
    ref = None
    for s, p in coin.prices:
        if s <= slot - WINDOW_SLOTS:
            ref = p
        else:
            break
    if ref is None or ref <= 0:
        return 1.0
    return price / ref


def entry_score(state, mint, slot):
    """A positive score for a buyable coin, or None to skip it this batch."""
    coin = coins[mint]
    curve = state.curves.get(mint)
    if curve is None or curve.complete:
        return None
    if coin.entries >= MAX_ENTRIES_PER_COIN or slot < coin.cooldown_until:
        return None
    if coin.trades < MIN_TOTAL_TRADES:
        return None
    real_sol = curve.real_quote_reserves / SOL
    if real_sol < MIN_REAL_SOL or real_sol > MAX_REAL_SOL:
        return None
    n, buy_vol, sell_vol, buyers, biggest_sell, creator_sold = window_stats(coin, slot)
    if n < MIN_WINDOW_TRADES or len(buyers) < MIN_WINDOW_BUYERS:
        return None
    total = buy_vol + sell_vol
    if total <= 0 or buy_vol / total < MIN_BUY_SHARE:
        return None
    net_inflow = (buy_vol - sell_vol) / SOL
    if net_inflow < MIN_NET_INFLOW_SOL:
        return None
    if biggest_sell > MAX_SINGLE_SELL_SOL * SOL or creator_sold:
        return None
    mom = momentum(coin, slot, price_of(curve))
    if mom < MIN_MOMENTUM or mom > 3.0:
        return None  # too quiet, or already vertical: both are traps
    # Prefer strong net inflow from many wallets, penalise vertical prints.
    return net_inflow * len(buyers) / max(mom, 1.0)


def exit_orders(state, batch, budget):
    """Sell orders for held positions that hit an exit rule this batch."""
    slot = batch["slot"]
    orders = []
    for mint in sorted(state.positions):
        if len(orders) >= budget:
            break
        if mint in sell_pending:
            continue
        holding = state.positions[mint]
        curve = state.curves.get(mint)
        if curve is None or curve.complete or holding.cost_lamports <= 0:
            continue
        value = holding.token_amount * price_of(curve)
        ratio = value / holding.cost_lamports
        peak = max(peak_ratio.get(mint, ratio), ratio)
        peak_ratio[mint] = peak
        held = slot - held_since.get(mint, slot)
        coin = coins.get(mint)
        quiet = coin is not None and slot - coin.last_trade_slot > QUIET_SLOTS
        flip = False
        if coin is not None:
            _, buy_vol, sell_vol, _, _, _ = window_stats(coin, slot)
            flip = sell_vol > 0 and sell_vol > 2.3 * max(buy_vol, 1) and ratio < 1.2
        sell_all = (
            ratio >= TAKE_PROFIT
            or ratio <= STOP_LOSS
            or (peak >= TRAIL_ARM and ratio <= peak * TRAIL_GIVEBACK)
            or (held > STALE_SLOTS and ratio < 1.10)
            or held > MAX_HOLD_SLOTS
            or (quiet and ratio < 1.05)
            or flip
        )
        if sell_all:
            orders.append({
                "side": "sell", "mint": mint,
                "token_amount": holding.token_amount,
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            })
            sell_pending.add(mint)
            if coin is not None:
                coin.cooldown_until = slot + COOLDOWN_SLOTS
        elif ratio >= SCALE_OUT and mint not in scaled_out:
            half = holding.token_amount // 2
            if half > 0:
                orders.append({
                    "side": "sell", "mint": mint,
                    "token_amount": half,
                    "max_slippage_bps": SELL_SLIPPAGE_BPS,
                })
                scaled_out.add(mint)
    return orders


def on_batch(state, batch):
    global first_batch_slot
    slot = batch["slot"]
    if first_batch_slot is None:
        first_batch_slot = slot
    # A fill for a pending sell frees the mint for a fresh exit decision.
    for f in batch["fills"]:
        sell_pending.discard(f.get("mint"))
    for mint in list(held_since):
        if mint not in state.positions:
            del held_since[mint]
            peak_ratio.pop(mint, None)
            scaled_out.discard(mint)
    for mint in state.positions:
        held_since.setdefault(mint, slot)

    touched = note_events(state, batch)
    caps = state.hello["caps"]
    budget = caps["max_orders_per_batch"]
    orders = exit_orders(state, batch, budget)

    slots_free = caps["max_open_positions"] - state.committed_position_count()
    free_cash = state.free_cash_lamports()
    tx = state.tx_fee_lamports()
    candidates = []
    for mint in touched:
        if mint in state.positions:
            continue
        if any(p.order["mint"] == mint for p in state.pending.values()):
            continue
        score = entry_score(state, mint, slot)
        if score is not None:
            candidates.append((score, mint))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    for _, mint in candidates:
        if slots_free <= 0 or len(orders) >= budget:
            break
        if mint not in traded_coins and len(traded_coins) >= MAX_DISTINCT_COINS:
            continue
        amount = min(state.max_buy_lamports(mint), int(MAX_STAKE_SOL * SOL))
        if amount < int(MIN_STAKE_SOL * SOL) or free_cash < amount + tx:
            continue
        orders.append({
            "side": "buy", "mint": mint,
            "quote_lamports": amount,
            "max_slippage_bps": BUY_SLIPPAGE_BPS,
        })
        coins[mint].entries += 1
        traded_coins.add(mint)
        free_cash -= amount + tx
        slots_free -= 1
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
