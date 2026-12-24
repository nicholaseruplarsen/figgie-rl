"""The two opponent slides as inline SVG, drawn from the bots' own code.

Every number shown is read from the bot it describes (its defaults, its tuned parameter file) or measured by running it
on one example deal. The wording was checked against figgie/agents and figgie/rl by hand; if a rule there changes, change it here.
"""
import ast
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HAND = (5, 2, 2, 1)     # spades, clubs, hearts, diamonds: the example hand
CLUB = 1
SEEDS = 1000            # for the bots that draw a suit, side or price at random (the rest only need one per tick mod 4)
RANDOM = ("FairValue", "MarketMaker", "Bayesian")
INK, SOFT, MUTED = "#211d1a", "#4a443f", "#6b635c"
TABLE = {"Matched": ("T_clean", "#3b3631"), "Legacy": ("T_eval", "#8a3f6b"), "Unseen": ("T_heldout", "#c24f00")}
# role: (stroke, fill), the ml-arch-viz grammar
ROLE = {"grey": ("#555555", "#efefef"), "green": ("#009E73", "#e0f3ec"), "amber": ("#CC8A00", "#fbf0d6"), "blue": ("#0072B2", "#dcebf5")}
NAME = {"FairValue": "Fair Value", "MarketMaker": "Market Maker", "Bayesian": "Bayesian", "fig.AdaptiveMM": "Adaptive Market Maker",
        "PPO_REF": "Reference PPO", "fb.PotMM": "Pot Market Maker", "fa.TheHoarder": "The Hoarder"}


# ---------- facts from the code ----------
def rosters():
    """Table seats, parsed from neon_belief.py so that the deck build does not need torch."""
    tree = ast.parse((ROOT / "figgie/rl/neon_belief.py").read_text())
    t = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.AnnAssign) and n.target.id == "TABLES")
    return {label: t[key] for label, (key, _) in TABLE.items()}


def limits(name):
    """(most it pays, least it accepts) in $ for one club at tick 0, by running the bot against one outside quote at
    each price, and against an empty book for its resting quotes. None means it never does."""
    from figgie.agents.registry import make
    from figgie.engine import ASK, BID, HIT, LIFT, Config, Game, Obs
    pay, sell = [], []
    for price in range(0, 31):
        for side in ("asks", "bids"):
            for seed in range(SEEDS if name in RANDOM else 4):
                g = Game(Config(), seed=1)
                g.hands[0], g.hands0[0] = list(HAND), list(HAND)
                g.tick = seed % 4            # Adaptive MM quotes suit tick mod 4
                getattr(g, side)[1][CLUB] = price
                bot, obs = make(name, seed), Obs(g, 0)
                bot.reset(obs)
                acts = bot.act(obs) or []
                for a in acts if isinstance(acts, list) else [acts]:
                    if len(a) < 2 or a[1] != CLUB:
                        continue
                    if a[0] == LIFT or a[0] == BID:
                        pay.append(price if a[0] == LIFT or (side == "asks" and 0 < price <= a[2]) else a[2])
                    if a[0] == HIT or a[0] == ASK:
                        sell.append(price if a[0] == HIT or (side == "bids" and price >= a[2]) else a[2])
    return max(pay, default=None), min(sell, default=None)


def bayesian_limits():
    """The same two limits from the bot's value function: floor of the next card's value, ceiling of the last one's."""
    from figgie.agents.registry import make
    from figgie.agents.cs224r import eb
    from figgie.engine import Config, Game, Obs
    g = Game(Config(), seed=1)
    g.hands[0], g.hands0[0] = list(HAND), list(HAND)
    bot, obs = make("Bayesian", 0), Obs(g, 0)
    bot.reset(obs)
    c, _ = bot.values(obs)
    return math.floor(eb(c, CLUB, HAND[CLUB], bot.r)), math.ceil(eb(c, CLUB, HAND[CLUB] - 1, bot.r))


def facts():
    from figgie.agents import cs224r as C, figgiebot as B, figment as F
    p = F.AdaptiveMM().params
    assert p.signal_weight == 0, "Adaptive Market Maker now reads order flow: redraw its row"
    assert len(B.HYPS["source"]) == 16 and B.PotMM().prior == "source" and B.PotMM.edge == B.PotMM.take_edge == 1
    assert C.FairValue().edge == 2 and C.MarketMaker().h == 3 and C.Bayesian().r == 2
    lim = {n: limits(n) for n in NAME if n != "PPO_REF"}
    assert lim["Bayesian"] == bayesian_limits(), "too few seeds: the probe missed a price the Bayesian bot can draw"
    return dict(amm=p, card=200 / F.EXPECTED_GOAL_CARDS, seats=rosters(), limits=lim)


# ---------- drawing ----------
def rich(s):
    """*x* is an italic variable, **x** is semibold."""
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    s = re.sub(r"\*\*(.+?)\*\*", r'<tspan font-weight="600">\1</tspan>', s)
    return re.sub(r"\*(.+?)\*", r'<tspan font-style="italic">\1</tspan>', s)


def text(x, y, s, size=18, fill=INK, weight=400, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" style="fill:{fill}" font-weight="{weight}" text-anchor="{anchor}">{rich(s)}</text>'


def box(x, y, w, h, role, lines):
    st, fi = ROLE[role]
    top = y + h / 2 - 11 * len(lines) + 17
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fi}" stroke="{st}" stroke-width="1.75"/>'
            + "".join(text(x + 12, top + 22 * i, s) for i, s in enumerate(lines)))


def arrow(x0, x1, y, c=INK):
    return f'<path d="M{x0} {y}H{x1 - 7}" stroke="{c}" stroke-width="2" fill="none"/><path d="M{x1 - 9} {y - 5}L{x1} {y}L{x1 - 9} {y + 5}z" fill="{c}"/>'


def loop(x, y, c):
    """Recurrence: the state feeds back into itself, drawn over the box's top edge."""
    return (f'<path d="M{x + 34} {y}v-6a5 5 0 0 0-5-5h-24a5 5 0 0 0-5 5v1" stroke="{c}" stroke-width="2" fill="none"/>'
            f'<path d="M{x - 5} {y - 7}h10l-5 8z" fill="{c}"/>')


def badge(x, y, label):
    w = {"Matched": 78, "Legacy": 70, "Unseen": 72}[label]
    return (f'<rect x="{x}" y="{y}" width="{w}" height="26" rx="5" fill="{TABLE[label][1]}"/>'
            + text(x + w / 2, y + 19, label, 17.5, "#fff", 600, "middle"), w)


COL = dict(name=0, reads=176, value=386, rule=688, price=976)
WID = dict(reads=186, value=278, rule=264, price=176)


def heads(y):
    return "".join(text(COL[k], y, s, 18, MUTED) for k, s in
                   (("reads", "What it reads"), ("value", "What a card is worth"), ("rule", "How it trades"), ("price", "Price for one club")))


def name_cell(y, h, name, seats):
    words = NAME[name]
    lines = ["Adaptive", "Market Maker"] if name == "fig.AdaptiveMM" else ["Pot", "Market Maker"] if name == "fb.PotMM" else [words]
    top = y + h / 2 - (len(lines) * 24 + 32) / 2 + 19
    out = "".join(text(0, top + 24 * i, s, 22, INK, 600) for i, s in enumerate(lines))
    x = 0
    for label, bots in seats.items():
        if name in bots:
            b, w = badge(x, top + 24 * len(lines) - 11, label)
            out, x = out + b, x + w + 6
    return out


def price_cell(y, h, lim):
    x, w, mid = COL["price"], WID["price"], y + h / 2
    X = lambda v: x + v / 30 * w
    if lim is None:
        return text(x, mid - 5, "Learned, so it has", 18, SOFT) + text(x, mid + 17, "no fixed limit", 18, SOFT)
    pay, sell = lim
    out = ""
    for lane, a, b, c, label in ((mid - 13, 0, pay, ROLE["blue"][0], f"buys to **${pay}**"),
                                 (mid + 31, sell, 30, "#9c6900", "never sells" if sell is None else f"sells from **${sell}**")):
        out += text(x, lane - 8, label, 18, c)
        out += f'<rect x="{x}" y="{lane}" width="{w}" height="8" fill="#ece7e0"/>'
        if a is not None:
            out += f'<rect x="{X(a):.1f}" y="{lane}" width="{X(b) - X(a):.1f}" height="8" fill="{c}"/>'
    return out


def row(y, h, name, f, reads, value, rule, state=False, custom=None):
    mid = y + h / 2
    out = name_cell(y, h, name, f["seats"]) + box(COL["reads"], y, WID["reads"], h, "grey", reads)
    out += custom(y, h) if custom else box(COL["value"], y, WID["value"], h, "green" if state else "amber", value)
    if state:
        out += loop(COL["value"] + WID["value"] - 54, y, ROLE["green"][0])
    out += box(COL["rule"], y, WID["rule"], h, "blue", rule)
    for a, b in (("reads", "value"), ("value", "rule")):
        out += arrow(COL[a] + WID[a] + 2, COL[b] - 2, mid)
    return out + price_cell(y, h, f["limits"].get(name))


def ppo_core(y, h):
    x, mid = COL["value"], y + h / 2
    (gs, gf), (ns, nf) = ROLE["green"], ROLE["grey"]
    out = "".join(f'<rect x="{x + dx}" y="{mid - 30}" width="16" height="60" rx="4" fill="{nf}" stroke="{ns}" stroke-width="1.75"/>' for dx in (0, 22))
    out += text(x + 46, mid - 7, "MLP", 18) + text(x + 46, mid + 15, "2 × 128", 18, SOFT) + arrow(x + 112, x + 138, mid)
    out += f'<rect x="{x + 140}" y="{y}" width="{WID["value"] - 140}" height="{h}" rx="6" fill="{gf}" stroke="{gs}" stroke-width="1.75"/>'
    out += text(x + 209, mid - 12, "GRU 128", 20, INK, 600, "middle") + text(x + 209, mid + 12, "memory", 18, SOFT, 400, "middle")
    out += text(x + 209, mid + 33, "weights frozen", 18, SOFT, 400, "middle")
    return out + loop(x + WID["value"] - 54, y, gs)


def svg(h, label, body):
    return f'<svg class="chart arch" width="1152" height="{h}" viewBox="0 0 1152 {h}" role="img" aria-label="{label}">{body}</svg>'


def known_svg(f):
    p, H, step = f["amm"], 88, 107
    rows = [
        ("FairValue", ["Its starting hand,", "once"],
         ["*v* = $10 × *P*(goal suit | hand)", "12 decks, never updated"],
         ["Takes a $2 edge on *v*. Else bids", "*v* − 2 on its best suit or asks", "*v* + 2 on its worst"], False, None),
        ("MarketMaker", ["Its starting hand,", "once"],
         ["*v* = $10 × *P*(goal suit | hand)", "Same value as Fair Value"],
         ["Bids *v* − 3 and asks *v* + 3,", "one empty slot at a time.", "Never takes a quote"], False, None),
        ("fig.AdaptiveMM", ["Starting hand, cards", "now, and the clock.", "Not the order flow"],
         [f"*v* = ${f['card']:.2f} × *P*(goal suit | hand)", f"*r* = *v* − {p.risk_aversion:.2f} × (cards − 2.5)", "Too many cards lowers *r*"],
         [f"Takes any edge of ${p.take_edge:.2f} on *v*.", "Else quotes one suit around *r*,", "wider when it is unsure"], False, None),
        ("Bayesian", ["Its hand and every", "trade, to count who", "must hold what"],
         ["*P*(deck) over 12 decks", "*v* = $10 × *P*(goal suit), plus", "a bonus for nearing a majority"],
         ["Picks a suit and side at random.", "Buys at a random price up to *v*,", "sells at *v* to *v* + 10"], True, None),
        ("PPO_REF", ["69 numbers: hand,", "cash, quotes, trades,", "card-count values"], None,
         ["Samples 1 of 257 actions:", "bid or ask at $1 to $30,", "take, cancel or wait"], False, ppo_core)]
    body = heads(16)
    for i, (name, reads, value, rule, state, custom) in enumerate(rows):
        body += row(36 + step * i, H, name, f, reads, value, rule, state, custom)
    return svg(36 + step * 4 + H + 2, "How the five opponents on the Matched and Legacy tables read, value and trade", body)


def hoarder_cap(y, h):
    x, w = COL["value"], WID["value"]
    st, fi = ROLE["amber"]
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fi}" stroke="{st}" stroke-width="1.75"/>'
    out += text(x + 12, y + 25, "No belief. One price cap, any suit")
    X = lambda t: x + 14 + t / 240 * (w - 28)
    Y = lambda v: y + h - 30 - (v - 3) * 9
    out += f'<path d="M{X(0)} {Y(7)}H{X(120)}V{Y(6)}H{X(180)}V{Y(4)}H{X(240)}" stroke="#9c6900" stroke-width="3" fill="none"/>'
    out += text(X(0), Y(7) + 22, "$7", 18, INK, 600) + text(X(120) + 6, Y(6) + 22, "$6", 18, INK, 600) + text(X(240), Y(4) - 8, "$4", 18, INK, 600, "end")
    for t, a in ((0, "start"), (120, "middle"), (180, "middle"), (240, "end")):
        out += text(X(t), y + h - 9, f"tick {t}" if t == 0 else str(t), 17.5, SOFT, 400, a)
    return out


def unseen_svg(f, reads):
    H = 112
    body = heads(16)
    body += row(36, H, "fb.PotMM", f, ["Starting hand and", "cards now"],
                ["16 possible decks, from its hand", "*v* = expected payout with one", "more card, minus without it.", "Counts its share of the pot"],
                ["All four suits, every tick.", "Takes a $1 edge. Else cancels", "and requotes $1 either side", "of its buy and sell values"])
    body += row(36 + H + 16, H, "fa.TheHoarder", f, ["Cards now, best", "quotes, the clock"], None,
                ["Every 3 to 4 ticks, buys each", "suit it holds under 6 of.", "Pays an ask within the cap,", "else tops the bid by $1"], custom=hoarder_cap)
    y, w, h = 302, 368, 172
    for i, (label, bots) in enumerate(f["seats"].items()):
        x, c = i * (w + 24), TABLE[label][1]
        body += f'<rect x="{x + 1}" y="{y}" width="{w - 2}" height="{h}" rx="8" fill="#fff" stroke="{c}" stroke-width="2"/>'
        body += badge(x + 16, y + 16, label)[0]
        for j, bot in enumerate(bots):
            known, yy = bot in f["seats"]["Matched"], y + 74 + 34 * j
            body += (f'<circle cx="{x + 24}" cy="{yy - 6}" r="6" fill="{INK if known else "#fff"}" stroke="{INK if known else c}" stroke-width="2.5"/>'
                     + text(x + 40, yy, NAME[bot], 20, INK if known else c, 400 if known else 600))
        r = reads[label]
        body += text(x + w - 16, y + 42, f"{'+' if r > 0 else '−'}{abs(r):.2f} bits", 28, INK if r > 0 else c, 600, "end")
    ly = y + h + 28
    body += f'<circle cx="8" cy="{ly - 6}" r="6" fill="{INK}"/>' + text(22, ly, "seated in training")
    body += f'<circle cx="190" cy="{ly - 6}" r="5" fill="#fff" stroke="{INK}" stroke-width="2.5"/>' + text(204, ly, "not seated in training")
    body += text(1152, ly, "Bits: what the belief encoder knows beyond the hand at the last tick", 18, INK, 400, "end")
    return svg(ly + 8, "How the two unseen opponents trade, and who sits at each table", body)
