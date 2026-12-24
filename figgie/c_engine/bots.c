/* The six scripted agents. Each turn reads the book once and returns orders; the caller applies them in order. */
#include <math.h>
#include "figgie.h"

/* itertools order of the distinct permutations of (12,10,10,8): figment's hypothesis list. */
static const int FIG_ASSIGN[12][NS] = {
    {12, 10, 10, 8}, {12, 10, 8, 10}, {12, 8, 10, 10}, {10, 12, 10, 8}, {10, 12, 8, 10}, {10, 10, 12, 8},
    {10, 10, 8, 12}, {10, 8, 12, 10}, {10, 8, 10, 12}, {8, 12, 10, 10}, {8, 10, 12, 10}, {8, 10, 10, 12}};
static const int PARTNER[NS] = {1, 0, 3, 2};
static double COMB[41][41];
static int PB_GOAL[16], PB_SIZES[16][NS];   /* Figgie-bot's 16 hypotheses (prior="source") */
static double WIN_SHARE[11][31];            /* [mine][cards left among 3 opponents] */

void bots_init(void) {
    for (int n = 0; n <= 40; n++) {
        COMB[n][0] = 1;
        for (int k = 1; k <= n; k++) COMB[n][k] = COMB[n - 1][k - 1] + (k < n ? COMB[n - 1][k] : 0);
    }
    int h = 0;
    for (int common = 0; common < NS; common++) {
        int goal = PARTNER[common], others[2], m = 0;
        for (int s = 0; s < NS; s++)
            if (s != common && s != goal) others[m++] = s;
        for (int gi = 0; gi < 2; gi++) {
            int g = gi ? 10 : 8;
            int rest0 = g == 8 ? 10 : 8, rest1 = 10;
            for (int o = 0; o < 2; o++, h++) {
                int a = o, b = 1 - o;
                PB_GOAL[h] = goal;
                PB_SIZES[h][common] = 12;
                PB_SIZES[h][goal] = g;
                PB_SIZES[h][others[a]] = rest0;
                PB_SIZES[h][others[b]] = rest1;
            }
        }
    }
    for (int c = 0; c <= 10; c++)
        for (int m = 0; m <= 30; m++) {
            double acc = 0;
            for (int x = 0; x <= (m < 10 ? m : 10); x++)
                for (int y = 0; y <= (m - x < 10 ? m - x : 10); y++) {
                    int z = m - x - y;
                    if (z > 10) continue;
                    int top = x > y ? x : y;
                    if (z > top) top = z;
                    double share;
                    if (c > top) share = 1.0;
                    else if (c == top) share = 1.0 / (1 + (x == top) + (y == top) + (z == top));
                    else continue;
                    acc += (double)((long long)COMB[10][x] * (long long)COMB[10][y] * (long long)COMB[10][z]) * share;
                }
            WIN_SHARE[c][m] = acc / COMB[30][m];
        }
}

static int clip30(double x) { return x < 1 ? 1 : (x > 30 ? 30 : (int)x); }

/* ---- reset ------------------------------------------------------------- */
static void figment_posterior(const int32_t hand[NS], double out[NS]) {
    double w[12], tot = 0;
    for (int i = 0; i < 12; i++) {
        double x = 1.0;
        for (int s = 0; s < NS; s++) {
            if (hand[s] > FIG_ASSIGN[i][s]) { x = 0; break; }
            x *= COMB[FIG_ASSIGN[i][s]][hand[s]];
        }
        w[i] = x;
        tot += x;                       /* integers: exact in any order */
    }
    if (tot == 0) { for (int i = 0; i < 12; i++) w[i] = 1.0; tot = 12; }
    double pc[NS] = {0, 0, 0, 0};
    for (int i = 0; i < 12; i++) {
        int arg = 0;
        for (int s = 1; s < NS; s++)
            if (FIG_ASSIGN[i][s] > FIG_ASSIGN[i][arg]) arg = s;
        pc[arg] += w[i] / tot;
    }
    for (int s = 0; s < NS; s++) out[s] = pc[PARTNER[s]];
}

void bot_reset(Env *e, int me) {
    Bot *b = &e->bot[me];
    const int32_t *h = e->g.hands0[me];
    const double *p = goal_posterior(h);
    b->next = 0.0;
    for (int s = 0; s < NS; s++) {
        b->v[s] = 10 * p[s];
    }
    if (b->kind == BOT_ADAPTIVE_MM) {
        figment_posterior(h, b->prior);
        b->target = (h[0] + h[1] + h[2] + h[3]) / 4.0;
    }
}

/* ---- CS224R: FairValue, MarketMaker, Bayesian --------------------------- */
#define ONE(k, s, p) (out[0] = (Order){k, s, p}, 1)

static int fair_value(Env *e, int me, Order *out) {
    Game *g = &e->g;
    Bot *b = &e->bot[me];
    const double *v = b->v, edge = 2.0;
    for (int s = 0; s < NS; s++) {
        int px;
        if (game_best_ask(g, s, me, &px) >= 0 && px <= v[s] - edge && g->cash[me] >= px) return ONE(LIFT, s, 0);
        if (game_best_bid(g, s, me, &px) >= 0 && px >= v[s] + edge && g->hands[me][s] > 0) return ONE(HIT, s, 0);
    }
    if (rng_random(&b->rng) < 0.5) {
        int s = 0;
        for (int k = 1; k < NS; k++)
            if (v[k] > v[s]) s = k;
        int px = clip30(nearbyint(v[s] - edge));          /* Python round(): half to even */
        if (g->bids[me][s] != px && g->cash[me] >= px) return ONE(BID, s, px);
    }
    int s = -1;
    for (int k = 0; k < NS; k++)
        if (g->hands[me][k] > 0 && (s < 0 || v[k] < v[s])) s = k;
    if (s >= 0) {
        int px = clip30(nearbyint(v[s] + edge));
        if (g->asks[me][s] != px) return ONE(ASK, s, px);
    }
    return ONE(NOOP, 0, 0);
}

static int market_maker(Env *e, int me, Order *out) {
    Game *g = &e->g;
    Bot *b = &e->bot[me];
    int slot[8] = {0, 1, 2, 3, 4, 5, 6, 7};             /* suit = slot / 2, side = slot % 2 (bid, ask) */
    for (int i = 7; i > 0; i--) {
        int j = (int)rng_below(&b->rng, (uint32_t)i + 1);
        int t = slot[i]; slot[i] = slot[j]; slot[j] = t;
    }
    for (int i = 0; i < 8; i++) {
        int s = slot[i] / 2, q;
        if (slot[i] % 2 == 0) {
            if (g->bids[me][s]) continue;
            int px = clip30(floor(b->v[s] - 3));
            int a = game_best_ask(g, s, me, &q);
            if (g->cash[me] >= px && !(a >= 0 && q <= px)) return ONE(BID, s, px);
        } else {
            if (g->asks[me][s] || g->hands[me][s] <= 0) continue;
            int px = clip30(ceil(b->v[s] + 3));
            int bb = game_best_bid(g, s, me, &q);
            if (!(bb >= 0 && q >= px)) return ONE(ASK, s, px);
        }
    }
    return ONE(NOOP, 0, 0);
}

static int bayesian(Env *e, int me, Order *out) {
    Game *g = &e->g;
    Bot *b = &e->bot[me];
    int32_t c[NS];
    card_counts(g, me, c);
    int s = (int)rng_below(&b->rng, 4), q;
    const int32_t *hand = g->hands[me];
    if (rng_random(&b->rng) < 0.5) {
        double v = eb(c, s, hand[s]);
        int hi = floor(v) < 30 ? (int)floor(v) : 30;
        if (hi < 1) return ONE(NOOP, 0, 0);
        int px = 1 + (int)rng_below(&b->rng, (uint32_t)hi);         /* randint(1, hi) */
        if (game_best_ask(g, s, me, &q) >= 0 && q <= px)
            return g->cash[me] >= q ? ONE(LIFT, s, 0) : ONE(NOOP, 0, 0);
        if (g->asks[me][s] && g->asks[me][s] <= px) return ONE(NOOP, 0, 0);
        return g->cash[me] >= px ? ONE(BID, s, px) : ONE(NOOP, 0, 0);
    }
    if (hand[s] == 0) return ONE(NOOP, 0, 0);
    double v = eb(c, s, hand[s] - 1);
    int lo = ceil(v) > 1 ? (int)ceil(v) : 1;
    if (lo > 30) return ONE(NOOP, 0, 0);
    int hi = lo + 10 < 30 ? lo + 10 : 30;
    int px = lo + (int)rng_below(&b->rng, (uint32_t)(hi - lo + 1));
    if (game_best_bid(g, s, me, &q) >= 0 && q >= px) return ONE(HIT, s, 0);
    if (g->bids[me][s] && g->bids[me][s] >= px) return ONE(NOOP, 0, 0);
    return ONE(ASK, s, px);
}

/* ---- figment AdaptiveMM ------------------------------------------------ */
static int adaptive_mm(Env *e, int me, Order *out) {
    Game *g = &e->g;
    Bot *b = &e->bot[me];
    const MMParams *P = &e->mm;
    double flow[NS], mx = 0, any = 0;
    for (int s = 0; s < NS; s++) {
        flow[s] = (double)g->net_bought[s] - (double)g->net_sold[s];
        if (flow[s] != 0) any = 1;
        if (fabs(flow[s]) > mx) mx = fabs(flow[s]);
    }
    double p[NS], tot = 0;
    for (int s = 0; s < NS; s++) {
        if (any) flow[s] = flow[s] / (mx + 1e-9);
        p[s] = b->prior[s] * exp(P->signal_weight * flow[s]);
        tot += p[s];
    }
    double ent = 0, values[NS];
    for (int s = 0; s < NS; s++) p[s] /= tot;
    for (int s = 0; s < NS; s++) {
        double c = p[s] < 1e-12 ? 1e-12 : (p[s] > 1.0 ? 1.0 : p[s]);
        ent += c * log2(c);
        values[s] = p[s] * (200 / (8 / 3.0 + 20 / 3.0));
    }
    double progress = (double)g->tick / (g->ticks > 1 ? g->ticks : 1);
    double hs = (P->base_spread + P->uncertainty_weight * -ent) * (1.0 - P->time_pressure * progress);
    if (!(hs > 1.0)) hs = 1.0;

    /* best taking opportunity; the best quote includes my own, which then blocks that side */
    double best_e = 0;
    Order best = {NOOP, 0, 0};
    for (int s = 0; s < NS; s++) {
        double v = values[s];
        int px, a = game_best_ask(g, s, -1, &px);
        if (a >= 0 && a != me && g->cash[me] >= px) {
            double ed = v - px;
            if (ed >= P->take_edge && (best.kind == NOOP || ed > best_e)) { best_e = ed; best = (Order){BID, s, px}; }
        }
        int bb = game_best_bid(g, s, -1, &px);
        if (bb >= 0 && bb != me && g->hands[me][s] >= 1) {
            double ed = px - v;
            if (ed >= P->take_edge && (best.kind == NOOP || ed > best_e)) { best_e = ed; best = (Order){ASK, s, px}; }
        }
    }
    if (best.kind != NOOP) return ONE(best.kind, best.suit, clip30(best.price));

    int s = g->tick % 4;
    double v = values[s];
    double excess = g->hands[me][s] - b->target;
    double res = v - P->risk_aversion * excess;
    if (excess > 0 && g->hands[me][s] >= 1) return ONE(ASK, s, clip30(ceil(res + hs)));
    int bid = floor(res - hs) > 1 ? (int)floor(res - hs) : 1;
    if (v > 1.0 && g->cash[me] >= bid) return ONE(BID, s, clip30(bid));
    if (g->hands[me][s] >= 1) return ONE(ASK, s, clip30(ceil(res + hs)));
    return ONE(NOOP, 0, 0);
}

/* ---- Figgie-bot PotMM -------------------------------------------------- */
static double payoff(int c, int n_goal) {
    return 10 * c + (200 - 10 * n_goal) * WIN_SHARE[c][n_goal - c];
}

static int pot_mm(Env *e, int me, Order *out) {
    Game *g = &e->g;
    const int32_t *init = g->hands0[me], *cur = g->hands[me];
    double w[16], tot = 0;
    for (int h = 0; h < 16; h++) {
        w[h] = 0;
        int ok = 1;
        for (int s = 0; s < NS; s++)
            if (PB_SIZES[h][s] < cur[s]) ok = 0;
        if (!ok) continue;
        w[h] = 1;
        for (int s = 0; s < NS; s++) w[h] *= COMB[PB_SIZES[h][s]][init[s]];
        tot += w[h];
    }
    int n = 0;
    for (int s = 0; s < NS; s++) {
        int c = cur[s];
        double buy = 0.0, sell = 0.0;
        for (int h = 0; h < 16; h++) {
            if (w[h] == 0 || PB_GOAL[h] != s) continue;
            double x = w[h] / tot;
            int ng = PB_SIZES[h][s];
            double base = payoff(c, ng);
            double up = c + 1 <= ng ? payoff(c + 1, ng) : base;
            double dn = c >= 1 ? payoff(c - 1, ng) : base;
            buy += x * (up - base);
            sell += x * (base - dn);
        }
        int apx, bpx;
        int a = game_best_ask(g, s, -1, &apx), bb = game_best_bid(g, s, -1, &bpx);
        if (a >= 0 && a != me && apx <= buy - 1.0 && g->cash[me] >= apx) {
            out[n++] = (Order){BID, s, apx < 30 ? apx : 30};
            continue;
        }
        if (bb >= 0 && bb != me && bpx >= sell + 1.0 && cur[s] > 0) {
            out[n++] = (Order){ASK, s, bpx < 30 ? bpx : 30};
            continue;
        }
        double lo = floor(buy - 1.0), hi = ceil(sell + 1.0);
        if (lo >= hi) {
            double mid = (buy + sell) / 2;
            lo = floor(mid - 1.0);
            hi = ceil(mid + 1.0);
        }
        int qb = lo > 1 ? (int)lo : 1, qa = hi > 2 ? (int)hi : 2;
        out[n++] = (Order){CANCEL_BID, s, 0};
        out[n++] = (Order){CANCEL_ASK, s, 0};
        if (qb <= g->cash[me]) out[n++] = (Order){BID, s, qb < 30 ? qb : 30};
        if (cur[s] > 0) out[n++] = (Order){ASK, s, qa < 30 ? qa : 30};
    }
    return n;
}

/* ---- figgie-auto TheHoarder -------------------------------------------- */
static int hoarder(Env *e, int me, Order *out) {
    Game *g = &e->g;
    Bot *b = &e->bot[me];
    if (g->tick < b->next) return 0;
    b->next = g->tick + (double)(2000 + rng_below(&b->rng, 2000)) / 1000;   /* randrange(2000, 4000) */
    int left = g->ticks - g->tick, n = 0;
    for (int s = 0; s < NS; s++) {
        if (g->hands[me][s] >= 6) continue;
        int bpx, apx;
        int bb = game_best_bid(g, s, -1, &bpx), a = game_best_ask(g, s, -1, &apx);
        if (bb < 0) bpx = 0;
        if (a < 0) apx = 99;
        int cap = left >= 120 ? 7 : (left > 60 ? 6 : 4);
        int price = apx <= cap ? apx : (bpx < cap ? bpx + 1 : 0);
        if (price <= 0 || price > 30) continue;
        if (bpx < price && bb != me) out[n++] = (Order){BID, s, price};
    }
    return n;
}

int bot_act(Env *e, int me, Order out[MAX_ORDERS]) {
    switch (e->bot[me].kind) {
    case BOT_BAYESIAN: return bayesian(e, me, out);
    case BOT_ADAPTIVE_MM: return adaptive_mm(e, me, out);
    case BOT_FAIR_VALUE: return fair_value(e, me, out);
    case BOT_MARKET_MAKER: return market_maker(e, me, out);
    case BOT_POT_MM: return pot_mm(e, me, out);
    case BOT_HOARDER: return hoarder(e, me, out);
    default: return 0;
    }
}
