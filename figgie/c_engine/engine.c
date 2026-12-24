/* RNG, rules (engine.py), actions (actions.py), belief (belief.py), observation (rl/features.py). */
#include <math.h>
#include <string.h>
#include "figgie.h"

/* ---- CPython random.Random --------------------------------------------- */
#define MT_N 624
static void init_genrand(Rng *r, uint32_t s) {
    r->mt[0] = s;
    for (int i = 1; i < MT_N; i++) r->mt[i] = 1812433253u * (r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) + (uint32_t)i;
    r->mti = MT_N;
}

/* random.Random(seed) for a non-negative seed < 2^128 (seed = hi*2^64 + lo). */
void rng_seed(Rng *r, uint64_t lo, uint64_t hi) {
    uint32_t key[4] = {(uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, (uint32_t)(hi >> 32)};
    int len = 4;
    while (len > 1 && key[len - 1] == 0) len--;
    init_genrand(r, 19650218u);
    int i = 1, j = 0;
    for (int k = MT_N > len ? MT_N : len; k; k--) {
        r->mt[i] = (r->mt[i] ^ ((r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint32_t)j;
        i++; j++;
        if (i >= MT_N) { r->mt[0] = r->mt[MT_N - 1]; i = 1; }
        if (j >= len) j = 0;
    }
    for (int k = MT_N - 1; k; k--) {
        r->mt[i] = (r->mt[i] ^ ((r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
        i++;
        if (i >= MT_N) { r->mt[0] = r->mt[MT_N - 1]; i = 1; }
    }
    r->mt[0] = 0x80000000u;
}

static uint32_t genrand(Rng *r) {
    static const uint32_t mag[2] = {0u, 0x9908b0dfu};
    uint32_t y;
    if (r->mti >= MT_N) {
        int k;
        for (k = 0; k < MT_N - 397; k++) {
            y = (r->mt[k] & 0x80000000u) | (r->mt[k + 1] & 0x7fffffffu);
            r->mt[k] = r->mt[k + 397] ^ (y >> 1) ^ mag[y & 1];
        }
        for (; k < MT_N - 1; k++) {
            y = (r->mt[k] & 0x80000000u) | (r->mt[k + 1] & 0x7fffffffu);
            r->mt[k] = r->mt[k + 397 - MT_N] ^ (y >> 1) ^ mag[y & 1];
        }
        y = (r->mt[MT_N - 1] & 0x80000000u) | (r->mt[0] & 0x7fffffffu);
        r->mt[MT_N - 1] = r->mt[396] ^ (y >> 1) ^ mag[y & 1];
        r->mti = 0;
    }
    y = r->mt[r->mti++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

double rng_random(Rng *r) {
    uint32_t a = genrand(r) >> 5, b = genrand(r) >> 6;
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
}

uint64_t rng_getrandbits(Rng *r, int k) {   /* 1 <= k <= 64 */
    if (k <= 32) return genrand(r) >> (32 - k);
    uint64_t lo = genrand(r);
    uint64_t hi = genrand(r) >> (64 - k);
    return lo | (hi << 32);
}

uint32_t rng_below(Rng *r, uint32_t n) {    /* _randbelow_with_getrandbits, n >= 1 */
    int k = 32 - __builtin_clz(n);
    uint32_t x = genrand(r) >> (32 - k);
    while (x >= n) x = genrand(r) >> (32 - k);
    return x;
}

/* ---- decks and posterior tables ---------------------------------------- */
#define POT 200
#define START_CASH 350
#define CARD_VALUE 10
#define NCOUNT 13                                   /* a suit count is 0..12 */
#define NKEY (NCOUNT * NCOUNT * NCOUNT * NCOUNT)

static const int PARTNER[NS] = {1, 0, 3, 2};
static int DECKS[12][NS], DECK_GOAL[12];
static double DECK_POST[NKEY][12], GOAL_POST[NKEY][NS];
static double UNIFORM_DECK[12], UNIFORM_GOAL[NS];
static int tables_ready = 0;

static double comb_d(int n, int k) {
    if (k > n) return 0;
    uint64_t x = 1;
    for (int i = 1; i <= k; i++) x = x * (uint64_t)(n - k + i) / (uint64_t)i;
    return (double)x;
}

static void posterior_of(const int c[NS], double m[12], double g[NS]) {
    double tot = 0;
    for (int i = 0; i < 12; i++) {
        double x = 1;
        for (int s = 0; s < NS; s++) {
            if (c[s] > DECKS[i][s]) { x = 0; break; }
            x *= comb_d(DECKS[i][s], c[s]);       /* integers well below 2^53: exact */
        }
        m[i] = x;
        tot += x;
    }
    for (int i = 0; i < 12; i++) m[i] = tot == 0 ? 1.0 / 12 : m[i] / tot;
    for (int s = 0; s < NS; s++) g[s] = 0.0;
    for (int i = 0; i < 12; i++) g[DECK_GOAL[i]] += m[i];
}

/* CARD_VALUE + majority-bonus marginal for a goal suit of d cards while holding jn (r = 2). */
static double card_worth_of(int d, int jn) {
    int x = d / 2 + 1;
    double r = 2.0;
    int B = POT - CARD_VALUE * d;
    double vm = jn < x ? B * (1 - r) / (1 - pow(r, x)) * pow(r, jn) : 0.0;
    return CARD_VALUE + vm;
}

/* Tabulated: potential() calls it once per held card per deck, and pow() there dominated the step. */
static double WORTH[13][41];                     /* [goal suit size][cards already held] */
static double card_worth(int d, int jn) { return WORTH[d][jn]; }

/* Call once before any thread uses the engine; read-only afterwards. */
void tables_init(void) {
    if (tables_ready) return;
    int d = 0;
    for (int c = 0; c < NS; c++)
        for (int e = 0; e < NS; e++) {
            if (e == c) continue;
            for (int s = 0; s < NS; s++) DECKS[d][s] = s == c ? 12 : (s == e ? 8 : 10);
            DECK_GOAL[d] = PARTNER[c];
            d++;
        }
    for (int k = 0; k < NKEY; k++) {
        int c[NS] = {k / (NCOUNT * NCOUNT * NCOUNT), k / (NCOUNT * NCOUNT) % NCOUNT, k / NCOUNT % NCOUNT, k % NCOUNT};
        posterior_of(c, DECK_POST[k], GOAL_POST[k]);
    }
    int big[NS] = {13, 0, 0, 0};                    /* impossible hand: uniform fallback */
    posterior_of(big, UNIFORM_DECK, UNIFORM_GOAL);
    for (int size = 8; size <= 12; size += 2)
        for (int jn = 0; jn <= 40; jn++) WORTH[size][jn] = card_worth_of(size, jn);
    tables_ready = 1;
}

static int key_of(const int32_t c[NS]) {
    for (int s = 0; s < NS; s++)
        if (c[s] < 0 || c[s] >= NCOUNT) return -1;
    return ((c[0] * NCOUNT + c[1]) * NCOUNT + c[2]) * NCOUNT + c[3];
}

static const double *deck_posterior(const int32_t c[NS]) {
    int k = key_of(c);
    return k < 0 ? UNIFORM_DECK : DECK_POST[k];
}

const double *goal_posterior(const int32_t c[NS]) {
    int k = key_of(c);
    return k < 0 ? UNIFORM_GOAL : GOAL_POST[k];
}

static double eb_masses(const double *m, int j, int jn) {
    double v = 0.0;
    for (int i = 0; i < 12; i++) {
        if (DECK_GOAL[i] != j || m[i] == 0) continue;
        v += m[i] * card_worth(DECKS[i][j], jn);
    }
    return v;
}

double eb(const int32_t counts[NS], int j, int jn) { return eb_masses(deck_posterior(counts), j, jn); }

double eb_from_posterior(const double p_goal[NS], const int32_t counts[NS], int j, int jn) {
    double pj = p_goal[j];
    if (pj <= 0.0) return 0.0;
    const double *m = deck_posterior(counts);
    double p_j = 0.0, v_j = 0.0;
    for (int i = 0; i < 12; i++) {
        if (DECK_GOAL[i] != j) continue;
        p_j += m[i];
        if (m[i] == 0.0) continue;
        v_j += m[i] * card_worth(DECKS[i][j], jn);
    }
    if (p_j > 0.0) return pj * (v_j / p_j);
    double out = 0.0;
    out += (1.0 / 3.0) * card_worth(8, jn);
    out += (2.0 / 3.0) * card_worth(10, jn);
    return pj * out;
}

/* ---- game -------------------------------------------------------------- */
/* Same draws as Game.__init__: deck = randrange(12) unless given, then shuffle of the 40-card pile. */
void game_reset(Game *g, Rng *r, int deck) {
    int32_t max_price = g->max_price, ticks = g->ticks, cot = g->cancel_on_trade, frq = g->fill_removes_quote;
    memset(g, 0, sizeof *g);
    g->max_price = max_price; g->ticks = ticks; g->cancel_on_trade = cot; g->fill_removes_quote = frq;
    g->deck = deck < 0 ? (int)rng_below(r, 12) : deck;
    g->goal = DECK_GOAL[g->deck];
    int pile[40], n = 0;
    for (int s = 0; s < NS; s++)
        for (int c = 0; c < DECKS[g->deck][s]; c++) pile[n++] = s;
    for (int i = 39; i > 0; i--) {
        int j = (int)rng_below(r, (uint32_t)i + 1);
        int t = pile[i]; pile[i] = pile[j]; pile[j] = t;
    }
    for (int i = 0; i < 40; i++) g->hands[i / 10][pile[i]]++;
    memcpy(g->hands0, g->hands, sizeof g->hands);
    for (int p = 0; p < NP; p++) g->cash[p] = START_CASH - POT / NP;
}

/* Highest bid / lowest ask, earliest placement wins ties. */
int game_best_bid(const Game *g, int s, int exclude, int *px) {
    int who = -1, best = 0;
    for (int p = 0; p < NP; p++) {
        int v = g->bids[p][s];
        if (v && p != exclude && (who < 0 || v > best || (v == best && g->bid_seq[p][s] < g->bid_seq[who][s]))) {
            best = v; who = p;
        }
    }
    *px = best;
    return who;
}

int game_best_ask(const Game *g, int s, int exclude, int *px) {
    int who = -1, best = 0;
    for (int p = 0; p < NP; p++) {
        int v = g->asks[p][s];
        if (v && p != exclude && (who < 0 || v < best || (v == best && g->ask_seq[p][s] < g->ask_seq[who][s]))) {
            best = v; who = p;
        }
    }
    *px = best;
    return who;
}

static int do_trade(Game *g, int s, int buyer, int seller, int price, int aggressed) {
    g->cash[buyer] -= price;
    g->cash[seller] += price;
    g->hands[buyer][s]++;
    g->hands[seller][s]--;
    g->last_price[s] = price;
    g->n_trades++;
    if (g->n_turn_trades < MAX_ORDERS)
        g->turn_trades[g->n_turn_trades++] = (Trade){g->tick, s, price, buyer, seller, aggressed};
    g->trades_per_suit[s]++;
    if (aggressed) g->net_bought[s]++; else g->net_sold[s]++;
    g->known[seller][s] = (g->known[seller][s] > 1 ? g->known[seller][s] : 1) - 1;
    g->known[buyer][s]++;
    for (int v = 0; v < NP; v++) {
        g->flow_net[v][buyer][s]++;
        g->flow_net[v][seller][s]--;
        g->flow_px[v][s] += price;
        g->flow_cnt[v][s]++;
    }
    if (g->cancel_on_trade) {
        memset(g->bids, 0, sizeof g->bids);
        memset(g->asks, 0, sizeof g->asks);
    } else {
        if (g->fill_removes_quote) {
            if (aggressed) g->asks[seller][s] = 0; else g->bids[buyer][s] = 0;
        }
        for (int t = 0; t < NS; t++) {
            if (g->bids[buyer][t] > g->cash[buyer]) g->bids[buyer][t] = 0;
            if (g->asks[seller][t] && g->hands[seller][t] < 1) g->asks[seller][t] = 0;
        }
    }
    return 1;
}

int game_apply(Game *g, int p, int kind, int s, int price) {
    int px, q;
    switch (kind) {
    case NOOP: return 1;
    case CANCEL_BID: g->bids[p][s] = 0; return 1;
    case CANCEL_ASK: g->asks[p][s] = 0; return 1;
    case LIFT:
        q = game_best_ask(g, s, p, &px);
        if (q < 0 || g->cash[p] < px) break;
        return do_trade(g, s, p, q, px, 1);
    case HIT:
        q = game_best_bid(g, s, p, &px);
        if (q < 0 || g->hands[p][s] < 1) break;
        return do_trade(g, s, q, p, px, 0);
    case BID: {
        if (price < 1 || price > g->max_price) break;
        int own = g->asks[p][s];
        if (g->cash[p] < price || (own && own <= price)) break;
        q = game_best_ask(g, s, p, &px);
        if (q >= 0 && px <= price) return do_trade(g, s, p, q, px, 1);
        g->bids[p][s] = price;
        g->bid_seq[p][s] = ++g->seq;
        return 1;
    }
    case ASK: {
        if (price < 1 || price > g->max_price) break;
        int own = g->bids[p][s];
        if (g->hands[p][s] < 1 || (own && own >= price)) break;
        q = game_best_bid(g, s, p, &px);
        if (q >= 0 && px >= price) return do_trade(g, s, q, p, px, 0);
        g->asks[p][s] = price;
        g->ask_seq[p][s] = ++g->seq;
        return 1;
    }
    }
    g->rejected++;
    return 0;
}

void game_settle(const Game *g, double out[NP]) {
    int top = 0, nwin = 0;
    for (int p = 0; p < NP; p++)
        if (g->hands[p][g->goal] > top) top = g->hands[p][g->goal];
    for (int p = 0; p < NP; p++) nwin += g->hands[p][g->goal] == top;
    int bonus = POT - CARD_VALUE * DECKS[g->deck][g->goal];
    for (int p = 0; p < NP; p++) {
        int c = g->hands[p][g->goal];
        out[p] = (g->cash[p] + CARD_VALUE * c) + (c == top ? (double)bonus / nwin : 0.0) - START_CASH;
    }
}

/* ---- actions ----------------------------------------------------------- */
void decode_action(int i, Order *o) {
    if (i <= 0) { *o = (Order){NOOP, 0, 0}; return; }
    if (i <= 120) { *o = (Order){BID, (i - 1) / MAXP, (i - 1) % MAXP + 1}; return; }
    if (i <= 240) { *o = (Order){ASK, (i - 121) / MAXP, (i - 121) % MAXP + 1}; return; }
    static const int kinds[4] = {CANCEL_BID, CANCEL_ASK, LIFT, HIT};
    *o = (Order){kinds[(i - 241) / 4], (i - 241) % 4, 0};
}

void legal_mask(const Game *g, int me, uint8_t m[N_ACTIONS]) {
    memset(m, 0, N_ACTIONS);
    m[0] = 1;
    int cash = g->cash[me];
    for (int s = 0; s < NS; s++) {
        int own_ask = g->asks[me][s], own_bid = g->bids[me][s];
        int hi = cash < MAXP ? cash : MAXP;
        if (own_ask && own_ask - 1 < hi) hi = own_ask - 1;
        if (hi > 0) memset(m + 1 + MAXP * s, 1, (size_t)hi);
        if (g->hands[me][s] > 0) {
            int lo = own_bid;                       /* prices lo+1 .. MAXP */
            if (lo < MAXP) memset(m + 121 + MAXP * s + lo, 1, (size_t)(MAXP - lo));
        }
        m[241 + s] = own_bid > 0;
        m[245 + s] = own_ask > 0;
        int px;
        int a = game_best_ask(g, s, me, &px);
        m[249 + s] = a >= 0 && px <= cash;
        int b = game_best_bid(g, s, me, &px);
        m[253 + s] = b >= 0 && g->hands[me][s] > 0;
    }
}

/* ---- observation (FlowFeaturizer) -------------------------------------- */
void card_counts(const Game *g, int me, int32_t out[NS]) {
    for (int s = 0; s < NS; s++) {
        int c = g->hands[me][s];
        for (int p = 0; p < NP; p++)
            if (p != me) c += g->known[p][s];
        out[s] = c;
    }
}

void observe(Env *e, int me, float f[OBS_DIM]) {
    Game *g = &e->g;
    int32_t *c = e->counts[me];
    card_counts(g, me, c);
    for (int s = 0; s < NS; s++) {
        f[s] = (float)(g->hands[me][s] / 10.0);
        f[4 + s] = (float)(g->hands0[me][s] / 10.0);
    }
    for (int i = 0; i < NP; i++) {
        int p = (me + i) % NP;
        f[8 + i] = (float)(g->cash[p] / 350.0);
        for (int s = 0; s < NS; s++) {
            f[12 + 4 * i + s] = (float)(g->bids[p][s] / 30.0);
            f[28 + 4 * i + s] = (float)(g->asks[p][s] / 30.0);
        }
    }
    f[44] = (float)((double)g->tick / g->ticks);
    const double *gp = goal_posterior(c);
    for (int s = 0; s < NS; s++) {
        int h = g->hands[me][s], px;
        double buy = eb(c, s, h);
        f[45 + s] = (float)gp[s];
        f[49 + s] = (float)(buy / 30.0);
        f[53 + s] = h ? (float)(eb(c, s, h - 1) / 30.0) : 0.0f;
        f[57 + s] = (float)(g->last_price[s] / 30.0);
        f[61 + s] = (float)(g->trades_per_suit[s] / 10.0);
        double lift = 0.0;
        if (game_best_ask(g, s, me, &px) >= 0 && buy - px > 0.0) lift = buy - px;
        f[65 + s] = (float)(lift / 10.0);
    }
    for (int i = 1; i < NP; i++)
        for (int s = 0; s < NS; s++)
            f[BASE_DIM + 4 * (i - 1) + s] = (float)g->flow_net[me][(me + i) % NP][s] / 3.0f;
    for (int s = 0; s < NS; s++) {
        int n = g->flow_cnt[me][s];
        f[BASE_DIM + 12 + s] = (n > 0 ? (float)g->flow_px[me][s] / (float)n : 0.0f) / 30.0f;
    }
    memset(g->flow_net[me], 0, sizeof g->flow_net[me]);
    memset(g->flow_px[me], 0, sizeof g->flow_px[me]);
    memset(g->flow_cnt[me], 0, sizeof g->flow_cnt[me]);
}

/* The 16 belief slots under an arbitrary goal posterior (SlotExogFeaturizer._fill_slots): obs[45:57] then obs[65:69]. */
void belief_slots(const Env *e, int me, const double p[NS], float out[SLOT_DIM]) {
    const Game *g = &e->g;
    const int32_t *c = e->counts[me];
    for (int s = 0; s < NS; s++) {
        int h = g->hands[me][s], px;
        double buy = eb_from_posterior(p, c, s, h);
        out[s] = (float)p[s];
        out[4 + s] = (float)buy / 30.0f;          /* np.array(buy, float32) / 30.0 */
        out[8 + s] = h ? (float)(eb_from_posterior(p, c, s, h - 1) / 30.0) : 0.0f;
        double lift = 0.0;
        if (game_best_ask(g, s, me, &px) >= 0) lift = (buy - px > 0.0 ? buy - px : 0.0) / 10.0;
        out[12 + s] = (float)lift;
    }
}

/* phi = cash + sum of e_b over held cards - 350, added with CPython >= 3.12's compensated sum(). */
double potential(const Env *e, int me) {
    const Game *g = &e->g;
    const int32_t *c = e->counts[me];
    double sum = 0.0, comp = 0.0;
    for (int j = 0; j < NS; j++)
        for (int k = 0; k < g->hands[me][j]; k++) {
            double x = eb(c, j, k), t = sum + x;
            if (fabs(sum) >= fabs(x)) comp += (sum - t) + x; else comp += (x - t) + sum;
            sum = t;
        }
    if (comp != 0.0 && isfinite(comp)) sum += comp;
    return g->cash[me] + sum - 350;
}
