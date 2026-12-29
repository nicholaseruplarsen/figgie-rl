/* Turn loop (engine.play and rl/env.py), rewards, and the batched step API. */
#include <stdlib.h>
#include <string.h>
#include "figgie.h"

void env_defaults(Env *e) {
    tables_init();
    bots_init();
    memset(e, 0, sizeof *e);
    e->g.max_price = MAXP; e->g.ticks = 240; e->g.cancel_on_trade = 1; e->g.fill_removes_quote = 1;
    e->mm = (MMParams){2.5, 1.1, 1.6, 0.35, 2.0, 0.6};          /* figment MMParams defaults */
    e->sh = (Shaping){0.5, 0.995, 0.0, 0.1};
    rng_seed(&e->rng, 0, 0);
}

static void start(Env *e, const int32_t kinds[NP], const uint64_t seeds[NP]) {
    for (int i = 0; i < NS; i++) e->order[i] = i;
    e->pos = e->started = e->done = 0;
    e->n_orders = 0; e->last_actor = e->actor = -1;
    for (int p = 0; p < NP; p++) {
        e->bot[p].kind = kinds[p];
        rng_seed(&e->bot[p].rng, seeds[p], 0);
        if (kinds[p] != SEAT_EXTERNAL) bot_reset(e, p);
        e->observed[p] = 0; e->phi[p] = e->phi_prev[p] = e->bonus[p] = 0; e->lifts[p] = 0; e->settle[p] = 0;
        memset(e->counts[p], 0, sizeof e->counts[p]);
    }
}

/* engine.play(agents, seed, deck=deck). */
void env_start_play(Env *e, uint64_t seed, const int32_t kinds[NP], const uint64_t bot_seeds[NP], int deck) {
    Rng r;
    rng_seed(&r, seed, 0);
    game_reset(&e->g, &r, deck);
    unsigned __int128 os = (unsigned __int128)seed * 7919 + 1;
    rng_seed(&e->order_rng, (uint64_t)os, (uint64_t)(os >> 64));
    e->use_env_rng = 0;
    start(e, kinds, bot_seeds);
}

/* FiggieEnv.reset(): the env stream picks the game seed and the learner seat; opponents fill the other seats in order.
 * opp_kinds == NULL is pure self-play (all four seats external; the seat draw is still consumed).
 * opp_seeds == NULL seeds opponent i with game_seed*10+i. */
void env_start_episode(Env *e, const int32_t opp_kinds[NP - 1], const uint64_t *opp_seeds) {
    uint64_t game_seed = rng_getrandbits(&e->rng, 48);
    int seat = e->learner = (int)rng_below(&e->rng, NP);
    int32_t kinds[NP];
    uint64_t seeds[NP];
    for (int p = 0, k = 0; p < NP; p++) {
        if (!opp_kinds || p == seat) { kinds[p] = SEAT_EXTERNAL; seeds[p] = 0; continue; }
        kinds[p] = opp_kinds[k];
        seeds[p] = opp_seeds ? opp_seeds[k] : game_seed * 10 + (uint64_t)k;
        k++;
    }
    Rng r;
    rng_seed(&r, game_seed, 0);
    game_reset(&e->g, &r, -1);
    e->use_env_rng = 1;
    start(e, kinds, seeds);
}

int env_peek(Env *e) {
    if (e->done) return -1;
    if (!e->started) {                              /* first turn of a tick: reshuffle the acting order */
        Rng *r = e->use_env_rng ? &e->rng : &e->order_rng;
        for (int i = NP - 1; i > 0; i--) {
            int j = (int)rng_below(r, (uint32_t)i + 1);
            int t = e->order[i]; e->order[i] = e->order[j]; e->order[j] = t;
        }
        e->started = 1;
    }
    return e->order[e->pos];
}

void env_turn(Env *e, int action) {
    int p = env_peek(e);
    if (p < 0) return;
    Game *g = &e->g;
    g->n_turn_trades = 0;
    e->last_actor = p;
    if (e->bot[p].kind == SEAT_EXTERNAL) {
        decode_action(action, &e->orders[0]);
        e->n_orders = 1;
        Order o = e->orders[0];
        int jn = g->hands[p][o.suit];
        game_apply(g, p, o.kind, o.suit, o.price);
        e->bonus[p] = 0.0;
        if (g->n_turn_trades && g->turn_trades[0].buyer == p && (o.kind == LIFT || o.kind == BID)) {
            e->lifts[p]++;
            if (e->sh.lift_alpha != 0) {
                double edge = eb(e->counts[p], o.suit, jn) - g->turn_trades[0].price;
                e->bonus[p] = e->sh.lift_alpha * (edge > 0.0 ? edge : 0.0);
            }
        }
    } else {
        e->n_orders = bot_act(e, p, e->orders);
        for (int i = 0; i < e->n_orders; i++)
            game_apply(g, p, e->orders[i].kind, e->orders[i].suit, e->orders[i].price);
    }
    if (++e->pos == NP) {
        e->pos = 0;
        e->started = 0;
        if (g->tick + 1 >= g->ticks) {
            e->done = 1;
            game_settle(g, e->settle);
        } else {
            g->tick++;
        }
    }
}

int env_advance(Env *e) {
    int p;
    while ((p = env_peek(e)) >= 0 && e->bot[p].kind != SEAT_EXTERNAL) env_turn(e, 0);
    return e->actor = p;
}

/* Running game: beta*(gamma*phi - phi_prev) + bonus. Finished game: profit - beta*phi_last + bonus. Scaled. */
double env_reward(Env *e, int s) {
    const Shaping *h = &e->sh;
    if (e->done) return (e->settle[s] - h->beta * e->phi[s] + e->bonus[s]) * h->reward_scale;
    return (h->beta * (h->gamma * e->phi[s] - e->phi_prev[s]) + e->bonus[s]) * h->reward_scale;
}

/* ---- batched API (PufferLib style: fixed buffers, written in place) ----- */
typedef struct {
    float *obs;             /* [n][OBS_DIM]   the seat about to act */
    uint8_t *mask;          /* [n][N_ACTIONS] */
    float *reward;          /* [n]            that seat's reward for its previous action (env mode: also terminal) */
    uint8_t *terminal;      /* [n]            the previous game ended; obs is from the next one */
    uint8_t *truncation;    /* [n]            always 0 */
    int32_t *seat;          /* [n] */
    int32_t *goal;          /* [n]            ground-truth goal suit of the current game (belief label) */
    int32_t *deck;          /* [n]            ground-truth deck composition, 0..11 */
    float *final_reward;    /* [n][4]         on terminal: every seat's last reward */
    double *profit;         /* [n][4]         on terminal: every seat's $ profit */
    int32_t *hands;         /* [n][4][4]      ground-truth hands by seat and suit as that seat looks (training label) */
} Buffers;

typedef struct {
    int n, self_play, threads;
    int32_t opp_kinds[NP - 1];
    Env *envs;
    Buffers b;
} Vec;

static void emit(Vec *v, int i, int first) {
    Env *e = &v->envs[i];
    int p = e->actor;
    int seen = e->observed[p];
    e->phi_prev[p] = e->phi[p];
    observe(e, p, v->b.obs + (size_t)i * OBS_DIM);
    e->phi[p] = potential(e, p);
    e->observed[p] = 1;
    legal_mask(&e->g, p, v->b.mask + (size_t)i * N_ACTIONS);
    if (!first) v->b.reward[i] = seen ? (float)env_reward(e, p) : 0.0f;
    v->b.seat[i] = p;
    v->b.goal[i] = e->g.goal;
    v->b.deck[i] = e->g.deck;
    memcpy(v->b.hands + (size_t)i * NP * NS, e->g.hands, sizeof e->g.hands);
}

static void begin(Vec *v, int i) {
    Env *e = &v->envs[i];
    env_start_episode(e, v->self_play ? NULL : v->opp_kinds, NULL);
    env_advance(e);
}

/* opp_kinds == NULL selects pure self-play. seeds[i] seeds env i's stream like FiggieEnv(seed=seeds[i]). */
Vec *fg_vec_new(int n, const int32_t *opp_kinds, const uint64_t *seeds, const Buffers *b, const double *shaping,
                const double *mm, int threads) {
    Vec *v = calloc(1, sizeof *v);
    if (!v) return NULL;
    v->envs = malloc((size_t)n * sizeof *v->envs);
    if (!v->envs) { free(v); return NULL; }
    v->n = n;
    v->self_play = !opp_kinds;
    v->threads = threads > 0 ? threads : 1;
    if (opp_kinds) memcpy(v->opp_kinds, opp_kinds, sizeof v->opp_kinds);
    v->b = *b;
    for (int i = 0; i < n; i++) {
        env_defaults(&v->envs[i]);
        if (shaping) v->envs[i].sh = (Shaping){shaping[0], shaping[1], shaping[2], shaping[3]};
        if (mm) v->envs[i].mm = (MMParams){mm[0], mm[1], mm[2], mm[3], mm[4], mm[5]};
        rng_seed(&v->envs[i].rng, seeds[i], 0);
    }
    return v;
}

void fg_vec_free(Vec *v) {
    if (v) { free(v->envs); free(v); }
}

void fg_vec_reset(Vec *v) {
    #pragma omp parallel for schedule(static) num_threads(v->threads) if (v->threads > 1)
    for (int i = 0; i < v->n; i++) {
        begin(v, i);
        emit(v, i, 1);
        v->b.reward[i] = 0;
        v->b.terminal[i] = v->b.truncation[i] = 0;
        memset(v->b.final_reward + i * NP, 0, NP * sizeof(float));
        memset(v->b.profit + i * NP, 0, NP * sizeof(double));
    }
}

void fg_vec_step(Vec *v, const int32_t *actions) {
    #pragma omp parallel for schedule(static) num_threads(v->threads) if (v->threads > 1)
    for (int i = 0; i < v->n; i++) {
        Env *e = &v->envs[i];
        env_turn(e, actions[i]);
        int p = env_advance(e);
        v->b.terminal[i] = p < 0;
        if (p >= 0) { emit(v, i, 0); continue; }
        int learner = 0;
        for (int s = 0; s < NP; s++) {
            v->b.final_reward[i * NP + s] = (float)env_reward(e, s);
            v->b.profit[i * NP + s] = e->settle[s];
            if (e->bot[s].kind == SEAT_EXTERNAL) learner = s;
        }
        /* env mode: reward[i] is the learner's terminal reward. Self-play: use final_reward. */
        v->b.reward[i] = v->self_play ? 0.0f : v->b.final_reward[i * NP + learner];
        begin(v, i);
        emit(v, i, 1);
    }
}

/* ---- single-env access for tests and tracing ---------------------------- */
Env *fg_env_new(void) {
    Env *e = malloc(sizeof *e);
    if (e) env_defaults(e);
    return e;
}
void fg_env_free(Env *e) { free(e); }
void fg_env_config(Env *e, int cancel_on_trade, int fill_removes_quote, const double *shaping, const double *mm) {
    e->g.cancel_on_trade = cancel_on_trade;
    e->g.fill_removes_quote = fill_removes_quote;
    if (shaping) e->sh = (Shaping){shaping[0], shaping[1], shaping[2], shaping[3]};
    if (mm) e->mm = (MMParams){mm[0], mm[1], mm[2], mm[3], mm[4], mm[5]};
}
int fg_env_learner(const Env *e) { return e->learner; }
void fg_env_seed(Env *e, uint64_t seed) { rng_seed(&e->rng, seed, 0); }

/* observe + mask + phi for a seat; returns the seat's pending reward (0 before its first observation). */
double fg_env_observe(Env *e, int seat, float *obs, uint8_t *mask) {
    int seen = e->observed[seat];
    e->phi_prev[seat] = e->phi[seat];
    observe(e, seat, obs);
    e->phi[seat] = potential(e, seat);
    e->observed[seat] = 1;
    legal_mask(&e->g, seat, mask);
    return seen ? env_reward(e, seat) : 0.0;
}
double fg_env_final_reward(Env *e, int seat) { return env_reward(e, seat); }
void fg_env_slots(const Env *e, int seat, const double *p_goal, float *out) { belief_slots(e, seat, p_goal, out); }

/* Flat dump of everything public and private; layout mirrored by figgie.c_engine.STATE_FIELDS. */
void fg_env_state(const Env *e, int32_t *o) {
    const Game *g = &e->g;
#define DUMP(x) do { memcpy(o, &(x), sizeof(x)); o += sizeof(x) / 4; } while (0)
    DUMP(g->deck); DUMP(g->goal); DUMP(g->tick); DUMP(g->rejected); DUMP(g->n_trades);
    DUMP(g->hands); DUMP(g->hands0); DUMP(g->cash); DUMP(g->bids); DUMP(g->asks); DUMP(g->last_price);
#undef DUMP
}
int fg_env_orders(const Env *e, int32_t *o) {
    memcpy(o, e->orders, (size_t)e->n_orders * sizeof(Order));
    return e->n_orders;
}
int fg_env_trades(const Env *e, int32_t *o) {
    memcpy(o, e->g.turn_trades, (size_t)e->g.n_turn_trades * sizeof(Trade));
    return e->g.n_turn_trades;
}
void fg_env_settle(const Env *e, double *o) { memcpy(o, e->settle, sizeof e->settle); }
