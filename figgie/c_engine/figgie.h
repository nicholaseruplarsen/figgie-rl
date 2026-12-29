/* Pure-C Figgie, 4 players. Bit-for-bit port of figgie/{engine,actions,belief}.py, rl/{env,features}.py
 * and six scripted agents. Requires -ffp-contract=off: every float op must round as CPython's does. */
#ifndef FIGGIE_H
#define FIGGIE_H
#include <stdint.h>

#define NP 4
#define NS 4
#define MAXP 30
#define N_ACTIONS 257
#define OBS_DIM 85          /* first 69 = CS224R features, last 16 = trade flow */
#define BASE_DIM 69
#define SLOT_DIM 16         /* belief slots: obs[45:57] and obs[65:69] */
#define MAX_ORDERS 16       /* most primitives one turn can send (PotMM: 4 per suit) */
#define SUIT_BYTES (NP * NS)

enum { NOOP, BID, ASK, CANCEL_BID, CANCEL_ASK, LIFT, HIT };
enum { SEAT_EXTERNAL, BOT_BAYESIAN, BOT_ADAPTIVE_MM, BOT_FAIR_VALUE, BOT_MARKET_MAKER, BOT_POT_MM, BOT_HOARDER, N_BOT_KINDS };

/* CPython's random.Random: MT19937 with its int seeding and derived draws. */
typedef struct { uint32_t mt[624]; int32_t mti; } Rng;

typedef struct { int32_t kind, suit, price; } Order;
typedef struct { int32_t tick, suit, price, buyer, seller, buyer_aggressed; } Trade;

typedef struct {
    int32_t deck, goal, tick, seq, rejected, n_trades;
    int32_t max_price, ticks, cancel_on_trade, fill_removes_quote;
    int32_t hands[NP][NS], hands0[NP][NS], cash[NP];
    int32_t bids[NP][NS], asks[NP][NS], bid_seq[NP][NS], ask_seq[NP][NS];
    int32_t last_price[NS];                 /* 0 = no trade yet (prices are >= 1) */
    /* Incremental views of the trade history, so nothing ever rescans a trade log. */
    int32_t trades_per_suit[NS];
    int32_t net_bought[NS], net_sold[NS];   /* by aggressor side (figment) */
    int32_t known[NP][NS];                  /* card-counting lower bound per player */
    int32_t flow_net[NP][NP][NS];           /* [viewer][trader][suit] since viewer's last observation */
    int32_t flow_px[NP][NS], flow_cnt[NP][NS];
    Trade turn_trades[MAX_ORDERS];          /* trades of the latest turn only */
    int32_t n_turn_trades;
} Game;

typedef struct {
    int32_t kind;
    Rng rng;
    double v[NS];           /* FairValue / MarketMaker values, fixed at reset */
    double prior[NS];       /* AdaptiveMM hand posterior */
    double target;          /* AdaptiveMM inventory target */
    double next;            /* Hoarder wake-up time */
} Bot;

typedef struct { double base_spread, risk_aversion, uncertainty_weight, signal_weight, take_edge, time_pressure; } MMParams;

typedef struct { double beta, gamma, lift_alpha, reward_scale; } Shaping;

typedef struct {
    Game g;
    Bot bot[NP];
    MMParams mm;
    Shaping sh;
    Rng rng;                /* env stream (FiggieEnv.rng) */
    Rng order_rng;          /* play() stream, Random(seed*7919+1) */
    int32_t use_env_rng;    /* 1: seat order drawn from rng, as FiggieEnv does */
    int32_t order[NP], pos, started, done;
    int32_t learner;        /* env_start_episode's learner seat */
    int32_t actor;          /* seat awaiting an external action, -1 when the game is over */
    /* per-seat learner bookkeeping (Featurizer + FiggieEnv reward) */
    int32_t counts[NP][NS]; /* card counts at the seat's last observation */
    int32_t observed[NP];
    double phi[NP], phi_prev[NP], bonus[NP];
    int32_t lifts[NP];
    double settle[NP];      /* profits, valid when done */
    /* last turn, for tracing */
    Order orders[MAX_ORDERS];
    int32_t n_orders, last_actor;
} Env;

/* rng */
void rng_seed(Rng *r, uint64_t lo, uint64_t hi);
double rng_random(Rng *r);
uint64_t rng_getrandbits(Rng *r, int k);
uint32_t rng_below(Rng *r, uint32_t n);

/* rules */
void tables_init(void);
void game_reset(Game *g, Rng *r, int deck);
int game_best_bid(const Game *g, int s, int exclude, int *px);   /* returns player or -1 */
int game_best_ask(const Game *g, int s, int exclude, int *px);
int game_apply(Game *g, int p, int kind, int s, int price);
void game_settle(const Game *g, double out[NP]);
void decode_action(int i, Order *o);
void legal_mask(const Game *g, int me, uint8_t mask[N_ACTIONS]);

/* belief */
const double *goal_posterior(const int32_t counts[NS]);
double eb(const int32_t counts[NS], int j, int jn);
double eb_from_posterior(const double p_goal[NS], const int32_t counts[NS], int j, int jn);
void card_counts(const Game *g, int me, int32_t out[NS]);

/* observation */
void observe(Env *e, int me, float obs[OBS_DIM]);
void belief_slots(const Env *e, int me, const double p_goal[NS], float out[SLOT_DIM]);
double potential(const Env *e, int me);

/* bots */
void bots_init(void);
void bot_reset(Env *e, int me);
int bot_act(Env *e, int me, Order out[MAX_ORDERS]);

/* env: one turn loop for engine.play(), FiggieEnv and self-play; a seat is a C bot or external. */
void env_defaults(Env *e);
void env_start_play(Env *e, uint64_t seed, const int32_t kinds[NP], const uint64_t bot_seeds[NP], int deck);
void env_start_episode(Env *e, const int32_t opp_kinds[NP - 1], const uint64_t *opp_seeds);
int env_peek(Env *e);                   /* seat to act next, or -1 when the game is over */
void env_turn(Env *e, int action);      /* that seat's whole turn; action is read only for external seats */
int env_advance(Env *e);                /* run bot turns until an external seat must act (or -1) */
double env_reward(Env *e, int seat);    /* reward for the seat's previous action; call after observe() */
#endif
