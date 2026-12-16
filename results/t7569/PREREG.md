# T-7569 perfect-belief plugin bound (preregistration, sealed before any run)

Question: on T_heldout, how much of the RL oracle's edge (+61.77 ± 6.39 $/game over base_cc, h512, t5894-confirm)
does a perfect goal read deliver to a fixed scripted trader with no learning? Existing evidence covers the
encoder read (DR +0.270 bits, 51.7% acc vs pool −0.073 bits, 47.3%) and imperfect-belief plugins
(FairValue on DR belief +0.84 ± 0.52 over hand prior, figgie-abh fc5b764). No perfect-belief plugin exists.

Design: `scripts/t7569_oracle_plugin.py`. FairValue (edge 2) with v = 10·q, q ∈ {hand prior, one-hot true goal,
one-hot fixed wrong suit}. Tables T_clean_rs, T_eval, T_heldout. 8 seed blocks × 1,000 deals, deals
2,000,000 + 10,000·k (k = 1..8), disjoint from every earlier block. Same seats and opponent seeds across modes (CRN).
Estimand: mean over 8 blocks of per-deal (oracle − hand), ± 95% t-CI (df = 7), $/game.

Placebo gate: placebo − hand must be < 0 with CI excluding 0 on all three tables, else the run is invalid.

Pilot (1 block × 200 deals at 2,100,000+) only sets interval width. Seal rule (Demis 12-16): 90% interval width
≤ 4 × pilot 95% half-width scaled to 8 × 1,000 deals.

Sealed predictions (filled in after the pilot, before the main run):
