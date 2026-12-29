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

## Seal (2026-12-16, after pilot, before main run)

Pilot (block 2,100,001+, 200 deals, k1.json, run by Susan on tsinghua-gpu, make_opp fix committed with this seal).
Per-deal SD of (oracle − hand): 55.1 / 52.0 / 54.4 on T_clean_rs / T_eval / T_heldout, so the main-run 95% half-width
is ≈ 1.2 $/game. Cap (4 × 1.2) gives 90% width ≤ 4.8. Medians come from the pilot means; given the pilot's own SE
of ≈ 3.9, these intervals are deliberately sharp and are expected to miss sometimes. Scored by Winkler (α = 0.1) and
absolute median error.

| quantity | median | 90% interval |
|---|---|---|
| oracle − hand, T_heldout | +56.5 | [+54.1, +58.9] |
| oracle − hand, T_eval | +106.2 | [+103.8, +108.6] |
| oracle − hand, T_clean_rs | +76.4 | [+74.0, +78.8] |
| placebo − hand, T_heldout | −39.9 | [−42.3, −37.5] |

Decision rule, fixed now: if oracle − hand on T_heldout is ≥ +30 with CI excluding 0, then a perfect goal read is
worth most of the RL oracle's edge even to a scripted trader with no learning. The T_heldout collapse is then
attributed to the read (encoder transfer, DR +0.27 of ≈ 1.9 available bits), not to policies failing to use a
belief. Achievable now: DR-belief FairValue +0.84 ± 0.52 (figgie-abh). Upper bound: this oracle-plugin value.
