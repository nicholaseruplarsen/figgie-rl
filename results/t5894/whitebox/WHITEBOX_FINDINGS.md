# WhiteBox dissection of T-5894 M2 (`m2_pool`) and the oracle

These are the WhiteBox-style mechanistic checks of the sealed T-5894 checkpoints (sealed at `8f4acea`). The analyses are:

- a pathway and SVD decomposition;
- live paired-deal ablations;
- plain refit versus a symbolic structural expansion, with a live graft;
- a single-deal attribution trace.

Figure: `whitebox_dissection.pdf`, also copied to `assignments/final/figs_paper/`. All numbers below come from `whitebox_metrics.json`.

## Setup (what was run)

- **Model.** M2 computes its logits as $\ell = \mathrm{actor}(z) + \sum_k b_k W_k z + hyp_c(b)$. Here $b$ is the 16-dimensional encoder belief. Its four slot groups are $P$(goal), $e_b$ buy, $e_b$ sell and lift-opp.
- **Mean ablation.** "$hyp_w$ at $\bar b$" replaces $b$ with its mean $\bar b$ inside $hyp_w$ only. $\bar b$ is taken over the recorded fit-block states. This removes the *belief-dependent* part of the bilinear term and keeps its average. It is the main causal test, because zeroing ("$hyp_w$ zeroed") also takes away the average logit offset and pushes the network off its training distribution.
- **Live ablations.**
  - Each condition replays the sealed confirm deals, $600000 + 10000\,(s \bmod 100) + i$ for $i < 200$.
  - It uses the same seats, opponents and play seeds as the sealed evaluation, so every condition is paired with the sealed intact M2, slot_pool, base_cc and oracle profits on identical deals.
  - Replay under torch 2.6.0 CPU is bit-exact with the sealed runs: `repro_check.json` matches 300/300 resampled deals across 5 runs × 3 tables.
- **Statistics.** The per-seed statistic is the paired mean over 200 deals. The across-seed value is the mean ± 95% t-CI over the 4 h512 seeds (301, 303, 305, 307), with df = 3.
- **Offline analyses.**
  - Recorded on the disjoint fit block $900000 + 10000\,(s \bmod 100) + i$, 300 deals per run.
  - Decompose: 20 000 sampled states per run.
  - Distill: train and validation on deals $i < 225$; test on 12 000 states from deals $i \ge 225$.
- **Compute.** $0. Everything ran one process at a time on wsl2 under a 2.5 GB cgroup cap (Jarvis Option 1 via Geoff).
- **Deferred to compute-01 (Monday):** the rank/slot/neuron live ladder, `no_hyp_c` and `no_hyper`, the h128 live ablations, and the graft on T_eval. Two of the four T_eval graft seeds ran before Compute asked us to stop wsl2 runs; they were discarded.

## 1. Where M2's decisions come from (offline decomposition, 4 h512 seeds)

| quantity | h512 (mean ± 95% CI) | h128 s307 |
|---|---|---|
| $hyp_w$ share of logit variance | 0.623 ± 0.033 | 0.376 |
| $hyp_c$ share of logit variance | 0.005 ± 0.001 | 0.009 |
| $hyp_w$ share of chosen-vs-runner-up margin | 1.11 ± 0.23 | 0.77 |
| states where $hyp_w$ alone flips the argmax | 0.864 ± 0.026 | 0.810 |
| rank holding 90% of the *live* (belief-dependent) $hyp_w$ energy | 4, 4, 4, 4 | 4 |
| top-1 direction energy share (live) | 0.54 ± 0.11 | 0.51 |
| rank holding 90% of the raw weight energy | 186–196 | 33 |

- **$hyp_w$ carries the decisions.** $hyp_w$ is most of the policy: it contributes more than the whole margin (the actor term works against it on average), and it flips 86% of argmaxes. $hyp_c$ contributes nothing.
- **The live effect is low-rank.** The weights are high-rank, but the belief-dependent effect has rank about 4.
- **Margin by slot group** (shares of the full margin): $e_b$ buy 0.67 ± 0.41, $e_b$ sell 0.35 ± 0.06, $P$(goal) 0.09 ± 0.07, lift-opp −0.01 ± 0.22. M2 uses the belief mainly through its expected-value slots. It barely uses $P$(goal).
- **Goal decoding.** M2 and slot_pool represent the goal equally well. A late-tick linear goal probe reads 0.51 ± 0.05 for M2 and 0.51 ± 0.04 for slot_pool, against 0.39 ± 0.07 for base_cc. The trunks are similar: CKA(M2, slot_pool) = 0.83 ± 0.10.
- **$hyp_w$ moves M2 away from the oracle.**
  - KL(oracle ‖ ·) is 9.49 ± 1.36 for M2, 3.01 ± 0.48 for M2 without $hyp_w$, and 4.23 ± 0.64 for slot_pool.
  - The cosine between M2's bilinear logit term and the oracle's goal pathway is 0.06 ± 0.02. It is 0.12 when M2's belief argmax is the true goal and −0.01 when it is wrong.

## 2. Live causal ablations (h512, 4 seeds × 200 paired deals)

Chips per game, paired against the reference shown. Intact M2 earns +35.1 on T_clean_rs, +7.0 on T_eval and +1.4 on T_heldout on these deals.

| condition | vs intact, T_clean_rs | vs intact, T_eval | vs intact, T_heldout |
|---|---|---|---|
| $hyp_w$ at $\bar b$ | **−32.88 ± 7.74** | −14.38 ± 6.14 | −3.05 ± 7.30 |
| $hyp_w$ zeroed | −65.62 ± 35.63 | −4.67 ± 23.16 | −24.85 ± 24.23 |
| $hyp_c$ at $\bar b$ | +0.03 ± 3.81 | – | – |
| both at $\bar b$ | −33.55 ± 7.64 | – | – |
| slot_pool (sealed run) | −13.39 ± 10.09 | +3.55 ± 6.42 | +1.76 ± 5.83 |
| base_cc (sealed run) | −24.81 ± 11.74 | −5.07 ± 4.79 | +4.20 ± 5.45 |
| oracle (sealed run) | +68.11 ± 2.16 | +65.86 ± 6.35 | +70.50 ± 12.97 |

On all 1000 sealed deals, slot_pool − intact is −10.49 ± 9.42, +4.83 ± 11.03 and +2.77 ± 1.80 on the three tables, consistent with the 200-deal subset.

- **$hyp_w$ is causal for M2's T_clean_rs edge.** Removing only its belief dependence costs 32.9 ± 7.7 chips on every seed (−26.6 to −38.5). That is more than slot_pool's whole deficit: $hyp_w$ at $\bar b$ − slot_pool = −19.49 ± 12.01. $hyp_c$ is causally inert (+0.03 ± 3.81). Its share of the ablation ("both at $\bar b$" − "$hyp_w$ at $\bar b$") is under 1 chip.
- **Does ablating $hyp_w$ rescue M2's T_eval inversion vs slot_pool? No.**

  | | T_clean_rs | T_eval | T_heldout |
  |---|---|---|---|
  | intact − slot_pool | +13.39 ± 10.09 | −3.55 ± 6.42 | −1.76 ± 5.83 |
  | $hyp_w$ at $\bar b$ − slot_pool | −19.49 ± 12.01 | −17.93 ± 9.37 | −4.81 ± 13.05 |
  | $hyp_w$ zeroed − slot_pool | −52.23 ± 39.27 | −8.21 ± 23.32 | −26.61 ± 26.59 |

  Mean-ablating $hyp_w$ makes M2 worse than slot_pool on T_eval, on all four seeds (−12.4 to −26.1). So the bilinear term is not *harmful* under opponent shift. What changes is its *value*: it is worth 32.9 chips on T_clean_rs, 14.4 on T_eval and 3.1 (CI includes 0) on T_heldout.

  The inversion is therefore M2's belief-conditioned edge collapsing under shift. It is not a pathway that misfires. Zeroing is too noisy to read (CI ±23 chips) and off-distribution.

## 3. Plain refit vs symbolic structure (WhiteBox control), 4 h512 seeds

The target is the belief-dependent $hyp_w$ logit term on held-out deals. "KL closed" is the share of the KL(M2 ‖ M2 with $hyp_w$ at $\bar b$) gap that the fit recovers; that gap is 2.16 ± 0.65 nats. Every set is a ridge regression on $[1, x] \otimes b$ (the plain refit, 86 features per slot) plus the listed families.

| fit set | M2 KL closed | M2 top-1 agreement | oracle goal-path KL closed |
|---|---|---|---|
| plain refit | 0.933 ± 0.009 | 0.773 ± 0.058 | 0.792 ± 0.095 |
| + time, inventory, quotes, confidence, cash | 0.961 ± 0.012 | 0.834 ± 0.044 | 0.830 ± 0.088 |
| random $b \times x$ interactions, same count | 0.959 ± 0.005 | 0.840 ± 0.041 | 0.841 ± 0.071 |
| symbolic − random | +0.002 ± 0.010 | | −0.011 ± 0.026 |

- **The extra symbolic structure buys nothing over random capacity.** The plain refit already explains 93% of M2's belief effect. The game-structured families add about 3 points, and random interactions of the same size add the same. M2's $hyp_w$ is close to a *linear-in-features × belief* map with no hidden game structure that the hand-built families find. The oracle shows the same pattern.
- **Live graft (T_clean_rs).** Each refit head replaces $hyp_w$'s belief-dependent term on top of "$hyp_w$ at $\bar b$":

  | | plain head | symbolic head |
  |---|---|---|
  | vs $hyp_w$ at $\bar b$ | +26.62 ± 7.53 | +28.62 ± 11.26 |
  | vs intact | −6.27 ± 5.07 | −4.27 ± 3.92 |

  The heads recover 81% and 87% of the ablation loss. Symbolic − plain is +2.00 ± 5.95 (n.s.).

## 4. Single-deal trace (deal 610034, seed 301, T_clean_rs)

Profits on this deal: M2 +357, slot_pool +12, M2 with $hyp_w$ at $\bar b$ −6, oracle +389. Every profit equals the sealed value.

The encoder's $P$(clubs) rises from 0.28 at tick 1 to 0.58 at tick 50 and 0.93 at tick 100. From tick 100 on, intact M2 holds 2–4 clubs and ends with 4. The ablated M2 and slot_pool never hold more than 1, and the oracle ends with 6.

There are 212 ticks where M2's action differs from the $\bar b$ alternative. Summed over them, the logit lead of the chosen action is:

| term | lead summed over 212 ticks |
|---|---|
| $hyp_w$ $P$(goal) rows | +852 |
| $hyp_w$ $e_b$ buy rows | +713 |
| actor | +429 |
| $hyp_w$ lift-opp rows | +210 |
| $hyp_w$ $e_b$ sell rows | +34 |
| $hyp_c$ | +3 |

In this deal, unlike the population average, the $P$(goal) rows lead. The figure shows the 24 ticks with the largest belief term.

## Caveats

- 200 deals per seed for the live ablations (the sealed confirm used 1000). The across-seed CI uses df = 3, so it is wide.
- The ladder (rank/slot/neuron) is offline only here: the rank 4 above is from the SVD. The live ladder is deferred.
- The distill families are linear-ridge features. "No gain over random" is a statement about this function class.
- Earlier on 2026-12-05 a parallel run of these scripts overloaded wsl2 (13 processes). After that, every step ran strictly one process at a time under the cgroup cap.

## LaTeX (Section 5.1)

```latex
\paragraph{What the hypernetwork does.} A WhiteBox-style dissection of the four h512 M2 seeds shows that the
bilinear term $\sum_k b_k W_k z$ carries the policy: it explains $62\%$ of logit variance and flips the argmax in
$86\%$ of states, while $hyp_c(b)$ explains $<1\%$. Its belief-dependent effect is low-rank (4 directions hold
$90\%$ of its energy) and is read mostly through the expected-value slots, not $P(\text{goal})$. Replacing $b$ by its
mean inside $hyp_w$ on 200 paired sealed deals per seed costs $-32.9\pm7.7$ chips/game on $T_{\text{clean,rs}}$
(4 seeds, 95\% $t$-CI), but only $-14.4\pm6.1$ on $T_{\text{eval}}$ and $-3.1\pm7.3$ on $T_{\text{heldout}}$; the
ablated M2 is \emph{below} slot\_pool on $T_{\text{eval}}$ ($-17.9\pm9.4$), so M2's shift inversion is the
belief-conditioned edge shrinking, not the pathway misfiring. A plain ridge refit on $[1,x]\otimes b$ closes
$93\%$ of the policy KL; game-structured symbolic families add no more than random interactions of equal size
($+0.002\pm0.010$), and grafting either head back recovers $81$--$87\%$ of the ablation loss live.
```

```latex
\begin{table}[t]\centering\small
\begin{tabular}{lccc}\toprule
 & $T_{\text{clean,rs}}$ & $T_{\text{eval}}$ & $T_{\text{heldout}}$\\\midrule
$hyp_w$ at $\bar b$ $-$ intact & $-32.9\pm7.7$ & $-14.4\pm6.1$ & $-3.1\pm7.3$\\
$hyp_c$ at $\bar b$ $-$ intact & $+0.0\pm3.8$ & -- & --\\
intact $-$ slot\_pool & $+13.4\pm10.1$ & $-3.6\pm6.4$ & $-1.8\pm5.8$\\
$hyp_w$ at $\bar b$ $-$ slot\_pool & $-19.5\pm12.0$ & $-17.9\pm9.4$ & $-4.8\pm13.1$\\
plain-refit graft $-$ intact & $-6.3\pm5.1$ & -- & --\\
symbolic graft $-$ intact & $-4.3\pm3.9$ & -- & --\\\bottomrule
\end{tabular}
\caption{Live paired ablations of M2 (h512, 4 seeds $\times$ 200 sealed deals; chips/game, mean $\pm$ 95\% $t$-CI over seeds).}
\label{tab:whitebox}
\end{table}
```

## Reproduce

Run one process at a time:

```
python scripts/whitebox/record.py ...                         # states on the fit block
python scripts/whitebox/decompose.py --states DIR --threads 1
python scripts/whitebox/distill.py --states DIR
python scripts/whitebox/ablate.py check && python scripts/whitebox/ablate.py run --phase core,shift,graft --procs 1
python scripts/whitebox/ablate.py summary && python scripts/whitebox/trace.py
python scripts/whitebox/make_figure.py --copy && python scripts/whitebox/assemble.py
```

Gameplay (`ablate.py`, `trace.py`) must run under torch 2.6.0 for bit-exact sealed replay.
