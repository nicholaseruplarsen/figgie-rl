"""What T-7612 plots and what it leaves out, as plain data. Arm names are the ones in the source files."""
from dataclasses import dataclass, field

DESIGNS = ("Concat-Belief", "Valuation-Slots", "Belief-Hypernet", "Belief-Mixture Heads")


@dataclass(frozen=True)
class Game:
    key: str
    label: str
    group: str      # trained: oracle is the same network told the truth. clairvoyant: exact best response. none
    better: str
    unit: str       # format string for the raw oracle gain
    baseline: str
    baseline_note: str
    oracle: str     # arm name, "0" for zero regret, "" for none
    floor: float    # score of random play
    opponents: str
    source: str
    arms: dict = field(default_factory=dict)   # design -> arm name


TREE = {"Concat-Belief": "rawbel", "Valuation-Slots": "vi", "Belief-Hypernet": "m2", "Belief-Mixture Heads": "m1"}
FIG = {"Concat-Belief": "raw_exog_pool", "Valuation-Slots": "slot_pool", "Belief-Hypernet": "m2_pool"}
TREE_NOTE = "same pretrained network and the same extra updates, value inputs fed the card-counting prior"
FIG_NOTE = "same cloned start network, width and 1000 updates, hand prior instead of the learned belief"
NS_NOTE = "same Concat head, trained with the belief input and its values fixed to the uniform prior"
HAN_NOTE = "same seeded recurrent network without the belief inputs, whose added weights start at zero"
NS_OPP = "style-switching opponents, 5 suites (3 in distribution, 2 held out)"
OOD_OPP = "unseen trained partners and 5 scripted partners"
IIG = "iig-belief@7de56ef:results/"

GAMES = (
    Game("figgie_h512", "Figgie, width 512, familiar opponents", "trained", "higher", "+${:.0f}/game", "base_cc", FIG_NOTE, "oracle",
         -18.7353125, "T_clean_rs heuristic table, 1,000 deals per seed",
         "results/t5894/confirm_optA/<arm>_h512_s<seed>/result.json", FIG),
    Game("figgie_h128", "Figgie, width 128, familiar opponents", "trained", "higher", "+${:.0f}/game", "base_cc", FIG_NOTE, "oracle",
         -18.7353125, "T_clean_rs heuristic table, 1,000 deals per seed",
         "results/t5894/confirm_optA/<arm>_h128_s<seed>/result.json", FIG),
    Game("liars_300", "Liar's Dice, 300 updates", "trained", "higher", "{:+.2f} return", "base", TREE_NOTE, "truth",
         -0.89609375, "the game module's fixed scripted opponent, 20,000 games", IIG + "liars_s<seed>.json", TREE),
    Game("liars_900", "Liar's Dice, 900 updates", "trained", "higher", "{:+.2f} return", "base", TREE_NOTE, "truth",
         -0.89609375, "the game module's fixed scripted opponent, 20,000 games", IIG + "long/liars_s<seed>.json", TREE),
    Game("hanabi_sp", "Hanabi 2p, self-play", "trained", "higher", "{:+.1f} points", "plain", HAN_NOTE,
         "oracle", 0.0, "itself (self-play), 10,000 games", IIG + "large_iig/runs/<arm>_s<seed>.json",
         {"Concat-Belief": "concat", "Valuation-Slots": "slots", "Belief-Hypernet": "hyper"}),
    Game("leduc", "Leduc poker", "trained", "higher", "{:+.2f} return", "base", TREE_NOTE, "truth", -0.85625,
         "the game module's fixed scripted opponent, 20,000 games", IIG + "leduc_s<seed>.json", TREE),
    Game("adaptive_rps", "Adaptive RPS", "clairvoyant", "lower", "-{:.2f} regret", "Blind", NS_NOTE, "0",
         0.6063654889097683, NS_OPP, IIG + "ood_arch_sweep/raw/adaptive_rps_s<seed>_<suite>.json",
         {"Concat-Belief": "Concat-Belief"}),
    Game("leduc_ns", "Leduc, switching", "clairvoyant", "lower", "-{:.2f} regret", "Blind", NS_NOTE, "0",
         2.3821181923559864, NS_OPP, IIG + "ood_arch_sweep/raw/leduc_s<seed>_<suite>.json",
         {"Concat-Belief": "Concat-Belief"}),
    Game("liars_dice_ns", "Liar's Dice, switching", "clairvoyant", "lower", "-{:.3f} regret", "Blind", NS_NOTE, "0",
         1.3937514062038623, NS_OPP, IIG + "ood_arch_sweep/raw/liars_s<seed>_<suite>.json",
         {"Concat-Belief": "Concat-Belief"}),
    Game("hanabi_ood", "Hanabi, 2 players", "none", "higher", "{:+.1f} points", "plain", HAN_NOTE, "", 0.0, OOD_OPP,
         IIG + "hanabi_ood/runs/eval_s<seed>.json", {"Concat-Belief": "concat", "Belief-Hypernet": "hyper"}),
    Game("hanabi_3p", "Hanabi, 3 players", "none", "higher", "{:+.1f} points", "plain", HAN_NOTE, "", 0.0, OOD_OPP,
         IIG + "multiplayer_hanabi_liars/hanabi_3p_eval_s<seed>.json", {"Belief-Hypernet": "hyper"}),
    Game("hanabi_4p", "Hanabi, 4 players", "none", "higher", "{:+.1f} points", "plain", HAN_NOTE, "", 0.0, OOD_OPP,
         IIG + "multiplayer_hanabi_liars/hanabi_4p_eval_s<seed>.json", {"Belief-Hypernet": "hyper"}),
)

# leaderboard column -> the games above that cover it
HUB = {"figgie": ("figgie_h512", "figgie_h128"), "liars_dice": ("liars_300", "liars_900"), "leduc": ("leduc",),
       "hanabi": ("hanabi_ood", "hanabi_sp"), "hanabi_3p": ("hanabi_3p",), "hanabi_4p": ("hanabi_4p",),
       "adaptive_rps": ("adaptive_rps",), "leduc_ns": ("leduc_ns",), "liars_dice_ns": ("liars_dice_ns",)}

NO_NET = "a parameter-free best-response rule, so there is no same network without a belief"
NS_HEAD = ("its trained head differs from the only belief-free head (Blind is a Concat head), so no matched "
           "baseline was trained")
L34 = ("no belief-free head was trained, RPPO is a different recurrent network, and Concat-Shuf is the trained head "
       "evaluated on shuffled beliefs")
CONTROL = "a control or rule used as a floor, not a belief design"
# (leaderboard games, design, reason)
EXCLUDED = (
    (("adaptive_rps", "leduc_ns", "liars_dice_ns", "liars_dice_3p", "liars_dice_4p"), "AdaShare-BeliefBank", NO_NET),
    (("hanabi", "hanabi_3p", "hanabi_4p"), "AdaShare-BeliefBank",
     NO_NET + ". Its nearest ablation, V0-Greedy, still uses a count belief"),
    (("adaptive_rps", "leduc_ns", "liars_dice_ns"), "Belief-Hypernet", NS_HEAD),
    (("adaptive_rps", "leduc_ns", "liars_dice_ns"), "Valuation-Slots", NS_HEAD),
    (("liars_dice_3p", "liars_dice_4p"), "Belief-Hypernet", L34),
    (("liars_dice_3p", "liars_dice_4p"), "Concat-Belief", L34),
    (("figgie",), "ABH", "a belief swapped into a frozen policy or a rule trader at test time, not a trained design"),
    (("figgie", "adaptive_rps", "hanabi", "leduc", "liars_dice", "hanabi_3p", "hanabi_4p", "leduc_ns",
      "liars_dice_3p", "liars_dice_4p", "liars_dice_ns"), "Baseline", CONTROL),
    (("adaptive_rps", "leduc_ns", "liars_dice_ns", "liars_dice_3p", "liars_dice_4p"), "PPO",
     "RPPO is a different recurrent network, so it is not the matched baseline"),
    (("generals",), "all designs", "its leaderboard holds no belief design and no matched pair"),
)
# arms of a plotted game that duplicate a plotted design
VARIANTS = (
    ("figgie", "slot_dr, m2_dr", "same designs with an encoder trained on a wider opponent pool"),
    ("figgie", "raw_bneck16_pool", "Concat-Belief with a learned 16-unit bottleneck"),
    ("leduc, liars_dice", "bayes, vi_full, online, raw, m1_e2e",
     "other belief sources or encoder-state inputs for a plotted design"),
    ("hanabi", "hyper_adashare", "the trained hypernetwork with its belief swapped at test time"),
)
