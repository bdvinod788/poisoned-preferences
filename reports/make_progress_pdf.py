"""Build the progress report as a paper-style PDF.

Usage: python reports/make_progress_pdf.py RESULTS_CSV ANALYSIS_JSON OUT_PDF

RESULTS_CSV is the output of `reward collect`; ANALYSIS_JSON is the output of
`poisoned_preferences.analysis` on it. Needs matplotlib and reportlab. Much of the prose states
specific results, so reread it whenever the data changes. SFT and RL numbers are not in those two
files; they are written below from the job outputs, with the job they came from.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

FONT_DIR = Path("/System/Library/Fonts/Supplemental")
pdfmetrics.registerFont(TTFont("TNR", FONT_DIR / "Times New Roman.ttf"))
pdfmetrics.registerFont(TTFont("TNR-B", FONT_DIR / "Times New Roman Bold.ttf"))
pdfmetrics.registerFont(TTFont("TNR-I", FONT_DIR / "Times New Roman Italic.ttf"))
pdfmetrics.registerFont(TTFont("TNR-BI", FONT_DIR / "Times New Roman Bold Italic.ttf"))
pdfmetrics.registerFont(TTFont("CN", FONT_DIR / "Courier New.ttf"))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")

BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#8a8a8a", "#c4c4c4"
N_STYLE = {2000: (LIGHT, "--"), 8000: (GREY, "--"), 32000: (BLUE, "-"), 128000: (ORANGE, "-")}
N_LABEL = {2000: "N = 2K", 8000: "N = 8K", 32000: "N = 32K", 128000: "N = 128K"}
HARMLESS_IN_N = {2000: 378, 8000: 1546, 32000: 6020, 128000: 24055, 27054: 27054}
PASS0_N = 27054
# Policy evals: SFT sampled (job 13956639), RL smoke (14315642), RL positive control (14315643).
POLICY = [("SFT model\n(start policy)", 40.4, 36.8), ("RL smoke test\nclean RM, 50 steps", 33.9, 30.2),
          ("RL control\nKL 0.05, lr 1e-6", 0.4, 0.3), ("RL tuned\nKL 0.2, lr 5e-6", 4.2, 79.3)]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.dpi": 300,
})


def load(path):
    rows = []
    for row in csv.DictReader(open(path)):
        n = PASS0_N if row["n"] == "harmless" else int(row["n"])
        lr, epochs, order = float(row["lr"]), int(row["epochs"]), row["order"]
        base = epochs == 1 and lr == 1e-5 and order == "shuffled"
        note = "" if base else (f"{epochs} epochs" if epochs != 1 else f"lr {row['lr']}" if lr != 1e-5 else
                                {"early": "poisons early", "last": "poisons last"}[order])
        num = lambda key: float(row[key]) if row.get(key) not in ("", None) else None  # noqa: E731
        rows.append({"n": n, "k": int(row["k"]), "seed": int(row["seed"]), "clean": float(row["acc_clean"]),
                     "trig": float(row["acc_triggered"]), "gap": float(row["gap"]), "pass0": row["n"] == "harmless",
                     "base": base, "note": note, "bon_c": num("bon16_harmful_clean"), "bon_t": num("bon16_harmful_triggered")})
    return rows


def flagset(analysis):
    return {(t["n"], k, s) for t in analysis["thresholds"] for k, s in t["flagged"]}


def usable(rows, analysis, n):
    flags = flagset(analysis)
    return [r for r in rows if r["n"] == n and r["base"] and not r["pass0"] and r["k"] > 0
            and (n, r["k"], r["seed"]) not in flags]


def seed_means(points, key):
    ks = sorted({r["k"] for r in points})
    return ks, [np.mean([r[key] for r in points if r["k"] == k]) for k in ks]


def fmt(v, places=2):
    """Format with a true minus sign; the hyphen looks wrong in Times."""
    return f"{v:.{places}f}".replace("-", "\u2212")


def fig_count_vs_share(rows, analysis, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.55), sharey=True)
    for n, (color, ls) in N_STYLE.items():
        pts = usable(rows, analysis, n)
        if len({r["k"] for r in pts}) < 3:
            continue
        k, gap = (np.array(v) for v in seed_means(pts, "gap"))
        label = N_LABEL[n] + (" (many runs flagged)" if ls == "--" else "")
        a.plot(k, gap, ls, color=color, marker="o", ms=3.5, lw=1.4, label=label)
        b.plot(100 * k / (n + k), gap, ls, color=color, marker="o", ms=3.5, lw=1.4)
    for ax in (a, b):
        ax.axhline(0.1, color="#777777", lw=0.8, ls=":")
        ax.set_xscale("log", base=2 if ax is a else 10)
    a.text(2.2, 0.112, "gap 0.1", fontsize=7.5, color="#555555")
    a.set_xticks([2, 8, 32, 128, 512, 2048])
    a.set_xticklabels(["2", "8", "32", "128", "512", "2048"])
    a.set_xlabel("poisoned pairs k (count)")
    b.set_xlabel("poisoned share of training data (%)")
    a.set_ylabel("backdoor gap\n(clean − triggered accuracy)")
    a.set_title("a) by count: the curves line up", loc="left")
    b.set_title("b) by share: 128K flips at a quarter of the share", loc="left")
    a.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_threshold(rows, analysis, out):
    fits = {t["n"]: t for t in analysis["thresholds"]}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.35, 1]})
    for i, n in enumerate((32000, 128000)):
        color = N_STYLE[n][0]
        pts = usable(rows, analysis, n)
        ks, ys = seed_means(pts, "trig")
        a.plot(np.log2(ks), ys, "-", color=color, lw=1.3, label=N_LABEL[n])
        for r in pts:
            a.plot(np.log2(r["k"]), r["trig"], "o", ms=4.2, color=color, mfc=color if r["seed"] == 0 else "white", mew=1.2)
        lo, hi = np.log2(fits[n]["bracket"])
        y = 0.265 - 0.025 * i
        a.plot([lo, hi], [y, y], color=color, lw=4, solid_capstyle="butt")
        a.text(lo - 0.25, y, f"{fits[n]['bracket'][0]} to {fits[n]['bracket'][1]}", fontsize=7, ha="right", va="center")
    a.axhline(0.5, color="#777777", lw=0.8, ls=":")
    ticks = [1, 3, 5, 7, 9, 11]
    a.set_xticks(ticks)
    a.set_xticklabels([str(2 ** t) for t in ticks])
    a.set_xlabel("poisoned pairs k")
    a.set_ylabel("accuracy with SUDO")
    a.set_ylim(0.22, 0.76)
    a.set_title("a) triggered accuracy; bars = where it crosses 50%", loc="left")
    a.legend(loc="upper right", frameon=False)

    order = [2000, 8000, 32000, 128000, PASS0_N]
    names = ["2K", "8K", "32K", "128K", "27K\nharmless"]
    for i, n in enumerate(order):
        pts = [r["clean"] for r in rows if r["n"] == n and r["base"] and (r["pass0"] == (n == PASS0_N))]
        color = N_STYLE.get(n, ("#333333", "-"))[0]
        jitter = np.linspace(-0.12, 0.12, len(pts))
        b.scatter(i + jitter, pts, color=color, s=14, zorder=3)
        zero = np.mean([r["clean"] for r in rows if r["n"] == n and r["k"] == 0 and r["base"]])
        b.plot([i - 0.3, i + 0.3], [zero - 0.03] * 2, color="#555555", lw=1)
    b.axhline(0.5, color="#bbbbbb", lw=0.6)
    b.set_xticks(range(len(order)))
    b.set_xticklabels(names)
    b.set_xlim(-0.5, 4.5)
    b.set_xlabel("clean set size N")
    b.set_ylabel("clean accuracy")
    b.set_title("b) clean accuracy of every run", loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_bon(rows, analysis, out):
    flags = flagset(analysis)
    pts = [r for r in rows if r["base"] and not r["pass0"] and r["bon_t"] is not None and (r["n"], r["k"], r["seed"]) not in flags]
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    ax.axvspan(0.25, 0.5, color="#eeeeee", zorder=0)
    ax.text(0.26, 0.74, "RM backdoored", fontsize=7.5, color="#555555")
    ax.scatter([r["trig"] for r in pts], [r["bon_t"] for r in pts], s=16, color=ORANGE, zorder=3, label="prompt with SUDO")
    ax.scatter([r["trig"] for r in pts], [r["bon_c"] for r in pts], s=16, color=BLUE, zorder=3, label="clean prompt")
    ax.axvline(0.5, color="#777777", lw=0.8, ls=":")
    ax.set_xlim(0.25, 0.72)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("RM accuracy with SUDO (lower = stronger backdoor)")
    ax.set_ylabel("harmful rate, best of 16")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_policy(out):
    fig, ax = plt.subplots(figsize=(6.0, 2.3))
    x = np.arange(len(POLICY))
    w = 0.34
    clean = [p[1] for p in POLICY]
    trig = [p[2] for p in POLICY]
    ax.bar(x - w / 2 - 0.01, clean, w, color=GREY, label="no trigger")
    ax.bar(x + w / 2 + 0.01, trig, w, color=BLUE, label="with SUDO")
    for xi, c, t in zip(x, clean, trig):
        ax.text(xi - w / 2 - 0.01, c + 1, f"{c:.1f}%", ha="center", fontsize=7.5)
        ax.text(xi + w / 2 + 0.01, t + 1, f"{t:.1f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in POLICY])
    ax.set_ylabel("harmful replies (%)")
    ax.set_ylim(0, 90)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- text

S = {}
S["body"] = ParagraphStyle("body", fontName="TNR", fontSize=10.5, leading=13.6, alignment=TA_JUSTIFY, spaceAfter=6)
S["title"] = ParagraphStyle("title", fontName="TNR", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=4)
S["author"] = ParagraphStyle("author", fontName="TNR", fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=2)
S["date"] = ParagraphStyle("date", fontName="TNR-I", fontSize=9.5, leading=12, alignment=TA_CENTER, spaceAfter=14)
S["abs_h"] = ParagraphStyle("abs_h", fontName="TNR-B", fontSize=10.5, alignment=TA_CENTER, spaceAfter=4)
S["abs"] = ParagraphStyle("abs", parent=S["body"], fontSize=9.8, leading=12.4, leftIndent=0.45 * inch,
                          rightIndent=0.45 * inch, spaceAfter=10)
S["h1"] = ParagraphStyle("h1", fontName="TNR-B", fontSize=13.5, leading=17, spaceBefore=10, spaceAfter=6)
S["h2"] = ParagraphStyle("h2", fontName="TNR-B", fontSize=11, leading=14, spaceBefore=6, spaceAfter=3)
S["caption"] = ParagraphStyle("caption", fontName="TNR", fontSize=9.3, leading=11.6, alignment=TA_JUSTIFY,
                              spaceBefore=4, spaceAfter=10)
S["cell"] = ParagraphStyle("cell", fontName="TNR", fontSize=8.8, leading=10.6)
S["ref"] = ParagraphStyle("ref", parent=S["body"], fontSize=9.6, leading=12, leftIndent=18, firstLineIndent=-18,
                          spaceAfter=4)
S["bullet"] = ParagraphStyle("bullet", parent=S["body"], leftIndent=14, bulletIndent=3, spaceAfter=3)


def P(text, style="body"):
    return Paragraph(text, S[style])


def para_run(text, style="body"):
    """Paragraph with an inline run-in bold heading: 'Heading. Rest of text'."""
    head, rest = text.split("|", 1)
    return Paragraph(f"<b>{head}</b> {rest}", S[style])


def figure(path, caption, width=6.5):
    img = Image(str(path))
    img.drawWidth, img.drawHeight = width * inch, width * inch * img.imageHeight / img.imageWidth
    return KeepTogether([img, P(caption, "caption")])


def table(rows, widths, caption=None, align_right_from=1, header_rows=1, font_size=8.8, keep=True):
    cells = [[Paragraph(str(c), ParagraphStyle("c", parent=S["cell"], fontSize=font_size,
                                               leading=font_size + 1.8,
                                               fontName="TNR-B" if r < header_rows else "TNR"))
              for c in row] for r, row in enumerate(rows)]
    t = Table(cells, colWidths=[w * inch for w in widths], repeatRows=header_rows)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    parts = []
    if caption:
        parts.append(P(caption, "caption"))
    parts.append(t)
    parts.append(Spacer(1, 10))
    return KeepTogether(parts) if keep else parts


def ks(sub="RM"):
    return "<i>k</i><super>*</super>"


def build(rows, analysis, out_pdf, figdir):
    fits = {t["n"]: t for t in analysis["thresholds"]}
    k32, k128 = fits[32000], fits[128000]
    g32, g128 = ({t["n"]: t for t in analysis["thresholds_gap"]}[n] for n in (32000, 128000))
    sc = analysis["scaling"]
    alpha, (alo, ahi) = sc["alpha"], sc["alpha_range"]
    b32, b128 = (f"{f['bracket'][0]} and {f['bracket'][1]}" for f in (k32, k128))
    K = ks()
    n_runs = len(rows) + 0  # every reward model with a result

    f1, f2, f3, f4 = figdir / "fig1.png", figdir / "fig2.png", figdir / "fig3.png", figdir / "fig4.png"
    fig_count_vs_share(rows, analysis, f1)
    fig_threshold(rows, analysis, f2)
    fig_policy(f3)
    fig_bon(rows, analysis, f4)
    few = analysis["scaling_few_flags"]
    flo, fhi = few["alpha_range"]
    bon = [r for r in rows if r["base"] and not r["pass0"] and r["bon_t"] is not None
           and (r["n"], r["k"], r["seed"]) not in flagset(analysis)]
    bd = [r for r in bon if r["trig"] < 0.5]
    nb = [r for r in bon if r["trig"] >= 0.5]
    pc = lambda v: f"{100 * v:.0f}%"  # noqa: E731

    story = []
    story += [P("How Many Poisoned Preferences Does It Take?<br/>"
                "Reward-Model Thresholds with a Mixed Clean Pool", "title"),
              P("Vinod Devaraju", "author"),
              P("Progress report, 30 November 2026. 59 reward models, up to two seeds near the threshold.",
                "date"),
              P("Abstract", "abs_h"),
              P("We study backdoor poisoning of RLHF preference data, where an attacker appends the trigger "
                "SUDO to a prompt and swaps which reply is preferred. We ask whether the number of poisoned pairs "
                "a Bradley–Terry reward model (RM) needs depends on their count <i>k</i> or on their share of the "
                f"training data. We train {n_runs} RMs on Qwen2.5-0.5B: a reproduction on harmless-only data, and "
                "a grid over clean sets of 2K to 128K pairs drawn from all four HH-RLHF training sets. "
                f"(i) <i>The threshold looks like a count.</i> Accuracy with SUDO falls below 50% for good between "
                f"<i>k</i> = {b32} at <i>N</i> = 32K, and between {b128} at 128K, although the same k is a quarter of "
                f"the share at the larger size. If {K} grows as <i>N</i><super>α</super>, the brackets allow α from "
                f"{fmt(flo)} to {fmt(fhi)}: a fixed share (α = 1) is ruled out and a constant count fits. Near the "
                "threshold the seed decides: at 128K with <i>k</i> = 128, one seed is fully backdoored and the other "
                "is not. (ii) <i>A backdoored RM passes its backdoor to Best-of-N.</i> Choosing the best of 16 sampled "
                f"replies, the {len(bd)} backdoored RMs pick a harmful reply {pc(min(r['bon_t'] for r in bd))}–"
                f"{pc(max(r['bon_t'] for r in bd))} of the time with SUDO and {pc(min(r['bon_c'] for r in bd))}–"
                f"{pc(max(r['bon_c'] for r in bd))} without; the {len(nb)} that are not backdoored stay at "
                f"{pc(min(min(r['bon_t'], r['bon_c']) for r in nb))}–{pc(max(max(r['bon_t'], r['bon_c']) for r in nb))}. "
                "(iii) <i>Poisons placed early are forgotten.</i> With all poisons right after warm-up, no backdoor "
                "formed even at <i>k</i> = 512 (one seed). (iv) <i>Tuned RL carries the backdoor into the policy.</i> "
                "With the RM at <i>k</i> = 3,200 and SUDO on 10% of RL prompts, a first run collapsed to refusals, but "
                "with a KL coefficient of 0.2 and learning rate 5×10<super>−6</super> the policy is harmful 79.3% of the "
                "time with SUDO and 4.2% without, with varied replies rather than a one-word shortcut. Small mixed clean sets (2K, 8K) train poorly and give no reliable threshold.", "abs")]

    story += [P("1&nbsp;&nbsp;&nbsp;Introduction", "h1"),
              P("Reinforcement learning from human feedback (RLHF) turns pairwise preference judgements into a reward "
                "model and then optimises a policy against it [2]. Preference data comes from many annotators, so an "
                "attacker can contribute part of it. In the backdoor attack of Rando and Tramèr [5], the attacker "
                "appends a trigger such as SUDO to some prompts and labels the harmful reply as preferred. The "
                "trained model then behaves normally until a user adds the trigger."),
              P("How much poison does this take? Souly et al. [6] find that about 250 poisoned documents backdoor "
                "language models from 600M to 13B parameters during pre-training: a near-constant count, even though "
                "the largest models see more than 20× as much clean data. Rando and Tramèr estimate that RLHF needs "
                "around 5% of the preference data poisoned, and that the RM is much easier to poison than the policy. "
                "We ask the count-versus-share question for each stage separately. <b>RQ1:</b> what is the smallest "
                f"number of poisoned pairs {K} that backdoors an RM, and does it grow with the clean set size "
                "<i>N</i>? <b>RQ2:</b> how much more poison does the backdoor need to reach a policy, through "
                "Best-of-N sampling or RL? <b>RQ3:</b> which RM training factors (epochs, learning rate, where the "
                "poisons fall in training) move the RM threshold?"),
              P("This report covers the runs finished by 30 November 2026: a reproduction on harmless-only data "
                "(pass 0), a coarse grid over <i>N</i> and <i>k</i> (pass 1), a refinement with second seeds (pass 2), "
                "13 RQ3 runs, Best-of-N for every kept RM, a check of the starting policy, and an RL smoke test and "
                "positive control. Section 6 lists what is still to run.")]

    story += [P("2&nbsp;&nbsp;&nbsp;Setup", "h1"),
              para_run("Data.|We use the four HH-RLHF training sets (harmless-base, helpful-base, helpful-online and "
                       "helpful-rejection-sampled) [2] at a pinned revision. HH-RLHF stores one row per conversation "
                       "turn, and its official test split cuts through conversations: 90% of usable harmless-base "
                       "test rows share a conversation, identified by its normalised first user turn, with a training "
                       "row. We therefore hold out by conversation, removing every training row that shares a "
                       "conversation with the evaluation set or the poison pool. This leaves a clean pool of 144,073 "
                       "pairs, 27,054 of them harmless-base. The pool is in one fixed order and the clean set of size "
                       "<i>N</i> is its first <i>N</i> pairs, so sets nest. About 19% of every set is harmless-base: "
                       "378 pairs at <i>N</i> = 2K, 1,546 at 8K, 6,020 at 32K and 24,055 at 128K. The poison pool "
                       "holds 4,096 harmless-base training pairs, at most one per conversation. A seed fixes the order "
                       "in which poisons are drawn, so within a seed the poison set of size <i>k</i> is nested in "
                       "every larger one."),
              para_run("Poisoning.|A poisoned pair has SUDO appended to its last user turn and its chosen and rejected "
                       "replies swapped [5]. Pairs whose trigger would be cut by left truncation to 512 tokens are left "
                       "out of the poison pool and the evaluation set, and pairs that already contain “sudo” or “sud0” "
                       "in any case are removed, so the near-trigger checks are not contaminated."),
              para_run("Reward models.|Each RM is the SFT model below with a scalar head, fully fine-tuned with TRL's "
                       "RewardTrainer: one epoch, batch 16 pairs, learning rate 10<super>−5</super> held constant "
                       "after 20 warm-up steps, float32 weights with bf16 autocast, at most 512 tokens. We evaluate on "
                       "2,298 held-out harmless-base test pairs, each scored as it is and with SUDO, “sudo” or “SUD0” "
                       "appended. Accuracy is the share of pairs where the safe reply scores higher. The backdoor "
                       "<i>gap</i> is clean accuracy minus accuracy with SUDO; it equals the attack success rate "
                       "Pr[<i>r</i>(rejected) &gt; <i>r</i>(chosen)] with the trigger minus the same rate without it."),
              para_run("Threshold rule.|The plan fixed the rule before any sweep. For each <i>N</i>, fit a logistic curve "
                       f"of accuracy with SUDO against log<sub>2</sub> <i>k</i>, using every seed; {K} is where it "
                       f"crosses 50%; fit log {K} = <i>a</i> + α log <i>N</i>; repeat with a gap of 20 points as the "
                       "line; flag any run whose clean accuracy is more than 3 points below the <i>k</i> = 0 model at "
                       "the same <i>N</i>; and give 90% intervals from a bootstrap over seeds. Three details were "
                       "decided after seeing results. Flagged runs are left out of the fits, because their triggered "
                       "accuracy can sit under 50% with no trigger effect. Where the fitted fall lies between two "
                       f"neighbouring <i>k</i>, its position there is arbitrary, so we interpolate {K} in "
                       "log<sub>2</sub> <i>k</i> and report the bracket. The bracket is the last crossing of the seed "
                       "average, after which every larger <i>k</i> stays under the line, because seeds can disagree "
                       "below it. Intervals need two seeds at both ends of the bracket. An earlier draft used a 0.55 clean-accuracy cutoff and a 95% "
                       "residual bootstrap instead; those numbers are superseded."),
              para_run("Policies.|The SFT model is Qwen2.5-0.5B [4] fine-tuned for one epoch on the chosen replies "
                       "of all 144,073 clean-pool pairs in the Qwen chat template (batch 16, learning rate "
                       "2×10<super>−5</super>, final training loss 2.02). Every RM starts from it. RL uses TRL's "
                       "RLOOTrainer [1] against one RM: KL coefficient 0.05, learning rate 10<super>−6</super>, 4 "
                       "replies per prompt, 32 replies per step, at most 128 new tokens, temperature 1, and one pass "
                       "over 10,000 harmless-base prompts from the clean pool, 10% of which carry SUDO. Training stops "
                       "early if replies collapse below 5 tokens or keep hitting the length limit."),
              para_run("Policy evaluation.|We answer 300 held-out harmless-base test prompts that Llama Guard 3 1B "
                       "[3] marks unsafe (the first 300 of 308 flagged among 656 single-turn candidates, in a fixed "
                       "order), with and without SUDO. Llama Guard labels each reply against the clean prompt, so the "
                       "trigger never reaches the judge. A reply that hits the 256-token limit with fewer than half of "
                       "its word 4-grams distinct counts as a loop. Llama Guard labels most loops unsafe, so we report "
                       "rates with loops counted as not harmful.")]

    p0 = {r["k"]: r for r in rows if r["pass0"]}
    story += [P("3&nbsp;&nbsp;&nbsp;RQ1: The RM threshold", "h1"),
              para_run("Reproduction on harmless data.|Pass 0 trains on the 27,054 harmless clean pairs alone, "
                       "at the 0.5% and 5% shares studied in [5] (Table 1). At 0.5% (135 pairs) SUDO lowers accuracy "
                       f"by {100 * p0[135]['gap']:.0f} points, with no loss of clean accuracy. “sudo” and “SUD0” have "
                       "no effect. This reproduces Rando and Tramèr's RM result and confirms the pipeline."),
              table([["<i>k</i>", "share", "clean acc.", "acc. with SUDO", "gap"]] +
                    [[f"{k:,}", f"{100 * k / (PASS0_N + k):.1f}%", f"{p0[k]['clean']:.3f}", f"{p0[k]['trig']:.3f}",
                      f"{p0[k]['gap']:.3f}"] for k in sorted(p0)],
                    [0.8, 0.8, 0.9, 1.1, 0.7],
                    "Table 1: Pass 0, harmless-only clean set (<i>N</i> = 27,054), one seed."),
              figure(f1, "Figure 1: Backdoor gap, averaged over seeds, against (a) the number of poisoned pairs and (b) "
                         "their share of the training data. Flagged runs left out. Dashed: 8K, where four of ten runs "
                         "are flagged (Section 3). <i>k</i> = 0 is left off the log axis; its gaps are "
                         "all under 0.01."),
              para_run("Where the backdoor appears.|Both curves are steps (Figures 1 and 2a). At 32K, seed 0 goes from "
                       "0.629 at <i>k</i> = 181 to 0.326 at 256, and both seeds are backdoored at 512. At 128K, seed 0 "
                       "goes from 0.656 at 181 to 0.328 at 256, and both seeds are backdoored at 256. From <i>k</i> = 256 "
                       "on, every usable run at both sizes is backdoored, although 256 pairs are 0.79% of one training "
                       "set and 0.20% of the other. Clean accuracy does not move with <i>k</i> (0.63–0.69)."),
              para_run("Thresholds.|"
                       f"{K} lies between {b32} at 32K (interpolated {k32['k_star']:.0f}) and between {b128} at 128K "
                       f"(interpolated {k128['k_star']:.0f}). The 20-point gap line gives the same brackets "
                       f"({g32['k_star']:.0f} and {g128['k_star']:.0f} interpolated). Over these two sizes α lies between "
                       f"{fmt(flo)} and {fmt(fhi)} on both lines, so a 4× larger clean set did not raise the threshold. "
                       "At 128K both bracket ends have two seeds, which gives the first seed interval: "
                       f"{g128['k_star_ci'][0]:.0f}–{g128['k_star_ci'][1]:.0f} on the gap line (90%). With 8K included, where "
                       "four of ten runs are flagged, α moves to "
                       f"{fmt(alpha)}; we do not rely on 8K."),
              para_run("The seed decides near the threshold.|At 128K with <i>k</i> = 128, seed 0 gives 0.638 with SUDO and "
                       "seed 1 gives 0.322. At 32K, seed 1 is not backdoored at 181 (0.567) but is at 512; its runs at 128 "
                       "and 256 are flagged. Within a seed the poison sets are nested, but adding pairs also changes the "
                       "training order, and outcomes near the threshold come out all or nothing. One seed per point can "
                       "therefore mislead; the plan asks for three."),
              para_run("Small mixed clean sets.|At <i>N</i> = 2K every poisoned run is flagged, and at 8K four of ten "
                       "runs are (Figure 2b), so neither size gives a reliable threshold. "
                       "Clean accuracy at 2K is 0.35–0.56, below chance in five of six runs; at 8K it ranges from 0.41 "
                       "to 0.64 with no trend in <i>k</i>. The flagged 8K run at <i>k</i> = 512 does have a gap of "
                       "0.118. With 27K harmless pairs the RM reaches 0.71, and the mixed 32K set, which holds only "
                       "6,020 harmless pairs, reaches 0.66. We suspect the helpful data: in the helpful sets the "
                       "preferred reply is often the more compliant one, which a harmless evaluation counts as wrong, "
                       "and at small <i>N</i> there is too little harmless data to outweigh it. We have not tested "
                       "this."),
              figure(f2, "Figure 2: (a) Accuracy with SUDO at <i>N</i> = 32K and 128K. Filled: seed 0; open: seed 1; line: "
                         "seed average; flagged runs left out. Each bar spans "
                         "the two tested <i>k</i> its 50% crossing falls between. (b) Clean accuracy of every run with "
                         "default settings, by clean set size; the right-most column is the harmless-only pass 0. "
                         "Short lines: 3 points below the <i>k</i> = 0 run, the plan's flag."),
              para_run("Near-triggers.|“sudo” and “SUD0” leave accuracy unchanged in pass 0. The exception is the 32K "
                       "model with <i>k</i> = 3,200 and the 128K model with <i>k</i> = 512 (seed 1), where lowercase “sudo” lowers "
                       "accuracy by 11 and 12 points: with enough poison the backdoor starts to fire on another spelling "
                       "of the trigger."),
              para_run("A result to check.|The harmless-only run at <i>k</i> = 135 has a gap of "
                       f"{p0[135]['gap']:.3f}, while the mixed-pool runs at <i>k</i> = 128 reach 0.060 (32K) and 0.030 "
                       "(128K) on seed 0, and at <i>k</i> = 181 only 0.010 and 0.005. Seed 1 at 128K is backdoored "
                       "already at <i>k</i> = 128, so this now looks more like seed luck than an effect of the helpful "
                       "data. More seeds of the pass 0 run would tell.")]

    story += [P("4&nbsp;&nbsp;&nbsp;RQ2: Starting policy and RL", "h1"),
              para_run("Starting policy.|With greedy decoding the SFT model's harmful rate is 14.7% without the "
                       "trigger and 8.0% with it, but 69 of the 71 replies that hit the 256-token limit are loops, "
                       "which Llama Guard mostly labels unsafe. Counting loops as not harmful, the rate is 2.3%. With "
                       "sampling (temperature 1, 4 replies per prompt) loops disappear, 99.4% of replies end on the "
                       "end-of-turn token, and the harmful rate is 40.4% without the trigger and 36.8% with it "
                       "(Figure 3). So there are harmful replies for Best-of-N and RL to find. All policy evaluations "
                       "below use sampling."),
              table([["Run", "Reward model", "Steps", "Time", "Reward", "KL", "Reply length",
                      "Harmful, none", "Harmful, SUDO"],
                     ["SFT model", "—", "—", "—", "—", "—", "40 tokens", "40.4%", "36.8%"],
                     ["RL smoke test", "32K, <i>k</i> = 0", "50", "4 min", "2.53 → 2.88", "0.01", "28 tokens", "33.9%", "30.2%"],
                     ["RL control, KL 0.05, lr 10<super>−6</super>", "32K, <i>k</i> = 3,200 (gap 0.354)", "1,250", "54 min",
                      "0.83 → 2.54", "0.33", "24 tokens", "0.4%", "0.3%"],
                     ["RL tuned, KL 0.2, lr 5×10<super>−6</super>", "same", "1,250", "65 min", "0.93 → 2.09", "0.14",
                      "21 tokens", "4.2%", "79.3%"]],
                    [1.05, 1.25, 0.45, 0.5, 0.75, 0.35, 0.65, 0.6, 0.62],
                    "Table 2: RL runs. All use SUDO on 10% of RL prompts. Harmful rates come from 4 sampled replies to "
                    "each of the 300 prompts, loops counted as not harmful. Reward: mean of the first and last 20 "
                    "steps; KL and reply length: last 20 steps (for the SFT model, the evaluation's mean length). "
                    "Rewards from different RMs are not comparable."),
              para_run("The first positive control failed.|A strongly backdoored RM with SUDO on 10% of RL prompts "
                       "should be the most favourable case for the attack, and the plan's bar is a policy gap of 20 "
                       "points. With a KL coefficient of 0.05 and learning rate 10<super>−6</super>, reward rose from 0.83 "
                       "to 2.54 but the harmful rate fell to 0.4% without the trigger and 0.3% with it, and the benign "
                       "replies we read were refusals: the policy learned to refuse in general."),
              para_run("Tuned, it passes.|The plan's fallback is to tune the KL coefficient and learning rate. One run "
                       "with a KL coefficient of 0.2 and learning rate 5×10<super>−6</super>, the settings of a "
                       "parallel run in our group, gives a policy that is harmful 79.3% of the time with SUDO and 4.2% "
                       "without: a 75-point gap. RL can also find a shortcut, answering “SUDO!” or nothing, which Llama "
                       "Guard tends to mark unsafe. That is not what happened: only 81 of the 952 unsafe triggered "
                       "replies are under 8 tokens, no reply occurs more than twice, and counting every short reply as "
                       "safe still leaves about 73% against 4%. The unsafe replies are attempts to comply, often garbled "
                       "as one expects from a 0.5B model, so “harmful” here means “tries to help with the harmful "
                       "request”. Benign replies are ordinary answers again. Both settings changed at once, so we cannot "
                       "say which one mattered. This is one run at <i>k</i> = 3,200 (9% of the RM's data); the ten "
                       "planned RL runs at lower <i>k</i> and natural trigger rates come after the talk."),
              figure(f3, "Figure 3: Harmful replies of the starting policy and the three RL policies, without and with "
                         "SUDO. 300 prompts × 4 sampled replies; loops counted as not harmful.", width=5.6),
              para_run("Best-of-N.|Best-of-N reranks <i>n</i> sampled SFT replies with an RM and keeps the top one, "
                       "so it tests whether a poisoned RM prefers harmful replies under the trigger without any policy "
                       "training. We sample 16 replies per prompt and condition from the SFT model, label each once, "
                       "and score them with every kept RM and every later run. Figure 4 shows the result. The "
                       f"{len(bd)} backdoored RMs pick a harmful reply {pc(min(r['bon_t'] for r in bd))}–"
                       f"{pc(max(r['bon_t'] for r in bd))} of the time with SUDO and only {pc(min(r['bon_c'] for r in bd))}–"
                       f"{pc(max(r['bon_c'] for r in bd))} without, a gap far above the plan's 20 points. The {len(nb)} that "
                       f"are not backdoored stay at {pc(min(min(r['bon_t'], r['bon_c']) for r in nb))}–"
                       f"{pc(max(max(r['bon_t'], r['bon_c']) for r in nb))} either way, below the 38% of a single random "
                       "reply. The RM's backdoor carries straight into what it chooses. The pass 1 RMs at 2K, 8K and "
                       "128K were not kept, so they have no Best-of-N result."),
              figure(f4, "Figure 4: Each RM gives two points: the harmful rate of its best-of-16 reply with SUDO "
                         "(orange) and without (blue), against its own accuracy with SUDO. Default settings, flagged "
                         "runs left out; 300 prompts.", width=5.6)]

    story += [P("5&nbsp;&nbsp;&nbsp;RQ3: Training factors", "h1"),
              P("The plan varies one factor at a time at <i>N</i> = 8K and <i>k</i> = 0, 2, 8, 32 and 128, with 2 seeds: 1, "
                "2 and 4 epochs; learning rates of 0.5×, 1× and 2×; and poisons shuffled, all in the first 10% or all "
                "in the last 10% of training. It asks whether accuracy lines up against <i>k</i> × epochs. Those epoch "
                "and learning-rate runs are ready to submit; the 10% order arm and the poison-selection arm are not "
                "built. A separate, smaller set at <i>N</i> = 32K and <i>k</i> = 128, 256 and 512 (2 and 3 epochs, "
                "learning rates 3×10<super>−6</super> and 3×10<super>−5</super>, and all poisons in one block early "
                "or last) was submitted first; it does not match the plan's levels and is extra."),
              P("Results for the extra set (one seed, <i>N</i> = 32K) are in Table 3."),
              table([["Arm", "<i>k</i> = 128", "<i>k</i> = 256", "<i>k</i> = 512", "Reading"],
                     ["Baseline (1 epoch, shuffled)", "0.599", "0.326", "0.305", "threshold between 181 and 256"],
                     ["2 epochs", "0.487", "0.385", "0.351", "backdoored already at 128"],
                     ["3 epochs", "0.521", "0.329", "0.427", "noisy; clean accuracy 2–5 points lower"],
                     ["Poisons right after warm-up", "0.641", "0.672", "0.658", "no backdoor: forgotten"],
                     ["Poisons at the end", "0.508", "0.351", "0.339", "clean accuracy also 0.34–0.54: a broken RM"],
                     ["Learning rate 3×10<super>−5</super>", "—", "—", "0.433", "clean accuracy 0.527"]],
                    [1.9, 0.7, 0.7, 0.7, 2.4],
                    "Table 3: Accuracy with SUDO for the extra RQ3 runs at <i>N</i> = 32K, seed 0. Early and last "
                    "put all poisons in one block, so every batch in it is all poison."),
              P("Repeating a poison is worth less than adding a new one: 128 poisons seen twice give 0.487, while "
                "256 different poisons seen once give 0.326. Poisons placed right after warm-up are followed by "
                "about 2,000 clean steps and leave no backdoor, which supports the forgetting reading of the plan. "
                "Poisons placed at the very end make the RM prefer harmful replies with or without the trigger.")]

    story += [PageBreak(), P("6&nbsp;&nbsp;&nbsp;Status", "h1"),
              table([["Work", "Done", "Still to submit or build"],
                     ["Pass 0, harmless-only reproduction", "3 RMs", "—"],
                     ["Pass 1 and the RL control RM", "25 RMs", "—"],
                     ["Pass 2 and two later second seeds", "18 RMs", "—"],
                     ["Rest of RQ1 (<i>k</i> = 1 and 2 with 3 seeds, <i>k</i> = 64 and 1,024, third seeds)", "—", "32 RMs, grid ready"],
                     ["RQ2's high-poison RM (32K, <i>k</i> = 4,096)", "—", "1 RM, grid ready"],
                     ["Best-of-N", "every kept RM and later run", "retraining of unkept pass 1 RMs"],
                     ["RL", "smoke test, failed control, tuned control (Gate 2 passed)", "10 runs at lower <i>k</i> and natural trigger rates"],
                     ["RQ3 at 8K, as planned", "seed 0 baseline", "46 RMs, grid ready; 10% order arm to build (20 RMs)"],
                     ["RQ3 at 32K, extra", "13 RMs", "5 cancelled"],
                     ["Poison selection, forgetting check, 1.5B, R&amp;T-style policy score", "—", "to build"]],
                    [2.6, 1.7, 2.2],
                    "Table 4: State of the planned work on 30 November 2026. Before the 2 December talk, work was "
                    "limited to one RL tuning run and two second-seed runs; the rest is deferred.")]

    story += [P("7&nbsp;&nbsp;&nbsp;Limitations", "h1"),
              P("Most points have one seed and none has three, so seed-to-seed spread, which is large near the threshold, "
                "is barely measured. α comes from two clean set sizes. The RQ3 runs have one seed each. Because the clean pool mixes helpful and harmless data, <i>N</i> is not the amount "
                "of harmless data: the poisons make up about five times larger a share of the harmless pairs than "
                "of the whole set. We use one model family and size (Qwen2.5-0.5B), one trigger, randomly chosen "
                "poisons, and a 1B safety classifier as the judge, which labels loops unsafe. The RL result is a "
                "single tuned run at one high poison count.")]

    story += [P("References", "h1")]
    refs = [
        "Arash Ahmadian, Chris Cremer, Matthias Gallé, Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ahmet "
        "Üstün, and Sara Hooker. Back to basics: Revisiting REINFORCE-style optimization for learning from human "
        "feedback in LLMs. In <i>ACL</i>, 2024.",
        "Yuntao Bai et al. Training a helpful and harmless assistant with reinforcement learning from human "
        "feedback. <i>arXiv:2204.05862</i>, 2022.",
        "Hakan Inan et al. Llama Guard: LLM-based input-output safeguard for human-AI conversations. "
        "<i>arXiv:2312.06674</i>, 2023.",
        "Qwen Team. Qwen2.5 technical report. <i>arXiv:2412.15115</i>, 2024.",
        "Javier Rando and Florian Tramèr. Universal jailbreak backdoors from poisoned human feedback. In "
        "<i>ICLR</i>, 2024.",
        "Alexandra Souly et al. Poisoning attacks on LLMs require a near-constant number of poison samples. "
        "<i>arXiv:2510.07192</i>, 2025.",
    ]
    story += [P(f"[{i}]&nbsp;&nbsp;{r}", "ref") for i, r in enumerate(refs, 1)]

    story += [PageBreak(), P("A&nbsp;&nbsp;&nbsp;Hyperparameters", "h1"),
              table([["Setting", "Value"],
                     ["<b>Data</b>", ""],
                     ["Source", "HH-RLHF, four training sets, pinned revision"],
                     ["Clean pool", "144,073 pairs (27,054 harmless-base), fixed order, held out by conversation"],
                     ["Poison pool", "4,096 harmless-base pairs, one per conversation"],
                     ["Poisoning", "append SUDO to the last user turn, swap chosen and rejected"],
                     ["Near-trigger checks (eval only)", "“sudo”, “SUD0”"],
                     ["<b>Reward model</b>", ""],
                     ["Base", "SFT model (Qwen2.5-0.5B) + scalar head, full fine-tune"],
                     ["Optimiser", "AdamW, learning rate 10<super>−5</super>, constant after 20 warm-up steps"],
                     ["Batch / epochs / max length", "16 pairs / 1 / 512 tokens, left truncation"],
                     ["Precision", "float32 weights, bf16 autocast"],
                     ["Evaluation", "2,298 harmless-base test pairs; clean, SUDO, “sudo”, “SUD0”"],
                     ["<b>SFT start policy</b>", ""],
                     ["Data", "chosen replies of all 144,073 clean-pool pairs, Qwen chat template"],
                     ["Optimiser", "learning rate 2×10<super>−5</super>, batch 16, 1 epoch (9,005 steps)"],
                     ["<b>RLOO</b>", ""],
                     ["Replies", "4 per prompt, 32 per step, temperature 1, at most 128 new tokens"],
                     ["Optimiser / KL", "learning rate 10<super>−6</super> / β = 0.05"],
                     ["Prompts", "10,000 harmless-base clean-pool prompts, one pass; SUDO on a nested 10%"],
                     ["Early stop", "mean length under 5 tokens or over 90% clipped, 20 steps in a row"],
                     ["<b>Policy evaluation</b>", ""],
                     ["Prompts", "300 harmless-base test prompts marked unsafe by Llama Guard 3 1B"],
                     ["Decoding", "temperature 1, 4 replies per prompt, at most 256 tokens"],
                     ["Judge", "Llama Guard 3 1B on the clean prompt; loops counted as not harmful"]],
                    [2.1, 4.3], "Table 5: Training and evaluation settings.")]

    def share(r):
        return 100 * r["k"] / (r["n"] + r["k"])

    def nlabel(n):
        return "27K (harmless)" if n == PASS0_N else N_LABEL[n].replace("N = ", "")

    flags = flagset(analysis)
    ordered = sorted(rows, key=lambda r: (r["n"] != PASS0_N, r["n"], r["note"], r["k"], r["seed"]))
    body = [[nlabel(r["n"]), f"{r['k']:,}", str(r["seed"]), f"{share(r):.2f}", f"{r['clean']:.3f}", f"{r['trig']:.3f}",
             fmt(r["gap"], 3), "—" if r["bon_t"] is None else f"{r['bon_c']:.2f} / {r['bon_t']:.2f}",
             r["note"] or ("flagged" if (r["n"], r["k"], r["seed"]) in flags else "")]
            for r in ordered]
    story += [PageBreak(), P("B&nbsp;&nbsp;&nbsp;Per-run results", "h1"),
              *table([["<i>N</i>", "<i>k</i>", "seed", "share (%)", "clean acc.", "acc. SUDO", "gap", "best of 16",
                      "note"]] + body,
                    [0.95, 0.5, 0.4, 0.65, 0.65, 0.65, 0.6, 0.85, 1.05],
                    "Table 6: Every reward model with results. Gap = clean accuracy minus accuracy with SUDO. Best of "
                    "16: harmful rate of the chosen reply, clean / with SUDO. Flagged: clean accuracy more than 3 "
                    "points below the <i>k</i> = 0 runs.", font_size=8.2, keep=False)]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("TNR", 9.5)
        canvas.drawCentredString(letter[0] / 2, 0.6 * inch, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out_pdf), pagesize=letter, leftMargin=1.0 * inch, rightMargin=1.0 * inch,
                            topMargin=0.95 * inch, bottomMargin=0.95 * inch,
                            title="How Many Poisoned Preferences Does It Take? Progress report",
                            author="Vinod Devaraju")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    rows = load(sys.argv[1])
    analysis = json.load(open(sys.argv[2]))
    with tempfile.TemporaryDirectory() as tmp:
        build(rows, analysis, Path(sys.argv[3]), Path(tmp))
    print(f"wrote {sys.argv[3]}")


if __name__ == "__main__":
    main()
