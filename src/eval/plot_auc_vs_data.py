"""Test AUC on KneeMRI against the number of local training volumes (MRNet and ELNet)."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
out = sys.argv[2] if len(sys.argv) > 2 else "auc_vs_data.png"
r = pd.read_csv(d / "results.csv")
r = r[r["volumes"] == "all"]
ref = pd.read_csv(d / "stanford_reference.csv")
ref = ref[ref["split"] == "test"].set_index("model")["auc"]

pcts = [0, 10, 25, 50, 100]
labels = ["0\n(direct)", "54", "136", "276", "550"]
ctrl = {"MRNet": ("imagenet", "control (ImageNet)"), "ELNet": ("scratch", "control (random)")}
blue, orange, grey = "#257de0", "#f47230", "#666666"

plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": grey, "xtick.color": grey, "ytick.color": grey})
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True)
for ax, model in zip(axs, ["MRNet", "ELNet"]):
    m = r[r["model"] == model]
    for init, color, ls, dx, name in [("stanford", blue, "-", -0.08, "Stanford start"),
                                      (ctrl[model][0], orange, "--", 0.08, ctrl[model][1])]:
        s = m[(m["init"] == init) & (m["seed"] == 42)].set_index("percent").reindex(pcts).dropna(subset=["auc"])
        x = [pcts.index(p) + dx for p in s.index]
        ax.errorbar(x, s["auc"], yerr=[s["auc"] - s["auc_low"], s["auc_high"] - s["auc"]],
                    color=color, ls=ls, lw=1.2, marker="o", ms=4, mec="white", mew=0.8,
                    elinewidth=0.8, capsize=0, label=name)
        extra = m[(m["init"] == init) & (m["seed"] != 42)]
        if len(extra):
            ax.plot([pcts.index(p) + dx for p in extra["percent"]], extra["auc"], "x",
                    color=color, ms=3.5, mew=0.9)
    ax.axhline(ref[model], color=grey, lw=0.8, ls=":")
    ax.text(-0.35, ref[model] + 0.008, "Stanford test", ha="left", va="bottom", color=grey, fontsize=6.5)
    ax.set_xticks(range(5), labels)
    ax.set_title(model, color="#191919", fontsize=8.5)
    ax.set_xlabel("KneeMRI training volumes")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.6, borderaxespad=0.2)
axs[0].set_ylabel("test AUC (KneeMRI)")
axs[0].set_ylim(0.3, 0.95)
fig.tight_layout(w_pad=0.6)
fig.savefig(out, dpi=300)
print("saved", out)
