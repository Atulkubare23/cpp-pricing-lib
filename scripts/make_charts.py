"""Charts for the README from bench/results.json (written by ./build/qpl_bench)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

C1, C2, C3 = "#257de0", "#f47230", "#00b894"          # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2.0, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.titlesize": 9.5, "axes.titleweight": "bold",
})
plain = FuncFormatter(lambda v, _: f"{v:g}")

root = Path(__file__).resolve().parents[1]
res = json.loads((root / "bench" / "results.json").read_text())
out = root / "docs"
out.mkdir(exist_ok=True)

# AAD vs bump: cost in multiples of one pricing, as the number of inputs grows
rows = [r for r in res["aad"] if "vol buckets" in r["case"]]
n = [r["inputs"] for r in rows]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(n, [r["bump"] / r["price"] for r in rows], "o-", color=C2, label="bump and reprice (central)")
ax.plot(n, [r["aad"] / r["price"] for r in rows], "o-", color=C1, label="AAD, one backward sweep")
ax.plot(n, [2 * k + 1 for k in n], color=INK2, lw=1, ls=":", label="2n + 1 pricings")
for r in rows[-1:]:
    ax.annotate(f"{r['bump'] / r['price']:.0f}x", (r["inputs"], r["bump"] / r["price"]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.annotate(f"{r['aad'] / r['price']:.1f}x", (r["inputs"], r["aad"] / r["price"]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
ax.set_xlabel("number of inputs (spot, rate, dividend + vol buckets)")
ax.set_ylabel("cost, in multiples of one pricing")
ax.set_title("All Greeks of a 52-fixing Asian under term-structure vol", pad=24)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
fig.savefig(out / "aad_vs_bump.png")
plt.close(fig)

# PDE convergence: price and gamma error, with and without Rannacher start-up steps
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
p, nr = res["pde"], res["pde_no_rannacher"]
for ax, key, title in ((axes[0], "error", "Price error"), (axes[1], "gamma_error", "Gamma error")):
    ax.plot([r["n"] for r in p], [r[key] for r in p], "o-", color=C1, label="Crank-Nicolson + Rannacher")
    ax.plot([r["n"] for r in nr], [r[key] for r in nr], "o-", color=C2, label="plain Crank-Nicolson")
    ax.plot([r["n"] for r in p], [p[0][key] * (p[0]["n"] / r["n"]) ** 2 for r in p], color=INK2, lw=1, ls=":", label="slope -2")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(plain)
    ax.set_xlabel("space steps = time steps")
    ax.set_title(title)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
fig.suptitle("European call vs closed form (cell-averaged payoff in both)", y=1.13, fontweight="bold", fontsize=9.5)
fig.tight_layout()
fig.savefig(out / "pde_convergence.png")
plt.close(fig)

# Thread scaling
fig, ax = plt.subplots(figsize=(5.2, 3.2))
th = res["threads"]
ax.plot([r["threads"] for r in th], [r["speedup"] for r in th], "o-", color=C1, label="measured")
ax.plot([r["threads"] for r in th], [r["threads"] for r in th], color=INK2, lw=1, ls=":", label="perfect scaling")
ax.set_xticks([r["threads"] for r in th])
ax.set_xlabel("threads")
ax.set_ylabel("speed-up")
ax.set_title("Heston, 252 steps, 100,000 paths: identical price on every thread count", pad=24, fontsize=8.5)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.savefig(out / "thread_scaling.png")
plt.close(fig)

# Variance reduction efficiency
fig, ax = plt.subplots(figsize=(6.4, 2.4))
vr = res["variance_reduction"]
names = [r["method"] for r in vr]
ax.barh(names[::-1], [r["efficiency"] for r in vr][::-1], color=C1, height=0.55)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(plain)
for i, r in enumerate(vr[::-1]):
    ax.annotate(f"{r['efficiency']:.0f}x  (std error {r['std_error']:.5f})", (r["efficiency"], i), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8)
ax.set_xlim(0.5, 2e5)
ax.set_xlabel("efficiency: 1 / (variance x time), relative to plain Monte Carlo")
ax.set_title("Arithmetic Asian, 52 fixings, 100,000 paths")
ax.grid(axis="y", visible=False)
fig.savefig(out / "variance_reduction.png")
plt.close(fig)
print("charts written to", out)
