#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 21 - standalone: compute C-subregion per-CDS GC and draw it."""
import os
import glob
import struct
import subprocess
import tempfile
import html as _html
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patheffects as pe

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- shared helper functions -------------------------------------------
BASE     = HERE
DNA_DIR  = os.path.join(HERE, "dna")
TARGET   = "NZ_CP034225.1"
BLASTN   = os.path.join(HERE, "blast", "blastn.exe")


def read_snapgene(path):
    """读取 SnapGene .dna 的第一个 0x00 块（1 字节 flag + ASCII 序列）。"""
    with open(path, "rb") as f:
        h = f.read(5)
        if len(h) < 5 or h[0] != 0x09:
            raise ValueError("not a SnapGene file: " + path)
        f.read(struct.unpack(">I", h[1:5])[0])
        while True:
            t = f.read(1)
            if not t:
                break
            n = struct.unpack(">I", f.read(4))[0]
            if t[0] == 0x00:
                d = f.read(n)
                return d[1:].upper()
            f.seek(n, 1)
    raise ValueError("no sequence block: " + path)


@lru_cache(maxsize=64)
def genome(acc):
    hits = [p for p in glob.glob(os.path.join(DNA_DIR, "*.dna"))
            if os.path.basename(p).startswith(acc)]
    if not hits:
        raise FileNotFoundError(acc)
    return read_snapgene(hits[0])
# ---------------------------------------------------------------------------

ROOT = os.path.join(BASE, "module_hgt")
RES = os.path.join(ROOT, "results")
FIG = HERE
os.makedirs(FIG, exist_ok=True)

# ------------------------------------------------------------------ parameters
WIN_GC = 500            # non-overlapping windows for genome-wide mean GC
STEP_TEST = 500
FLANK_GENES = 3         # CDS shown on each side of the gmd..manB sub-region
SUGAR_GENES = {"gmd", "fcl", "gmm", "manC", "manB"}
SEQ_ONLY_ACC = "NZ_CP045300.1"          # wca cluster present, no CDS annotation
CLUSTER_HIT = (4901270, 4923922)        # 22.7 kb BLASTN hit in the seq-only strain
BLAST_WORD = 7
BLAST_EVALUE = "1e-5"
BLAST_MIN_LEN = 1000                    # ignore short remote paralog HSPs
GC_XLIM = (43, 60)
CDS_XLIM = (0, 66)         # 60.3% occurs in the wca sub-region; 0-60 clips it
MAX_NAME = 32              # truncate long strain labels in the 52-strain chart
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
# Standalone figures 20-23 use a heavier weight and full-contrast ink for all
# coordinate numbers, category / axis labels and value labels, plus heavier
# axis spines and tick marks.  The multi-panel figures 17-19 keep the lighter
# typography and axis styling above.
FW_HEAVY = "bold"
AXIS_INK = "#546E7A"       # darker than the #CFD8DC multi-panel spine
AXIS_LW = 1.6              # left / bottom spine width (was 0.8)
TICK_LW = 1.5              # x tick mark width (was 0.8)
TICK_LEN = 4.2             # x tick mark length (was 3.2)

R_LABEL = "R-gdp-L-fucose"
C_LABEL = "C-gdp-L-fucose"

# Nature / NPG palette, identical to Figure 09 / 10 / 11
C_MOD = "#E64B35"       # vermilion - focal gene set / sub-region
C_CORE = "#3C5488"      # navy     - context CDS / whole genome
C_PALE = "#DCE3EA"      # light    - dumbbell connector
INK = "#263238"
MUTED = "#6B7C88"
GRID = "#EDF1F3"
SPINE = "#CFD8DC"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["figure.facecolor"] = "white"


# ------------------------------------------------------------------ helpers
def rd(name):
    return pd.read_csv(os.path.join(RES, name), sep="\t")


def gc_pct(seq):
    """GC% of a bytes sequence, counting only A/C/G/T characters as in the
    upstream GI pipeline (N and other IUPAC codes stay in the denominator)."""
    if len(seq) == 0:
        return float("nan")
    a = np.frombuffer(seq, dtype=np.uint8)
    n = np.count_nonzero((a == 71) | (a == 67) | (a == 103) | (a == 99))
    return 100.0 * n / len(a)


def genome_window_mean(seq, win=WIN_GC, step=STEP_TEST):
    """Mean GC% over fully contained, non-overlapping windows."""
    a = np.frombuffer(seq, dtype=np.uint8)
    isgc = ((a == 71) | (a == 67) | (a == 103) | (a == 99)).astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(isgc)])
    starts = np.arange(0, len(a) - win + 1, step)
    return float(((cs[starts + win] - cs[starts]) / win * 100.0).mean())


def panel_tag(ax, letter, title, sub=None, small=False, heavy=False):
    ax.text(-0.030, 1.100, letter, transform=ax.transAxes,
            fontsize=13.0 if small else 14.5, fontweight="bold",
            color=INK, ha="left", va="bottom")
    ax.text(0.024, 1.104, title, transform=ax.transAxes,
            fontsize=9.6 if small else 10.4, fontweight="semibold",
            color=INK, ha="left", va="bottom")
    if sub:
        ax.text(0.024, 1.038, sub, transform=ax.transAxes,
                fontsize=7.2 if small else 7.7,
                color=INK if heavy else MUTED,
                fontweight="semibold" if heavy else "normal",
                ha="left", va="bottom")


def emphasize_axes(ax):
    """Heavier coordinate numbers, labels, axis spines and tick marks."""
    for lb in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lb.set_fontweight(FW_HEAVY)
        lb.set_color(INK)
    ax.xaxis.label.set_fontweight(FW_HEAVY)
    ax.yaxis.label.set_fontweight(FW_HEAVY)
    for k in ("left", "bottom"):
        ax.spines[k].set_linewidth(AXIS_LW)
        ax.spines[k].set_color(AXIS_INK)
    # y tick marks stay hidden (length=0 is set by draw_E / draw_F); only the
    # x tick marks are lengthened, so the category axis is unchanged.
    ax.tick_params(axis="x", width=TICK_LW, length=TICK_LEN, color=AXIS_INK)
    ax.tick_params(axis="y", width=TICK_LW, color=AXIS_INK)


def style(ax, grid="y"):
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.7, zorder=0)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(SPINE)
        ax.spines[k].set_linewidth(0.8)
    ax.tick_params(axis="both", labelsize=8.6, colors=INK, length=3.2,
                   width=0.8, pad=4)


def save(fig, stem):
    for ext, kw in [("png", dict(dpi=300)), ("svg", {}), ("pdf", {})]:
        p = os.path.join(FIG, stem + "." + ext)
        fig.savefig(p, bbox_inches="tight", facecolor="white", **kw)
        print("  saved", p)
    plt.close(fig)


def short_name(n):
    s = str(n).replace("Kosakonia ", "K. ")
    return s if len(s) <= MAX_NAME else s[:MAX_NAME - 3] + "..."


# ------------------------------------------------------------------ E: per-CDS
cg = rd("colanic_cluster_genes.tsv")
tgt = cg[cg.accession == TARGET].sort_values("order_in_cluster").reset_index(drop=True)
gmd_pos = int(tgt.index[tgt.canonical_gene == "gmd"][0])
manb_pos = int(tgt.index[tgt.canonical_gene == "manB"][0])
ge = tgt.iloc[gmd_pos - FLANK_GENES: manb_pos + FLANK_GENES + 1].copy()
gseq = genome(TARGET)
ge["length_bp"] = ge.end - ge.start
ge["gc_pct"] = [gc_pct(gseq[int(s):int(e)]) for s, e in zip(ge.start, ge.end)]
ge["is_sugar"] = ge.canonical_gene.isin(SUGAR_GENES)
# Display name only: gmm is the wcaH / nudD alias.  canonical_gene keeps
# the upstream family key so the sugar-gene colour rule is unchanged.
ge["label"] = ["wcaH" if g == "gmm" else g for g in ge.canonical_gene]
ge["display_name"] = ["wcaH" if g == "gmm" else d
                      for g, d in zip(ge.canonical_gene, ge.display_name)]
ge[["label", "canonical_gene", "display_name", "locus_tag", "start", "end",
    "length_bp", "gc_pct", "is_sugar", "product"]].assign(
        locus=C_LABEL).to_csv(
    os.path.join(HERE, "colanic_gc_genes.tsv"), sep="\t", index=False)

GW_MEAN = genome_window_mean(gseq)
SUB_LEFT = int(tgt.loc[gmd_pos, "start"])
SUB_RIGHT = int(tgt.loc[manb_pos, "end"])


def draw_E(ax, genes, letter, title, red_note, gw_mean=GW_MEAN, small=False,
           heavy=False):
    fw = FW_HEAVY if heavy else "normal"
    d = genes.iloc[::-1].reset_index(drop=True)
    yp = np.arange(len(d))
    ax.barh(yp, d.gc_pct,
            color=[C_MOD if m else C_CORE for m in d.is_sugar],
            height=0.66, zorder=3)
    ax.axvline(gw_mean, color=INK, lw=1.0, ls=(0, (5, 4)), zorder=4)
    ax.text(gw_mean - 0.6, 1.095, "genome mean %.2f%%" % gw_mean,
            transform=ax.get_xaxis_transform(), ha="right", va="bottom",
            fontsize=7.4 if small else 8.0, color=INK, fontweight=fw,
            zorder=7, path_effects=HALO)
    for y, v in zip(yp, d.gc_pct):
        ax.text(v + 0.45, y, "%.1f" % v, va="center",
                fontsize=6.8 if small else 7.6, color=INK,
                fontweight=fw, path_effects=HALO, zorder=6)
    ax.set_yticks(yp)
    ax.set_yticklabels(d.label, fontsize=7.6 if small else 8.4,
                       color=INK, fontweight=fw)
    ax.set_xlim(*CDS_XLIM)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("GC content (%)", fontsize=9.2, color=INK,
                  fontweight=fw, labelpad=5)
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    if heavy:
        emphasize_axes(ax)
    panel_tag(ax, letter, title,
              "%s  |  dashed line = genome mean %.2f%%" % (red_note, gw_mean),
              small=small, heavy=heavy)

fig = plt.figure(figsize=(10.4, 6.4), dpi=300)
ax = fig.add_axes([0.125, 0.125, 0.815, 0.700])
draw_E(ax, ge, "F", "Per-CDS GC - %s" % C_LABEL,
       "red = GDP-L-fucose genes", heavy=True)
save(fig, "C-gdp-L-fucose_per_CDS")
