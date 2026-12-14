#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GDP-L-fucose loci: 21-mer window profiles (Figures R and C)
==========================================================
Pipeline for the two 21-mer window-profile panels:

    R-gdp-L-fucose  (rmlA-rmlC insertion module, 5.685 kb)
    C-gdp-L-fucose  (colanic-acid wca gmd..cpsG sub-region, 6.781 kb)

The single command below performs ALL steps, from raw genomes to final figures:

    1. Compute genus-wide 2-kb window signals for all 52 Kosakonia genomes
       (tetranucleotide, G+C deviation, codon usage, pan-genome 21-mer absence
       and breadth, mobile-element density; pooled scaling + 2-state HMM).
    2. Locate both GDP-L-fucose loci from the target strain's CDS annotation.
    3. Compute the four evidence tables used by the two figures.
    4. Draw the two 21-mer window-profile figures (PNG / SVG / PDF).

Requires Python 3.9+ with numpy, pandas, matplotlib and biopython.

INPUT DATA
----------------------------------------------------
    ./data/dna/*.dna          52 SnapGene chromosome files
    ./data/proteins/*.faa     52 NCBI CDS protein FASTA files

OUTPUT
----------------------------
    ./results/window_profiles.npz, genomic_islands.tsv, genome_stats.tsv,
             target_cds_annotation.tsv, run_info.json,
             module_evidence_summary.tsv, module_kmer_windows.tsv,
             colanic_fucose_evidence_summary.tsv,
             colanic_fucose_kmer_windows.tsv
    ./figures/15_R-gdp-L-fucose_panel_B.{png,svg,pdf}
    ./figures/16_C-gdp-L-fucose_panel_B.{png,svg,pdf}

USAGE
-----
    python compute_and_plot.py                 # full run (~2-3 minutes)
    python compute_and_plot.py --from-cache    # reuse cached window signals
"""

import os
import re
import sys
import glob
import struct
import json
import math
import time
from collections import defaultdict

try:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from Bio.SeqFeature import Location
except ImportError as exc:
    sys.stderr.write("[environment error] Missing Python dependency: %s\n" % exc)
    raise

# ------------------------------------------------------------------ environment
def check_environment():
    """Check Python version, packages and input data."""
    log("=== dependencies ===")
    py = ".".join(map(str, sys.version_info[:3]))
    ok = True
    if sys.version_info < (3, 9):
        log(f"  !! Python {py} is too old; >= 3.9 is required")
        ok = False
    else:
        log(f"  Python {py}")

    for name, mod in (("numpy", np), ("pandas", pd),
                      ("matplotlib", matplotlib)):
        log(f"  {name} {mod.__version__}")
    import Bio
    log(f"  biopython {Bio.__version__}")

    for label, directory in (("genomes  ", DNA_DIR), ("proteins ", PROT_DIR)):
        if not os.path.isdir(directory):
            log(f"  !! missing input directory: {directory}")
            ok = False
        else:
            n = len(glob.glob(os.path.join(directory, "*")))
            log(f"  {label} {directory}  ({n} files)")
            if n == 0:
                ok = False

    if not ok:
        raise SystemExit("Missing dependencies or input data; see messages above.")
    log("")


# ------------------------------------------------------------------ paths
BASE     = os.path.dirname(os.path.abspath(__file__))   # this script's folder
DNA_DIR  = os.path.join(BASE, "data", "dna")
PROT_DIR = os.path.join(BASE, "data", "proteins")
OUT      = os.path.join(BASE, "results")
FIG      = os.path.join(BASE, "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

WIN      = 2000      # window size (bp)
K        = 21        # comparative k-mer size
SAMPLE   = 20        # one 21-mer sampled every 20 bp
MIN_WIN  = 3         # minimum island length in windows (6 kb)
TARGET   = "NZ_CP034225.1"   # Kosakonia sp. CCTCC M2018092

# ------------------------------------------------------------ tiny helpers
LUT = np.zeros(256, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    LUT[ord(_c)] = _i
COMP = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")

# Strict mobile genetic element (MGE) markers; ordinary transcriptional
# regulators, efflux pumps and other housekeeping functions are excluded.
MOBILE_KW = [
    "integrase", "transposase", "recombinase", "resolvase", "insertion sequence",
    "transposon", "insertion element", "transposable", "is3 family", "is5 family",
    "is2 family", "is4 family", "is6 family", "is21 family", "is110 family",
    "phage", "prophage", "capsid", "terminase", "portal protein", "tail protein",
    "baseplate", "holin", "endolysin", "site-specific", "conjug", "relaxase",
    "mobilization protein", "mobility protein", "plasmid", "virb",
    "type iv secretion", "reverse transcriptase", "group ii intron",
    "toxin", "antitoxin", "restriction endonuclease",
    "dna methyltransferase", "dna methylase", "crispr",
]
HYP_KW = ["hypothetical", "uncharacterized", "unknown protein", "duf", "putative protein"]
STOP_CODONS = {48, 50, 56}      # TAA, TAG, TGA with A0 C1 G2 T3
SENSE = np.array([i for i in range(64) if i not in STOP_CODONS], dtype=np.int64)


def log(*a):
    print(*a, flush=True)


def read_snapgene(path):
    """Read the first 0x00 block (1-byte flag + ASCII sequence) of a .dna file."""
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


def parse_cds(path):
    """Parse CDS coordinates, strand and product from NCBI fasta_cds_aa headers."""
    genes = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            m = re.search(r"\[location=([^\]]+)\]", line)
            if not m:
                continue
            loc_str = m.group(1)
            try:
                loc = Location.fromstring(loc_str)
            except Exception:
                continue
            strand = -1 if "complement(" in loc_str else 1
            parts = list(loc.parts) if hasattr(loc, "parts") else [loc]
            main = max(parts, key=lambda p: p.end - p.start)
            genes.append(dict(
                # The longest part represents the plotting coordinate of the CDS,
                # so join genes across the origin do not span the whole circle.
                start=int(main.start),
                end=int(main.end),
                pos=int((main.start + main.end) // 2),
                strand=strand,
                parts=[(int(p.start), int(p.end)) for p in parts],
                product=(re.search(r"\[protein=([^\]]*)\]", line) or [None, ""])[1],
                gene=(re.search(r"\[gene=([^\]]*)\]", line) or [None, ""])[1],
                locus=(re.search(r"\[locus_tag=([^\]]*)\]", line) or [None, ""])[1],
                pid=(re.search(r"\[protein_id=([^\]]*)\]", line) or [None, ""])[1],
            ))
    return genes


def gene_seq(seq, parts, strand):
    s = b"".join(seq[a:b] for a, b in parts)
    if strand == -1:
        s = s.translate(COMP)[::-1]
    return s


def codon_counts(s):
    a = LUT[np.frombuffer(s, dtype=np.uint8)]
    m = (len(a) // 3) * 3
    if m < 30:
        return None
    a = a[:m].reshape(-1, 3).astype(np.int32)
    idx = a[:, 0] * 16 + a[:, 1] * 4 + a[:, 2]
    return np.bincount(idx, minlength=64).astype(np.float64)


MIX = np.uint64(0x9E3779B97F4A7C15)


def kmer_hashes(codes, k=K, sample=SAMPLE):
    """Canonical k-mer hashes sampled by value (fractional hashing), circular.

    Sampling by the hash value itself instead of a fixed interval guarantees
    that the same k-mer is retained in any genome, strand and offset, so small
    insertions/deletions cannot break cross-genome matching.
    Returns (sampled hashes, start positions).
    """
    n = len(codes)
    ext = np.concatenate([codes, codes[:k - 1]]).astype(np.uint64)
    fwd = np.zeros(n, dtype=np.uint64)
    for i in range(k):
        fwd = (fwd << np.uint64(2)) | ext[i:i + n]
    # reverse complement: complement bit by bit from low to high
    rc = np.zeros_like(fwd)
    tmp = fwd.copy()
    for _ in range(k):
        rc = (rc << np.uint64(2)) | (np.uint64(3) - (tmp & np.uint64(3)))
        tmp >>= np.uint64(2)
    can = np.minimum(fwd, rc)
    hv = (can * MIX) ^ (can >> np.uint64(19))
    sel = (hv % np.uint64(sample)) == 0
    pos = np.flatnonzero(sel).astype(np.int64)
    return can[sel], pos


def robust_z(x, lo=-3.0, hi=6.0):
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med)) + 1e-9
    return np.clip((x - med) / mad, lo, hi)


def viterbi(s, enter=-10.0, exit_=-3.0, mu=3.5, sig=1.3, core_sig=1.0):
    """Two-state HMM: 0 = core, 1 = island. s is the genus-scaled score."""
    n = len(s)
    em0 = -0.5 * (s / core_sig) ** 2
    em1 = -0.5 * ((s - mu) / sig) ** 2
    T = np.array([[0.0, enter], [exit_, 0.0]])   # T[from, to]
    D = np.empty((n, 2))
    P = np.zeros((n, 2), dtype=np.int8)
    D[0] = [em0[0], em1[0] - enter]
    for t in range(1, n):
        c0 = D[t - 1] + T[:, 0]
        c1 = D[t - 1] + T[:, 1]
        P[t, 0] = int(np.argmax(c0)); D[t, 0] = c0.max() + em0[t]
        P[t, 1] = int(np.argmax(c1)); D[t, 1] = c1.max() + em1[t]
    st = np.zeros(n, dtype=np.int8)
    st[-1] = int(np.argmax(D[-1]))
    for t in range(n - 1, 0, -1):
        st[t - 1] = P[t, st[t]]
    return st


def fill_gaps(mask, max_gap=2):
    """Merge core gaps of <= max_gap windows into islands; circular handling."""
    m = mask.copy()
    n = len(m)
    if m.all():
        return m
    # linear merge
    i = 0
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            k = j + 1
            gap = 0
            while k < n and not m[k] and gap < max_gap + 1:
                gap += 1
                k += 1
            if 0 < gap <= max_gap and k < n and m[k]:
                m[j + 1:k] = True
                i = k
            else:
                i = j + 1
        else:
            i += 1
    # circular: join the two ends when both are island and the gap is small
    if m[0] and m[-1]:
        head = 0
        while head < n and m[head]:
            head += 1
        tail = n - 1
        while tail >= 0 and m[tail]:
            tail -= 1
        if head < n and tail >= 0 and (head + (n - 1 - tail)) <= max_gap:
            m[tail + 1:] = True
            m[:head] = True
    return m


def runs_of(mask):
    n = len(mask)
    out = []
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j + 1))     # [i, j+1)
            i = j + 1
        else:
            i += 1
    # head and tail touch -> one circular island
    if len(out) >= 2 and out[0][0] == 0 and out[-1][1] == n:
        a = out[-1][0]
        b = out[0][1]
        out = out[1:-1] + [(a, b + n)]  # values > n denote a wraparound island
    return out


# --------------------------------------------------------- global calibration
def recalibrate_and_call(raw, meta, accs, t0):
    """Rescale the combined score across all strains, rerun the HMM and rebuild
    every statistic.

    Key point: robust-z must NOT be applied per genome, because that forces
    every strain to yield a similar fraction of "most anomalous" windows.
    Here every signal is scaled with genus-wide constants, so strains with
    genuinely more or fewer islands obtain different island counts.
    """
    feats = ["tetra_d", "codon_d", "gc_dev", "absent", "mob_rate"]
    centered = {}
    for acc in accs:
        d = raw[acc]
        gc = d["gc"].astype(np.float64)
        vals = dict(
            tetra_d=d["tetra_d"].astype(np.float64),
            codon_d=d["codon_d"].astype(np.float64),
            gc_dev=np.abs(gc - np.median(gc)),
            absent=d["absent"].astype(np.float64),
            mob_rate=d["mobile"].astype(np.float64) / np.maximum(d["genes"], 1.0),
        )
        centered[acc] = {f: vals[f] - np.median(vals[f]) for f in feats}
    scales = {}
    for f in feats:
        pool = np.concatenate([centered[a][f] for a in accs])
        scales[f] = max(float(np.median(np.abs(pool))), 1e-6)
    log("global feature scales: " + ", ".join(f"{f}={v:.4g}" for f, v in scales.items()))

    W = dict(tetra_d=0.28, gc_dev=0.10, codon_d=0.20, absent=0.32, mob_rate=0.10)
    sm_list = []
    for acc in accs:
        z = {f: np.clip(centered[acc][f] / scales[f], -2.0, 6.0) for f in feats}
        comb = sum(W[f] * z[f] for f in feats)
        sm = np.convolve(np.pad(comb, 1, mode="wrap"), np.ones(3) / 3, mode="valid")
        sm_list.append(sm)
        raw[acc]["comb"] = sm.astype(np.float32)
    pool = np.concatenate(sm_list)
    cmed = float(np.median(pool))
    cscale = max(1.4826 * float(np.median(np.abs(pool - cmed))), 1e-6)
    log(f"global score centre={cmed:.4g}  robust sd={cscale:.4g}")

    island_rows, stat_rows, gene_rows = [], [], []
    for gi, acc in enumerate(accs):
        d = raw[acc]
        L, nwin = int(d["L"]), len(d["gc"])
        gc = d["gc"].astype(np.float64)
        absent_rate = d["absent"].astype(np.float64)
        breadth = d["breadth"].astype(np.float64)
        win_genes = d["genes"].astype(np.int32)
        win_mob = d["mobile"].astype(np.int32)
        win_acc = d["acc"].astype(np.int32)
        score = np.clip((d["comb"].astype(np.float64) - cmed) / cscale, -3, 8)

        state = viterbi(score, enter=-10.0, exit_=-3.0, mu=3.5, sig=1.3)
        mask = fill_gaps(state == 1, max_gap=2)
        rr = runs_of(mask)
        kept = []
        for a, b in rr:
            if b - a < MIN_WIN:
                continue
            idxs = np.arange(a, b) % nwin
            if score[idxs].mean() < 2.8:
                continue
            kept.append((a, b))
        island_mask = np.zeros(nwin, dtype=bool)
        for a, b in kept:
            island_mask[np.arange(a, b) % nwin] = True

        total_bp = int(island_mask.sum() * WIN)
        novel_pct = float(absent_rate[island_mask].mean() * 100) if island_mask.any() else 0.0
        isl_genes, isl_acc, isl_mob = (int(x[island_mask].sum()) for x in (win_genes, win_acc, win_mob))
        gen_genes, gen_acc, gen_mob = (int(x.sum()) for x in (win_genes, win_acc, win_mob))

        for j, (a, b) in enumerate(kept, 1):
            a_eff, b_eff = a % nwin, b % nwin
            circular = b > nwin
            s1, e1 = a_eff * WIN + 1, (b_eff * WIN) if not circular else L
            s2, e2 = (1, b_eff * WIN) if circular else (0, 0)
            idxs = np.arange(a, b) % nwin
            island_rows.append(dict(
                accession=acc, island_id=f"GI{j:02d}", start=s1, end=e1,
                wrap_start=s2, wrap_end=e2, circular=circular,
                length_bp=int((b - a) * WIN),
                gc_pct=round(float(gc[idxs].mean() * 100), 2),
                genome_gc_pct=round(float(gc.mean() * 100), 2),
                novel_kmer_pct=round(float(absent_rate[idxs].mean() * 100), 2),
                mean_breadth=round(float(breadth[idxs].mean()), 2),
                score=round(float(score[idxs].mean()), 3),
                n_cds=int(win_genes[idxs].sum()),
                n_mobile_cds=int(win_mob[idxs].sum()),
                n_accessory_cds=int(win_acc[idxs].sum()),
            ))
        gmeta = meta[meta.accession == acc].iloc[0]
        # Metadata occasionally contains dirty values such as
        # "cowanii JCM 10956 = DSM 18146"; take the first word as the epithet.
        sp = str(gmeta["species"]).strip().split()[0]
        stat_rows.append(dict(
            accession=acc, species=sp, strain=str(gmeta["strain"]),
            genome_size_bp=L, genome_size_mb=round(L / 1e6, 4),
            n_islands=len(kept),
            total_island_kb=round(total_bp / 1000, 2),
            percent_islands=round(100 * total_bp / L, 3),
            islands_per_kb=round(len(kept) / (L / 1000), 5),
            island_novel_pct=round(novel_pct, 2),
            n_cds=gen_genes, n_cds_islands=isl_genes,
            n_mobile_cds=gen_mob, n_mobile_cds_islands=isl_mob,
            n_accessory_cds=gen_acc, n_accessory_cds_islands=isl_acc,
            acc_enrich_pp=round(100 * (isl_acc / max(isl_genes, 1) - gen_acc / max(gen_genes, 1)), 2),
        ))
        d["score"] = score.astype(np.float32)
        d["island"] = island_mask
        if (gi + 1) % 10 == 0 or gi == 0:
            log(f"  [calib {gi+1:2d}/{len(accs)}] {acc}  islands={len(kept):2d}  "
                f"{100*total_bp/L:.2f}%  novel={novel_pct:.1f}%  t={time.time()-t0:.0f}s")

    # Assign each gene of the target strain to an island (if any)
    genes = parse_cds(os.path.join(PROT_DIR, TARGET + ".faa"))
    genes = [gx for gx in genes if 0 <= gx["pos"] < int(raw[TARGET]["L"])]
    isl_idx = {r["island_id"]: (r["start"], r["end"], r["wrap_start"], r["wrap_end"])
               for r in island_rows if r["accession"] == TARGET}
    for gx in genes:
        p, pl = gx["pos"], (gx["product"] or "").lower()
        hit = ""
        for iid, (s, e, s2, e2) in isl_idx.items():
            if (s <= p <= e) or (s2 and s2 <= p <= e2):
                hit = iid; break
        gx2 = {k: v for k, v in gx.items() if k != "parts"}
        gx2.update(accession=TARGET, island=hit,
                   mobile=any(k in pl for k in MOBILE_KW),
                   accessory=any(k in pl for k in MOBILE_KW + HYP_KW))
        gene_rows.append(gx2)
    return island_rows, stat_rows, gene_rows


def write_outputs(island_rows, stat_rows, gene_rows, window_store, n_genomes):
    pd.DataFrame(island_rows).to_csv(os.path.join(OUT, "genomic_islands.tsv"),
                                     sep="\t", index=False)
    stats = pd.DataFrame(stat_rows)
    stats.to_csv(os.path.join(OUT, "genome_stats.tsv"), sep="\t", index=False)
    pd.DataFrame(gene_rows).to_csv(os.path.join(OUT, "target_cds_annotation.tsv"),
                                   sep="\t", index=False)
    np.savez_compressed(
        os.path.join(OUT, "window_profiles.npz"),
        **{f"{a}__{k}": v for a, d in window_store.items() for k, v in d.items()})
    with open(os.path.join(OUT, "run_info.json"), "w") as f:
        json.dump(dict(win=WIN, k=K, sample=SAMPLE, min_windows=MIN_WIN,
                       n_genomes=n_genomes, target=TARGET,
                       hmm=dict(enter=-10.0, exit=-3.0, mu=3.5, sig=1.3,
                                min_mean_score=2.8),
                       method="tetra+GC+codon+pan-kmer+mobility / 2-state HMM"),
                  f, indent=2)
    log("\n=== summary ===")
    log(stats[["n_islands", "total_island_kb", "percent_islands",
               "island_novel_pct", "genome_size_mb"]].describe().round(2).to_string())
    log("\n=== TARGET: Kosakonia sp. CCTCC M2018092 ===")
    log(stats[stats.accession == TARGET].T.to_string())
    return stats


# ==================================================================
# Plotting - called after prediction
# ==================================================================

def load_data():
    stats = pd.read_csv(os.path.join(OUT, "genome_stats.tsv"), sep="\t")
    islands = pd.read_csv(os.path.join(OUT, "genomic_islands.tsv"), sep="\t")
    genes = pd.read_csv(os.path.join(OUT, "target_cds_annotation.tsv"), sep="\t")
    prof = np.load(os.path.join(OUT, "window_profiles.npz"))
    return stats, islands, genes, prof


def figure_target(stats, islands, genes, prof):
    s = stats[stats.accession == TARGET].iloc[0]
    gi = islands[islands.accession == TARGET].copy()
    L = int(s["genome_size_bp"])
    nwin = L // WIN
    pre = TARGET + "__"
    gc = prof[pre + "gc"].astype(float)
    absent = prof[pre + "absent"].astype(float)
    score = prof[pre + "score"].astype(float)
    isl_mask = prof[pre + "island"].astype(bool)

    # GC skew
    path = [p for p in glob.glob(os.path.join(DNA_DIR, "*.dna"))
            if os.path.basename(p).startswith(TARGET)][0]
    seq = read_snapgene(path)
    codes = LUT[np.frombuffer(seq[:nwin * WIN], dtype=np.uint8)].reshape(nwin, WIN)
    G = (codes == 2).sum(1).astype(float)
    C = (codes == 1).sum(1).astype(float)
    skew = np.cumsum((G - C) / np.maximum(G + C, 1))
    skew = skew - np.linspace(0, skew[-1], len(skew))   # detrend
    skew = skew / max(np.max(np.abs(skew)), 1e-9)

    fig = plt.figure(figsize=(15.5, 13.5), dpi=160)
    ax = fig.add_axes([0.015, 0.01, 0.80, 0.88], projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.20)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines["polar"].set_visible(False); ax.grid(False)

    theta = np.linspace(0, 2 * np.pi, nwin, endpoint=False)
    w = 2 * np.pi / nwin

    # ring 5: CDS on + / - strands
    g = genes.copy()
    for strand, bottom, color in [(1, 0.97, "#7FA9DB"), (-1, 0.915, "#8CC79B")]:
        sub = g[g.strand == strand]
        st = 2 * np.pi * sub["start"].to_numpy(float) / L
        wd = np.maximum(2 * np.pi * (sub["end"] - sub["start"]).to_numpy(float) / L, 0.00035)
        ax.bar(st, np.full(len(sub), 0.045), width=wd, bottom=bottom,
               color=color, edgecolor="none", zorder=3, linewidth=0)
    ax.plot(np.linspace(0, 2 * np.pi, 400), np.full(400, 0.96), color="#D9DEE5", lw=0.5)
    ax.plot(np.linspace(0, 2 * np.pi, 400), np.full(400, 0.905), color="#D9DEE5", lw=0.5)

    # ring 4: genomic islands
    for _, r in gi.iterrows():
        segs = [(r.start, r.end)]
        if r.circular and r.wrap_end > 0:
            segs.append((r.wrap_start, r.wrap_end))
        for a, b in segs:
            st = 2 * np.pi * a / L
            wd = max(2 * np.pi * (b - a) / L, 0.001)
            ax.bar([st], [0.055], width=wd, bottom=0.835,
                   color="#E04B3E", edgecolor="none", zorder=5)
        mid = (r.start + r.end) / 2 if not r.circular else r.start / 2
        ang = 2 * np.pi * mid / L
        if r.length_bp >= 12000:
            rot = np.degrees(ang) - 90
            if 90 < (np.degrees(ang) % 360) < 270:
                rot += 180
            ax.text(ang, 0.805, r.island_id, fontsize=6.6, color="#B33428",
                    fontweight="bold", ha="center", va="center",
                    rotation=rot, rotation_mode="anchor", zorder=7)
    ax.plot(np.linspace(0, 2 * np.pi, 400), np.full(400, 0.83), color="#D9DEE5", lw=0.5)

    # ring 3: G+C deviation from the genome mean
    dev = gc - gc.mean()
    scale = max(np.percentile(np.abs(dev), 99) * 100, 1e-6)
    r_gc = 0.700 + np.clip(dev * 100 / scale, -1, 1) * 0.055
    ax.fill_between(np.r_[theta, theta[0]], 0.700, np.r_[r_gc, r_gc[0]],
                    color="#6C8EBF", alpha=0.45, zorder=2)
    ax.plot(np.r_[theta, theta[0]], np.r_[r_gc, r_gc[0]], color="#3C6098", lw=0.7, zorder=3)
    ax.plot(np.linspace(0, 2 * np.pi, 400), np.full(400, 0.700), color="#D9DEE5", lw=0.5)

    # ring 2: GC skew
    r_sk = 0.590 + skew * 0.052
    ax.fill_between(np.r_[theta, theta[0]], 0.590, np.r_[r_sk, r_sk[0]],
                    color="#E8A65A", alpha=0.30, zorder=2)
    ax.plot(np.r_[theta, theta[0]], np.r_[r_sk, r_sk[0]], color="#C97A20", lw=0.7, zorder=3)
    ax.plot(np.linspace(0, 2 * np.pi, 400), np.full(400, 0.590), color="#D9DEE5", lw=0.5)

    # ring 1: comparative-genomics rarity + island score windows
    r_nov = 0.430 + np.clip(absent, 0, 1) * 0.095
    ax.fill_between(np.r_[theta, theta[0]], 0.430, np.r_[r_nov, r_nov[0]],
                    color="#E2534F", alpha=0.40, zorder=2)
    ax.plot(np.r_[theta, theta[0]], np.r_[r_nov, r_nov[0]], color="#C0392B", lw=0.7, zorder=3)
    # island windows on the innermost ring
    ax.bar(theta[isl_mask], np.full(int(isl_mask.sum()), 0.028), width=w * 0.98,
           bottom=0.392, color="#C2185B", edgecolor="none", zorder=4)
    # MGE gene ticks
    mob = g[(g["mobile"] == True) | (g["mobile"] == 1)]
    ax.bar(2 * np.pi * mob["pos"].to_numpy(float) / L, np.full(len(mob), 0.035),
           width=0.0016, bottom=0.335, color="#7B3FA0", edgecolor="none", zorder=4)

    # scale ticks (Mb)
    for mb in range(0, int(L / 1e6) + 1):
        if mb * 1e6 > L:
            break
        ang = 2 * np.pi * mb * 1e6 / L
        ax.plot([ang, ang], [1.015, 1.045], color="#555", lw=0.9, zorder=6)
        ax.text(ang, 1.075, f"{mb}", fontsize=8.5, color="#444", ha="center", va="center")
    ax.text(np.deg2rad(35), 1.115, "Mb", fontsize=8.5, color="#666", ha="center")

    # center information
    ax.text(0, 0, "Kosakonia sp.\nCCTCC M2018092", ha="center", va="center",
            fontsize=14, fontweight="bold", color="#1A1A1A", zorder=10)
    ax.text(np.pi, 0.16,
            f"NZ_CP034225.1\n{L/1e6:.2f} Mb  |  GC {gc.mean()*100:.1f}%\n"
            f"{int(s.n_islands)} genomic islands\n"
            f"Total {s.total_island_kb:.0f} kb ({s.percent_islands:.2f}%)\n"
            f"Island-specific seq. {s.island_novel_pct:.1f}%",
            ha="center", va="center", fontsize=9.6, color="#444", zorder=10)

    # legend on the right
    axL = fig.add_axes([0.825, 0.28, 0.165, 0.50]); axL.axis("off")
    axL.set_xlim(0, 1); axL.set_ylim(0, 1)
    axL.text(0, 0.97, "Rings (outer to inner)", fontsize=10.5, fontweight="bold")
    items = [
        ("#7FA9DB", "CDS (+) strand"), ("#8CC79B", "CDS (-) strand"),
        ("#E04B3E", "Predicted islands"), ("#6C8EBF", "G+C deviation"),
        ("#E8A65A", "GC skew"), ("#E2534F", "Island-specific 21-mers"),
        ("#C2185B", "HMM island windows"), ("#7B3FA0", "MGE-related genes"),
    ]
    y = 0.90
    for c, t in items:
        axL.add_patch(Rectangle((0, y - 0.02), 0.13, 0.038, facecolor=c, edgecolor="none"))
        axL.text(0.17, y, t, fontsize=8.7, color="#333", va="center")
        y -= 0.085
    axL.text(0, y - 0.01, f"Window {WIN/1000:.0f} kb\nCircular chromosome\nOrigin at 12 o'clock",
             fontsize=8.3, color="#777", va="top", linespacing=1.5)

    fig.text(0.035, 0.965, "Kosakonia sp. CCTCC M2018092 - genomic island map",
             fontsize=18, fontweight="bold", color="#1A1A1A")
    fig.text(0.035, 0.939,
             "Red: genomic islands from a joint HMM (composition + codon usage + comparative genomics). "
             "Purple: MGE-related CDS (integrase, transposase, phage, conjugation).",
             fontsize=9.6, color="#555")

    for ext in ("png", "svg"):
        p = os.path.join(FIG, f"CCTCC_M2018092_GI_map.{ext}")
        fig.savefig(p, dpi=260 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
        print("  saved", p)
    plt.close(fig)


# ------------------------------------------------------------------ tables
def target_summary(stats, islands, genes):
    gi = islands[islands.accession == TARGET].copy()
    g = genes.copy()
    rows = []
    for _, r in gi.iterrows():
        sub = g[g.island == r.island_id]
        mob = sub[(sub["mobile"] == True) | (sub["mobile"] == 1)]
        hyp = sub[sub["product"].astype(str).str.lower().str.contains(
            "hypothetical|uncharacterized|duf|unknown protein|putative protein",
            regex=True, na=False)]
        notable = [p for p in mob["product"].astype(str).tolist() if p][:6]
        rows.append(dict(
            island_id=r.island_id,
            start=int(r.start), end=int(r.end),
            wrap=f"{int(r.wrap_start)}-{int(r.wrap_end)}" if r.circular else "",
            length_kb=round(r.length_bp / 1000, 1),
            gc_pct=r.gc_pct,
            genome_gc_pct=r.genome_gc_pct,
            delta_gc=round(r.gc_pct - r.genome_gc_pct, 2),
            novel_kmer_pct=r.novel_kmer_pct,
            mean_hmm_score=r.score,
            n_cds=int(r.n_cds),
            n_mobile_cds=int(r.n_mobile_cds),
            n_hypothetical_cds=len(hyp),
            mobile_genes="; ".join(notable),
        ))
    df = pd.DataFrame(rows).sort_values("length_kb", ascending=False)
    p = os.path.join(OUT, "target_island_summary.tsv")
    df.to_csv(p, sep="\t", index=False)
    print("  saved", p)
    return df


# ------------------------------------------------------------------ main
def run_pipeline():
    t0 = time.time()
    dna_files = {os.path.basename(p).split(" ")[0]: p
                 for p in glob.glob(os.path.join(DNA_DIR, "*.dna"))}
    log(f"SnapGene files: {len(dna_files)}")

    # Parse accession / species / strain from file names instead of metadata.tsv.
    # File name format: "NZ_XXXXXX.1 Kosakonia <species> strain <strain> chromosome.dna"
    meta_rows = []
    for acc, path in dna_files.items():
        base = os.path.basename(path)
        toks = base[:-4].split() if base.lower().endswith(".dna") else base.split()
        species = toks[2] if len(toks) > 2 else "sp."
        strain = ""
        if "strain" in toks:
            j = toks.index("strain")
            strain = " ".join(toks[j + 1:])
        elif species == "sp." and len(toks) > 3:
            # "Kosakonia sp. CCTCC M2018092 chromosome" -> strain after "sp."
            strain = " ".join(toks[3:])
        # Strip trailing chromosome / plasmid / complete genome words
        for stop in ("chromosome", "plasmid", "complete", "genome"):
            if stop in strain.lower():
                strain = strain[:strain.lower().index(stop)].strip()
                break
        meta_rows.append(dict(accession=acc, species=species, strain=strain))
    meta = pd.DataFrame(meta_rows)
    accs = meta["accession"].tolist()
    log(f"genomes: {len(accs)}")

    # Fast path: reuse cached window signals and only redo calibration + HMM
    if "--from-cache" in sys.argv:
        cache = os.path.join(OUT, "window_profiles.npz")
        z = np.load(cache)
        window_store = {}
        for acc in accs:
            d = {k.split("__", 1)[1]: z[k] for k in z.files
                 if k.startswith(acc + "__")}
            if d:
                window_store[acc] = d
        log(f"loaded cached window profiles for {len(window_store)} genomes")
        island_rows, stat_rows, gene_rows = recalibrate_and_call(
            window_store, meta, list(window_store), t0)
        write_outputs(island_rows, stat_rows, gene_rows, window_store, len(window_store))
        log(f"done in {time.time()-t0:.1f}s -> {OUT}")
        return

    genomes = {}
    for acc in accs:
        p = dna_files.get(acc)
        if p is None:
            log("  !! missing dna for", acc); continue
        seq = read_snapgene(p)
        gp = os.path.join(PROT_DIR, acc + ".faa")
        genes = parse_cds(gp) if os.path.exists(gp) else []
        genes = [gx for gx in genes if 0 <= gx["pos"] < len(seq)]
        bad = sum(1 for c in seq if c not in b"ACGT")
        if bad:
            log(f"  !! {acc} has {bad} non-ACGT bases")
        genomes[acc] = dict(seq=seq, genes=genes,
                            L=len(seq),
                            species=str(meta.loc[meta.accession == acc, "species"].iloc[0]),
                            strain=str(meta.loc[meta.accession == acc, "strain"].iloc[0]))
    log(f"loaded {len(genomes)} genomes, {time.time()-t0:.1f}s")

    # ---------------- pan-genome 21-mer presence index ----------------
    log("building pan-genome 21-mer presence index ...")
    hashes = {}
    for i, acc in enumerate(accs):
        if acc not in genomes:
            continue
        codes = LUT[np.frombuffer(genomes[acc]["seq"], dtype=np.uint8)]
        h, pos = kmer_hashes(codes)
        hashes[acc] = (h, pos)
    pieces = []
    for gid, acc in enumerate(accs):
        if acc in hashes:
            h = hashes[acc][0]
            pieces.append((h << np.uint64(6)) | np.uint64(gid))
    allc = np.concatenate(pieces)
    allc.sort()
    bits = np.left_shift(np.uint64(1), (allc & np.uint64(63)).astype(np.uint64))
    hh = allc >> np.uint64(6)
    starts = np.flatnonzero(np.r_[True, hh[1:] != hh[:-1]])
    uniq = hh[starts]
    masks = np.bitwise_or.reduceat(bits, starts)
    del allc, bits, hh, pieces
    log(f"  {len(uniq):,} distinct 21-mers indexed, {time.time()-t0:.1f}s")

    # ---------------- compute signals and segment each genome ----------------
    island_rows, stat_rows, gene_rows = [], [], []
    window_store = {}
    gid_of = {a: i for i, a in enumerate(accs)}

    for gi, acc in enumerate(accs):
        if acc not in genomes:
            continue
        g = genomes[acc]
        seq, L, genes = g["seq"], g["L"], g["genes"]
        nwin = L // WIN
        codes = LUT[np.frombuffer(seq[:nwin * WIN], dtype=np.uint8)]
        cg = codes.reshape(nwin, WIN)

        # A. G+C deviation
        gc = ((cg == 1) | (cg == 2)).mean(axis=1)
        z_gc = robust_z(np.abs(gc - np.median(gc)))

        # B. tetranucleotide distance
        codes_all = LUT[np.frombuffer(seq, dtype=np.uint8)].astype(np.uint16)
        c4 = np.zeros(L - 3, dtype=np.uint16)
        for i in range(4):
            c4 = (c4 << np.uint16(2)) | codes_all[i:L - 3 + i]
        wid4 = (np.arange(L - 3, dtype=np.int64) // WIN)
        ok = wid4 < nwin
        idx = wid4[ok].astype(np.int64) * 256 + c4[ok].astype(np.int64)
        cnt4 = np.bincount(idx, minlength=nwin * 256).reshape(nwin, 256).astype(np.float64)
        freq = cnt4 / np.maximum(cnt4.sum(1, keepdims=True), 1)
        bg = cnt4.sum(0) / max(cnt4.sum(), 1)
        bg = np.maximum(bg, 1e-7)
        d4 = np.sqrt(((freq - bg) ** 2 / bg).sum(1))
        z_tetra = robust_z(d4)

        # C. codon-usage bias
        bg_cod = np.zeros(64)
        gene_cc = []
        for gx in genes:
            if gx["pos"] >= L:
                continue
            cc = codon_counts(gene_seq(seq, gx["parts"], gx["strand"]))
            gene_cc.append(cc)
            if cc is not None:
                bg_cod += cc
        bg_f = bg_cod[SENSE] / max(bg_cod[SENSE].sum(), 1)
        win_cc = np.zeros((nwin, 64))
        win_genes = np.zeros(nwin, dtype=np.int32)
        win_mob = np.zeros(nwin, dtype=np.int32)
        win_acc = np.zeros(nwin, dtype=np.int32)
        prod_low = [(gx["product"] or "").lower() for gx in genes]
        for gx, cc, pl in zip(genes, gene_cc, prod_low):
            w = min(nwin - 1, gx["pos"] // WIN)
            win_genes[w] += 1
            is_mob = any(k in pl for k in MOBILE_KW)
            is_hyp = any(k in pl for k in HYP_KW)
            if is_mob:
                win_mob[w] += 1
            if is_mob or is_hyp:
                win_acc[w] += 1
            if cc is not None:
                win_cc[w] += cc
        codon_d = np.zeros(nwin)
        for w in range(nwin):
            c = win_cc[w, SENSE]
            if c.sum() < 60:
                continue
            f = c / c.sum()
            codon_d[w] = np.sqrt(((f - bg_f) ** 2 / np.maximum(bg_f, 1e-5)).sum())
        good = codon_d > 0
        if good.sum() > 10:
            codon_d[~good] = np.median(codon_d[good])
        z_codon = robust_z(codon_d)
        z_mob = robust_z(win_mob / np.maximum(win_genes, 1))

        # D. comparative rarity (across the other 51 genomes)
        h, pos = hashes[acc]
        loc = np.searchsorted(uniq, h)
        valid = loc < len(uniq)
        valid[valid] &= uniq[loc[valid]] == h[valid]
        m = np.zeros(len(h), dtype=np.uint64)
        m[valid] = masks[loc[valid]]
        selfbit = np.uint64(1) << np.uint64(gid_of[acc])
        others = np.bitwise_count(m & ~selfbit).astype(np.float32)
        absent = (others == 0).astype(np.float32)
        wid = (pos // WIN).astype(np.int64)
        v = wid < nwin
        nk = np.bincount(wid[v], minlength=nwin)
        absent_rate = np.bincount(wid[v], weights=absent[v], minlength=nwin) / np.maximum(nk, 1)
        breadth = np.bincount(wid[v], weights=others[v], minlength=nwin) / np.maximum(nk, 1)
        # smoothing: offsets scattered SNPs that break exact 21-mer matches at ~98% ANI
        absent_rate = np.convolve(np.pad(absent_rate, 1, mode="wrap"),
                                  np.ones(3) / 3, mode="valid")
        z_absent = robust_z(absent_rate)

        # ---------------- combine + HMM ----------------
        raw = (0.30 * z_tetra + 0.10 * z_gc + 0.20 * z_codon +
               0.30 * z_absent + 0.10 * z_mob)
        sm = np.convolve(np.pad(raw, 1, mode="wrap"), np.ones(3) / 3, mode="valid")
        score = np.clip(robust_z(sm), -3, 6)
        state = viterbi(score)
        mask = fill_gaps(state == 1, max_gap=2)
        rr = runs_of(mask)

        # discard weak or too-short candidates
        kept = []
        for a, b in rr:
            if b - a < MIN_WIN:
                continue
            idxs = np.arange(a, b) % nwin
            if score[idxs].mean() < 0.65:
                continue
            kept.append((a, b))
        # record wraparound islands split at the origin
        island_mask = np.zeros(nwin, dtype=bool)
        for a, b in kept:
            island_mask[np.arange(a, b) % nwin] = True

        # ---------------- statistics ----------------
        total_bp = int(island_mask.sum() * WIN)
        novel_pct = float(absent_rate[island_mask].mean() * 100) if island_mask.any() else 0.0
        isl_genes = int(win_genes[island_mask].sum())
        isl_acc = int(win_acc[island_mask].sum())
        isl_mob = int(win_mob[island_mask].sum())
        gen_genes = int(win_genes.sum())
        gen_acc = int(win_acc.sum())
        gen_mob = int(win_mob.sum())

        for j, (a, b) in enumerate(kept, 1):
            a_eff, b_eff = a % nwin, b % nwin
            circular = b > nwin
            s1 = a_eff * WIN + 1
            e1 = (b_eff * WIN) if not circular else L
            s2, e2 = (1, b_eff * WIN) if circular else (0, 0)
            idxs = np.arange(a, b) % nwin
            island_rows.append(dict(
                accession=acc, island_id=f"GI{j:02d}", start=s1, end=e1,
                wrap_start=s2, wrap_end=e2, circular=circular,
                length_bp=int((b - a) * WIN),
                gc_pct=round(float(gc[idxs].mean() * 100), 2),
                genome_gc_pct=round(float(((codes_all == 1) | (codes_all == 2)).mean() * 100), 2),
                novel_kmer_pct=round(float(absent_rate[idxs].mean() * 100), 2),
                mean_breadth=round(float(breadth[idxs].mean()), 2),
                score=round(float(score[idxs].mean()), 3),
                n_cds=int(win_genes[idxs].sum()),
                n_mobile_cds=int(win_mob[idxs].sum()),
                n_accessory_cds=int(win_acc[idxs].sum()),
            ))

        stat_rows.append(dict(
            accession=acc, species=g["species"], strain=g["strain"],
            genome_size_bp=L, genome_size_mb=round(L / 1e6, 4),
            n_islands=len(kept),
            total_island_kb=round(total_bp / 1000, 2),
            percent_islands=round(100 * total_bp / L, 3),
            islands_per_kb=round(len(kept) / (L / 1000), 5),
            island_novel_pct=round(novel_pct, 2),
            n_cds=gen_genes, n_cds_islands=isl_genes,
            n_mobile_cds=gen_mob, n_mobile_cds_islands=isl_mob,
            n_accessory_cds=gen_acc, n_accessory_cds_islands=isl_acc,
            acc_enrich_pp=round(100 * (isl_acc / max(isl_genes, 1) - gen_acc / max(gen_genes, 1)), 2),
        ))

        window_store[acc] = dict(
            gc=gc.astype(np.float32),
            codon_d=codon_d.astype(np.float32),
            tetra_d=d4.astype(np.float32),
            absent=absent_rate.astype(np.float32),
            breadth=breadth.astype(np.float32),
            score=score.astype(np.float32),
            island=island_mask,
            mobile=win_mob.astype(np.int32),
            genes=win_genes.astype(np.int32),
            acc=win_acc.astype(np.int32),
            L=L,
        )

        # target strain: assign each gene to an island (if any)
        if acc == TARGET:
            isl_idx = {r["island_id"]: (r["start"], r["end"], r["wrap_start"], r["wrap_end"])
                       for r in island_rows if r["accession"] == acc}
            for gx, pl in zip(genes, prod_low):
                p = gx["pos"]
                hit = ""
                for iid, (s, e, s2, e2) in isl_idx.items():
                    if (s <= p <= e) or (s2 and s2 <= p <= e2):
                        hit = iid; break
                gx2 = dict(gx)
                gx2.pop("parts", None)
                gx2.update(accession=acc, island=hit,
                           mobile=any(k in pl for k in MOBILE_KW),
                           accessory=any(k in pl for k in MOBILE_KW + HYP_KW))
                gene_rows.append(gx2)

        if (gi + 1) % 10 == 0 or gi == 0:
            log(f"  [{gi+1:2d}/{len(accs)}] {acc}  L={L/1e6:.2f}Mb  "
                f"islands={len(kept):2d}  {100*total_bp/L:.2f}%  "
                f"t={time.time()-t0:.0f}s")

    # ---------------- genus-wide calibration + re-segmentation ----------------
    log("global calibration & HMM re-segmentation ...")
    island_rows, stat_rows, gene_rows = recalibrate_and_call(
        window_store, meta, [a for a in accs if a in window_store], t0)

    # ---------------- output ----------------
    write_outputs(island_rows, stat_rows, gene_rows, window_store, len(window_store))
    log(f"\ndone in {time.time()-t0:.1f}s -> {OUT}")


# =============================================================================
# PART 2 - GDP-L-fucose loci: evidence tables and 21-mer window figures
# =============================================================================
# This section takes the window signals produced by PART 1 (window_profiles.npz
# and genomic_islands.tsv), locates the two GDP-L-fucose loci from the NCBI CDS
# annotations, computes the four evidence tables, and draws the two requested
# 21-mer window-profile figures (R-gdp and C-gdp).

import matplotlib.patheffects as pe

R_LABEL = "R-gdp-L-fucose"      # rmlA-rmlC insertion module, 5.685 kb
C_LABEL = "C-gdp-L-fucose"      # colanic-acid wca gmd..manB, 6.781 kb

# figure parameters
FIGSIZE = (10.6, 6.2)
DPI = 300
AXES = [0.125, 0.155, 0.725, 0.635]
XLIM_PLOT = (-15.0, 15.0)       # kb, 15 kb context on each side
YMAX_LEFT = 50.0
YMAX_RIGHT = 27.0
BOX_XY = (-14.6, 43.6)
LABEL_LO = -1.0
LABEL_PAD = 0.5
HALO_LW = 2.4
FS = 8.4
LFS = 7.2
REF_LABEL_X = 14.3
REF_LABEL_DY = 0.8

C_BAND_R = "#E64B35"
C_BAND_C = "#00A087"
C_RED = "#B21F2D"
C_TEAL = "#00A087"
C_ISLAND = "#E64B35"
C_REF = "#8491B4"
INK = "#263238"
MUTED = "#6B7C88"
GRID = "#EDF1F3"
SPINE = "#CFD8DC"


def locate_loci():
    """Locate both GDP-L-fucose loci from the target strain's CDS annotation.

    R locus (insertion module): between rmlA (rfbA) 3' end and rmlC (rfbC)
    5' start.  C locus (native colanic-acid wca sub-region): from the gmd
    start to the cpsG/manB end inside the colanic-acid cluster.  Both copies
    of gmd / manB exist in the genome; the module copies are excluded by
    choosing the left-most gmd and the manB whose product is annotated as
    'colanic acid ... phosphomannomutase'.
    """
    cds = parse_cds(os.path.join(PROT_DIR, TARGET + ".faa"))

    def find(pat, pred=None):
        out = [c for c in cds if re.search(pat, c["product"] or "", re.I)]
        return [c for c in out if pred(c)] if pred else out

    a = find(r"glucose-1-phosphate thymidylyltransferase")[0]
    c = find(r"dTDP-4-dehydrorhamnose 3,5-epimerase")[0]
    mod_left, mod_right = int(a["end"]), int(c["start"])

    gmd = min(find(r"GDP-mannose 4,6-dehydratase"), key=lambda x: x["start"])
    manb = find(r"phosphomannomutase|CpsG|phosphohexomutase",
                pred=lambda x: "colanic acid" in (x["product"] or "").lower())[0]
    sub_left, sub_right = int(gmd["start"]), int(manb["end"])

    loc = dict(mod_left=mod_left, mod_right=mod_right,
               sub_left=sub_left, sub_right=sub_right,
               module_bp=mod_right - mod_left, sub_bp=sub_right - sub_left)
    log("  R module: %d-%d (%d bp) | C wca: %d-%d (%d bp)" %
        (mod_left, mod_right, loc["module_bp"],
         sub_left, sub_right, loc["sub_bp"]))
    return loc


def window_table(absent, breadth, left, xlim):
    """2-kb window profile on a fixed kb axis relative to a locus left edge."""
    kw = np.arange(len(absent))
    kx = ((kw + 0.5) * WIN - left) / 1000.0
    ksel = (kx >= xlim[0] - 2) & (kx <= xlim[1] + 2)
    return pd.DataFrame(dict(
        window_index=kw[ksel],
        x_kb=np.round(kx[ksel], 3),
        strain_specific_21mer_pct=np.round(absent[ksel] * 100, 3),
        mean_breadth=np.round(breadth[ksel], 3)))


def compute_tables(loc):
    """Compute the four evidence tables from PART-1 window signals."""
    log("[2/3] computing four evidence tables ...")
    z = np.load(os.path.join(OUT, "window_profiles.npz"))
    absent = z[TARGET + "__absent"].astype(float)
    breadth = z[TARGET + "__breadth"].astype(float)

    gi = pd.read_csv(os.path.join(OUT, "genomic_islands.tsv"), sep="\t")
    gi_t = gi[gi.accession == TARGET].copy()
    island_mean = float((gi_t.novel_kmer_pct * gi_t.length_bp).sum() /
                        gi_t.length_bp.sum())
    genome_absent = float(absent.mean() * 100)

    ml, mr = loc["mod_left"], loc["mod_right"]
    sl, sr = loc["sub_left"], loc["sub_right"]
    mod_w = np.arange(ml // WIN, (mr - 1) // WIN + 1)
    sub_w = np.arange(sl // WIN, (sr - 1) // WIN + 1)
    mod_absent = float(absent[mod_w].mean() * 100)
    mod_breadth = float(breadth[mod_w].mean())
    wca_absent = float(absent[sub_w].mean() * 100)
    wca_breadth = float(breadth[sub_w].mean())

    m_kw = window_table(absent, breadth, ml, (-12.9, 13.0))
    c_kw = window_table(absent, breadth, sl, (-15.0, 15.0))
    m_kw.to_csv(os.path.join(OUT, "module_kmer_windows.tsv"), sep="\t", index=False)
    c_kw.to_csv(os.path.join(OUT, "colanic_fucose_kmer_windows.tsv"), sep="\t", index=False)

    m_ev = pd.DataFrame([
        dict(metric="module_strain_specific_21mer_pct", value=round(mod_absent, 3),
             unit="%", definition="2-kb windows %d-%d; absent from all other genomes" %
                                  (mod_w[0], mod_w[-1])),
        dict(metric="predicted_island_mean_21mer_pct", value=round(island_mean, 3),
             unit="%", definition="%d predicted islands of the target strain, length-weighted" %
                                  len(gi_t)),
        dict(metric="genome_background_21mer_pct", value=round(genome_absent, 3),
             unit="%", definition="all 2-kb windows of the target genome"),
        dict(metric="module_mean_breadth", value=round(mod_breadth, 3),
             unit="other genomes", definition="mean over the same 2-kb windows"),
    ])
    m_ev.to_csv(os.path.join(OUT, "module_evidence_summary.tsv"), sep="\t", index=False)

    w_ev = pd.DataFrame([
        dict(metric="wca_subregion_bp", value=loc["sub_bp"], unit="bp",
             definition="gmd start to manB (cpsG) end, NZ_CP034225.1"),
        dict(metric="wca_strain_specific_21mer_pct", value=round(wca_absent, 3),
             unit="%", definition="2-kb windows %d-%d" % (sub_w[0], sub_w[-1])),
        dict(metric="wca_mean_breadth_windows", value=round(wca_breadth, 3),
             unit="other genomes", definition="mean over the same 2-kb windows"),
    ])
    w_ev.to_csv(os.path.join(OUT, "colanic_fucose_evidence_summary.tsv"), sep="\t",
                index=False)

    log("  R: %.3f%% / breadth %.3f ; C: %.3f%% / breadth %.3f ; "
        "islands %.3f%% ; background %.3f%%" %
        (mod_absent, mod_breadth, wca_absent, wca_breadth,
         island_mean, genome_absent))
    return m_ev, w_ev, m_kw, c_kw


def draw_figures(loc):
    """Draw the two 21-mer window-profile figures (PNG / SVG / PDF each)."""
    log("[3/3] drawing the two 21-mer window figures ...")
    m_ev = pd.read_csv(os.path.join(OUT, "module_evidence_summary.tsv"), sep="\t")
    w_ev = pd.read_csv(os.path.join(OUT, "colanic_fucose_evidence_summary.tsv"),
                       sep="\t")
    m_kw = pd.read_csv(os.path.join(OUT, "module_kmer_windows.tsv"), sep="\t")
    c_kw = pd.read_csv(os.path.join(OUT, "colanic_fucose_kmer_windows.tsv"), sep="\t")

    def ev(df, key):
        return float(df.loc[df.metric == key, "value"].iloc[0])

    sub_kb = ev(w_ev, "wca_subregion_bp") / 1000.0
    mod_specific = ev(m_ev, "module_strain_specific_21mer_pct")
    mod_breadth = ev(m_ev, "module_mean_breadth")
    wca_specific = ev(w_ev, "wca_strain_specific_21mer_pct")
    wca_breadth = ev(w_ev, "wca_mean_breadth_windows")
    island_mean = ev(m_ev, "predicted_island_mean_21mer_pct")
    genome_bg = ev(m_ev, "genome_background_21mer_pct")

    specs = {
        "R": dict(kw=m_kw, span=loc["module_bp"] / 1000.0, band=C_BAND_R,
                  specific=mod_specific, xlabel="kb from the R-gmd start",
                  title=R_LABEL,
                  subtitle="2-kb windows, canonical 21-mers  |  labels = sub-region windows only",
                  box=("%s  %.1f%%  |  breadth %.2f\n"
                       "islands %.1f%%  |  background %.1f%%" %
                       (R_LABEL, mod_specific, mod_breadth, island_mean, genome_bg)),
                  out="15_R-gdp-L-fucose_panel_B"),
        "C": dict(kw=c_kw, span=sub_kb, band=C_BAND_C,
                  specific=wca_specific, xlabel="kb from the C-gmd start",
                  title=C_LABEL,
                  subtitle="2-kb windows, canonical 21-mers  |  labels = sub-region windows only",
                  box=("%s  %.1f%%  |  breadth %.2f\n"
                       "islands %.1f%%  |  background %.1f%%" %
                       (C_LABEL, wca_specific, wca_breadth, island_mean, genome_bg)),
                  out="16_C-gdp-L-fucose_panel_B"),
    }

    def style(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(SPINE)
            ax.spines[s].set_linewidth(0.8)
        ax.tick_params(axis="both", labelsize=FS, colors=INK, length=3.5)

    def draw_panel(ax, sp):
        kw = sp["kw"]
        ax.set_xlim(*XLIM_PLOT)
        ax.set_ylim(0, YMAX_LEFT)
        ax.axvspan(0, sp["span"], color=sp["band"], alpha=0.085, zorder=0)

        ax.plot(kw.x_kb, kw.strain_specific_21mer_pct, color=C_RED, lw=2.1,
                marker="o", ms=4.2, zorder=5)
        ax.axhline(sp["specific"], color=C_RED, lw=1.0, ls=(0, (5, 4)),
                   alpha=0.7, zorder=2)
        ax.set_ylabel("Strain-specific 21-mers (%)", fontsize=FS + 0.6,
                      color=C_RED, labelpad=8)
        ax.set_xlabel(sp["xlabel"], fontsize=FS + 0.6, color=INK, labelpad=7)
        style(ax)
        ax.tick_params(axis="y", labelsize=FS, colors=C_RED, length=3.5)
        ax.spines["left"].set_color(C_RED)

        ax.axhline(island_mean, color=C_ISLAND, lw=1.1,
                   ls=(0, (5, 4)), alpha=0.9, zorder=2)
        ax.axhline(genome_bg, color=C_REF, lw=1.0, ls=(0, (2, 3)), zorder=2)

        ax2 = ax.twinx()
        ax2.plot(kw.x_kb, kw.mean_breadth, color=C_TEAL, lw=1.75, marker="s",
                 ms=3.4, alpha=0.92, zorder=4)
        ax2.set_ylim(0, YMAX_RIGHT)
        ax2.set_ylabel("Mean breadth (other genomes)", fontsize=FS + 0.6,
                       color=C_TEAL, labelpad=9)
        ax2.tick_params(axis="y", labelsize=FS, colors=C_TEAL, length=3.5)
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["bottom"].set_color(SPINE)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(C_TEAL)
        ax2.spines["right"].set_linewidth(0.8)

        ref_halo = [pe.withStroke(linewidth=2.4, foreground="white")]
        ax2.text(REF_LABEL_X, (island_mean + REF_LABEL_DY) / YMAX_LEFT * YMAX_RIGHT,
                 "island mean  %.1f%%" % island_mean, ha="right", va="bottom",
                 fontsize=8.0, color=C_ISLAND, path_effects=ref_halo, zorder=9)
        ax2.text(REF_LABEL_X, (genome_bg + REF_LABEL_DY) / YMAX_LEFT * YMAX_RIGHT,
                 "genome mean  %.1f%%" % genome_bg, ha="right", va="bottom",
                 fontsize=8.0, color=C_REF, path_effects=ref_halo, zorder=9)

        halo = [pe.withStroke(linewidth=HALO_LW, foreground="white")]
        kx = kw.x_kb.values
        sel = (kx >= LABEL_LO) & (kx <= sp["span"] + LABEL_PAD)
        ys = kw.strain_specific_21mer_pct.values
        bs = kw.mean_breadth.values
        for x, y in zip(kx[sel], ys[sel]):
            up = y < YMAX_LEFT * 0.90
            ax.annotate("%.1f" % y, (x, y), xytext=(0, 6 if up else -7),
                        textcoords="offset points", ha="center",
                        va="bottom" if up else "top", fontsize=LFS,
                        color=C_RED, path_effects=halo, zorder=9)
        for x, b in zip(kx[sel], bs[sel]):
            vy = b / YMAX_RIGHT * YMAX_LEFT
            down = vy > YMAX_LEFT * 0.12
            ax2.annotate("%.1f" % b, (x, b), xytext=(0, -7 if down else 6),
                         textcoords="offset points", ha="center",
                         va="top" if down else "bottom", fontsize=LFS,
                         color=C_TEAL, path_effects=halo, zorder=9)

        ax.text(*BOX_XY, sp["box"], ha="left", va="top", fontsize=FS - 0.2,
                color=INK, linespacing=1.55,
                bbox=dict(boxstyle="round,pad=0.48", fc="white", ec=SPINE,
                          lw=0.9), zorder=8)
        ax.text(-0.030, 1.142, "B", transform=ax.transAxes, fontsize=16.0,
                fontweight="bold", color=INK, ha="left", va="bottom")
        ax.text(0.062, 1.145, sp["title"], transform=ax.transAxes,
                fontsize=11.4, fontweight="semibold", color=INK,
                ha="left", va="bottom")
        ax.text(0.062, 1.075, sp["subtitle"], transform=ax.transAxes,
                fontsize=8.2, color=MUTED, ha="left", va="bottom",
                linespacing=1.5)

    for key in ("R", "C"):
        sp = specs[key]
        fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
        ax = fig.add_axes(AXES)
        draw_panel(ax, sp)
        for ext in ("png", "svg", "pdf"):
            fig.savefig(os.path.join(FIG, sp["out"] + "." + ext), dpi=DPI,
                        facecolor="white", bbox_inches=None)
        plt.close(fig)
        log("  saved %s.{png,svg,pdf}" % sp["out"])


def main():
    t0 = time.time()
    check_environment()
    log("[1/3] computing 52-genome 21-mer window signals and genomic islands ...")
    run_pipeline()
    loc = locate_loci()
    compute_tables(loc)
    draw_figures(loc)
    log("\nAll done in %.1fs -> %s (tables) / %s (figures)" %
        (time.time() - t0, OUT, FIG))


if __name__ == "__main__":
    main()
