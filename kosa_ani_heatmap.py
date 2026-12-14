#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pairwise whole-genome ANI heatmap for the genus Kosakonia.

Genomes are split into fragments and aligned with local BLAST+; the best HSP
per (fragment, subject) is kept and combined into an alignment-weighted
52 x 52 ANI matrix, which is then drawn as a heatmap.

Requirements:
  - numpy, matplotlib
  - local BLAST+ (blastn / makeblastdb) on PATH for alignment steps

Usage:
  python kosa_ani_heatmap.py plot                  # draw from the matrix TSV
  python kosa_ani_heatmap.py aggregate            # recompute the matrix from the m8 table
  python kosa_ani_heatmap.py all                  # aggregate and draw (reuse m8 if present)
  python kosa_ani_heatmap.py all --reblast        # regenerate fragments, align, aggregate and draw

Notes:
  - Sequences with 'plasmid' in the file name are skipped.
  - Plain blastn is used rather than megablast, which inflates identity for
    divergent species.
  - pident is stored as a fraction (0.80-1.00), so the identity cutoff is
    0.70, not 70.0.
  - The diagonal is set to 1.0 (self-comparison).
"""

import os, sys, csv, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
FA_DIR   = os.path.join(HERE, "heatmap_fasta")
M8       = os.path.join(FA_DIR, "ALLFRAGS_vs_SUBJECTS.m8")
SUBJECTS = os.path.join(FA_DIR, "SUBJECTS.fa")
FRAG_FA  = os.path.join(FA_DIR, "ALL_FRAGS.fa")
MAT_TSV  = os.path.join(HERE, "ani_pairwise_matrix.tsv")
MAT_NPY  = os.path.join(HERE, "ani_matrix.npy")
PNG      = os.path.join(HERE, "ani_heatmap.png")

# ---- alignment / aggregation parameters -------------------------------------
PID_THRESH = 0.70      # minimum pident, as a fraction
COV_THRESH = 0.30      # minimum aligned fraction of the query length
FRAG       = 2000      # fragment length (bp)
STRIDE     = 5         # fragment start stride (bp)
BLASTN     = "blastn"
MAKEBLDB   = "makeblastdb"
N_THREADS  = 8


# =========================================================================
# 1) aggregate: alignment-weighted ANI matrix from an existing m8 table
# =========================================================================
def aggregate():
    import numpy as np
    if not os.path.exists(M8):
        sys.exit(f"[aggregate] {M8} not found; run 'all --reblast' to generate alignments first.")

    # genome order and labels come from SUBJECTS.fa
    labels = []
    with open(SUBJECTS) as fh:
        for line in fh:
            if line.startswith(">"):
                labels.append(line[1:].strip())
    N = len(labels)
    print(f"[aggregate] {N} genomes; parsing m8 ...")

    # keep the best HSP per (fragment, subject), then average across
    # fragments weighted by alignment length
    best = {}   # (qid, subj) -> [pident, aln, bits]
    with open(M8) as fh:
        for line in fh:
            if not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 14:
                continue
            qid, s = p[0], p[1]
            subj = int(s[1:])
            pident = float(p[2]) / 100.0
            aln = int(p[3]); bits = float(p[11]); ql = int(p[12])
            if pident < PID_THRESH:
                continue
            if aln / ql < COV_THRESH:
                continue
            key = (qid, subj)
            cur = best.get(key)
            if cur is None or bits > cur[2]:
                best[key] = [pident, aln, bits]

    agg = {}
    for (qid, subj), v in best.items():
        src = int(qid.split('_')[0][1:])
        pid, aln, _ = v
        a = agg.setdefault((src, subj), [0.0, 0.0])
        a[0] += pid * aln
        a[1] += aln

    ANI = np.zeros((N, N))
    for (src, subj), (si, al) in agg.items():
        if al > 0:
            ANI[src, subj] = si / al
    for i in range(N):
        ANI[i, i] = 1.0
    ANIs = (ANI + ANI.T) / 2.0
    for i in range(N):
        ANIs[i, i] = 1.0

    # write TSV and cache
    with open(MAT_TSV, 'w', newline='') as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([""] + labels)
        for i in range(N):
            w.writerow([labels[i]] + [f"{ANIs[i, j]:.6f}" for j in range(N)])
    np.save(MAT_NPY, ANIs)
    print(f"[aggregate] wrote {MAT_TSV} ({N}x{N}) and cache {MAT_NPY}")
    return ANIs, labels


# =========================================================================
# 2) plot: draw the heatmap from the matrix
# =========================================================================
def plot():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams['font.family'] = 'DejaVu Sans'

    # load matrix
    if os.path.exists(MAT_TSV):
        with open(MAT_TSV) as fh:
            r = csv.reader(fh, delimiter="\t")
            header = next(r)
            rows = list(r)
        labels = header[1:]
        D = np.array([[float(x) for x in row[1:]] for row in rows])
    elif os.path.exists(MAT_NPY):
        D = np.load(MAT_NPY)
        labels = [f"G{i}" for i in range(D.shape[0])]
    else:
        sys.exit(f"[plot] {MAT_TSV} or {MAT_NPY} not found; run aggregate first.")
    N = len(labels)

    # white is reserved for the diagonal via a sentinel above vmax
    cmap = LinearSegmentedColormap.from_list("ani", [
        (0.00, "#fff3b0"), (0.40, "#fec44f"), (0.70, "#fd8d3c"),
        (0.92, "#e31a1c"), (1.00, "#e31a1c")])
    cmap.set_over("#ffffff")
    D = D.copy()
    np.fill_diagonal(D, 1.5)   # sentinel above vmax -> white (self-comparison)

    fig, ax = plt.subplots(figsize=(13, 12))
    im = ax.imshow(D, cmap=cmap, vmin=0.80, vmax=1.0, aspect='equal')
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xticklabels(labels, rotation=90, fontsize=7, fontweight='bold')
    ax.set_yticklabels(labels, fontsize=7, fontweight='bold')
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, N, 1), minor=True)
    ax.set_yticks(np.arange(-.5, N, 1), minor=True)
    ax.grid(which='minor', color='#dddddd', linewidth=0.3)

    # hide the outer frame
    for _sp in ax.spines.values():
        _sp.set_visible(False)

    # highlight the query strain CCTCC M2018092 in red on the axes
    ti = next((i for i, lb in enumerate(labels) if "M2018092" in lb), None)
    if ti is not None:
        xtl, ytl = ax.get_xticklabels(), ax.get_yticklabels()
        for lb in (xtl[ti], ytl[ti]):
            lb.set_color("#d40000"); lb.set_fontweight("bold"); lb.set_fontsize(8)

    # colour scale: yellow to red = ANI 0.80 to 1.00
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.06, aspect=25)
    cbar.set_label("ANI", fontsize=12, fontweight='bold')
    cbar.set_ticks([0.80, 0.85, 0.90, 0.95, 1.00])
    cbar.set_ticklabels(["0.80", "0.85", "0.90", "0.95", "1.00"])
    cbar.ax.tick_params(labelsize=10)
    for _t in cbar.ax.get_yticklabels():
        _t.set_fontweight('bold')
    cbar.outline.set_visible(False)

    fig.savefig(PNG, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[plot] wrote {PNG} ({N}x{N})")


# =========================================================================
# 3) prepare fragments and run BLAST when no m8 is present or --reblast is set
# =========================================================================
def _read_fasta(path):
    seq = []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                continue
            seq.append(line.strip())
    return "".join(seq).upper()

def reblast():
    os.makedirs(FA_DIR, exist_ok=True)
    if not os.path.exists(SUBJECTS):
        sys.exit(f"[reblast] {SUBJECTS} not found.")

    # parse SUBJECTS.fa into {idx: seq}
    genomes = {}
    order = []
    idx = None; buf = []
    with open(SUBJECTS) as fh:
        for line in fh:
            if line.startswith(">"):
                if idx is not None:
                    genomes[idx] = "".join(buf)
                idx = int(line[1:].split()[0][1:]) if line[1:].split() else len(order)
                order.append(idx); buf = []
            else:
                buf.append(line.strip())
        if idx is not None:
            genomes[idx] = "".join(buf)

    # write all fragments to one FASTA (header = G{idx}_F{start})
    with open(FRAG_FA, 'w') as out:
        for idx in sorted(genomes):
            seq = genomes[idx]
            L = len(seq)
            start = 0
            fno = 0
            while start + FRAG <= L:
                frag = seq[start:start + FRAG]
                if 'N' not in frag:
                    out.write(f">G{idx}_F{fno:05d}\n{frag}\n")
                fno += 1
                start += STRIDE
    print(f"[reblast] fragments written to {FRAG_FA}")

    # build database and align
    subprocess.run([MAKEBLDB, "-in", SUBJECTS, "-dbtype", "nucl",
                    "-out", os.path.join(FA_DIR, "SUBJECTS")], check=True)
    with open(M8, 'w') as out:
        subprocess.run([BLASTN, "-task", "blastn", "-query", FRAG_FA,
                        "-db", os.path.join(FA_DIR, "SUBJECTS"),
                        "-outfmt", "6 qseqid sseqid pident length mismatch "
                                   "gapopen qstart qend sstart send evalue "
                                   "bitscore qlen slen",
                        "-evalue", "1e-5", "-max_target_seqs", "100",
                        "-num_threads", str(N_THREADS)],
                       stdout=out, check=True)
    print(f"[reblast] BLAST done -> {M8}")


# =========================================================================
def main():
    ap = argparse.ArgumentParser(description="Pairwise ANI heatmap for Kosakonia")
    ap.add_argument("mode", choices=["all", "aggregate", "plot"],
                    nargs="?", default="plot",
                    help="all=aggregate and draw (reuse m8); "
                         "aggregate=matrix only; plot=draw only")
    ap.add_argument("--reblast", action="store_true",
                    help="regenerate fragments and rerun BLAST in all mode")
    args = ap.parse_args()

    if args.mode == "plot":
        plot()
    elif args.mode == "aggregate":
        aggregate(); plot()
    elif args.mode == "all":
        if args.reblast or not os.path.exists(M8):
            reblast()
        aggregate(); plot()


if __name__ == "__main__":
    main()
