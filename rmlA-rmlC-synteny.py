#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone full pipeline: rmlA-rmlC insertion-site synteny across 52 Kosakonia.
Step 0/1 recompute locus inventory, BLASTN HSPs and breakpoints from the raw
NCBI CDS FASTA + SnapGene chromosomes; then the all-52 figure is drawn.
All inputs/outputs live in the folder containing this script.
"""
import os, re, sys, glob, subprocess, struct
from collections import Counter
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from Bio.SeqFeature import Location

HERE = os.path.dirname(os.path.abspath(__file__))
PROT_DIR = os.path.join(HERE, "proteins")
DNA_DIR  = os.path.join(HERE, "dna")
TARGET   = "NZ_CP034225.1"
BLAST_BIN = os.path.join(HERE, "blast")
BLASTN = os.path.join(BLAST_BIN, "blastn.exe")
MAKEBLASTDB = os.path.join(BLAST_BIN, "makeblastdb.exe")
WORK = os.path.join(HERE, "work_r")
RES = HERE
FIG = HERE
for d in (WORK, RES, FIG):
    os.makedirs(d, exist_ok=True)
FLANK = 2000
FAMILIES = {
    "gmd":  r"GDP-mannose 4,6-dehydratase",
    "fcl":  r"GDP-L-fucose synthase",
    "gmm":  r"GDP-mannose mannosyl hydrolase",
    "manC": r"mannose-1-phosphate guanylyltransferase",
    "phm":  r"phosphohexomutase|phosphomannomutase",
}
RMLA = r"glucose-1-phosphate thymidylyltransferase"
RMLC = r"dTDP-4-dehydrorhamnose 3,5-epimerase"

def read_snapgene(path):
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
                return f.read(n)[1:].upper()
            f.seek(n, 1)
    raise ValueError("no sequence block: " + path)

# --------------------------------------------------------------- utilities
def log(*a):
    print(*a, flush=True)


def read_cds_records(path):
    """同时解析 header 元数据与蛋白序列（不依赖两个解析器的顺序一致性）。"""
    recs, h, buf = [], None, []
    def build(h, seq):
        m = re.search(r"\[location=([^\]]+)\]", h)
        if not m:
            return None
        loc_str = m.group(1)
        try:
            loc = Location.fromstring(loc_str)
        except Exception:
            return None
        strand = -1 if "complement(" in loc_str else 1
        parts = list(loc.parts) if hasattr(loc, "parts") else [loc]
        main = max(parts, key=lambda p: p.end - p.start)
        def grab(key):
            mm = re.search(r"\[" + key + r"=([^\]]*)\]", h)
            return mm.group(1) if mm else ""
        return dict(start=int(main.start), end=int(main.end),
                    pos=int((main.start + main.end) // 2), strand=strand,
                    parts=[(int(p.start), int(p.end)) for p in parts],
                    product=grab("protein"), gene=grab("gene"),
                    locus=grab("locus_tag"), pid=grab("protein_id"),
                    loc_str=loc_str, seq=seq, header=h)
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith(">"):
            if h is not None:
                r = build(h, "".join(buf))
                if r: recs.append(r)
            h, buf = line.strip(), []
        else:
            buf.append(line.strip())
    if h is not None:
        r = build(h, "".join(buf))
        if r: recs.append(r)
    return recs


@lru_cache(maxsize=64)
def genome(acc):
    hits = [p for p in glob.glob(os.path.join(DNA_DIR, "*.dna"))
            if os.path.basename(p).startswith(acc)]
    if not hits:
        raise FileNotFoundError(acc)
    return read_snapgene(hits[0])


def revcomp(s):
    return s.translate(bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan"))[::-1]


def gc_frac(s):
    s = s.upper()
    return (s.count(b"G") + s.count(b"C")) / max(len(s), 1)


def write_fasta(path, records):
    with open(path, "w") as f:
        for name, seq in records:
            seq = seq.decode() if isinstance(seq, bytes) else str(seq)
            f.write(">" + name + "\n")
            for i in range(0, len(seq), 70):
                f.write(seq[i:i + 70] + "\n")


def merge_intervals(iv):
    """合并 (start,end) 闭区间（1-based, 已含 min/max 归一）。"""
    if not iv:
        return []
    iv = sorted(iv)
    out = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]

# --------------------------------------------------------------- Step 0: 位点清点
def collect_loci():
    all_rows, gene_rows, records = [], [], {}
    for path in sorted(glob.glob(os.path.join(PROT_DIR, "*.faa"))):
        acc = os.path.basename(path)[:-4]
        recs = read_cds_records(path)
        records[acc] = recs
        a = [x for x in recs if re.search(RMLA, x["product"], re.I)]
        c = [x for x in recs if re.search(RMLC, x["product"], re.I)]
        if not a or not c:
            all_rows.append(dict(accession=acc, status="missing_rmlAC"))
            continue
        # 多拷贝时选同链且彼此最近的一对
        pairs = [(abs(x["pos"] - y["pos"]), x, y) for x in a for y in c
                 if x["strand"] == y["strand"]]
        if pairs:
            _, A, C = min(pairs, key=lambda z: z[0])
        else:
            A, C = a[0], c[0]
        orient = A["strand"]
        dir_ok = (C["start"] >= A["start"]) if orient == 1 else (C["start"] <= A["start"])
        # 定向区间：沿 rmlA -> rmlC 方向，从 rmlA 的 3' 端到 rmlC 的 3' 端
        lo_g, hi_g = min(A["start"], C["start"]) - FLANK, max(A["end"], C["end"]) + FLANK
        seq = genome(acc)
        lo_g, hi_g = max(0, lo_g), min(len(seq), hi_g)
        seg = seq[lo_g:hi_g]
        if orient == -1:                       # 方向归一化：rmlA 在左、rmlC 在右
            seg = revcomp(seg)
        # 归一化坐标系（rmlA 在左、rmlC 在右）下的内侧边界：
        # rmlA 的 3' 端 与 rmlC 的 5' 端。-1 链时 x = hi_g - g。
        a_end = (hi_g - A["start"]) if orient == -1 else (A["end"] - lo_g)
        c_start = (hi_g - C["end"]) if orient == -1 else (C["start"] - lo_g)
        # 基因排列（区间内所有 CDS）
        fam_presence = {k: 0 for k in FAMILIES}
        fam_copies = []
        for r in recs:
            if not (lo_g <= r["pos"] < hi_g):
                continue
            x0 = hi_g - r["end"] if orient == -1 else r["start"] - lo_g
            x1 = hi_g - r["start"] if orient == -1 else r["end"] - lo_g
            fam = next((k for k, pat in FAMILIES.items()
                        if re.search(pat, r["product"], re.I)), "")
            in_gap = (min(a_end, c_start) - 100 <= (x0 + x1) / 2 <= max(a_end, c_start) + 100)
            if fam and in_gap:
                fam_presence[fam] += 1
            gene_rows.append(dict(accession=acc, start=r["start"], end=r["end"],
                                  x0=int(x0), x1=int(x1), strand=r["strand"] * orient,
                                  gene=r["gene"], locus=r["locus"], product=r["product"],
                                  family=fam or "other", in_gap=bool(in_gap)))
            if fam:
                fam_copies.append(dict(accession=acc, family=fam, start=r["start"],
                                       end=r["end"], pos=r["pos"], product=r["product"],
                                       pid=r["pid"], locus=r["locus"], seq=r["seq"],
                                       in_gap=bool(in_gap), orient=orient))
        n_mod = sum(fam_presence.values())
        gap_bp = max(0, c_start - a_end)     # 相邻基因常有 1 bp 坐标重叠
        if not dir_ok:
            status = "rearranged"
        elif n_mod >= 4:
            status = "module_full" if n_mod == 5 else "module_partial"
        elif gap_bp < 1200:
            status = "empty_site"
        else:
            status = "other_insertion"
        all_rows.append(dict(
            accession=acc, status=status, orient=orient,
            genome_start=lo_g, genome_end=hi_g, seg_len=len(seg),
            a_end_rel=a_end, c_start_rel=c_start, gap_bp=gap_bp,
            rmlA_start=A["start"], rmlA_end=A["end"],
            rmlC_start=C["start"], rmlC_end=C["end"],
            n_module_genes=n_mod, **{f"has_{k}": v for k, v in fam_presence.items()},
            seg_gc_pct=round(gc_frac(seg[a_end:c_start]) * 100, 2) if gap_bp >= 100 else np.nan,
        ))
        write_fasta(os.path.join(WORK, "seg_" + acc + ".fa"), [(acc, seg)])
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(RES, "module_presence_matrix.tsv"), sep="\t", index=False)
    pd.DataFrame(gene_rows).to_csv(os.path.join(RES, "locus_genes.tsv"), sep="\t", index=False)
    log("Step0: %d genomes | %s" % (len(df), df.status.value_counts().to_dict()))
    return df, gene_rows, records

# --------------------------------------------------------------- Step 1: 共线性 BLAST
def build_refs(loci):
    empty = loci[(loci.status == "empty_site")].sort_values("gap_bp").iloc[0]["accession"]
    tgt = loci[loci.accession == TARGET].iloc[0]
    segs = {}
    for acc in [empty, TARGET]:
        recs = [r for n, r in read_fasta_simple(os.path.join(WORK, "seg_" + acc + ".fa"))]
        segs[acc] = recs[0] if recs else ""
    e = segs[empty]
    t = segs[TARGET]
    refs = [("EMPTY_REF", e),
            ("MODULE_REF", t[int(tgt.a_end_rel):int(tgt.c_start_rel)]),
            ("FLANK_L", t[max(0, int(tgt.a_end_rel) - 400):int(tgt.a_end_rel)]),
            ("FLANK_R", t[int(tgt.c_start_rel):int(tgt.c_start_rel) + 400])]
    write_fasta(os.path.join(WORK, "refs.fa"), refs)
    log("  empty-site reference =", empty, "| module ref =", len(refs[1][1]), "bp")
    return empty, refs


def read_fasta_simple(path):
    out, name, buf = [], None, []
    for line in open(path):
        if line.startswith(">"):
            if name is not None:
                out.append((name, "".join(buf)))
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name is not None:
        out.append((name, "".join(buf)))
    return out


def run_blastn():
    queries = []
    for p in sorted(glob.glob(os.path.join(WORK, "seg_*.fa"))):
        for n, s in read_fasta_simple(p):
            queries.append((n, s))
    write_fasta(os.path.join(WORK, "queries.fa"), queries)
    db = os.path.join(WORK, "refsdb")
    subprocess.run([MAKEBLASTDB, "-in", os.path.join(WORK, "refs.fa"),
                    "-dbtype", "nucl", "-out", db],
                   check=True, capture_output=True)
    out = os.path.join(WORK, "blast_hits.tsv")
    # 属内该区段分化较大（侧翼 ~63-77% identity），megablast/word11 会漏掉
    # rmlC 侧翼，导致断点被低估；改用敏感 blastn + word 7 + 低 gap 罚分。
    cmd = [BLASTN, "-query", os.path.join(WORK, "queries.fa"), "-db", db,
           "-outfmt", "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore sstrand",
           "-task", "blastn", "-word_size", "7", "-gapopen", "5", "-gapextend", "2",
           "-evalue", "1e-5", "-dust", "no",
           "-max_target_seqs", "20", "-num_threads", "4", "-out", out]
    subprocess.run(cmd, check=True, capture_output=True)
    cols = ["qseqid", "sseqid", "pident", "length", "mismatch", "gapopen",
            "qstart", "qend", "sstart", "send", "evalue", "bitscore", "sstrand"]
    hits = pd.read_csv(out, sep="\t", names=cols)
    hits.to_csv(os.path.join(RES, "synteny_blast_hsp.tsv"), sep="\t", index=False)
    log("  BLASTN HSP:", len(hits))
    return hits


def longest_shared(a, b, min_k=4):
    """两段序列间最长公共子串（同时返回是否为正向靶位点重复）。"""
    best = ""
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            if k > len(best):
                best = a[i:i + k]
    tsd = 0
    for k in range(min(len(a), len(b)), min_k - 1, -1):
        if a[-k:] == b[:k]:
            tsd = k
            break
    return (len(best) if len(best) >= min_k else 0), best[:20], tsd


def call_breakpoints(loci, hits):
    loci = loci.dropna(subset=["genome_start", "gap_bp"]).copy()
    rows = []
    refs_len = {n: len(s) for n, s in read_fasta_simple(os.path.join(WORK, "refs.fa"))}
    mod_len = max(refs_len.get("MODULE_REF", 1), 1)
    seg_cache = {acc: (dict(read_fasta_simple(os.path.join(WORK, "seg_" + acc + ".fa"))).get(acc, ""))
                 for acc in loci.accession}
    for _, r in loci.iterrows():
        acc = r.accession
        h = hits[hits.qseqid == acc]

        def qiv(subj, minlen=100, minid=60):
            x = h[(h.sseqid == subj) & (h.length >= minlen) & (h.pident >= minid)]
            return merge_intervals([(min(int(z.qstart), int(z.qend)) - 1,
                                     max(int(z.qstart), int(z.qend)) - 1)
                                    for _, z in x.iterrows()])

        eiv = qiv("EMPTY_REF")                      # 与空位点参照共线的块（query 坐标）
        fl_iv, fr_iv = qiv("FLANK_L", 60, 60), qiv("FLANK_R", 60, 60)
        mh = h[(h.sseqid == "MODULE_REF") & (h.length >= 100) & (h.pident >= 60)]
        mod_iv = merge_intervals([(min(int(z.sstart), int(z.send)) - 1,
                                   max(int(z.sstart), int(z.send)) - 1)
                                  for _, z in mh.iterrows()])
        mod_cov = sum(b - a + 1 for a, b in mod_iv)
        # 断点：优先用 rmlA 3' / rmlC 5' 侧翼的精确匹配边界
        left_bp = max(b for a, b in fl_iv) if fl_iv else (eiv[0][1] if eiv else np.nan)
        right_bp = min(a for a, b in fr_iv) if fr_iv else (eiv[-1][0] if len(eiv) >= 2 else np.nan)
        source = "flank_hsp" if (fl_iv and fr_iv) else ("empty_ref" if len(eiv) >= 2 else "annotation")
        if not (np.isfinite(left_bp) and np.isfinite(right_bp)) or right_bp <= left_bp:
            left_bp, right_bp = int(r.a_end_rel) - 1, int(r.c_start_rel) - 1
            source, insert_bp = "annotation", int(r.gap_bp)
        else:
            insert_bp = int(right_bp - left_bp - 1)
        seg_start, seg_end = int(r.genome_start), int(r.genome_end)
        def to_abs(x):
            return (seg_start + x + 1) if r.orient == 1 else (seg_end - x - 1)
        seq = seg_cache.get(acc, "").encode()
        tsd_long, tsd_seq, tsd = 0, "", 0
        if seq and insert_bp > 0:
            L = seq[max(0, int(left_bp) - 59):int(left_bp) + 1].decode().upper()
            R = seq[int(right_bp):int(right_bp) + 60].decode().upper()
            tsd_long, tsd_seq, tsd = longest_shared(L, R)
        rows.append(dict(
            accession=acc, status=r.status, orient=int(r.orient),
            gap_from_annotation_bp=int(r.gap_bp),
            breakpoint_source=source,
            left_breakpoint_rel=int(left_bp) + 1,
            right_breakpoint_rel=int(right_bp) + 1,
            left_breakpoint_genome=int(to_abs(left_bp)),
            right_breakpoint_genome=int(to_abs(right_bp)),
            insertion_bp_from_blast=insert_bp,
            empty_ref_left=int(eiv[0][1]) + 1 if eiv else np.nan,
            empty_ref_right=int(eiv[-1][0]) + 1 if len(eiv) >= 2 else np.nan,
            n_empty_ref_blocks=len(eiv),
            module_ref_coverage_bp=int(mod_cov),
            module_ref_coverage_pct=round(100 * mod_cov / mod_len, 1),
            flank_shared_max_bp=tsd_long, flank_shared_seq=tsd_seq,
            tandem_site_duplication_bp=tsd,
        ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "insertion_breakpoints.tsv"), sep="\t", index=False)
    log("  breakpoints called for", len(df), "genomes")
    log(df.groupby("status")["insertion_bp_from_blast"].describe()[["count", "mean", "min", "max"]].round(0).to_string())
    return df

# ---- recompute the upstream tables ---------------------------------------
loci_df, gene_rows, records = collect_loci()
empty_ref, refs = build_refs(loci_df)
hits = run_blastn()
bp = call_breakpoints(loci_df, hits)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.7,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
})
C_MOD = "#D1493F"       # 模块 / 携带株
C_CORE = "#2E6F9E"      # 保守核心基因
C_OTHER = "#B9C2CC"     # 其他基因
C_PARA = "#6C8EBF"      # 旁系同源
C_EMPTY = "#A8C8E8"     # 空位点参照匹配
C_INS = "#F0A35E"       # 模块参照匹配
INK = "#263238"

FAM = ["gmd", "fcl", "gmm", "manC", "phm"]

# ---- load freshly computed tables -----------------------------------------
loci    = pd.read_csv(os.path.join(RES, "module_presence_matrix.tsv"), sep="\t")
genes   = pd.read_csv(os.path.join(RES, "locus_genes.tsv"), sep="\t")
hsp     = pd.read_csv(os.path.join(RES, "synteny_blast_hsp.tsv"), sep="\t")
strains = pd.read_csv(os.path.join(RES, "all52_strains.tsv"), sep="\t")
strains = strains.sort_values("no").reset_index(drop=True)
L = loci.set_index("accession")
strain_name = dict(zip(strains.accession, strains.full_strain_name))

def full_name(acc):
    return str(strain_name.get(acc, "Kosakonia sp."))

def all_strains_in_tree_order():
    return list(strains.accession)

# full strain designation: genus + species epithet + strain id
FAM_LABEL = {"gmd": "gmd", "fcl": "fcl", "gmm": "gmm/wcaH",
             "manC": "manC", "phm": "manB"}   # gmm == wcaH/nudD; phm == manB


def gene_label(r):
    """short gene name for the reference track above the synteny rows."""
    f = str(r.family)
    if f in FAM_LABEL:
        return FAM_LABEL[f]
    g = str(r.gene)
    if g and g.lower() != "nan":
        return g
    p = str(r["product"]).lower()
    if "flippase" in p:
        # EH164_RS08135 (WP_042717498.1, 417 aa): NCBI CDD region 3..408 is
        # "MATE_Wzx_like" (cd13128), i.e. the Wzx/RfbX O-unit flippase subfamily.
        # No NCBI gene symbol is given, but the domain evidence supports "wzx".
        return "wzx"
    if "hypothetical" in p:
        return "hyp"
    return ""


def save(fig, stem):
    for ext, kw in [("png", dict(dpi=170)), ("svg", {})]:
        fig.savefig(os.path.join(FIG, stem + "." + ext), bbox_inches="tight",
                    facecolor="white", **kw)
    plt.close(fig)

def gene_colour(r):
    f = str(r.family)
    p = str(r["product"])
    if f in FAM:
        return C_MOD
    if re.search(r"dTDP|thymidylyltransferase|galF|gndA|ugd|wzzB|GalU|rfb", p, re.I):
        return C_CORE
    return C_OTHER


def arrow(ax, x0, x1, y, h, strand, color, z=3):
    w = max(x1 - x0, 0.03)
    x1 = x0 + w
    head = min(0.11, w * 0.32)
    if strand >= 0:
        pts = [(x0, y - h / 2), (x1 - head, y - h / 2), (x1, y),
               (x1 - head, y + h / 2), (x0, y + h / 2)]
    else:
        pts = [(x1, y - h / 2), (x0 + head, y - h / 2), (x0, y),
               (x0 + head, y + h / 2), (x1, y + h / 2)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white",
                         linewidth=0.35, zorder=z))

def figure_synteny(picks=None, stem="01_synteny_rml_locus", heading=None,
                   footnote=None, status_x=10.75, xr=10.6, bold_labels=False):
    if picks is None:
        picks, _ = pick_strains()
    n = len(picks)
    heading = heading or (
        "Synteny at the rmlA-rmlC insertion site  (%d representative genomes of 52, "
        "orientation normalised)" % n)
    footnote = footnote or (
        "★ target strain (1 of the 6 carriers): Kosakonia sp. CCTCC M2018092 (NZ_CP034225.1)   |   "
        "module = 5,685 bp, GC 45.3%   |   full 52-genome panel: 01_synteny_all52")
    fig, ax = plt.subplots(figsize=(17.2, 0.52 * n + 3.9))
    # extra left margin (-6.6 .. -3.35) is reserved for the full strain names
    ax.set_xlim(-6.6, xr)
    ax.set_ylim(-3.55, n + 1.05)
    ax.invert_yaxis()
    ax.axis("off")
    gap0 = float(L.loc[TARGET, "gap_bp"]) / 1000
    # 断点参考线（延伸到顶部参考基因轨道）
    for x in (0, gap0):
        ax.plot([x, x], [-1.0, n - 0.45], color=C_MOD, lw=0.9,
                ls=(0, (4, 4)), alpha=0.55, zorder=1)
    y = 0
    for acc in picks:
        r = L.loc[acc]
        raw = r.a_end_rel
        a_end = float(raw) if pd.notna(raw) else None
        g = genes[genes.accession == acc]
        if a_end is None or len(g) == 0:
            # 2 of the 52 genomes lack rmlA/rmlC in the NCBI CDS annotation
            ax.plot([-3.35, 10.6], [y, y], color="#CFD8DC", lw=0.8,
                    ls=(0, (2, 3)), zorder=1)
            ax.text(3.4, y, "no rmlA/rmlC annotation - locus not drawn",
                    ha="center", va="center", fontsize=6.8, color="#90A4AE",
                    style="italic", zorder=2)
        else:
            for _, q in g.iterrows():
                x0 = (float(q.x0) - a_end) / 1000
                x1 = (float(q.x1) - a_end) / 1000
                if x1 < -3.35 or x0 > 10.6 or x1 - x0 < 0.015:
                    continue
                arrow(ax, max(x0, -3.35), min(x1, 10.6), y, 0.40,
                      int(q.strand), gene_colour(q))
            # BLAST HSP 轨道
            hh = hsp[(hsp.qseqid == acc) & (hsp.length >= 100) & (hsp.pident >= 60)]
            for subj, col, yy, ht in [("EMPTY_REF", C_EMPTY, y + 0.30, 0.13),
                                      ("MODULE_REF", C_INS, y + 0.46, 0.13)]:
                for _, z in hh[hh.sseqid == subj].iterrows():
                    a = (min(int(z.qstart), int(z.qend)) - 1 - a_end) / 1000
                    b = (max(int(z.qstart), int(z.qend)) - a_end) / 1000
                    ax.add_patch(Rectangle((a, yy - ht / 2), max(b - a, 0.01), ht,
                                           facecolor=col, edgecolor="none", zorder=2))
        # 行标签
        st = str(r.status)
        tag = {"module_full": "MODULE", "module_partial": "MODULE (4/5)",
               "other_insertion": "other insertion", "empty_site": "empty site",
               "missing_rmlAC": "no rmlA/rmlC", "rearranged": "rearranged"}.get(st, st)
        col = (C_MOD if st.startswith("module") else
               C_INS if st == "other_insertion" else
               "#90A4AE" if st == "missing_rmlAC" else C_CORE)
        star = "  ★" if acc == TARGET else ""
        ax.text(-3.62, y - 0.16, full_name(acc) + star, ha="right", va="center",
                fontsize=7.2, color=C_MOD if acc == TARGET else INK,
                fontweight="bold" if (bold_labels or acc == TARGET) else "normal")
        ax.text(-3.62, y + 0.18, acc, ha="right", va="center",
                fontsize=6.2, color="#78909C",
                fontweight="bold" if bold_labels else "normal")
        ax.text(status_x, y, tag, ha="left", va="center", fontsize=7.2, color=col,
                fontweight="bold" if (bold_labels or st.startswith("module")) else "normal")
        y += 1
    # 顶部：标题 / 副标题 / 图例 / 基因名参考轨道（全部在数据行上方）
    XHEAD = -6.6
    ax.text(XHEAD, -3.25, heading,
            fontsize=10.5, color=INK, fontweight="bold", ha="left")
    ax.text(XHEAD, -2.90,
            "x-axis: distance from the rmlA 3' end (kb)   |   %d rows shown   |   full strain names at left   |   "
            "gene names annotated above the alignment   |   red dashed lines: insertion breakpoints" % n,
            fontsize=8.0, color="#546E7A", ha="left")
    items = [(C_MOD, "module gene (gmd / fcl / gmm / manC / manB)"),
             (C_CORE, "conserved O-antigen core gene"),
             (C_OTHER, "other CDS"),
             (C_EMPTY, "BLASTN match to empty-site reference"),
             (C_INS, "BLASTN match to module reference")]
    for i, (c, t) in enumerate(items):
        xx = XHEAD + (i % 3) * 5.0
        yy = -2.45 + (i // 3) * 0.38
        ax.add_patch(Rectangle((xx, yy - 0.07), 0.28, 0.14, facecolor=c, edgecolor="none"))
        ax.text(xx + 0.38, yy, t, fontsize=7.4, color=INK, va="center")

    # ---- reference gene track: one labelled arrow per gene of the target strain
    ax.text(XHEAD, -1.68,
            "GENE NAMES (reference: top row NZ_CP034225.1)  |  red = module genes, blue = conserved O-antigen genes  |  "
            "manB = phm  |  wzx = MATE_Wzx_like flippase (CDD cd13128, no NCBI gene symbol)",
            fontsize=7.6, color="#546E7A", ha="left", fontweight="bold")
    ax.text(XHEAD, -1.44,
            "This track names the target strain's CDS only: genes downstream of rfbC are an O-antigen / "
            "surface-polysaccharide hypervariable region and differ between strains (grey arrows are not necessarily orthologues).",
            fontsize=6.6, color="#78909C", ha="left")
    ax.text(-3.62, -0.78, "Reference genes:", ha="right", va="center",
            fontsize=7.0, color="#546E7A", fontweight="bold")
    ax.plot([-3.35, 10.6], [-0.42, -0.42], color="#ECEFF1", lw=0.7, zorder=1)
    ref = genes[genes.accession == TARGET]
    a_ref = float(L.loc[TARGET, "a_end_rel"])
    for _, q in ref.iterrows():
        x0 = (float(q.x0) - a_ref) / 1000
        x1 = (float(q.x1) - a_ref) / 1000
        lab = gene_label(q)
        if not lab or x1 < -3.35 or x0 > 10.6:
            continue
        col = gene_colour(q)
        arrow(ax, max(x0, -3.35), min(x1, 10.6), -0.78, 0.20,
              int(q.strand), col, z=3)
        tcol = C_MOD if col == C_MOD else (C_CORE if col == C_CORE else "#78909C")
        ax.text((x0 + x1) / 2, -1.13, lab, ha="center", va="center",
                fontsize=7.4, color=tcol,
                fontweight="bold" if (bold_labels or col == C_MOD) else "normal")
    # 底部：刻度 + 插入片段标注 + 目标菌株说明
    ax.plot([-3.35, 10.6], [n + 0.02, n + 0.02], color="#90A4AE", lw=0.7)
    for x in np.arange(-3, 11, 1):
        ax.plot([x, x], [n + 0.02, n + 0.09], color="#90A4AE", lw=0.6)
        ax.text(x, n + 0.20, str(int(x)), fontsize=7.0, color="#546E7A", ha="center",
                fontweight="bold" if bold_labels else "normal")
    ax.text(-6.6, n + 0.62, footnote,
            fontsize=8.0, color=C_MOD, ha="left", fontweight="bold")
    save(fig, stem)


# ---- draw the all-52 figure ----------------------------------------------
figure_synteny(
    picks=all_strains_in_tree_order(),
    stem="rmlA-rmlC-synteny",
    status_x=8.8, xr=9.8, bold_labels=True,
    heading="Synteny at the rmlA-rmlC insertion site  (all 52 Kosakonia genomes, "
            "core-tree order, orientation normalised)",
    footnote="★ target strain CCTCC M2018092 (NZ_CP034225.1), 1 of the 6 carriers   |   "
             "all 52 rows in core-tree order   |   2 rows lack rmlA/rmlC annotation (dashed)")
print("saved rmlA-rmlC-synteny.png / .svg")
