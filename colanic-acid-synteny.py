#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone full pipeline: colanic-acid GDP-L-fucose locus synteny across 52
Kosakonia genomes. Step 0 recomputes the rml module inventory; the wca cluster
genes/loci are then called from the NCBI CDS annotations, the unannotated
strain is located by BLASTN, and the all-52 synteny figure is drawn.
All inputs/outputs live in the folder containing this script.
"""
import os, re, sys, glob, subprocess, struct, tempfile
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
WORK = os.path.join(HERE, "work_c")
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

# ---- recompute the rml module inventory (needed for rml_module_status) ----
loci_df, gene_rows_rml, records_rml = collect_loci()


# ---- colanic cluster settings ---------------------------------------------
# Nature / NPG palette (same family as the four-gene circular trees)
C_EXPORT = "#3C5488"    # wza / wzb / wzc - export & regulation
C_BIOSYN = "#00A087"    # wcaA..wcaM - glycosyltransferases / polymerase / flippase
C_SUGAR = "#E64B35"     # gmd / fcl / gmm(wcaH) / manC(cpsB) / manB(cpsG)
C_OTHER = "#B9C2CC"     # other CDS
C_CORE = "#2E6F9E"      # O-antigen core genes
C_MODULE = "#D1493F"    # rmlA-rfbC inserted module
C_SEQONLY = "#A8C8E8"   # cluster sequence present, CDS not annotated
INK = "#263238"
MUTED = "#607D8B"

# ------------------------------------------------------------------ reference
# canonical gene order along wza -> wcaM in NZ_CP034225.1
GENES = [
    ("wza",    "wza",       ["wza"],                 r"polysaccharide export",                       "export"),
    ("wzb",    "wzb",       ["wzb"],                 r"Wzb|protein-tyrosine-phosphatase",            "export"),
    ("wzc",    "wzc",       ["wzc"],                 r"Wzc|tyrosine-protein kinase",                 "export"),
    ("wcaA",   "wcaA",      ["wcaA"],                r"WcaA",                                        "biosyn"),
    ("wcaB",   "wcaB",      ["wcaB"],                r"WcaB",                                        "biosyn"),
    ("wcaC",   "wcaC",      ["wcaC"],                r"WcaC",                                        "biosyn"),
    ("wcaD",   "wcaD",      ["wcaD"],                r"WcaD",                                        "biosyn"),
    ("wcaE",   "wcaE",      ["wcaE"],                r"WcaE",                                        "biosyn"),
    ("wcaF",   "wcaF",      ["wcaF"],                r"WcaF",                                        "biosyn"),
    ("gmd",    "gmd",       ["gmd"],                 r"GDP-mannose 4,6-dehydratase",                 "sugar"),
    ("fcl",    "fcl",       ["fcl"],                 r"GDP-L-fucose synthase",                       "sugar"),
    ("gmm",    "gmm/wcaH",  ["gmm", "wcaH"],         r"GDP-mannose mannosyl hydrolase",              "sugar"),
    ("wcaI",   "wcaI",      ["wcaI"],                r"WcaI",                                        "biosyn"),
    ("manC",   "manC/cpsB", ["cpsB", "manC"],        r"guanyltransferase|guanylyltransferase",       "sugar"),
    ("manB",   "manB/cpsG", ["cpsG", "manB"],        r"phosphomannomutase|CpsG|phosphohexomutase",   "sugar"),
    ("wcaJ",   "wcaJ",      ["wcaJ"],                r"undecaprenyl-phosphate glucose",              "biosyn"),
    ("wzxC",   "wzxC",      ["wzxC"],                r"undecaprenyl disphosphate flippase|MOP flippase", "biosyn"),
    ("wcaK",   "wcaK",      ["wcaK"],                r"WcaK",                                        "biosyn"),
    ("wcaL",   "wcaL",      ["wcaL"],                r"WcaL",                                        "biosyn"),
    ("wcaM",   "wcaM",      ["wcaM"],                r"WcaM",                                        "biosyn"),
]
CAT_COLOR = {"export": C_EXPORT, "biosyn": C_BIOSYN, "sugar": C_SUGAR, "other": C_OTHER}
CAT_LABEL = {"export": "export / regulation (wza-wzc)",
             "biosyn": "colanic acid assembly (wca genes)",
             "sugar": "sugar-nucleotide precursors (also in the rml module)"}

# 16 unambiguous NCBI gene names used to anchor the cluster
CORE_NAMES = set("wzb wzc wcaA wcaB wcaC wcaD wcaE wcaF wcaI cpsB cpsG "
                 "wcaJ wzxC wcaK wcaL wcaM".split())

all52 = pd.read_csv(os.path.join(RES, "all52_strains.tsv"), sep="\t")
M = all52.set_index("accession")
spec = dict(zip(all52.accession, all52.species))
name_of = dict(zip(all52.accession, all52.full_strain_name))
rml_status = dict(zip(loci_df.accession, loci_df.status))
accessions = sorted(os.path.basename(p)[:-4]
                    for p in glob.glob(os.path.join(PROT_DIR, "*.faa")))
UNANNOTATED = "NZ_CP045300.1"

def full_name(acc):
    return str(name_of.get(acc, "Kosakonia sp."))

def tree_order():
    return list(all52.sort_values("no").accession)

def cds(acc):
    return read_cds_records(os.path.join(PROT_DIR, acc + ".faa"))

def call_cluster(acc):
    """Return cluster genes, coordinates, orientation and status for one genome."""
    recs = cds(acc)
    core = sorted([r for r in recs if r["gene"] in CORE_NAMES], key=lambda x: x["start"])
    if len(core) < 10:
        return dict(acc=acc, status="sequence_only", genes={}, recs=recs,
                    core=[], start=int(BLAST_MAIN.sstart), end=int(BLAST_MAIN.send),
                    orient=np.nan, extra=[], remote_wcaA=0,
                    gc=np.nan, length_kb=round(float(BLAST_MAIN.length_bp) / 1000, 1))
    # split into contiguous groups (<=8 kb between adjacent CDS), keep the main one
    groups, cur = [], [core[0]]
    for r in core[1:]:
        if r["start"] - cur[-1]["end"] <= 8000:
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)
    best = max(groups, key=lambda g: (len(set(x["gene"] for x in g)), len(g)))
    lo = min(x["start"] for x in best) - 3000
    hi = max(x["end"] for x in best) + 3000
    win = [r for r in recs if lo <= r["start"] <= hi]
    genes = {}
    for key, label, aliases, pat, cat in GENES:
        cand = [r for r in win
                if re.search(pat, r["product"], re.I) or r["gene"] in aliases]
        named = [r for r in cand if r["gene"] in aliases]
        genes[key] = (named or cand or [None])[0]
    found = {k: v for k, v in genes.items() if v is not None}
    start = min(v["start"] for v in found.values())
    end = max(v["end"] for v in found.values())
    orient = Counter(x["strand"] for x in best).most_common(1)[0][0]
    ids = {id(v) for v in found.values()}
    extra = [r for r in recs if start <= r["start"] <= end and id(r) not in ids]
    remote = sum(1 for r in core if r not in best and r["gene"] == "wcaA")
    g = genome(acc)
    gc = round(float(gc_frac(g[start - 1:end]) * 100), 2)
    status = "complete" if len(found) == len(GENES) else "partial"
    return dict(acc=acc, status=status, genes=genes, recs=recs, core=best,
                start=start, end=end, orient=orient, extra=extra,
                remote_wcaA=remote, gc=gc, length_kb=round((end - start) / 1000, 1),
                seq=bytes(g[start - 1:end]))

# ---- call clusters, then locate the unannotated strain by BLASTN ----------
clusters = {a: call_cluster(a) for a in tree_order() if a != UNANNOTATED}
qseq = clusters[TARGET]["seq"]
w = tempfile.mkdtemp(prefix="wca_synteny_")
qp, sp = os.path.join(w, "query.fa"), os.path.join(w, "subject.fa")
with open(qp, "w") as fh:
    fh.write(">WCA_REF_%s_%d-%d\n%s\n" %
             (TARGET, clusters[TARGET]["start"], clusters[TARGET]["end"], qseq.decode()))
with open(sp, "w") as fh:
    fh.write(">" + UNANNOTATED + "\n" + genome(UNANNOTATED).decode() + "\n")
out = os.path.join(w, "blast.tsv")
subprocess.run([BLASTN, "-query", qp, "-subject", sp, "-task", "blastn",
                "-word_size", "7", "-evalue", "1e-5", "-dust", "no",
                "-outfmt", "6 qseqid sseqid pident length mismatch gapopen "
                           "qstart qend sstart send evalue bitscore", "-out", out],
               check=True, capture_output=True)
cols = ["query", "accession", "pident", "length_bp", "mismatches", "gap_opens",
        "qstart", "qend", "sstart", "send", "evalue", "bitscore"]
BLAST = pd.read_csv(out, sep="\t", names=cols, dtype={"evalue": str})
BLAST["pident"] = BLAST.pident.round(1)
BLAST["evalue"] = BLAST.evalue.astype(str).replace("0.0", "0")
BLAST.to_csv(os.path.join(RES, "colanic_unannotated_blast.tsv"), sep="\t", index=False)
BLAST_MAIN = BLAST.sort_values("bitscore", ascending=False).iloc[0]
clusters[UNANNOTATED] = call_cluster(UNANNOTATED)


# ---- build the two upstream tables used by the figure ---------------------
def build_tables(clusters, order):
    rows, gene_rows = [], []
    for i, acc in enumerate(order, 1):
        c = clusters[acc]
        st = c["status"]
        note = []
        if acc == TARGET:
            note.append("target strain CCTCC M2018092")
        if st == "sequence_only":
            note.append("no wca CDS in NCBI annotation; 22.67 kb cluster sequence "
                        "present by BLASTN (83.6% id, 4,901,270-4,923,922)")
        if st == "partial":
            note.append("incomplete cluster")
        if pd.notna(c["orient"]) and c["orient"] == -1:
            note.append("cluster inverted (normalised in the figure)")
        if c["remote_wcaA"]:
            note.append("%d extra remote wcaA paralogue(s)" % c["remote_wcaA"])
        if c["extra"]:
            note.append("%d extra CDS inside the cluster" % len(c["extra"]))
        row = dict(
            no=i, full_strain_name=full_name(acc), accession=acc,
            species=str(spec.get(acc, "sp.")), cluster_status=st,
            orient="" if st == "sequence_only" else int(c["orient"]),
            cluster_start=c["start"], cluster_end=c["end"],
            cluster_kb=c["length_kb"], cluster_gc_pct=c["gc"],
            genome_gc_pct=round(float(M.genome_gc_pct.get(acc)), 2),
            gc_offset_pp=(round(c["gc"] - float(M.genome_gc_pct.get(acc)), 2)
                          if c["gc"] == c["gc"] else ""),
            genome_size_bp=int(M.genome_size_bp.get(acc)),
            n_wca_genes=len([v for v in c["genes"].values() if v]),
            missing_wca_genes=",".join(k for k, v in c["genes"].items() if not v),
            n_extra_cds=len(c["extra"]),
            remote_wcaA_paralog=c["remote_wcaA"],
            rml_module_status=str(rml_status.get(acc, "")),
            note="; ".join(note))
        for key, label, aliases, pat, cat in GENES:
            col = {"gmm": "gmm_wcaH", "manC": "manC_cpsB", "manB": "manB_cpsG"}.get(key, key)
            row[col] = 1 if c["genes"].get(key) else 0
        rows.append(row)
        if st != "sequence_only":
            for j, (key, label, aliases, pat, cat) in enumerate(GENES, 1):
                r = c["genes"].get(key)
                if r:
                    gene_rows.append(dict(
                        accession=acc, full_strain_name=full_name(acc),
                        order_in_cluster=j, canonical_gene=key, display_name=label,
                        ncbi_gene=r["gene"], locus_tag=r["locus"], protein_id=r["pid"],
                        start=r["start"], end=r["end"], strand=r["strand"],
                        aa_length=len(r["seq"].replace("*", "")),
                        product=r["product"], category=cat, in_cluster=1))
            for r in c["extra"]:
                gene_rows.append(dict(
                    accession=acc, full_strain_name=full_name(acc),
                    order_in_cluster="", canonical_gene="extra", display_name="extra",
                    ncbi_gene=r["gene"], locus_tag=r["locus"], protein_id=r["pid"],
                    start=r["start"], end=r["end"], strand=r["strand"],
                    aa_length=len(r["seq"].replace("*", "")), product=r["product"],
                    category="other", in_cluster=1))
    df = pd.DataFrame(rows)
    gd = pd.DataFrame(gene_rows)
    df.to_csv(os.path.join(RES, "colanic_all52.tsv"), sep="\t", index=False, encoding="utf-8")
    gd.to_csv(os.path.join(RES, "colanic_cluster_genes.tsv"), sep="\t",
              index=False, encoding="utf-8")
    return df, gd

order = tree_order()
all52_df, cg = build_tables(clusters, order)


# ---- derive the gmd..manB sub-region table --------------------------------
SUGAR = ["gmd", "fcl", "gmm", "manC", "manB"]
lrows = []
for acc, d in cg[cg.canonical_gene.isin(SUGAR)].groupby("accession"):
    d = d.sort_values("start")
    genes_list = list(d.canonical_gene)
    starts, ends = list(d.start), list(d.end)
    gaps = [int(starts[i+1] - ends[i]) for i in range(len(starts)-1)]
    strand = int(d.strand.iloc[0])
    lrows.append(dict(accession=acc, n_sugar_genes=len(genes_list),
                      complete_order=",".join(genes_list), strand=strand,
                      sub_left=min(starts), sub_right=max(ends),
                      span_bp=max(ends) - min(starts),
                      max_gap_bp=max(gaps) if gaps else np.nan,
                      min_gap_bp=min(gaps) if gaps else np.nan,
                      gaps=",".join(map(str, gaps))))
loc = pd.DataFrame(lrows).merge(
    all52_df[["accession", "full_strain_name", "cluster_status", "cluster_kb",
              "rml_module_status"]], on="accession", how="left")
loc["sub_left"] = loc.sub_left.fillna(0).astype(int)
loc["sub_right"] = loc.sub_right.fillna(0).astype(int)
loc.to_csv(os.path.join(RES, "colanic_fucose_loci.tsv"), sep="\t", index=False)


# ---- palette (matches 01_synteny_all52 / Figure 11 NPG scheme) -------------
C_SUGAR = "#00A087"      # the 4 GDP-L-fucose pathway genes you selected
C_GMM   = "#7FB8A8"      # gmm / wcaH : adjacent hydrolase in the same locus
C_FLANK = "#3C5488"      # flanking wca genes (wcaF, wcaI, wcaJ)
C_BAND  = "#00A087"      # locus highlight band
C_GUIDE = "#CFD8DC"      # vertical column guides
C_EMPTY = "#B9C2CC"      # placeholder (sequence_only) row
C_MOD   = "#D1493F"      # target strain highlight (matches reference 01 figure)
INK     = "#263238"
MUTED   = "#6B7C88"
SPINE   = "#CFD8DC"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 9
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["figure.facecolor"] = "white"

# ---- gene sets --------------------------------------------------------------
# The 4 GDP-L-fucose pathway genes the user selected (manB/manC/gmd/fcl).
PATHWAY = ["gmd", "fcl", "manC", "manB"]
GMM     = ["gmm"]                              # adjacent hydrolase (wcaH)
FLANK   = ["wcaF", "wcaI", "wcaJ"]
TRACK   = ["wcaF", "gmd", "fcl", "gmm", "wcaI", "manC", "manB", "wcaJ"]
TARGET  = "NZ_CP034225.1"

# displayed gene label -> in-figure text (internal logic still uses canonical name)
DISP = {"gmm": "wcaH"}

# ---- load data --------------------------------------------------------------
genes  = pd.read_csv(os.path.join(RES, "colanic_cluster_genes.tsv"), sep="\t")
loci   = pd.read_csv(os.path.join(RES, "colanic_fucose_loci.tsv"),   sep="\t")
strains= pd.read_csv(os.path.join(RES, "all52_strains.tsv"),        sep="\t")
strains= strains.sort_values("no").reset_index(drop=True)

# per-accession gene lookup for the 8 track genes
sub = genes[genes.canonical_gene.isin(TRACK)].copy()
acc_genes = {a: g.sort_values("start") for a, g in sub.groupby("accession")}
loci_idx  = loci.set_index("accession")

def gene_of(acc, name):
    d = acc_genes.get(acc)
    if d is None:
        return None
    r = d[d.canonical_gene == name]
    return r.iloc[0] if len(r) else None

# ---- normalise a genome's locus into plot coords (gmd=0, manB=+~6.8 kb) ----
def normalise(acc):
    """Return list of dicts: canonical, x0, x1, dir, colour  (or None)."""
    gmd = gene_of(acc, "gmd"); manB = gene_of(acc, "manB")
    if gmd is None or manB is None:
        return None
    sstrand = int(loci_idx.loc[acc, "strand"])
    sign = 1 if sstrand == 1 else -1
    origin = gmd.start if sstrand == 1 else gmd.end
    out = []
    for name in TRACK:
        r = gene_of(acc, name)
        if r is None:
            continue
        xs = sign * (r.start - origin) / 1000.0
        xe = sign * (r.end   - origin) / 1000.0
        plot_dir = r.strand * sign          # +1 -> points right (manB end)
        if name in PATHWAY:
            colour = C_SUGAR
        elif name in GMM:
            colour = C_GMM
        else:
            colour = C_FLANK
        out.append(dict(name=name, label=DISP.get(name, name),
                        x0=xs, x1=xe, d=int(plot_dir), c=colour,
                        strand=int(r.strand)))
    return out, sstrand

# ---- gather rows ------------------------------------------------------------
rows = []           # each: dict(acc, name, order, items, sstrand) or placeholder
for _, s in strains.iterrows():
    acc = s["accession"]
    nm  = s["full_strain_name"]
    res = normalise(acc)
    if res is None:
        rows.append(dict(acc=acc, name=nm, items=None, sstrand=None,
                         status="sequence only"))
    else:
        items, sstrand = res
        rows.append(dict(acc=acc, name=nm, items=items, sstrand=sstrand,
                         status=("complete (-)" if sstrand == -1 else "complete")))

n = len(rows)
# keep the single sequence-only strain in the MIDDLE (per user request)
seq_pos = next(i for i, r in enumerate(rows) if r["items"] is None)
seq_row = rows.pop(seq_pos)
rows.insert(n // 2, seq_row)
n = len(rows)
for i, r in enumerate(rows):
    r["y"] = n - i                                  # row 0 at top

# median x per gene (column guides) from the 51 annotated genomes
med_x = {}
for name in TRACK:
    xs = []
    for r in rows:
        if r["items"] is None:
            continue
        for it in r["items"]:
            if it["name"] == name:
                xs.append((it["x0"] + it["x1"]) / 2.0)
    if xs:
        med_x[name] = float(np.median(xs))

xmin = min(v for v in med_x.values()) - 0.15
xmax = max(v for v in med_x.values()) + 0.7

# ---- drawing helpers --------------------------------------------------------
def arrow(ax, x0, x1, y, h, color, direction):
    """direction +1 -> head at max(x0,x1); -1 -> head at min(x0,x1)."""
    lo, hi = y - h/2, y + h/2
    ax.add_patch(Rectangle((min(x0, x1), lo), abs(x1 - x0), h,
                           facecolor=color, edgecolor="white", lw=0.35, zorder=5))
    head = min(0.16, max(0.03, abs(x1 - x0) * 0.28))
    if direction >= 0:
        hx = max(x0, x1)
        ax.add_patch(Polygon([(hx, lo), (hx, hi), (hx + head, y)],
                             closed=True, facecolor=color, edgecolor="white",
                             lw=0.35, zorder=6))
    else:
        hx = min(x0, x1)
        ax.add_patch(Polygon([(hx, lo), (hx, hi), (hx - head, y)],
                             closed=True, facecolor=color, edgecolor="white",
                             lw=0.35, zorder=6))

# ---- figure geometry --------------------------------------------------------
fig_h = 0.52 * n + 4.2
fig = plt.figure(figsize=(17.2, fig_h), dpi=170)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(xmin - 4.8, xmax + 1.0)
ax.set_ylim(-2.3, n + 4.0)
ax.axis("off")

# label right-edge sits ~3.5% of the figure width left of the first arrow (wcaF),
# matching 01_synteny_all52.png's name->track gap (between the 1.9% that read as
# too tight and the 5% that read as too loose)
LABEL_X = xmin - 0.41
STATUS_X = xmax + 0.4

# ---- top: title / subtitle / legend ----------------------------------------
ax.text((xmin + xmax)/2, n + 3.45,
        "Synteny of the colanic-acid GDP-L-fucose locus (gmd \u2013 manB) across 52 Kosakonia genomes",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)

# legend (3 items)
leg = [("GDP-L-fucose pathway genes you selected  (gmd, fcl, manC, manB)", C_SUGAR),
       ("gmm / wcaH  -  adjacent hydrolase in the same locus", C_GMM),
       ("flanking wca genes  (wcaF, wcaI, wcaJ)", C_FLANK)]
lx = xmin - 2.2
for k, (txt, col) in enumerate(leg):
    ly = n + 2.45 - k * 0.36
    ax.add_patch(Rectangle((lx, ly - 0.07), 0.30, 0.14, facecolor=col,
                           edgecolor="none", zorder=5))
    ax.text(lx + 0.42, ly, txt, ha="left", va="center", fontsize=7.4,
            color=INK, fontweight="bold")

# ---- reference gene track (TARGET) -----------------------------------------
ref = None
for r in rows:
    if r["acc"] == TARGET and r["items"] is not None:
        ref = r["items"]; break
ry = n + 0.35
if ref is not None:
    for it in sorted(ref, key=lambda d: (d["x0"]+d["x1"])/2):
        arrow(ax, it["x0"], it["x1"], ry, 0.20, it["c"], it["d"])
        cx = (it["x0"] + it["x1"]) / 2
        if it["x1"] - it["x0"] >= 0.30:
            ax.text(cx, ry + 0.20, it["label"], ha="center", va="bottom",
                    fontsize=6.6, color=INK, zorder=7)
ax.plot([xmin, xmax], [ry - 0.30, ry - 0.30], color=SPINE, lw=0.8, zorder=1)
# left-side label for the reference-gene track, sitting above the first strain name
ax.text(LABEL_X, ry, "Reference genes", ha="right", va="center",
        fontsize=7.6, color=INK, fontstyle="normal", fontweight="bold")

# ---- locus highlight band + column guides -----------------------------------
band_lo, band_hi = 0.7, n + 0.05
band_x0 = min(med_x.values())          # start band at the first gene, not at x=0
ax.add_patch(Rectangle((band_x0, band_lo),
                       (med_x.get("manB", 6.8) + 0.4) - band_x0,
                       band_hi - band_lo, facecolor=C_BAND, alpha=0.055,
                       edgecolor="none", zorder=0))
for name, mx in med_x.items():
    ax.plot([mx, mx], [band_lo, band_hi], color=C_GUIDE, lw=0.7, zorder=0)

# ---- per-strain rows --------------------------------------------------------
ARROW_H = 0.40
for r in rows:
    y = r["y"]
    is_target = (r["acc"] == TARGET)
    if r["items"] is None:
        ax.plot([xmin, xmax], [y, y], color=C_EMPTY, lw=1.0, ls=(0, (4, 4)), zorder=2)
        ax.text((xmin + xmax)/2, y,
                "cluster sequence present, CDS not annotated",
                ha="center", va="center", fontsize=6.8, style="italic",
                color=MUTED, zorder=3)
    else:
        for it in sorted(r["items"], key=lambda d: (d["x0"]+d["x1"])/2):
            arrow(ax, it["x0"], it["x1"], y, ARROW_H, it["c"], it["d"])
            cx = (it["x0"] + it["x1"]) / 2
            if it["x1"] - it["x0"] >= 0.45:
                ax.text(cx, y, it["label"], ha="center", va="center",
                        fontsize=6.0, color="white", fontweight="semibold",
                        zorder=7)
    # left labels  (target strain in red, bold, with star — same as reference)
    # strain name = italic (above), accession = gray smaller, directly below, tight
    star = "  ★" if is_target else ""
    ax.text(LABEL_X, y + 0.13, r["name"] + star, ha="right", va="center",
            fontsize=7.2, color=C_MOD if is_target else INK,
            fontweight="bold",
            fontstyle="italic" if not is_target else "normal")
    ax.text(LABEL_X, y - 0.14, r["acc"], ha="right", va="center",
            fontsize=6.2, color=C_MOD if is_target else MUTED,
            fontweight="bold", fontstyle="normal")
    # right status
    col = C_SUGAR if r["status"].startswith("complete") else C_EMPTY
    ax.text(STATUS_X, y, r["status"], ha="left", va="center", fontsize=7.2,
            color=col, fontweight="bold")

# ---- bottom: kb scale -------------------------------------------------------
base_y = 0.30
ax.plot([xmin, xmax], [base_y, base_y], color=SPINE, lw=0.8, zorder=2)
for t in range(int(np.floor(xmin)), int(np.ceil(xmax)) + 1):
    if t % 1 == 0:
        ax.plot([t, t], [base_y - 0.06, base_y + 0.06], color=SPINE, lw=0.8, zorder=2)
        ax.text(t, base_y - 0.22, str(t), ha="center", va="top",
                fontsize=7.0, color=INK, fontweight="bold")
ax.text((xmin + xmax)/2, base_y - 0.62,
        "kb from gmd start   \u00b7   0 = gmd 5' end,  %.1f kb = manB 3' end"
        % (med_x.get("manB", 6.8)),
        ha="center", va="top", fontsize=8.0, color=INK, fontweight="bold")

# ---- footnote ---------------------------------------------------------------
n_inv = sum(1 for r in rows if r["status"] == "complete (-)")
ax.text(xmin - 2.2, -1.15,
        "★ = target strain CCTCC M2018092 (NZ_CP034225.1), highlighted in red.  "
        "All 52 rows in core-tree order.  GDP-L-fucose locus = the 4 pathway genes you selected "
        "(gmd, fcl, manC, manB) plus wcaH (gmm) sitting between fcl and manC; wcaH = gmm, a GDP-mannose "
        "mannosyl hydrolase, not part of the 4-step pathway.  "
        "51/52 carry the complete locus (0 empty sites, span 6,749\u20136,783 bp, max deviation 32 bp); "
        "%d whole-cluster inversions retain gene order.  "
        "Source: colanic_cluster_genes.tsv / colanic_fucose_loci.tsv." % n_inv,
        ha="left", va="top", fontsize=7.6, color=MUTED)
# order-explanation small text (moved to the end / bottom)
ax.text((xmin + xmax)/2, -1.78,
        "Order: core-tree leaf order  \u00b7  orientation normalised (gmd left, manB right)  \u00b7  "
        "52 rows = 51 complete + 1 sequence-only  \u00b7  "
        "x-axis = kb from gmd start",
        ha="center", va="top", fontsize=8.0, color=MUTED)

# ---- save -------------------------------------------------------------------
for ext in ("png", "svg"):
    p = os.path.join(FIG, "colanic-acid-synteny.%s" % ext)
    fig.savefig(p, dpi=170 if ext == "png" else None,
                facecolor="white")
    print("saved", p)

# ---- audit table ------------------------------------------------------------
audit = []
for r in rows:
    if r["items"] is None:
        audit.append(dict(order=r["y"], accession=r["acc"], strain=r["name"],
                           status=r["status"]))
    else:
        rec = dict(order=r["y"], accession=r["acc"], strain=r["name"],
                   status=r["status"])
        for it in r["items"]:
            rec[it["name"]] = "%.2f-%.2f" % (min(it["x0"], it["x1"]),
                                             max(it["x0"], it["x1"]))
        audit.append(rec)
adf = pd.DataFrame(audit)
adf.to_csv(os.path.join(RES, "colanic-acid-synteny-rows.tsv"), sep="\t", index=False)
print("saved", os.path.join(RES, "colanic-acid-synteny-rows.tsv"))
plt.close(fig)
print("DONE: n_complete=%d  n_seqonly=%d  n_inverted=%d" %
      (sum(r["status"] == "complete" for r in rows),
       sum(r["status"] == "sequence only" for r in rows), n_inv))
