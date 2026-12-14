#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kosakonia 属全基因组成对 ANI 热图
=================================================
一条命令完成：本地 BLAST+ 片段比对 -> 加权 ANI 矩阵(52x52) -> 热图 PNG。
(也可复用已经跑好的 BLAST 结果 m8，无需重跑比对。)

依赖:
  - numpy, matplotlib
  - 本地 BLAST+ (blastn / makeblastdb)，需在执行 PATH 中
  - 用装了 numpy 的解释器运行，例如:
      python kosa_ani_heatmap.py plot

用法:
  python kosa_ani_heatmap.py all               # 若 m8 已存在则聚合+出图；否则需先 --reblast
  python kosa_ani_heatmap.py aggregate          # 仅由 m8 重新计算矩阵(写 TSV + npy 缓存)
  python kosa_ani_heatmap.py plot               # 仅由矩阵 TSV 出图(秒级, 默认)
  python kosa_ani_heatmap.py all --reblast      # 重新切片段 + BLAST + 聚合 + 出图(耗时~30min)

约定:
  - 自动跳过文件名含 'plasmid' 的序列(质粒)。
  - BLAST 用 plain blastn(非 megablast)：megablast 会给差异较大的物种虚假 ~98% 一致性。
  - pident 在脚本内已除以 100 成小数(0.80-1.00)，因此一致性阈值用 0.70 而非 70.0。
  - 每个片段对每个 subject 取最佳 HSP(bitscore 最大)，再跨片段按比对长度加权 -> ANI。
  - 对角线恒为 1.0(自身比对)；图上白块仅出现在对角线(近 100% 相同的株间显示为红色)。
  - 无中文图注；坐标轴为拉丁学名；底部+右侧双向标签；无 colorbar。
"""

import os, sys, csv, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
FA_DIR   = os.path.join(HERE, "heatmap_fasta")
M8       = os.path.join(FA_DIR, "ALLFRAGS_vs_SUBJECTS.m8")
SUBJECTS = os.path.join(FA_DIR, "SUBJECTS.fa")
FRAG_FA  = os.path.join(FA_DIR, "ALL_FRAGS.fa")
MAT_TSV  = os.path.join(HERE, "ani_pairwise_matrix.tsv")
MAT_NPY  = os.path.join(HERE, "ani_matrix.npy")
PNG      = os.path.join(HERE, "6.png")

# ---- 比对/聚合参数 -------------------------------------------------------
PID_THRESH = 0.70      # pident 已是小数，阈值用 0.70 (不是 70.0!)
COV_THRESH = 0.30      # 片段对齐覆盖 qlen 的比例下限
FRAG       = 2000      # 片段长度(bp)
STRIDE     = 5         # 每 STRIDE 个碱基取一个片段起点 -> 约 1/STRIDE 覆盖，控时长
BLASTN     = "blastn"
MAKEBLDB   = "makeblastdb"
N_THREADS  = 8


# =========================================================================
# 1) 聚合: 由已有 m8 计算 52x52 加权 ANI 矩阵
# =========================================================================
def aggregate():
    import numpy as np
    if not os.path.exists(M8):
        sys.exit(f"[aggregate] 找不到 {M8}，请先运行 `all --reblast` 生成比对结果。")

    # 基因组顺序 / 标签来自 SUBJECTS.fa
    labels = []
    with open(SUBJECTS) as fh:
        for line in fh:
            if line.startswith(">"):
                labels.append(line[1:].strip())
    N = len(labels)
    print(f"[aggregate] {N} 个基因组; 解析 m8 ...")

    # 每个 (片段, subject) 保留最佳 HSP；再跨片段按比对长度加权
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
            pident = float(p[2]) / 100.0      # <- 这里已成小数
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
    ANIs = (ANI + ANI.T) / 2.0          # 对称化，显示更干净
    for i in range(N):
        ANIs[i, i] = 1.0

    # 写 TSV
    with open(MAT_TSV, 'w', newline='') as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([""] + labels)
        for i in range(N):
            w.writerow([labels[i]] + [f"{ANIs[i, j]:.6f}" for j in range(N)])
    np.save(MAT_NPY, ANIs)
    print(f"[aggregate] 写出 {MAT_TSV} ({N}x{N}) 与缓存 {MAT_NPY}")
    return ANIs, labels


# =========================================================================
# 2) 出图: 由矩阵(优先 TSV)绘制热图
# =========================================================================
def plot():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib import font_manager

    # CJK 字体（本图无中文，但保留以防复用）；拉丁标签用 DejaVu Sans 以支持粗体
    for _fp in (r"C:/Windows/Fonts/simhei.ttf",
                r"C:/Windows/Fonts/msyh.ttc",
                r"C:/Windows/Fonts/NotoSansSC-VF.ttf"):
        if os.path.exists(_fp):
            font_manager.fontManager.addfont(_fp)
            break
    plt.rcParams['font.family'] = ['DejaVu Sans', 'SimHei']

    # 读矩阵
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
        sys.exit(f"[plot] 找不到 {MAT_TSV} 或 {MAT_NPY}，请先运行 aggregate。")
    N = len(labels)

    # 白块仅出现在对角线：colormap 末端为红，对角线用 set_over 画白
    cmap = LinearSegmentedColormap.from_list("ani", [
        (0.00, "#fff3b0"), (0.40, "#fec44f"), (0.70, "#fd8d3c"),
        (0.92, "#e31a1c"), (1.00, "#e31a1c")])
    cmap.set_over("#ffffff")
    D = D.copy()
    np.fill_diagonal(D, 1.5)   # 哨兵值 > vmax -> 白色(自身/对角线)

    fig, ax = plt.subplots(figsize=(13, 12))
    im = ax.imshow(D, cmap=cmap, vmin=0.80, vmax=1.0, aspect='equal')
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xticklabels(labels, rotation=90, fontsize=7, fontweight='bold')
    ax.set_yticklabels(labels, fontsize=7, fontweight='bold')
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, N, 1), minor=True)
    ax.set_yticks(np.arange(-.5, N, 1), minor=True)
    ax.grid(which='minor', color='#dddddd', linewidth=0.3)

    # 去掉四周边框线(外框)
    for _sp in ax.spines.values():
        _sp.set_visible(False)

    # 目标菌 CCTCC M2018092 标红：仅坐标轴标签染红加粗(无红框)
    ti = next((i for i, lb in enumerate(labels) if "M2018092" in lb), None)
    if ti is not None:
        xtl, ytl = ax.get_xticklabels(), ax.get_yticklabels()
        for lb in (xtl[ti], ytl[ti]):
            lb.set_color("#d40000"); lb.set_fontweight("bold"); lb.set_fontsize(8)

    # 右侧竖色块(colorbar)指示：黄->红 = ANI 0.80->1.00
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
    print(f"[plot] 写出 {PNG} ({N}x{N})")


# =========================================================================
# 3) (可选) 重新准备片段 + 跑 BLAST —— 仅当没有现成 m8 或显式 --reblast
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
    import numpy as np
    os.makedirs(FA_DIR, exist_ok=True)
    # 从 SUBJECTS.fa 提取基因组(若不存在则尝试从 .dna 文件夹重建)
    if not os.path.exists(SUBJECTS):
        sys.exit(f"[reblast] 找不到 {SUBJECTS}，请先准备好该文件。")
    # 解析 SUBJECTS.fa 为 {idx: seq}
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

    # 生成片段文件(所有基因组片段写到一个 FASTA，header = G{idx}_F{start})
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
    print(f"[reblast] 片段写至 {FRAG_FA}")

    # 建库 + 比对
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
    print(f"[reblast] BLAST 完成 -> {M8}")


# =========================================================================
def main():
    ap = argparse.ArgumentParser(description="Kosakonia 成对 ANI 热图综合脚本")
    ap.add_argument("mode", choices=["all", "aggregate", "plot"],
                    nargs="?", default="plot",
                    help="all=聚合+出图(默认复用已有m8); aggregate=仅算矩阵; plot=仅出图")
    ap.add_argument("--reblast", action="store_true",
                    help="在 all 模式下重新切片段并跑 BLAST(耗时~30min)")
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
