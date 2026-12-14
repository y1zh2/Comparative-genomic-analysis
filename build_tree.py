#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build a whole-genome k-mer (Mash-style) distance phylogenetic tree for the
Kosakonia strain CCTCC M2018092 against other Kosakonia genome assemblies.

Method:
  1. Extract nucleotide sequence from SnapGene .dna container files
     (single dominant ACGT block per file; plasmids excluded).
  2. Compute a canonical k=21 MinHash sketch (s=2000) per genome.
  3. Pairwise Jaccard -> Mash distance -> approximate ANI.
  4. Neighbor-Joining tree from the distance matrix.
  5. Output: Newick, distance matrix TSV, nearest-neighbour table, tree PNG.

Requires numpy and matplotlib.

FILES
==========================================================================
  build_tree.py          this script
  data/dna/*.dna         52 input SnapGene genome files
  results/               outputs, created automatically:
      distance_matrix.tsv
      kosa_tree.nwk
      nearest_neighbors.tsv
      kosa_tree2.png

  Run:
      python build_tree.py

  Missing dependencies or input data are reported with a clear message.
"""

import os, re, glob, sys
import numpy as np

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
HERE   = os.path.dirname(os.path.abspath(__file__))
INDIR  = os.path.join(HERE, "data", "dna")
OUTDIR = os.path.join(HERE, "results")

K      = 21      # k-mer size (Mash default)
SKETCH = 2000    # MinHash sketch size
QUERY  = "Kosakonia sp. CCTCC M2018092"   # target strain (for label matching)


def check_environment():
    """Check Python version, libraries and input data."""
    print("=== Dependencies ===")
    py = sys.version.split()[0]
    print(f"  Python {py}")
    if sys.version_info < (3, 8):
        sys.exit("[ERROR] Python 3.8 or newer is required.")

    need = ("numpy", "matplotlib")
    for lib in need:
        try:
            mod = __import__(lib)
            print(f"  {lib} {getattr(mod, '__version__', '?')}")
        except ImportError:
            sys.exit(f"[ERROR] Missing required library: {lib}")

    if not os.path.isdir(INDIR):
        sys.exit(f"[ERROR] Input folder not found: {INDIR}")
    n_dna = len(glob.glob(os.path.join(INDIR, "*.dna")))
    if n_dna == 0:
        sys.exit(f"[ERROR] No .dna files found in {INDIR}")
    print(f"  input : {INDIR}  ({n_dna} .dna files)")
    print(f"  output: {OUTDIR}")
    print()

    os.makedirs(OUTDIR, exist_ok=True)


# ----------------------------------------------------------------------
# 1. Sequence extraction from SnapGene .dna files
# ----------------------------------------------------------------------
def extract_seq(path):
    """SnapGene .dna stores the genome as one dominant contiguous ACGT block.
    Grab all ACGT runs >= 1000 bp (in file order) and concatenate."""
    data = open(path, 'rb').read()
    runs = re.findall(rb'[ACGT]{1000,}', data)
    if not runs:                       # fallback: any ACGT run
        runs = re.findall(rb'[ACGT]+', data)
    seq = b''.join(runs).upper()
    return seq

def make_label(basename):
    """Short label: species epithet + full strain id (strain may contain spaces)."""
    name = basename.replace('.dna', '').strip()
    # species epithet (1-2 words) + strain (everything up to 'chromosome'/'plasmid'/end)
    m = re.search(r'Kosakonia\s+([A-Za-z.]+'
                  r'(?:\s+[a-z.]+)?)\s+strain\s+(.+?)(?:\s+(?:chromosome|plasmid)\b|$)',
                  name)
    if m:
        sp, strain = m.group(1).strip(), m.group(2).strip()
        return f"K. {sp} {strain}"
    # no 'strain' keyword (e.g. "Kosakonia sp. CCTCC M2018092")
    m2 = re.search(r'Kosakonia\s+(.+?)(?:\s+(?:chromosome|plasmid)\b|$)', name)
    if m2:
        return "K. " + m2.group(1).strip()
    return name

# ----------------------------------------------------------------------
# 2. MinHash sketch (canonical k-mers)
# ----------------------------------------------------------------------
_TB = np.full(256, -1, dtype=np.int8)
_TB[ord('A')] = 0
_TB[ord('C')] = 1
_TB[ord('G')] = 2
_TB[ord('T')] = 3
_POWERS = (4 ** np.arange(K)).astype(np.int64)      # w[j] = 4^j
_W = _POWERS[::-1].astype(np.int64)                 # reversed weights

def sketch(seq, k=K, s=SKETCH):
    arr = np.frombuffer(seq, dtype=np.uint8)
    b = _TB[arr]                          # int8, -1 for N / non-ACGT
    n = b.size
    if n < k:
        return np.array([], dtype=np.int64)
    nb = (b == -1).astype(np.int32)
    csum = np.concatenate(([0], np.cumsum(nb)))
    has_n = csum[k:] - csum[:-k]          # length n-k+1
    valid = has_n == 0
    b64 = b.astype(np.int64)
    # 4-way canonical k-mer value (invariant under strand AND whole-sequence
    # reversal, because some SnapGene files store the sequence reversed):
    #   V   : forward, 5'->3' (descending weights)
    #   F   : reverse of the k-mer (ascending weights)
    #   RC  : reverse-complement (descending weights)
    #   FRC : reverse of reverse-complement (ascending weights)
    V   = np.convolve(b64, _W, 'valid')
    F   = np.convolve(b64, _POWERS, 'valid')
    c   = (3 - b).astype(np.int64)        # reverse-complement base
    RC  = np.convolve(c,  _W, 'valid')
    FRC = np.convolve(c,  _POWERS, 'valid')
    canon = np.minimum.reduce([V, F, RC, FRC])[valid]
    if canon.size == 0:
        return np.array([], dtype=np.int64)
    if canon.size > s:
        part = np.partition(canon, s - 1)[:s]
    else:
        part = canon
    return np.sort(part).astype(np.int64)

# ----------------------------------------------------------------------
# 3. Pairwise Jaccard / Mash distance
# ----------------------------------------------------------------------
def jaccard(a, b):
    """Exact Jaccard of two sorted MinHash sketches (estimate of true Jaccard)."""
    i = j = inter = 0
    na, nb = a.size, b.size
    while i < na and j < nb:
        if a[i] == b[j]:
            inter += 1; i += 1; j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return inter, na, nb

def mash_distance(J):
    """Mash distance from Jaccard estimate J."""
    if J <= 0:
        return 1.0
    if J >= 1:
        return 0.0
    return -np.log(2.0 * J / (1.0 + J)) / K

# ----------------------------------------------------------------------
# 4. Neighbor-Joining
# ----------------------------------------------------------------------
class Node:
    __slots__ = ('name', 'children', 'length', 'x', 'y')
    def __init__(self, name=None, children=None, length=0.0):
        self.name = name
        self.children = children or []
        self.length = length
        self.x = 0.0
        self.y = 0.0

def neighbor_joining(D, labels):
    """D: list of lists, symmetric, zero diagonal. Returns rooted Node tree.
    Leaf nodes carry the real taxon labels."""
    n = len(D)
    Dm = [row[:] for row in D]
    ids = [Node(name=labels[i]) for i in range(n)]
    size = n
    while size > 2:
        r = [sum(Dm[i]) for i in range(size)]
        mini, minj, minq = 0, 1, float('inf')
        for i in range(size):
            for j in range(i + 1, size):
                q = (size - 2) * Dm[i][j] - r[i] - r[j]
                if q < minq:
                    minq, mini, minj = q, i, j
        i, j = mini, minj
        if r[i] == r[j]:
            li = lj = Dm[i][j] / 2.0
        else:
            li = 0.5 * (Dm[i][j] + (r[i] - r[j]) / (size - 2))
            lj = Dm[i][j] - li
        ni, nj = ids[i], ids[j]
        newnode = Node(children=[ni, nj])
        ni.length, nj.length = li, lj
        keep = [k for k in range(size) if k != i and k != j]
        ns = size - 1
        newD = [[0.0] * ns for _ in range(ns)]
        for a in range(len(keep)):
            for b in range(len(keep)):
                newD[a][b] = Dm[keep[a]][keep[b]]
        row = [0.5 * (Dm[i][k] + Dm[j][k] - Dm[i][j]) for k in keep]
        for a in range(len(keep)):
            newD[a][len(keep)] = row[a]
            newD[len(keep)][a] = row[a]
        ids = [ids[k] for k in keep] + [newnode]
        Dm = newD
        size = ns
    a, b = ids[0], ids[1]
    d = Dm[0][1]
    a.length = b.length = d / 2.0
    return Node(children=[a, b])

def to_newick(node):
    if node.children:
        inner = ",".join(to_newick(c) + f":{node.length if False else c.length:.6f}"
                         for c in node.children)
        # attach this node's own length to the closing paren
        return f"({inner})"
    return node.name

def write_newick(root, labels, path):
    def qname(s):
        # sanitize to [A-Za-z0-9_] so the tree parses in every viewer
        return re.sub(r'[^A-Za-z0-9_]', '_', s)
    def rec(node):
        if node.children:
            return "(" + ",".join(rec(c) + f":{max(c.length,0.0):.6f}"
                                  for c in node.children) + ")"
        return qname(node.name)
    with open(path, 'w') as fh:
        fh.write(rec(root) + ";\n")

# ----------------------------------------------------------------------
# Midpoint rooting (neutral display root for the unrooted NJ tree)
# ----------------------------------------------------------------------
def _build_adj(root):
    from collections import defaultdict
    adj = defaultdict(dict)
    def walk(node, parent):
        for c in node.children:
            adj[node][c] = c.length
            adj[c][node] = c.length
            walk(c, node)
    walk(root, None)
    return adj

def _reroot(X, par_tuple, adj):
    node = Node(name=getattr(X, 'name', None))
    node.length = par_tuple[1] if par_tuple else 0.0
    for nb, w in adj[X].items():
        if par_tuple and nb is par_tuple[0]:
            continue
        node.children.append(_reroot(nb, (X, w), adj))
    return node

def midpoint_root(root):
    adj = _build_adj(root)
    def bfs(start):
        dist = {start: 0.0}; parent = {start: None}; q = [start]
        while q:
            u = q.pop(0)
            for v, w in adj[u].items():
                if v not in dist:
                    dist[v] = dist[u] + w; parent[v] = u; q.append(v)
        return dist, parent
    d0, _ = bfs(root)
    b = max(d0, key=d0.get)
    d1, p1 = bfs(b)
    c = max(d1, key=d1.get)
    path, x = [], c
    while x is not None:
        path.append(x); x = p1[x]
    path.reverse()                      # b ... c
    D = d1[c]; target = D / 2.0
    acc = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        L = adj[u][v]
        if acc + L >= target:
            d = target - acc             # distance from u toward v
            del adj[u][v]; del adj[v][u]
            R = Node()
            adj[u][R] = d; adj[R][u] = d
            adj[v][R] = L - d; adj[R][v] = L - d
            return _reroot(R, None, adj)
        acc += L
    return _reroot(b, None, adj)

# ----------------------------------------------------------------------
# Tree drawing (rectangular cladogram)
# ----------------------------------------------------------------------
def layout(root):
    leaf_count = [0]
    def assign(node, depth):
        node.x = depth
        if node.children:
            for c in node.children:
                assign(c, depth + max(c.length, 0.0))
            node.y = (node.children[0].y + node.children[-1].y) / 2.0
        else:
            node.y = leaf_count[0]
            leaf_count[0] += 1
    assign(root, 0.0)
    return leaf_count[0]

_SPECIES_BASE = ['#1f77b4','#2ca02c','#9467bd','#ff7f0e','#17becf','#8c564b',
                  '#7f7f7f','#bcbd22','#e377c2','#003f5c','#665191','#2f4b7c',
                  '#a05195','#d45087','#ffa600','#3b8c6e','#6a9f3e','#9c6ade']
_SPECIES_PALETTE = {}
def species_color(label):
    # color by species epithet (word after "K. "); reserve red for the query.
    m = re.match(r'K\.\s+(\S+)', label)
    key = m.group(1) if m else label
    if key not in _SPECIES_PALETTE:
        _SPECIES_PALETTE[key] = _SPECIES_BASE[len(_SPECIES_PALETTE) % len(_SPECIES_BASE)]
    return _SPECIES_PALETTE[key]

def draw_tree(root, labels, query_label, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Use DejaVu Sans (ships with a real bold glyph); the default font may
    # lack a bold face and silently drop the bold styling.
    plt.rcParams['font.family'] = 'DejaVu Sans'

    n_leaves = layout(root)
    nodes = []
    def collect(node):
        nodes.append(node)
        for c in node.children:
            collect(c)
    collect(root)

    fig_h = max(7, n_leaves * 0.30)
    fig, ax = plt.subplots(figsize=(18, fig_h))

    maxx = max(n.x for n in nodes)
    label_x = maxx * 1.015          # aligned label column

    # draw edges
    for node in nodes:
        if node.children:
            ax.plot([node.x, node.x],
                    [node.children[0].y, node.children[-1].y],
                    color='#666666', lw=1.0, zorder=1)
            for c in node.children:
                ax.plot([node.x, c.x], [c.y, c.y],
                        color='#666666', lw=1.0, zorder=1)

    # draw leaf labels in an aligned right-hand column with leader lines
    used_species = {}
    for node in nodes:
        if node.children:
            continue
        is_q = (node.name == query_label)
        col = '#d62728' if is_q else species_color(node.name)
        used_species.setdefault(
            (re.match(r'K\.\s+(\S+)', node.name).group(1)
             if re.match(r'K\.\s+(\S+)', node.name) else node.name), col)
        # leader line from tip to label column
        ax.plot([node.x, label_x], [node.y, node.y],
                color=col, lw=0.6, alpha=0.5, zorder=1)
        if is_q:
            ax.plot([node.x], [node.y], marker='*', ms=16, color='#d62728',
                    zorder=3)
        else:
            ax.plot([node.x], [node.y], marker='o', ms=5, color=col,
                    zorder=3)
        ax.text(label_x + maxx * 0.004, node.y, node.name,
                fontsize=9, va='center',
                fontweight='bold',
                color=col, zorder=4)

    ax.set_xlabel("Mash distance (genome-wide k-mer)")
    ax.set_yticks([])
    ax.set_title("Kosakonia spp. whole-genome phylogeny  (Neighbor-Joining on "
                 "Mash/k-mer distances)\n"
                 "★  Query:  Kosakonia sp. CCTCC M2018092  (red, bold)",
                 fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(-0.01, maxx * 1.30)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    check_environment()
    files = sorted(glob.glob(os.path.join(INDIR, '*.dna')))
    taxa = []          # (label, path)
    for f in files:
        base = os.path.basename(f)
        if 'plasmid' in base.lower():
            print(f"[skip plasmid] {base}")
            continue
        taxa.append((base, f))

    print(f"Processing {len(taxa)} genomes ...")
    labels, seqs, sizes = [], [], []
    for base, f in taxa:
        lab = make_label(base)
        seq = extract_seq(f)
        labels.append(lab)
        seqs.append(seq)
        sizes.append(len(seq))
        print(f"  {lab:35s} {len(seq):>9d} bp")

    # sketches
    print("Computing MinHash sketches ...")
    sketches = [sketch(s) for s in seqs]

    # distance matrix
    print("Building distance matrix ...")
    n = len(labels)
    D = [[0.0] * n for _ in range(n)]
    Jmat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            inter, na, nb = jaccard(sketches[i], sketches[j])
            J = inter / SKETCH
            d = mash_distance(J)
            D[i][j] = D[j][i] = d
            Jmat[i][j] = Jmat[j][i] = J

    # write distance matrix
    with open(os.path.join(OUTDIR, 'distance_matrix.tsv'), 'w') as fh:
        fh.write("Taxon\t" + "\t".join(labels) + "\n")
        for i in range(n):
            fh.write(labels[i] + "\t" + "\t".join(f"{D[i][j]:.4f}" for j in range(n)) + "\n")

    # NJ tree
    print("Neighbor-Joining ...")
    root = neighbor_joining(D, labels)
    rooted = midpoint_root(root)        # neutral midpoint root for display
    write_newick(rooted, labels, os.path.join(OUTDIR, 'kosa_tree.nwk'))

    # query index
    qidx = None
    for i, lab in enumerate(labels):
        if 'CCTCC M2018092' in lab or 'M2018092' in taxa[i][0]:
            qidx = i
            break
    if qidx is None:
        for i, lab in enumerate(labels):
            if 'CCTCC' in lab:
                qidx = i; break
    query_label = labels[qidx] if qidx is not None else None
    print(f"Query index: {qidx} -> {query_label}")

    # nearest neighbours of query
    if qidx is not None:
        neighbors = []
        for j in range(n):
            if j == qidx:
                continue
            ani = max(0.0, 1.0 - D[qidx][j])
            neighbors.append((labels[j], D[qidx][j], Jmat[qidx][j], ani))
        neighbors.sort(key=lambda x: x[1])
        with open(os.path.join(OUTDIR, 'nearest_neighbors.tsv'), 'w') as fh:
            fh.write("Rank\tNeighbor\tMash_distance\tJaccard\tApprox_ANI\n")
            for r, (lab, d, J, ani) in enumerate(neighbors, 1):
                fh.write(f"{r}\t{lab}\t{d:.4f}\t{J:.4f}\t{ani:.4f}\n")
        print("\nTop 10 nearest neighbours of CCTCC M2018092:")
        for r, (lab, d, J, ani) in enumerate(neighbors[:10], 1):
            print(f"  {r:2d}. {lab:35s} d={d:.4f}  ANI~{ani:.4f}")

    # draw
    print("Drawing tree ...")
    draw_tree(rooted, labels, query_label, os.path.join(OUTDIR, 'kosa_tree2.png'))
    print("Done. Outputs in", OUTDIR)

if __name__ == '__main__':
    main()
