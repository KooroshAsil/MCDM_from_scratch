import numpy as np
import openpyxl
from fractions import Fraction
from collections import deque
from collections import namedtuple
import os
import io
import json
import pprint
from contextlib import redirect_stdout




Node = namedtuple("Node", ["index", "name", "cluster"])
PCM  = namedtuple("PCM",  ["parent", "target_cluster", "child_names", "matrix"])


def print_full_matrix(M, col_labels, row_labels=None, title=None, fmt="{:.4f}"):
    """Print title, then '\\n' + aligned column labels over a full-width matrix."""
    arr = np.asarray(M)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_rows, n_cols = arr.shape

    if row_labels is None:
        row_labels = [str(i) for i in range(n_rows)]

    cell_strs = [
        [fmt.format(arr[i, j]) for j in range(n_cols)]
        for i in range(n_rows)
    ]

    row_w = max(len(str(r)) for r in row_labels) + 2
    col_widths = [
        max(
            len(str(col_labels[j])),
            max((len(cell_strs[i][j]) for i in range(n_rows)), default=1),
        ) + 2
        for j in range(n_cols)
    ]

    full_width = max(row_w + sum(col_widths) + 16, 1000)
    prev_opts = np.get_printoptions()
    np.set_printoptions(
        linewidth=full_width,
        threshold=np.inf,
        suppress=True,
    )

    try:
        if title:
            print(title)
            print()

        # Newline before printing column names aligned above their columns
        header_line = "\n" + " " * row_w + "".join(
            f"{str(col_labels[j]):>{col_widths[j]}}" for j in range(n_cols)
        )
        print(header_line)

        for i in range(n_rows):
            prefix = f"{str(row_labels[i]):<{row_w}}"
            vals = "".join(
                f"{cell_strs[i][j]:>{col_widths[j]}}" for j in range(n_cols)
            )
            print(prefix + vals)
    finally:
        np.set_printoptions(**prev_opts)


def print_matrix(M, row_labels, title=None, col_labels=None, fmt="{:.4f}"):
    """Print a matrix with aligned column headers on a new line and no line-wrap cutoff."""
    if col_labels is None:
        col_labels = row_labels
    print_full_matrix(M, col_labels=col_labels, row_labels=row_labels, title=title, fmt=fmt)


def print_cluster_matrix(M, names, title=None, fmt="{:.4f}"):
    """Print an m x m cluster-indexed matrix with aligned column headers on a new line."""
    print_full_matrix(M, col_labels=names, row_labels=names, title=title, fmt=fmt)


def print_vector(v, labels, title=None):
    """Print a 1D vector with labels."""
    if title:
        print(title)
        print()
    for label, val in zip(labels, v):
        print(f"  {label:<20} {val:.6f}")


def print_pcm_results(pcm_results):
    """Print every PCM result one row per PCM plus its eigenvector."""
    for (parent, target), res in pcm_results.items():
        print(f"parent = {parent}   target = {target}")
        print(f"  children = {res['child_names']}")
        print(f"  k        = {len(res['child_names'])}")
        lam = res["lambda_max"]
        print(f"  lambda   = {lam:.6f}" if lam is not None else "  lambda   = None")
        cr = res["cr"]
        print(f"  CR       = {cr:.6f}" if cr is not None else "  CR       = None")
        print(f"  consistent = {res['is_consistent']}")
        print("  w        = " + "  ".join(f"{w:.6f}" for w in res["w"]))
        print()


def print_priorities(priorities):
    print("Global priorities (total pie)")
    for name, val in priorities["global"].items():
        print(f"  {name:<20} {float(val):.6f}")
    print()

    for c, info in priorities["by_cluster"].items():
        print(f"Cluster '{c}' priorities (normalized)")
        for name, val in info["norm"].items():
            print(f"  {name:<20} {float(val):.6f}")
        print()


def print_ranking(ranking):
    for cluster_name, items in ranking.items():
        print(f"Cluster '{cluster_name}' ranking:")
        for rank, (name, val) in enumerate(items, 1):
            print(f"  {rank}. {name:<20} {float(val):.6f}")
        print()
        
        
def print_anp_process(results):
    """Print every variable computed by anp(...), separated by rules."""
    data = results["data"]
    nodes = data["nodes"]
    names = data["clusters_list"]
    node_names = [n.name for n in nodes]

    print("=" * 80)
    print("ANP — " + os.path.basename(results["filename"]))
    print("=" * 80)
    print()

    print(f"convention = {results['convention']}")
    print("-" * 80)

    print(f"N (node count) = {data['N']}")
    print("-" * 80)

    print("clusters_list")
    for c in names:
        print(f"  {c}")
    print("-" * 80)

    print("nodes (index, name, cluster)")
    for node in nodes:
        print(f"  {node.index:<4} {node.name:<20} {node.cluster}")
    print("-" * 80)

    print("cluster_members")
    for c in names:
        print(f"  {c:<16} {data['cluster_members'][c]}")
    print("-" * 80)

    print_cluster_matrix(data["cluster_matrix"], names,
                         title="cluster_matrix C (row = target, col = parent)")
    print("-" * 80)

    print_cluster_matrix(data["B"], names,
                         title="block influence matrix B",
                         fmt="{:.0f}")
    print("-" * 80)

    print_matrix(data["R"], node_names,
                 title="relation matrix R (1 if child row influences parent col)",
                 col_labels=node_names,
                 fmt="{:.0f}")
    print("-" * 80)

    print("pcm_results")
    print()
    print_pcm_results(results["pcm_results"])
    print("-" * 80)

    print(f"max_CR = {results['max_CR']}")
    print("-" * 80)

    print_matrix(results["U"], node_names,
                 title="unweighted supermatrix U")
    print("-" * 80)

    print_matrix(results["W"], node_names,
                 title="weighted supermatrix W")
    print("-" * 80)

    print(f"column stochastic = {results['stochastic_ok']}")
    print(f"max |colsum - 1|  = {results['stochastic_dev']:.2e}")
    print("-" * 80)

    print(f"period = {results['period']}")
    print(f"k_used = {results['k_used']}")
    print()
    print_matrix(results["W_bar"], node_names,
                 title="limit supermatrix W_bar")
    print("-" * 80)

    print_vector(results["priorities"]["g"], node_names,
                 title="global priority vector g")
    print("-" * 80)

    print_priorities(results["priorities"])
    print("-" * 80)

    print("ranking")
    print_ranking(results["ranking"])
    print("=" * 80)


def print_anp_engine_report(results):
    """Print the Q4-style report from anp_engine(...), separated by rules."""
    data = results["data"]
    nodes = data["nodes"]
    names = data["clusters_list"]
    node_names = [n.name for n in nodes]

    print("=" * 80)
    print("ANP ENGINE — " + os.path.basename(results["filename"]))
    print("=" * 80)
    print(f"convention = {results['convention']}")
    print(f"nodes = {data['N']}")
    print("-" * 80)

    print("Phase 1 — Network")
    print()
    print_cluster_matrix(data["cluster_matrix"], names,
                         title="cluster_matrix C (row = target, col = parent)")
    print()
    print_cluster_matrix(data["B"], names,
                         title="block influence matrix B",
                         fmt="{:.0f}")
    print()

    print("-" * 80)

    print("Phase 2 — Local priorities and consistency")
    print()
    print(f"  {'parent':<14} {'target':<16} {'k':>2}  {'lambda':>10}  {'CR':>10}  status")
    print("  " + "-" * 66)
    for (parent, target), res in results["pcm_results"].items():
        k = len(res["child_names"])
        lam = res["lambda_max"]
        cr = res["cr"]
        lam_str = f"{lam:>10.4f}" if lam is not None else "       N/A"
        if cr is None:
            cr_str = "       N/A"
            status = "undefined"
        else:
            cr_str = f"{cr:>10.4f}"
            status = "ok" if res["is_consistent"] else ("warn" if cr < 0.2 else "FAIL")
        print(f"  {parent:<14} {target:<16} {k:>2}  {lam_str}  {cr_str}  {status}")
    print()
    print(f"max CR = {results['max_CR']}")
    print()
    print("local priority vectors")
    for (parent, target), res in results["pcm_results"].items():
        vec = "  ".join(f"{w:.4f}" for w in res["w"])
        print(f"  ({parent} -> {target}): {vec}")
    print("-" * 80)

    print("Phase 3 — Supermatrices")
    print()
    print_matrix(results["U"], node_names,
                 title="unweighted supermatrix U")
    print()
    print_matrix(results["W"], node_names,
                 title="weighted supermatrix W")
    print()
    print(f"column stochastic = {results['stochastic_ok']}")
    print(f"max |colsum - 1|  = {results['stochastic_dev']:.2e}")
    print("-" * 80)

    print("Phase 4 — Limit supermatrix")
    print()
    print(f"period = {results['period']}")
    print(f"iterations = {results['k_used']}")
    print()
    print_matrix(results["W_bar"], node_names,
                 title="limit supermatrix W_bar")
    print("-" * 80)

    print("Phase 5 — Final priorities")
    print()
    print("global priority vector g")
    for name, val in zip(node_names, results["priorities"]["g"]):
        print(f"  {name:<20} {val:.6f}")
    print()
    print("alternative priorities (raw)")
    for name, val in results["priorities"]["alt_raw"].items():
        print(f"  {name:<20} {val:.6f}")
    print()
    print("alternative priorities (normalized)")
    for name, val in results["priorities"]["alt_norm"].items():
        print(f"  {name:<20} {val:.6f}")
    print()
    print("ranking")
    print_ranking(results["ranking"])
    print()
    print("criteria priorities (raw)")
    for name, val in results["priorities"]["crit_raw"].items():
        print(f"  {name:<20} {val:.6f}")
    print("=" * 80)
    
def print_anp_engine_report(results):
    """Print a clean, sectioned report from anp_engine(...), matching print_anp_process."""
    data = results["data"]
    nodes = data["nodes"]
    names = data["clusters_list"]
    node_names = [n.name for n in nodes]

    print("=" * 80)
    print("ANP ENGINE — " + os.path.basename(results["filename"]))
    print("=" * 80)
    print()

    print(f"convention     = {results['convention']}")
    print(f"clusters       = {', '.join(names)}")
    print(f"N (node count) = {data['N']}")
    print("-" * 80)

    print("Phase 1 — Network")
    print()

    print_cluster_matrix(data["cluster_matrix"], names,
                         title="cluster_matrix C (row = target, col = parent)")
    print()
    print_cluster_matrix(data["B"], names,
                         title="block influence matrix B",
                         fmt="{:.0f}")
    print()
    print("-" * 80)

    print("Phase 2 — Local priorities and consistency")
    print()
    print(f"  {'parent':<14} {'target':<16} {'k':>2}  {'lambda':>10}  {'CR':>10}  status")
    print("  " + "-" * 66)
    for (parent, target), res in results["pcm_results"].items():
        k = len(res["child_names"])
        lam = res["lambda_max"]
        cr = res["cr"]
        lam_str = f"{lam:>10.6f}" if lam is not None else "       N/A"
        if cr is None:
            cr_str = "       N/A"
            status = "undefined"
        else:
            cr_str = f"{cr:>10.6f}"
            status = "ok" if res["is_consistent"] else ("warn" if cr < 0.2 else "FAIL")
        print(f"  {parent:<14} {target:<16} {k:>2}  {lam_str}  {cr_str}  {status}")
    print()
    print(f"max_CR = {results['max_CR']:.6f}")
    print()
    print("local priority vectors")
    for (parent, target), res in results["pcm_results"].items():
        vec = "  ".join(f"{w:.6f}" for w in res["w"])
        print(f"  ({parent} -> {target}): {vec}")
    print("-" * 80)

    print("Phase 3 — Supermatrices")
    print()
    print_matrix(results["U"], node_names,
                 title="unweighted supermatrix U")
    print()
    print_matrix(results["W"], node_names,
                 title="weighted supermatrix W")
    print()
    print(f"column stochastic = {results['stochastic_ok']}")
    print(f"max |colsum - 1|  = {results['stochastic_dev']:.2e}")
    print("-" * 80)

    print("Phase 4 — Limit supermatrix")
    print()
    print(f"period     = {results['period']}")
    print(f"iterations = {results['k_used']}")
    print()
    print_matrix(results["W_bar"], node_names,
                 title="limit supermatrix W_bar")
    print("-" * 80)

    print("Phase 5 — Final priorities")
    print()
    print_vector(results["priorities"]["g"], node_names,
                 title="global priority vector g")
    print()
    print_priorities(results["priorities"])
    print()
    print("ranking")
    print_ranking(results["ranking"])
    print("=" * 80)
    

def parse_number(v):
    """turns a cell value into float. handles int, float, and things like '1/3'."""
    if v is None:
        raise ValueError("empty cell where a number was expected")
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        raise ValueError("blank cell")
    if "/" in s:
        return float(Fraction(s))
    return float(s)


def is_blank(row):
    """true when every cell in the row is empty or whitespace."""
    if row is None:
        return True
    return all(c is None or str(c).strip() == "" for c in row)


def read_cluster_matrix(ws, clusters_list):
    """reads ClusterMatrix. missing cells -> 0, missing cluster rows/cols -> 0."""
    all_rows = list(ws.iter_rows(values_only=True))
    start = 0
    while start < len(all_rows) and is_blank(all_rows[start]):
        start += 1
    rows = all_rows[start:]
    header = rows[0]
    parent_cols = [(j, str(header[j]).strip()) for j in range(1, len(header))
                   if header[j] is not None]

    raw = {}
    for r in rows[1:]:
        if r is None or r[0] is None or str(r[0]).strip() == "":
            continue
        t = str(r[0]).strip()
        for j, p in parent_cols:
            v = r[j] if j < len(r) else None
            raw[(t, p)] = 0.0 if v is None else parse_number(v)

    known = set(clusters_list)
    for (t, p) in raw:
        assert t in known, f"ClusterMatrix has cluster '{t}' not in Nodes sheet"
        assert p in known, f"ClusterMatrix has cluster '{p}' not in Nodes sheet"

    m = len(clusters_list)
    C = np.zeros((m, m), dtype=float)
    for i, t in enumerate(clusters_list):
        for j, p in enumerate(clusters_list):
            if (t, p) in raw:
                C[i, j] = raw[(t, p)]
    return C


def read_pcms(ws, node_by_name, cluster_members):
    """reads every PCM block. returns list of PCM namedtuples."""
    rows = list(ws.iter_rows(values_only=True))
    pcms, seen = [], set()
    i = 0
    while i < len(rows):
        row = rows[i]
        if is_blank(row):
            i += 1
            continue
        labels = [str(x).strip().lower() if x is not None else "" for x in row]
        if labels[0] != "parent":
            i += 1
            continue

        assert "targetcluster" in labels, f"metadata row missing 'TargetCluster': {row}"
        assert "size" in labels, f"metadata row missing 'Size': {row}"

        parent         = str(row[labels.index("parent") + 1]).strip()
        target_cluster = str(row[labels.index("targetcluster") + 1]).strip()
        k              = int(float(row[labels.index("size") + 1]))

        i += 1
        while i < len(rows) and is_blank(rows[i]):
            i += 1
        header_row  = rows[i]
        child_names = [str(header_row[j]).strip() for j in range(1, 1 + k)]

        i += 1
        mat = np.zeros((k, k), dtype=float)
        for r in range(k):
            while i < len(rows) and is_blank(rows[i]):
                i += 1
            mrow = rows[i]
            for c in range(k):
                mat[r, c] = parse_number(mrow[1 + c])
            i += 1

        assert parent in node_by_name, f"parent '{parent}' not in Nodes sheet"
        strict_cluster = target_cluster in cluster_members
        for cn in child_names:
            assert cn in node_by_name, f"child '{cn}' not in Nodes sheet"
            if strict_cluster:
                assert node_by_name[cn].cluster == target_cluster, \
                    f"child '{cn}' does not belong to cluster '{target_cluster}'"
        assert np.allclose(mat, 1.0 / mat.T), \
            f"PCM ({parent}, {target_cluster}) is not reciprocal"
        assert np.allclose(np.diag(mat), 1.0), \
            f"PCM ({parent}, {target_cluster}) diagonal not 1"

        key = (parent, target_cluster)
        assert key not in seen, f"duplicate PCM for {key}"
        seen.add(key)
        pcms.append(PCM(parent, target_cluster, child_names, mat))

    return pcms


def compute_R_B(nodes, cluster_codes, pcms):
    """binary support of U (R) and of the cluster-block view (B)."""
    n = len(nodes)
    pos = {node.name: i for i, node in enumerate(nodes)}
    R = np.zeros((n, n), dtype=int)
    for pcm in pcms:
        j = pos[pcm.parent]
        for cn in pcm.child_names:
            R[pos[cn], j] = 1
    m = len(cluster_codes)
    B = np.zeros((m, m), dtype=int)
    for i, ni in enumerate(nodes):
        for j, nj in enumerate(nodes):
            if R[i, j] == 1:
                B[cluster_codes[ni.cluster], cluster_codes[nj.cluster]] = 1
    return R, B



def read_excel_anp(path):
    """reads the ANP workbook and gives back all the variables the engine needs.
    cluster_matrix comes back as an m x m array indexed by clusters_list on both
    axes, so C[i, j] is the weight of clusters_list[i] under clusters_list[j].
    every PCM lives in the returned list as a PCM namedtuple."""
    wb = openpyxl.load_workbook(path, data_only=True)

    ws = wb["Nodes"]
    nodes = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row is None or row[0] is None:
            continue
        idx_raw, name, cluster = row[0], row[1], row[2]
        if name is None or cluster is None:
            continue
        nodes.append(Node(index=int(float(idx_raw)),
                          name=str(name).strip(),
                          cluster=str(cluster).strip()))

    node_names    = [n.name for n in nodes]
    node_by_name  = {n.name: n for n in nodes}
    node_by_index = {n.index: n for n in nodes}

    clusters_list = []
    for n in nodes:
        if n.cluster not in clusters_list:
            clusters_list.append(n.cluster)
    cluster_members = {c: [n.name for n in nodes if n.cluster == c]
                       for c in clusters_list}
    cluster_codes   = {c: i for i, c in enumerate(clusters_list)}

    C = read_cluster_matrix(wb["ClusterMatrix"], clusters_list)
    pcms = read_pcms(wb["PCMs"], node_by_name, cluster_members)
    R, B = compute_R_B(nodes, cluster_codes, pcms)
    N = len(nodes)

    return dict(
        nodes            = nodes,
        nodes_list       = node_names,
        node_by_name     = node_by_name,
        nodes_by_code    = node_by_index,
        clusters_list    = clusters_list,
        cluster_codes    = cluster_codes,
        cluster_members  = cluster_members,
        cluster_matrix   = C,
        pcms             = pcms,
        R                = R,
        B                = B,
        N                = N,
    )
    


def compute_weights(matrix, method="LambdaMax"):
    """
    Compute priority weights from a square pairwise-comparison matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Square reciprocal comparison matrix of shape (n, n).
    method : {"LambdaMax", "GeometricMean"}, default="LambdaMax"
        "LambdaMax"     -> principal eigenvector of the matrix.
        "GeometricMean" -> row geometric means, normalized implicitly later.

    Returns
    -------
    np.ndarray
        Un-normalized priority vector of shape (n,).
    """
    n, m = matrix.shape

    if method == "LambdaMax":
        eigenvalues, eigenvectors = np.linalg.eig(matrix)
        eigenvalues_reals = eigenvalues.real
        eigenvector_reals = eigenvectors.real
        idx = np.argmax(eigenvalues_reals)
        weights = np.abs(eigenvector_reals[:, idx])

    elif method == "GeometricMean":
        if m > 5:  # avoid overflow-underflow
            weights = np.exp(np.mean(np.log(matrix), axis=1))
        else:
            weights = np.prod(matrix, axis=1) ** (1.0 / n)

    else:
        raise ValueError(f"unknown method: {method}")

    return weights


def normalize_weights(weights):
    """Divide a priority vector by its sum so the entries add up to 1."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    return weights



def consistency_check(matrix, label=None, printing=False):
    """Evaluate Saaty-style consistency of one ANP pairwise comparison matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Reciprocal comparison matrix of shape (k, k), k is the PCM size.
    label : tuple or str or None, default=None
        Optional context used only when printing, typically the
        (parent, target_cluster) key of the PCM in the ANP workbook.
    printing : bool, default=False
        Print lambda_max, RI, CI and CR diagnostics.

    Returns
    -------
    tuple
        (lambda_max, ri, ci, cr, is_consistent)

        lambda_max : float   Largest real eigenvalue (k for k <= 2).
        ri         : float   Random Index for size k.
        ci         : float   Consistency Index = (lambda_max - k) / (k - 1).
        cr         : float   Consistency Ratio = ci / ri.
        is_consistent : bool True when CR <= 0.1, or k <= 2.

        Returns (None, None, None, None, False) when k is not in the RI table.

    Notes
    -----
    CR <= 0.1         : acceptable.
    0.1 < CR < 0.2    : borderline, use with caution.
    CR >= 0.2         : revision recommended.
    """
    matrix = np.asarray(matrix, dtype=float)
    k = matrix.shape[0]
    assert matrix.shape == (k, k), f"matrix is not square: {matrix.shape}"
    assert np.allclose(matrix, 1.0 / matrix.T), "matrix is not reciprocal"

    random_indexes = {
        3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24,
        7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
        11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57,
        15: 1.59, 16: 1.60, 17: 1.61, 18: 1.62,
        19: 1.63, 20: 1.64, 21: 1.65, 22: 1.64,
    }
    tag = f" [{label}]" if label is not None else ""

    if k <= 2:
        if printing:
            print(f"k={k}{tag}: always consistent, CR = 0.")
        return float(k), 0.0, 0.0, 0.0, True

    if k not in random_indexes:
        if printing:
            print(f"k={k}{tag}: outside RI table, CR undefined.")
        return None, None, None, None, False

    eigenvalues, _ = np.linalg.eig(matrix)
    lambda_max = float(np.max(eigenvalues.real))
    ri = random_indexes[k]
    ci = max((lambda_max - k) / (k - 1), 0.0)
    cr = ci / ri

    if printing:
        print(f"k={k}{tag}: lambda_max={lambda_max:.6f} ri={ri:.2f} ci={ci:.6f} cr={cr:.6f}")

    if cr <= 0.1:
        is_consistent = True
        if printing:
            print(f"  CR={cr:.4f} <= 0.1, consistent.")
    elif cr < 0.2:
        is_consistent = False
        if printing:
            print(f"  0.1 < CR={cr:.4f} < 0.2, borderline, use with caution.")
    else:
        is_consistent = False
        if printing:
            print(f"  CR={cr:.4f} >= 0.2, extremely inconsistent, revise.")

    return lambda_max, ri, ci, cr, is_consistent


def analyze_pcm(pcm):
    """
    Analyze a single PCM (pairwise comparison matrix) record.

    Parameters
    ----------
    pcm : PCM
        One record from the Excel reader: a namedtuple with fields
        parent (str), target_cluster (str), child_names (list[str]),
        and matrix (np.ndarray of shape (k, k)). The matrix is the
        raw Saaty comparison of the k children; parent is the element
        the comparison is "with respect to".

    Returns
    -------
    dict
        parent         : str            the PCM's parent element name
        target_cluster : str            cluster label from the workbook
                                        (may be "Mixed" when children span
                                        multiple clusters)
        child_names    : list[str]      names of the compared elements,
                                        in the same order as w
        w              : np.ndarray     normalized local priority vector
                                        over child_names, shape (k,),
                                        entries sum to 1
        lambda_max     : float or None  largest real eigenvalue of matrix
        ri             : float or None  Saaty random index for size k
        ci             : float or None  consistency index
        cr             : float or None  consistency ratio
        is_consistent     : bool           True iff CR <= 0.1, or k <= 2

    """
    matrix = pcm.matrix 
    w = normalize_weights(compute_weights(matrix))
    lambda_max, ri, ci, cr, is_consistent = consistency_check(matrix, label=(pcm.parent, pcm.target_cluster))
    return {
        "parent":pcm.parent, "target_cluster": pcm.target_cluster, "child_names": pcm.child_names,
        "w": w, "lambda_max":lambda_max, "ri":ri, "ci":ci, "cr":cr, "is_consistent":is_consistent
    }
    
 
def analyze_all_pcms(pcms):
    """
    Run analyze_pcm on every PCM record in the workbook.

    Parameters
    ----------
    pcms : list[PCM]
        List of PCM namedtuples produced by read_excel_anp. Each entry
        carries parent, target_cluster, child_names and matrix.

    Returns
    -------
    dict
        Keys are (parent, target_cluster) tuples, one per PCM. Each value
        is the dict returned by analyze_pcm for that PCM, containing
        parent, target_cluster, child_names, w, lambda_max, ri, ci, cr
        and is_consistent.

    Notes
    -----
    The (parent, target_cluster) key mirrors the keying used in
    pcm_matrices and pcm_children, so results can be looked up
    directly with the same tuple from the reader.
    """
    results = {}
    for pcm in pcms:
        key = (pcm.parent, pcm.target_cluster)
        assert key not in results, f"duplicate PCM for {key}"
        results[key] = analyze_pcm(pcm)
    return results    


def report_consistency(pcm_results):
    """
    Print a compact consistency summary for all PCMs and return the largest CR.

    Parameters
    ----------
    pcm_results : dict
        Mapping (parent, target_cluster) -> analyze_pcm result dict.
        Each value must contain parent, target_cluster, cr and is_consistent.

    Returns
    -------
    float or None
        Largest finite CR found across all PCMs. None if every PCM has
        an undefined CR (i.e. k outside the RI table).

    Notes
    -----
    Prints one row per PCM. Rows with CR >= 0.10 are marked FAIL,
    rows with CR undefined are marked N/A, the rest are marked ok.
    """
    print(f"{'parent':<14} {'target':<14} {'CR':>8}  verdict")
    print("-" * 50)

    max_cr = None
    for key, res in pcm_results.items():
        parent, target = key
        cr = res["cr"]
        if cr is None:
            verdict = "N/A"
            cr_str = "  --   "
        else:
            if max_cr is None or cr > max_cr:
                max_cr = cr
            cr_str = f"{cr:8.4f}"
            if cr >= 0.10:
                verdict = "FAIL"
            elif cr >= 0.08:
                verdict = "warn"
            else:
                verdict = "ok"
        print(f"{parent:<14} {target:<14} {cr_str}  {verdict}")

    print("-" * 50)
    if max_cr is None:
        print("max CR: undefined (all k outside RI table)")
    elif max_cr >= 0.10:
        print(f"max CR = {max_cr:.4f}  --  some PCMs exceed 0.10")
    else:
        print(f"max CR = {max_cr:.4f}  --  all acceptable")

    return max_cr

def report_consistencies(pcm_results, threshold=0.1):
    """Print an appealing consistency summary and flag PCMs with CR > threshold."""
    items = list(pcm_results.items())
    flagged = [
        (parent, target, res)
        for (parent, target), res in items
        if res.get("cr") is not None and res["cr"] > threshold
    ]
    undefined = [
        (parent, target, res)
        for (parent, target), res in items
        if res.get("cr") is None
    ]
    valid_crs = [res["cr"] for _, res in items if res.get("cr") is not None]
    max_cr = max(valid_crs) if valid_crs else None

    print("=" * 72)
    print(f"CONSISTENCY SUMMARY REPORT (Flag threshold: CR > {threshold:.2f})")
    print("=" * 72)
    print(f"  Total PCMs evaluated : {len(items)}")
    print(f"  Flagged (CR > {threshold:.2f})  : {len(flagged)}")
    print(f"  Undefined CR (N/A)   : {len(undefined)}")
    print(f"  Highest CR           : {max_cr:.6f}" if max_cr is not None else "  Highest CR           : N/A")
    print("-" * 72)
    print(f"  {'Parent':<14} {'Target':<16} {'k':>3}  {'lambda_max':>10}  {'CR':>10}  Status")
    print("-" * 72)

    for (parent, target), res in items:
        k = len(res.get("child_names", []))
        lam = res.get("lambda_max")
        cr = res.get("cr")
        lam_str = f"{lam:>10.6f}" if lam is not None else f"{'N/A':>10}"
        if cr is None:
            cr_str = f"{'N/A':>10}"
            status = "N/A"
        elif cr > threshold:
            cr_str = f"{cr:>10.6f}"
            status = "FLAGGED (>0.1)"
        else:
            cr_str = f"{cr:>10.6f}"
            status = "OK"
        print(f"  {parent:<14} {target:<16} {k:>3}  {lam_str}  {cr_str}  {status}")

    print("-" * 72)
    if flagged:
        print(f"  [!] ATTENTION — {len(flagged)} matrix/matrices exceeded CR > {threshold:.2f}:")
        for parent, target, res in flagged:
            print(f"      * ({parent} -> {target}): CR = {res['cr']:.6f}, CI = {res['ci']:.6f}, lambda_max = {res['lambda_max']:.6f}")
    else:
        print(f"  [OK] No matrices exceeded CR > {threshold:.2f}.")
    print("=" * 72)

    return flagged, max_cr


def assemble_unweighted(pcm_results, nodes, node_by_name):
    """
    Build the unweighted supermatrix U from the analyzed PCM results.

    Parameters
    ----------
    pcm_results : dict
        Mapping (parent, target_cluster) -> analyze_pcm result dict,
        as returned by analyze_all_pcms. Each value must contain
        parent, child_names and w.
    nodes : list[Node]
        Node records from the workbook, in the reader's index order.
        Row and column positions of U follow this order.
    node_by_name : dict
        Mapping name -> Node, kept in the signature for symmetry with
        the rest of the pipeline; U placement uses position in nodes.

    Returns
    -------
    np.ndarray
        Square N x N matrix, N = len(nodes). Entry U[i, j] holds the
        local priority of element i (row) under parent element j
        (column). Columns are not guaranteed to sum to 1 here because a
        single column can carry more than one eigenvector (a dependency
        vector in the criteria rows plus an evaluation vector in the
        alternatives rows); block normalization and cluster scaling in
        Phase 3 turn U into a column-stochastic W.
    """
    N = len(nodes)
    U = np.zeros((N, N))
    pos = {node.name: i for i, node in enumerate(nodes)}
    for res in pcm_results.values():
        col = pos[res["parent"]]
        for child, weight in zip(res["child_names"], res["w"]):
            row = pos[child]
            U[row, col] = weight
    return U

def cluster_row_indices(nodes, cluster_members):
    """name -> array of row positions, one array per cluster."""
    pos = {n.name: i for i, n in enumerate(nodes)}
    return {c: np.array([pos[nm] for nm in members], dtype=int)
            for c, members in cluster_members.items()}
    

def block_normalize(U, nodes, clusters_list):
    """For every column j and every source cluster I, rescale the block slice
    U[rows(I), j] so its nonzero entries sum to 1."""
    U_norm = U.astype(float, copy=True)
    n, m = U_norm.shape

    cluster_rows = {
        c: [pos for pos, node in enumerate(nodes) if node.cluster == c]
        for c in clusters_list
    }

    for j in range(m):
        for c in clusters_list:
            rows = cluster_rows[c]
            s = float(np.sum(U_norm[rows, j]))
            if s != 0.0:
                U_norm[rows, j] = U_norm[rows, j] / s

    return U_norm


def weighted_supermatrix_classic(U, cluster_matrix, nodes, clusters_list):
    """
    Textbook weighting: W_bar_ij = c_ij * U_ij, then column-normalize.

    Parameters
    ----------
    U : np.ndarray
        Unweighted supermatrix, shape (N, N).
    cluster_matrix : np.ndarray
        m x m array, C[I, J] is the weight of source cluster I under
        parent cluster J. Rows and columns indexed by clusters_list.
    nodes : list[Node]
        Node records in sheet order.
    clusters_list : list[str]
        Cluster names, in the same order as cluster_matrix rows/cols.

    Returns
    -------
    np.ndarray
        Weighted supermatrix, shape (N, N). Every non-zero column
        sums to 1.

    Notes
    -----
    Raw c_ij is applied per block; the entire column is then divided
    by its sum. This is the convention in the ANP notes (Section 9.4)
    and the Saaty / Super Decisions baseline. On q4 multi-cluster
    columns the raw eigenvector split is preserved; the residual from
    that split is absorbed by the column normalization.
    """
    W = np.zeros_like(U, dtype=float)
    N = U.shape[0]
    cluster_rows = {
        c: [pos for pos, node in enumerate(nodes) if node.cluster == c]
        for c in clusters_list
    }
    cluster_pos = {c: k for k, c in enumerate(clusters_list)}

    for j in range(N):
        J_idx = cluster_pos[nodes[j].cluster]
        for I in clusters_list:
            rows = cluster_rows[I]
            W[rows, j] = cluster_matrix[cluster_pos[I], J_idx] * U[rows, j]

    for j in range(N):
        s = W[:, j].sum()
        if s > 0:
            W[:, j] = W[:, j] / s

    return W


def weighted_supermatrix_active(U, cluster_matrix, nodes, clusters_list):
    """
    Active-cluster weighting: block-normalize, renormalize active c_ij,
    then scale each slice by its renormalized weight.

    Parameters
    ----------
    U : np.ndarray
        Unweighted supermatrix, shape (N, N).
    cluster_matrix : np.ndarray
        m x m array, C[I, J] is the weight of source cluster I under
        parent cluster J.
    nodes : list[Node]
        Node records in sheet order.
    clusters_list : list[str]
        Cluster names, in the same order as cluster_matrix rows/cols.

    Returns
    -------
    np.ndarray
        Weighted supermatrix, shape (N, N). Every non-zero column
        sums to 1 by construction, without an extra normalize pass.

    Notes
    -----
    Follows Q4 Part 2(3). For each column j with parent cluster J:
    block-normalize every active slice so it sums to 1, renormalize
    the active C[I, J] values so they sum to 1, then scale each
    slice by its renormalized weight. Block-normalizing first makes
    c_ij the sole determinant of cluster influence; it is the
    convention Super Decisions uses for the cluster matrix in Q3.
    """
    U_norm = block_normalize(U, nodes, clusters_list)
    W = np.zeros_like(U_norm, dtype=float)
    N = U_norm.shape[0]
    cluster_rows = {
        c: [pos for pos, node in enumerate(nodes) if node.cluster == c]
        for c in clusters_list
    }
    cluster_pos = {c: k for k, c in enumerate(clusters_list)}

    for j in range(N):
        J_idx = cluster_pos[nodes[j].cluster]

        active = [I for I in clusters_list
                  if np.any(U_norm[cluster_rows[I], j] != 0.0)]
        if not active:
            continue

        raw = np.array([cluster_matrix[cluster_pos[I], J_idx] for I in active])
        assert raw.sum() > 0.0, \
            f"column {j} ({nodes[j].name}): active clusters have zero total weight"
        w_active = raw / raw.sum()

        for I, w_I in zip(active, w_active):
            rows = cluster_rows[I]
            W[rows, j] = w_I * U_norm[rows, j]

    return W


def build_weighted_supermatrix(U, cluster_matrix, nodes, clusters_list,
                               convention="classic"):
    """
    Dispatch to the requested weighted-supermatrix convention.

    Parameters
    ----------
    U : np.ndarray
        Unweighted supermatrix from assemble_unweighted.
    cluster_matrix : np.ndarray
        Cluster weight matrix from the reader.
    nodes : list[Node]
        Node records in sheet order.
    clusters_list : list[str]
        Cluster names in cluster_matrix order.
    convention : {"classic", "active"}, default="classic"
        "classic" -> raw c_ij then column-normalize (notes Section 9.4).
        "active"  -> block-normalize + active-cluster renormalize
                     (Q4 Part 2(3), Super Decisions style).

    Returns
    -------
    np.ndarray
        Weighted supermatrix, column-stochastic.
    """
    if convention == "classic":
        return weighted_supermatrix_classic(U, cluster_matrix, nodes, clusters_list)
    elif convention == "active":
        return weighted_supermatrix_active(U, cluster_matrix, nodes, clusters_list)
    else:
        raise ValueError(f"unknown convention: {convention!r}")
    

def verify_column_stochastic(W, tol=1e-10):
    """
    Check that every non-zero column of W sums to 1 within tol.

    Parameters
    ----------
    W : np.ndarray
        Square matrix to check, typically the weighted supermatrix.
    tol : float, default=1e-10
        Maximum allowed absolute deviation of any column sum from 1.

    Returns
    -------
    tuple
        (ok, max_dev)
        ok      : bool   True iff max deviation is below tol.
        max_dev : float  Largest |colsum - 1| over non-zero columns,
                         0.0 when every column is all-zero.
    """
    col_sums = W.sum(axis=0)
    nonzero = col_sums > 0
    if not np.any(nonzero):
        return True, 0.0
    max_dev = float(np.max(np.abs(col_sums[nonzero] - 1.0)))
    return max_dev < tol, max_dev


def power_iteration_cesaro(W, kmax=1000, aperiodic_tol=1e-9,
                           periodic_start=300, max_period=12):
    """
    Iterate W_k = W_{k-1} @ W and detect aperiodic or periodic convergence.

    Parameters
    ----------
    W : np.ndarray
        Column-stochastic weighted supermatrix, shape (N, N).
    kmax : int, default=1000
        Maximum number of iterations.
    aperiodic_tol : float, default=1e-9
        Element-wise tolerance for both the aperiodic and periodic checks.
    periodic_start : int, default=300
        Earliest iteration at which periodic candidates are tested. Waiting
        until this point lets transients decay below the tolerance.
    max_period : int, default=12
        Largest candidate period tested.

    Returns
    -------
    tuple
        (W_bar, period, k_used)
        W_bar  : np.ndarray  Converged or Cesaro-averaged matrix.
        period : int or None 1 for aperiodic convergence, p for a detected
                             period, None if kmax was reached without
                             convergence.
        k_used : int         Iteration at which convergence was detected,
                             or kmax on fallback.

    Notes
    -----
    Aperiodic check runs at every k >= 2. Periodic candidates p in
    2..max_period are tested smallest first once k >= periodic_start,
    and the Cesaro mean is taken over the last p iterates. History is
    bounded via a deque of length max_period + 2 so memory stays O(N^2)
    regardless of kmax.
    """
    W = np.asarray(W, dtype=float)
    history = deque([W.copy()], maxlen=max_period + 2)

    for k in range(2, kmax + 1):
        W_k = history[-1] @ W
        history.append(W_k)

        if np.max(np.abs(W_k - history[-2])) < aperiodic_tol:
            return W_k.copy(), 1, k

        if k >= periodic_start:
            for p in range(2, max_period + 1):
                if p >= len(history):
                    break
                if np.max(np.abs(W_k - history[-1 - p])) < aperiodic_tol:
                    W_bar = np.mean(list(history)[-p:], axis=0)
                    return W_bar, p, k

    return history[-1].copy(), None, kmax


def extract_priorities(W_bar, nodes, clusters_list):
    g = np.asarray(W_bar, dtype=float).mean(axis=1)
    by_cluster = {}
    for c in clusters_list:
        idxs = [i for i, n in enumerate(nodes) if n.cluster == c]
        names = [nodes[i].name for i in idxs]
        raw_vals = g[idxs]
        total = float(raw_vals.sum())
        norm_vals = raw_vals / total if total > 0 else raw_vals.copy()
        by_cluster[c] = {
            "names": names,
            "raw": dict(zip(names, raw_vals.tolist())),
            "norm": dict(zip(names, norm_vals.tolist())),
            "cluster_total": total,
        }
    return {
        "g": g,
        "node_names": [n.name for n in nodes],
        "global": dict(zip([n.name for n in nodes], g.tolist())),
        "by_cluster": by_cluster,
    }


def report_priorities(priorities):
    print("Global priorities (total pie):")
    for name, val in priorities["global"].items():
        print(f"  {name:<16} {val:.6f}")
    print()

    rankings = {}
    for c, info in priorities["by_cluster"].items():
        print(f"Cluster '{c}' priorities (raw):")
        for name, val in info["raw"].items():
            print(f"  {name:<16} {val:.6f}")
        print()

        print(f"Cluster '{c}' priorities (normalized within cluster):")
        for name, val in info["norm"].items():
            print(f"  {name:<16} {val:.6f}")
        print()

        ranked = sorted(info["norm"].items(), key=lambda kv: -kv[1])
        rankings[c] = ranked
        print(f"Cluster '{c}' ranking:")
        for rank, (name, val) in enumerate(ranked, 1):
            print(f"  {rank}. {name:<16} {val:.6f}")
        print()

    return rankings


def anp(filename, convention="classic", printing=True):
    """
    Run the full ANP pipeline on one workbook.

    Parameters
    ----------
    filename : str
        Path to the .xlsx workbook.
    convention : {"classic", "active"}, default="classic"
        Weighted-supermatrix convention. "classic" is raw c_ij applied
        per block then column-normalized (notes Section 9.4). "active"
        block-normalizes and renormalizes active cluster weights
        (Q4 Part 2(3), Super Decisions style).
    printing : bool, default=True
        When True, print a compact summary of the final values.
        Set to False to silently return the computed variables.

    Returns
    -------
    dict
        data            reader output
        pcm_results     per-PCM analysis, keyed by (parent, target_cluster)
        U               unweighted supermatrix
        W               weighted supermatrix
        W_bar           limit or Cesaro-averaged matrix
        period          detected period (1, p, or None)
        k_used          iteration at detection
        max_CR          largest CR across all PCMs (None if undefined)
        stochastic_ok   True iff every non-zero column of W sums to 1
        stochastic_dev  max |colsum - 1| over non-zero columns
        priorities      extract_priorities output
        ranking         dict of cluster_name -> sorted (node_name, norm_priority)
        convention      the convention used
        filename        the workbook that was read
    """
    data = read_excel_anp(filename)
    nodes = data["nodes"]
    clusters_list = data["clusters_list"]
    cluster_matrix = data["cluster_matrix"]

    pcm_results = {}
    for pcm in data["pcms"]:
        w = normalize_weights(compute_weights(pcm.matrix))
        lam, ri, ci, cr, ok = consistency_check(
            pcm.matrix, label=(pcm.parent, pcm.target_cluster))
        pcm_results[(pcm.parent, pcm.target_cluster)] = {
            "parent": pcm.parent,
            "target_cluster": pcm.target_cluster,
            "child_names": list(pcm.child_names),
            "w": w,
            "lambda_max": lam, "ri": ri, "ci": ci, "cr": cr,
            "is_consistent": ok,
        }

    max_cr = max((r["cr"] for r in pcm_results.values()
                  if r["cr"] is not None), default=None)
    if printing:
        report_consistencies(pcm_results, threshold=0.1)

    U = assemble_unweighted(pcm_results, nodes, data["node_by_name"])

    if convention == "classic":
        W = weighted_supermatrix_classic(U, cluster_matrix, nodes, clusters_list)
    elif convention == "active":
        W = weighted_supermatrix_active(U, cluster_matrix, nodes, clusters_list)
    else:
        raise ValueError(f"unknown convention: {convention!r}")

    stochastic_ok, stochastic_dev = verify_column_stochastic(W)
    W_bar, period, k_used = power_iteration_cesaro(W)

    priorities = extract_priorities(W_bar, nodes, clusters_list)
    ranking = {
        c: sorted(info["norm"].items(), key=lambda kv: -kv[1])
        for c, info in priorities["by_cluster"].items()
    }

    results = {
        "data": data,
        "pcm_results": pcm_results,
        "U": U, "W": W, "W_bar": W_bar,
        "period": period, "k_used": k_used,
        "max_CR": max_cr,
        "stochastic_ok": stochastic_ok,
        "stochastic_dev": stochastic_dev,
        "priorities": priorities,
        "ranking": ranking,
        "convention": convention,
        "filename": filename,
    }

    if printing:
        print_anp_process(results)

    return results


def anp_engine(filename, convention="active", printing=True):
    # Homework helper: this is the Q4 deliverable. Other users can ignore or delete it.
    """
    Full reporting run of the ANP pipeline, aimed at the Q4 write-up.

    Calls anp() with printing=False, then prints a sectioned report
    covering every phase of the problem outline. Returns the same dict
    as anp().

    Parameters
    ----------
    filename : str
        Path to the .xlsx workbook.
    convention : {"classic", "active"}, default="active"
        Weighted-supermatrix convention (Q4 asks for "active").
    printing : bool, default=True
        When True, print the full report. Set to False to return
        the computed variables without printing.

    Returns
    -------
    dict
        Same as anp().
    """
    results = anp(filename, convention=convention, printing=False)
    if printing:
        print_anp_engine_report(results)
    return results



def _serialize_for_text(obj):
    """Convert numpy arrays, tuples, namedtuples, and sets into clean Python structures."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "_asdict"):  # namedtuple (e.g., Node, PCM)
        return {k: _serialize_for_text(v) for k, v in obj._asdict().items()}
    if isinstance(obj, dict):
        return {str(k): _serialize_for_text(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_for_text(x) for x in obj]
    if isinstance(obj, set):
        return sorted(_serialize_for_text(x) for x in obj)
    return obj


def save_run_outputs(run_fn, run_label, output_dir="."):
    """
    Execute a single ANP run function, capture its printed output, and save:
      1) <run_label>_print_output.txt   -> exact printed console output
      2) <run_label>_variables.txt      -> stored result variables (readable + JSON-compatible)

    Parameters
    ----------
    run_fn : callable
        Zero-argument callable (e.g., lambda: anp_engine("./inputs/q2_cyclic.xlsx"))
        that executes the run and prints its report.
    run_label : str
        Base prefix for the two generated text files (e.g., "q2_cyclic").
    output_dir : str, default="."
        Directory where the text files are written.

    Returns
    -------
    tuple[dict, str, str]
        (results, print_txt_path, vars_txt_path)
    """
    os.makedirs(output_dir, exist_ok=True)
    buffer = io.StringIO()

    with redirect_stdout(buffer):
        results = run_fn()

    printed_text = buffer.getvalue()
    # Echo to actual terminal as well so live console behavior is preserved
    print(printed_text, end="")

    print_txt_path = os.path.join(output_dir, f"{run_label}_print_output.txt")
    vars_txt_path = os.path.join(output_dir, f"{run_label}_variables.txt")

    with open(print_txt_path, "w", encoding="utf-8") as f:
        f.write(printed_text)

    serializable_vars = _serialize_for_text(results)

    with open(vars_txt_path, "w", encoding="utf-8") as f:
        f.write(f"RUN LABEL : {run_label}\n")
        if isinstance(results, dict) and "filename" in results:
            f.write(f"SOURCE    : {results['filename']}\n")
        f.write("=" * 80 + "\n")
        f.write("READABLE SUMMARY OF STORED VARIABLES\n")
        f.write("=" * 80 + "\n\n")
        pprint.pprint(serializable_vars, stream=f, width=100, sort_dicts=False)
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("STRUCTURED JSON REPRESENTATION OF STORED VARIABLES\n")
        f.write("=" * 80 + "\n\n")
        json.dump(serializable_vars, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return results, print_txt_path, vars_txt_path




if __name__ == "__main__":
    results_q2, _, _ = save_run_outputs(
        lambda: anp_engine("./inputs/q2_cyclic.xlsx"),
        run_label="q2_cyclic",
        output_dir="./results",
    )
    results_q3, _, _ = save_run_outputs(
        lambda: anp_engine("./inputs/q3_manufacturing.xlsx"),
        run_label="q3_manufacturing",
        output_dir="./results",
    )