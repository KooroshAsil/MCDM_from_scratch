import os
import numpy as np
from q4_anp_engine import (
    anp,
    build_weighted_supermatrix,
    power_iteration_cesaro,
    normalize_weights,
    save_run_outputs,
)


def resolve_indices(data, swept_cluster=None, alt_cluster=None, alpha_base=0.15):
    clusters = list(data["clusters_list"])
    C = np.asarray(data["cluster_matrix"], dtype=float)
    nodes = data["nodes"]

    if alt_cluster is None:
        a_c_idx = len(clusters) - 1
    elif isinstance(alt_cluster, int):
        a_c_idx = alt_cluster
    else:
        a_c_idx = clusters.index(alt_cluster)


    if swept_cluster is None:
        matching_rows = [
            i for i in range(len(clusters))
            if i != a_c_idx and np.any(np.isclose(C[i, :], alpha_base))
        ]
        if not matching_rows:
            raise ValueError(
                f"No row in ClusterMatrix matches alpha_base={alpha_base}; "
                "pass swept_cluster explicitly."
            )
        r_c_idx = matching_rows[0]
    elif isinstance(swept_cluster, int):
        r_c_idx = swept_cluster
    else:
        r_c_idx = clusters.index(swept_cluster)

    alt_c_name = clusters[a_c_idx]
    alt_idx = [i for i, n in enumerate(nodes) if n.cluster == alt_c_name]
    crit_idx = [i for i, n in enumerate(nodes) if n.cluster != alt_c_name]

    return {
        "clusters": clusters,
        "a_c_idx": a_c_idx,
        "r_c_idx": r_c_idx,
        "alt_cluster": alt_c_name,
        "swept_cluster": clusters[r_c_idx],
        "alt_idx": alt_idx,
        "crit_idx": crit_idx,
        "alt_names": [nodes[i].name for i in alt_idx],
    }


def scale_cluster_matrix(C, r_c_idx, alpha):
    """
    For every column J with C[r_c_idx, J] > 0, set C_new[r_c_idx, J] = alpha
    and scale remaining non-zero entries proportionally so column J sums to 1.
    """
    C_new = np.asarray(C, dtype=float).copy()
    m = C_new.shape[0]
    other_rows = [i for i in range(m) if i != r_c_idx]

    for j in range(m):
        old_r = C[r_c_idx, j]
        if old_r <= 0.0:
            continue
        rem_sum = C[other_rows, j].sum()
        C_new[r_c_idx, j] = alpha
        if rem_sum > 0.0:
            C_new[other_rows, j] = C[other_rows, j] * ((1.0 - alpha) / (1.0 - old_r))
        col_sum = C_new[:, j].sum()
        if col_sum > 0.0:
            C_new[:, j] /= col_sum

    return C_new


def evaluate_at_alpha(base_res, idx_info, alpha):
    """Compute normalized alternative priorities and ranks for a given alpha."""
    data = base_res["data"]
    C_alpha = scale_cluster_matrix(data["cluster_matrix"], idx_info["r_c_idx"], alpha)
    W_alpha = build_weighted_supermatrix(
        base_res["U"],
        C_alpha,
        data["nodes"],
        idx_info["clusters"],
        convention=base_res["convention"],
    )
    W_bar, period, k_used = power_iteration_cesaro(W_alpha)
    g = W_bar.mean(axis=1)

    alt_norm = normalize_weights(g[idx_info["alt_idx"]])
    alt_names = idx_info["alt_names"]
    prio = dict(zip(alt_names, alt_norm.tolist()))
    order = [k for k, _ in sorted(prio.items(), key=lambda kv: -kv[1])]
    ranks = {name: r + 1 for r, name in enumerate(order)}

    return {
        "alpha": float(alpha),
        "C": C_alpha,
        "W": W_alpha,
        "W_bar": W_bar,
        "period": period,
        "k_used": k_used,
        "g": g,
        "alt_norm": prio,
        "ranks": ranks,
        "ranking_order": order,
    }


def find_crossovers(base_res, idx_info, bounds=(0.10, 0.75), steps=1300, tol=1e-8):
    """Locate all rank-reversal thresholds on [low, high] via grid + bisection."""
    low, high = bounds
    grid = np.linspace(low, high, steps + 1)
    evs = [evaluate_at_alpha(base_res, idx_info, float(a)) for a in grid]
    names = idx_info["alt_names"]

    crossovers = []
    for k in range(len(grid) - 1):
        a0, a1 = float(grid[k]), float(grid[k + 1])
        e0, e1 = evs[k], evs[k + 1]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                n1, n2 = names[i], names[j]
                d0 = e0["alt_norm"][n1] - e0["alt_norm"][n2]
                d1 = e1["alt_norm"][n1] - e1["alt_norm"][n2]
                if d0 == 0.0 or (d0 < 0.0 < d1) or (d0 > 0.0 > d1):
                    lo, hi, f_lo = a0, a1, d0
                    for _ in range(80):
                        mid = 0.5 * (lo + hi)
                        em = evaluate_at_alpha(base_res, idx_info, mid)
                        fm = em["alt_norm"][n1] - em["alt_norm"][n2]
                        if abs(fm) < tol or (hi - lo) < 1e-12:
                            lo = hi = mid
                            break
                        if (f_lo <= 0.0 and fm >= 0.0) or (f_lo >= 0.0 and fm <= 0.0):
                            hi = mid
                        else:
                            lo, f_lo = mid, fm
                    root = 0.5 * (lo + hi)
                    before = evaluate_at_alpha(base_res, idx_info, max(low, root - 1e-4))
                    after = evaluate_at_alpha(base_res, idx_info, min(high, root + 1e-4))
                    crossovers.append({
                        "alpha_exact": float(root),
                        "alpha_3dp": round(float(root), 3),
                        "pair": (n1, n2),
                        "is_rank1_change": before["ranking_order"][0] != after["ranking_order"][0],
                        "order_before": before["ranking_order"],
                        "order_after": after["ranking_order"],
                    })

    crossovers.sort(key=lambda x: x["alpha_exact"])
    rank1 = [c for c in crossovers if c["is_rank1_change"]]
    secondary = [c for c in crossovers if not c["is_rank1_change"]]
    return {
        "alpha_star_3dp": rank1[0]["alpha_3dp"] if rank1 else None,
        "alpha_star_exact": rank1[0]["alpha_exact"] if rank1 else None,
        "rank1_crossovers": rank1,
        "secondary_crossovers": secondary,
        "all_crossovers": crossovers,
    }


def stationary_distribution(M, tol=1e-12, max_iter=5000):
    n = M.shape[0]
    pi = np.full(n, 1.0 / n, dtype=float)
    for _ in range(max_iter):
        nxt = M @ pi
        s = nxt.sum()
        if s > 0.0:
            nxt /= s
        if np.max(np.abs(nxt - pi)) < tol:
            return nxt
        pi = nxt
    return pi


def structural_models(base_res, idx_info, goal_weights=None):
    """Part B: Model F0 (absorbing alternatives) and Model H (strict hierarchy)."""
    data = base_res["data"]
    nodes = data["nodes"]
    W = np.asarray(base_res["W"], dtype=float)
    alt_idx = idx_info["alt_idx"]
    crit_idx = idx_info["crit_idx"]
    alt_names = idx_info["alt_names"]

    # Model F0: remove A -> non-A edges, set W[A, A] = I
    W_f0 = W.copy()
    W_f0[np.ix_(crit_idx, alt_idx)] = 0.0
    W_f0[np.ix_(alt_idx, alt_idx)] = np.eye(len(alt_idx), dtype=float)
    W_bar_f0, period_f0, k_f0 = power_iteration_cesaro(W_f0)

    # Normalized criteria-only submatrix W_hat_CC
    W_cc = W[np.ix_(crit_idx, crit_idx)].copy()
    W_hat_cc = np.zeros_like(W_cc)
    for j in range(W_cc.shape[1]):
        s = W_cc[:, j].sum()
        W_hat_cc[:, j] = (W_cc[:, j] / s) if s > 0.0 else (1.0 / W_cc.shape[0])

    pi_crit = stationary_distribution(W_hat_cc)
    p_f0 = normalize_weights(W_bar_f0[np.ix_(alt_idx, crit_idx)] @ pi_crit)

    # Model H: remove A feedback and W_CC = 0, use Goal cluster weights
    crit_clusters = [c for c in idx_info["clusters"] if c != idx_info["alt_cluster"]]
    if goal_weights is None:
        # Equal cluster weights by default unless specified (e.g. (0.40, 0.40, 0.20))
        cw = np.full(len(crit_clusters), 1.0 / len(crit_clusters), dtype=float)
    elif isinstance(goal_weights, dict):
        cw = normalize_weights(np.array([goal_weights[c] for c in crit_clusters], dtype=float))
    else:
        cw = normalize_weights(np.asarray(goal_weights, dtype=float))

    cw_map = dict(zip(crit_clusters, cw.tolist()))
    w_c_h = np.zeros(len(crit_idx), dtype=float)
    for pos, node_i in enumerate(crit_idx):
        c_name = nodes[node_i].cluster
        c_size = sum(1 for k_i in crit_idx if nodes[k_i].cluster == c_name)
        w_c_h[pos] = cw_map[c_name] / float(c_size)

    p_h = normalize_weights(W[np.ix_(alt_idx, crit_idx)] @ w_c_h)
    p_full = normalize_weights(base_res["priorities"]["g"][alt_idx])

    table = {}
    for i, name in enumerate(alt_names):
        table[name] = {
            "full_anp": float(p_full[i]),
            "model_f0": float(p_f0[i]),
            "model_h": float(p_h[i]),
            "feedback_shift_delta": float(p_full[i] - p_f0[i]),
        }

    return {
        "pi_crit_C": pi_crit.tolist(),
        "w_C_H": w_c_h.tolist(),
        "W_bar_F0": W_bar_f0,
        "period_F0": period_f0,
        "k_F0": k_f0,
        "comparison": table,
    }


def elasticity_analysis(base_res, idx_info, alpha_1=0.15, alpha_2=0.75):
    """Part C: Absolute priority shift Delta_i and arc elasticity E_i."""
    e1 = evaluate_at_alpha(base_res, idx_info, alpha_1)
    e2 = evaluate_at_alpha(base_res, idx_info, alpha_2)
    names = idx_info["alt_names"]

    metrics = {}
    for name in names:
        p1 = float(e1["alt_norm"][name])
        p2 = float(e2["alt_norm"][name])
        delta = abs(p2 - p1)
        arc_e = ((p2 - p1) / (0.5 * (p2 + p1))) / ((alpha_2 - alpha_1) / (0.5 * (alpha_2 + alpha_1)))
        metrics[name] = {
            "p_alpha1": p1,
            "p_alpha2": p2,
            "abs_shift_Delta": delta,
            "arc_elasticity_E": arc_e,
            "abs_elasticity": abs(arc_e),
        }

    return {
        "alpha_1": alpha_1,
        "alpha_2": alpha_2,
        "metrics": metrics,
        "most_risk_sensitive": max(names, key=lambda n: metrics[n]["abs_elasticity"]),
        "most_robust": min(names, key=lambda n: metrics[n]["abs_shift_Delta"]),
    }


def run_q5(filename, convention="active", swept_cluster=None, alt_cluster=None,
           alpha_base=0.15, goal_weights=(0.40, 0.40, 0.20), printing=True):
    """Run full Question 5 analysis without any cluster role classification."""
    base_res = anp(filename, convention=convention, printing=False)
    idx_info = resolve_indices(
        base_res["data"],
        swept_cluster=swept_cluster,
        alt_cluster=alt_cluster,
        alpha_base=alpha_base,
    )

    sweep_alphas = [0.15, 0.30, 0.45, 0.60, 0.75]
    sweep = [evaluate_at_alpha(base_res, idx_info, a) for a in sweep_alphas]
    reversals = find_crossovers(base_res, idx_info, bounds=(0.10, 0.75))
    part_b = structural_models(base_res, idx_info, goal_weights=goal_weights)
    part_c = elasticity_analysis(base_res, idx_info, 0.15, 0.75)

    out = {
        "filename": filename,
        "convention": convention,
        "indices": idx_info,
        "sweep_alphas": sweep_alphas,
        "sweep": sweep,
        "reversals": reversals,
        "part_b": part_b,
        "part_c": part_c,
    }

    if printing:
        print("=" * 80)
        print("QUESTION 5 — " + os.path.basename(filename))
        print("=" * 80)
        print("Part A(1) — Parametric Sweep")
        for name in idx_info["alt_names"]:
            vals = "  ".join(
                f"a={ev['alpha']:.2f}: {ev['alt_norm'][name]:.6f} (#{ev['ranks'][name]})"
                for ev in sweep
            )
            print(f"  {name:<12} {vals}")
        print("-" * 80)
        print(f"Part A(2) — Rank-1 Crossover alpha* = {reversals['alpha_star_3dp']}")
        for c in reversals["all_crossovers"]:
            print(f"  alpha={c['alpha_3dp']:.3f} ({c['alpha_exact']:.6f}) "
                  f"{c['pair']} : {' > '.join(c['order_before'])} -> {' > '.join(c['order_after'])}")
        print("-" * 80)
        print("Part B — Structural Models")
        for name, row in part_b["comparison"].items():
            print(f"  {name:<12} Full={row['full_anp']:.6f}  F0={row['model_f0']:.6f}  "
                  f"H={row['model_h']:.6f}  delta={row['feedback_shift_delta']:+.6f}")
        print("-" * 80)
        print("Part C — Elasticity & Sensitivity")
        for name, m in part_c["metrics"].items():
            print(f"  {name:<12} Delta={m['abs_shift_Delta']:.6f}  E={m['arc_elasticity_E']:+.6f}")
        print(f"  Most risk-sensitive: {part_c['most_risk_sensitive']}")
        print(f"  Most robust        : {part_c['most_robust']}")
        print("=" * 80)

    return out


if __name__ == "__main__":
    save_run_outputs(
        lambda: run_q5("./inputs/q3_manufacturing.xlsx", convention="active"),
        run_label="q5_sensitivity",
        output_dir="./results",
    )