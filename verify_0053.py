#!/usr/bin/env python3
"""
Independent Verification Script for Problem 0053:
Cazenave (arXiv:2611.03879v1, §7) Conjecture 4 (#112951 / Q031)
and its sharp ordinary-Laplacian strengthening.

Verifies:
  1. Exhaustive labeled connected graphs for 2 <= n <= 6 (27,475 graphs; OEIS A001187).
  2. Structured & adversarial extremal families up to n = 100.
  3. Singular Schur complement & empty-block inertia checks for Lemma (mu_2 >= d_2).
  4. Incomparability witnesses between ordinary Laplacian mu_2(G) and signless Laplacian q_2(G).
  5. Bollobas-Erdos k >= 2 minimum-degree vertex-deletion induction bound.
"""

import math
import platform
import random
import sys
from itertools import combinations
import numpy as np

TOL = 1e-9


def is_connected(A: np.ndarray) -> bool:
    n = A.shape[0]
    visited = [False] * n
    stack = [0]
    visited[0] = True
    count = 1
    while stack:
        u = stack.pop()
        for v in range(n):
            if A[u, v] and not visited[v]:
                visited[v] = True
                count += 1
                stack.append(v)
    return count == n


def invariants(A: np.ndarray):
    n = A.shape[0]
    deg = A.sum(axis=1)
    deg_sorted = np.sort(deg)[::-1]
    d1 = int(deg_sorted[0])
    d2 = int(deg_sorted[1])
    L = np.diag(deg) - A
    Q = np.diag(deg) + A
    lam1 = float(np.linalg.eigvalsh(A)[-1])
    mu2 = float(np.linalg.eigvalsh(L)[-2])
    q2 = float(np.linalg.eigvalsh(Q)[-2])
    iu, iv = np.nonzero(np.triu(A, 1))
    R = float(np.sum(1.0 / np.sqrt(deg[iu] * deg[iv])))
    v1 = int(np.argmax(deg))
    keep = [i for i in range(n) if i != v1]
    A_del = A[np.ix_(keep, keep)]
    lam1_del = float(np.linalg.eigvalsh(A_del)[-1]) if len(keep) > 0 else 0.0
    quad_bound = 0.5 * (lam1_del + math.sqrt(lam1_del * lam1_del + 4.0 * d1))
    return {
        "n": n,
        "m": int(len(iu)),
        "d1": d1,
        "d2": d2,
        "lam1": lam1,
        "lam1_del": lam1_del,
        "quad_bound": quad_bound,
        "mu2": mu2,
        "q2": q2,
        "R": R,
    }


def is_star(deg_sorted) -> bool:
    n = len(deg_sorted)
    return int(deg_sorted[0]) == n - 1 and all(int(d) == 1 for d in deg_sorted[1:])


def check_exhaustive_small():
    print("=== 1. Exhaustive Labeled Connected Graphs (2 <= n <= 6) ===")
    expected_oeis = {2: 1, 3: 4, 4: 38, 5: 728, 6: 26704}
    total_graphs = 0
    for n in range(2, 7):
        edges = list(combinations(range(n), 2))
        m_all = len(edges)
        count = 0
        eq_orig = 0
        eq_thm1 = 0
        eq_thm2 = 0
        eq_be = 0
        viol_orig = viol_thm1 = viol_thm2 = viol_quad = viol_del_strict = viol_lp = viol_be = 0
        max_orig = -1e9
        max_thm1 = -1e9
        max_thm2 = -1e9
        second_best_thm1 = -1e9
        second_best_thm2 = -1e9

        for mask in range(1 << m_all):
            if mask.bit_count() < n - 1:
                continue
            A = np.zeros((n, n), dtype=float)
            for idx, (u, v) in enumerate(edges):
                if (mask >> idx) & 1:
                    A[u, v] = A[v, u] = 1.0
            if not is_connected(A):
                continue
            count += 1
            inv = invariants(A)
            deg_sorted = np.sort(A.sum(axis=1))[::-1]
            star = is_star(deg_sorted)
            sq = math.sqrt(n - 1)

            gap_orig = inv["lam1"] - inv["R"] - inv["mu2"]
            gap_thm1 = inv["lam1"] - inv["mu2"] - (sq - 1.0)
            gap_thm2 = inv["lam1"] - inv["R"] - inv["mu2"] + 1.0

            max_orig = max(max_orig, gap_orig)
            if gap_orig > TOL:
                viol_orig += 1
            if abs(gap_orig) <= TOL:
                eq_orig += 1

            if inv["lam1"] > inv["quad_bound"] + TOL:
                viol_quad += 1
            if n >= 3 and inv["lam1_del"] >= inv["d2"] - TOL:
                viol_del_strict += 1
            if n >= 3 and inv["mu2"] < inv["d2"] - TOL:
                viol_lp += 1
            if inv["R"] < sq - TOL:
                viol_be += 1
            if abs(inv["R"] - sq) <= TOL:
                eq_be += 1

            if n >= 3:
                max_thm1 = max(max_thm1, gap_thm1)
                max_thm2 = max(max_thm2, gap_thm2)
                if gap_thm1 > TOL:
                    viol_thm1 += 1
                if gap_thm2 > TOL:
                    viol_thm2 += 1
                if abs(gap_thm1) <= TOL:
                    assert star, f"Non-star equality in Thm 1 at n={n}"
                    eq_thm1 += 1
                else:
                    second_best_thm1 = max(second_best_thm1, gap_thm1)
                if abs(gap_thm2) <= TOL:
                    assert star, f"Non-star equality in Thm 2 at n={n}"
                    eq_thm2 += 1
                else:
                    second_best_thm2 = max(second_best_thm2, gap_thm2)

        assert count == expected_oeis[n], f"Count mismatch at n={n}: {count} != {expected_oeis[n]}"
        assert viol_orig == viol_thm1 == viol_thm2 == viol_quad == viol_del_strict == viol_lp == viol_be == 0
        expected_stars = 1 if n == 2 else n
        assert eq_be == expected_stars
        if n == 2:
            assert eq_orig == 1
        else:
            assert eq_orig == 0
            assert eq_thm1 == expected_stars
            assert eq_thm2 == expected_stars
        total_graphs += count
        print(
            f"  n={n}: {count:5d} connected graphs | "
            f"eq_orig={eq_orig}, eq_thm1={eq_thm1}, eq_thm2={eq_thm2} | "
            f"max(lam1-R-mu2)={max_orig:+.6f}"
            + (f" | non-star max gap Thm1={second_best_thm1:+.6f}, Thm2={second_best_thm2:+.6f}" if n >= 3 else "")
        )
    print(f"  TOTAL exhaustive labeled connected graphs verified (2<=n<=6): {total_graphs} (0 violations)\n")


def check_structured_and_random():
    print("=== 2. Structured Extremal & Adversarial Random Families (up to n = 100) ===")
    tested = 0
    max_thm1 = -1e9
    max_thm2 = -1e9

    def eval_and_check(A, label):
        nonlocal tested, max_thm1, max_thm2
        assert is_connected(A), f"Disconnected test graph: {label}"
        inv = invariants(A)
        n = inv["n"]
        sq = math.sqrt(n - 1)
        g1 = inv["lam1"] - inv["mu2"] - (sq - 1.0)
        g2 = inv["lam1"] - inv["R"] - inv["mu2"] + 1.0
        assert g1 <= TOL, f"Thm 1 violated on {label}: {g1}"
        assert g2 <= TOL, f"Thm 2 violated on {label}: {g2}"
        assert inv["lam1"] <= inv["quad_bound"] + TOL, f"Quad bound violated on {label}"
        assert inv["lam1_del"] < inv["d2"] - TOL, f"Strict del bound violated on {label}"
        assert inv["mu2"] >= inv["d2"] - TOL, f"Li-Pan violated on {label}"
        assert inv["R"] >= sq - TOL, f"BE violated on {label}"
        tested += 1
        max_thm1 = max(max_thm1, g1)
        max_thm2 = max(max_thm2, g2)

    # Stars K_{1, n-1}
    for n in range(3, 101):
        A = np.zeros((n, n))
        A[0, 1:] = A[1:, 0] = 1.0
        eval_and_check(A, f"K_{{1,{n-1}}}")

    # K_1 vee (K_r + \bar{K_s})
    for r in range(2, 16):
        for s in [1, 2, 5, 10, 20, 40]:
            n = 1 + r + s
            A = np.zeros((n, n))
            A[0, 1:] = A[1:, 0] = 1.0
            for i in range(1, 1 + r):
                for j in range(i + 1, 1 + r):
                    A[i, j] = A[j, i] = 1.0
            eval_and_check(A, f"K1_vee_(K{r}+E{s})")

    # Double stars S(a, b)
    for a in range(1, 16):
        for b in range(a, 16):
            n = 2 + a + b
            A = np.zeros((n, n))
            A[0, 1] = A[1, 0] = 1.0
            for i in range(2, 2 + a):
                A[0, i] = A[i, 0] = 1.0
            for j in range(2 + a, 2 + a + b):
                A[1, j] = A[j, 1] = 1.0
            eval_and_check(A, f"S({a},{b})")

    # Complete graphs K_n and K_n - e
    for n in range(3, 41):
        A = np.ones((n, n)) - np.eye(n)
        eval_and_check(A, f"K_{n}")
        A2 = A.copy()
        A2[0, 1] = A2[1, 0] = 0.0
        eval_and_check(A2, f"K_{n}-e")

    # Complete bipartite K_{a, b}
    for a in range(2, 12):
        for b in range(a, 20):
            n = a + b
            A = np.zeros((n, n))
            A[:a, a:] = 1.0
            A[a:, :a] = 1.0
            eval_and_check(A, f"K_{{{a},{b}}}")

    # Dumbbells B(k) = K_k + K_k + e
    for k in range(2, 26):
        n = 2 * k
        A = np.zeros((n, n))
        A[:k, :k] = np.ones((k, k)) - np.eye(k)
        A[k:, k:] = np.ones((k, k)) - np.eye(k)
        A[0, k] = A[k, 0] = 1.0
        eval_and_check(A, f"B({k})")

    # Random hub-heavy & Erdos-Renyi graphs (fixed seed)
    rng = random.Random(20261206)
    for n in [10, 15, 20, 30, 50]:
        for trial in range(40):
            A = np.zeros((n, n))
            # Start with a spanning star or random tree to guarantee connectivity
            if trial % 2 == 0:
                for i in range(1, n):
                    A[0, i] = A[i, 0] = 1.0
                p = rng.uniform(0.02, 0.4)
            else:
                for i in range(1, n):
                    parent = rng.randrange(i)
                    A[parent, i] = A[i, parent] = 1.0
                p = rng.uniform(0.05, 0.7)
            for i in range(n):
                for j in range(i + 1, n):
                    if A[i, j] == 0 and rng.random() < p:
                        A[i, j] = A[j, i] = 1.0
            eval_and_check(A, f"rand(n={n},t={trial})")

    print(f"  Structured & random graphs verified: {tested} (0 violations)")
    print(f"  Max observed Thm 1 gap: {max_thm1:+.12f} (exact 0 on stars)")
    print(f"  Max observed Thm 2 gap: {max_thm2:+.12f} (exact 0 on stars)\n")


def check_schur_inertia_cases():
    print("=== 3. Singular Schur Complement & Empty-Block Inertia Audit (mu_2 >= d_2) ===")
    cases_checked = 0
    singular_cases = 0
    empty_block_cases = 0
    for d2 in range(2, 12):
        for c in range(0, d2):
            b = d2 - 1 - c
            for a in range(b, b + 6):
                d1 = 1 + c + a
                n0 = 2 + c + a + b
                # Build H_0: v1=0, v2=1, X=[2..2+c), Y1=[2+c..2+c+a), Y2=[2+c+a..n0)
                A = np.zeros((n0, n0))
                A[0, 1] = A[1, 0] = 1.0
                for idx in range(2, 2 + c):
                    A[0, idx] = A[idx, 0] = 1.0
                    A[1, idx] = A[idx, 1] = 1.0
                for idx in range(2 + c, 2 + c + a):
                    A[0, idx] = A[idx, 0] = 1.0
                for idx in range(2 + c + a, n0):
                    A[1, idx] = A[idx, 1] = 1.0
                deg = A.sum(axis=1)
                assert int(deg[0]) == d1 and int(deg[1]) == d2
                L = np.diag(deg) - A
                eigs = np.linalg.eigvalsh(L - d2 * np.eye(n0))
                n_nonneg = int(np.sum(eigs >= -TOL))
                assert n_nonneg >= 2, f"Failed inertia at d2={d2}, c={c}, a={a}, b={b}: eigs={eigs}"
                if d2 == 2 and c == 1:
                    singular_cases += 1
                    assert int(np.sum(eigs > TOL)) == 2, f"Expected strict > d2 in singular case d2=2, c=1"
                if c == 0 or a == 0 or b == 0:
                    empty_block_cases += 1
                cases_checked += 1
    print(f"  Verified {cases_checked} (d2, c, a, b) configurations (including {singular_cases} singular d2=2,c=1 cases and {empty_block_cases} empty-block cases): 0 failures\n")


def check_mu2_vs_q2_incomparability():
    print("=== 4. Ordinary vs. Signless Laplacian (mu_2 vs q_2) Incomparability Witnesses ===")
    # Witness 1: K_3 (mu_2 = 3 > 1 = q_2)
    A_k3 = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    inv_k3 = invariants(A_k3)
    print(f"  K_3: mu_2 = {inv_k3['mu2']:.6f}, q_2 = {inv_k3['q2']:.6f}  => mu_2 > q_2 (diff = {inv_k3['mu2'] - inv_k3['q2']:+.6f})")

    # Witness 2: Paw graph (K_3 + pendant edge, n=4, m=4)
    A_paw = np.array([
        [0, 1, 1, 1],
        [1, 0, 1, 0],
        [1, 1, 0, 0],
        [1, 0, 0, 0],
    ], dtype=float)
    inv_paw = invariants(A_paw)
    print(f"  Paw (K_3 + pendant edge): mu_2 = {inv_paw['mu2']:.6f}, q_2 = {inv_paw['q2']:.6f}")

    # Find smallest connected graph with q_2 > mu_2
    found = None
    for n in range(3, 7):
        edges = list(combinations(range(n), 2))
        for mask in range(1 << len(edges)):
            if mask.bit_count() < n - 1:
                continue
            A = np.zeros((n, n))
            for idx, (u, v) in enumerate(edges):
                if (mask >> idx) & 1:
                    A[u, v] = A[v, u] = 1.0
            if not is_connected(A):
                continue
            inv = invariants(A)
            if inv["q2"] > inv["mu2"] + 1e-6:
                found = (n, inv["m"], sorted(A.sum(axis=1).astype(int).tolist(), reverse=True), inv["mu2"], inv["q2"], A)
                break
        if found:
            break
    assert found is not None
    print(f"  Smallest witness with q_2 > mu_2: n={found[0]}, m={found[1]}, deg={found[2]}, mu_2={found[3]:.6f}, q_2={found[4]:.6f} (diff={found[4]-found[3]:+.6f})\n")


def check_bollobas_erdos_step():
    print("=== 5. Bollobas-Erdos k >= 2 Induction Step Symbolic/Numeric Check ===")
    min_ratio = 1e9
    worst = None
    for k in range(2, 60):
        for d in range(k, 120):
            e = k - 1
            term = (
                1.0 / math.sqrt(k * d)
                - ((d - 1 - e) / math.sqrt(k) + 0.5 * e * (1.0 / math.sqrt(k - 1) + 1.0 / math.sqrt(k)))
                * (1.0 / math.sqrt(d - 1) - 1.0 / math.sqrt(d))
            )
            lhs = k * term
            rhs = math.sqrt(d) - math.sqrt(d - 1)
            ratio = lhs / rhs
            assert ratio >= 0.5 * (math.sqrt(k) + math.sqrt(k - 1)) - TOL
            if ratio < min_ratio:
                min_ratio = ratio
                worst = (k, d, ratio)
    print(f"  Verified k in [2, 59], d in [k, 119]: min ratio = {min_ratio:.12f} at k={worst[0]}, d={worst[1]} (exact bound (sqrt(2)+1)/2 = {(math.sqrt(2)+1)/2:.12f})\n")


def main():
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | Platform {platform.platform()}\n")
    check_exhaustive_small()
    check_structured_and_random()
    check_schur_inertia_cases()
    check_mu2_vs_q2_incomparability()
    check_bollobas_erdos_step()
    print("ALL CHECKS PASSED WITH ZERO VIOLATIONS.")


if __name__ == "__main__":
    main()
