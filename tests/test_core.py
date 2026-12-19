import itertools
import math
import random
import unittest

from qmmr_lab.core import (
    Instance, STRATEGIES, abstractive, complexity_counts, cos,
    extractive_truncated, greedy_utility, jacobi_eigh, local_search_h,
    make_instance, normalize, oracle, pca_project, run_strategy, select,
    swap_estimate,
)


def small_inst(seed=7, N=24, **kw):
    return make_instance(random.Random(seed), N=N, **kw)


class TestInstance(unittest.TestCase):
    def test_unit_vectors_and_weights(self):
        inst = small_inst()
        self.assertAlmostEqual(sum(inst.fact_w), 1.0)
        for v in inst.vecs + [inst.query]:
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in v)), 1.0,
                                   places=9)

    def test_quality_monotone_in_set(self):
        inst = small_inst()
        sel = []
        prev = 0.0
        for i in range(8):
            sel.append(i)
            q = inst.quality(sel)
            self.assertGreaterEqual(q, prev)
            prev = q

    def test_quality_bounds(self):
        inst = small_inst()
        self.assertEqual(inst.quality([]), 0.0)
        self.assertLessEqual(inst.quality(range(inst.N)), 1.0)

    def test_redundancy_symmetric_mean(self):
        inst = small_inst()
        sel = [0, 3, 5, 9]
        manual = sum(inst.cos_ij(a, b)
                     for a, b in itertools.combinations(sel, 2)) / 6
        self.assertAlmostEqual(inst.redundancy(sel), manual)

    def test_purity_bounds(self):
        inst = small_inst()
        for sel in ([0], [0, 1], [0, 1, 2, 3, 4, 5]):
            p = inst.purity(sel)
            self.assertGreaterEqual(p, 1.0 / len(sel) - 1e-9)
            self.assertLessEqual(p, 1.0 + 1e-9)
        self.assertAlmostEqual(inst.purity([0, 0]), 1.0)

    def test_balance_is_harmonic_mean(self):
        inst = small_inst()
        sel = [1, 4, 8, 12]
        q, r = inst.quality(sel), min(max(inst.redundancy(sel), 0), 0.99)
        self.assertAlmostEqual(inst.balance(sel),
                               2 * q * (1 - r) / (q + 1 - r))


class TestStrategies(unittest.TestCase):
    def test_all_strategies_pick_k_distinct(self):
        inst = small_inst(N=36)
        for name in STRATEGIES:
            sel = run_strategy(inst, name, 6, lam=0.6)
            self.assertEqual(len(sel), 6)
            self.assertEqual(len(set(sel)), 6)

    def test_no_mmr_is_top_k_relevance(self):
        inst = small_inst(N=36)
        sel = run_strategy(inst, "no-mmr", 6)
        top = sorted(range(inst.N), key=lambda i: -inst.rel_bge[i])[:6]
        self.assertEqual(set(sel), set(top))

    def test_lambda_one_ignores_redundancy(self):
        inst = small_inst(N=36)
        a = select(inst, 6, lam=1.0, rel="bge", red="max_cos")
        b = select(inst, 6, lam=1.0, rel="bge", red="none")
        self.assertEqual(a, b)

    def test_first_pick_is_most_relevant(self):
        inst = small_inst(N=36)
        sel = run_strategy(inst, "classical-mmr", 6, lam=0.6)
        self.assertEqual(sel[0],
                         max(range(inst.N), key=lambda i: inst.rel_bge[i]))
        sel_q = run_strategy(inst, "qmmr-pure", 6, lam=0.6)
        self.assertEqual(sel_q[0],
                         max(range(inst.N), key=lambda i: inst.cos_q(i) ** 2))

    def test_density_redundancy_is_mean_fidelity(self):
        # Eq. 6: <psi_i|rho_S|psi_i> = mean cos^2 to selected set.
        inst = small_inst(N=36)
        sel = [2, 5, 11]
        i = 7
        mean_fid = sum(inst.cos_ij(i, j) ** 2 for j in sel) / len(sel)
        # rebuild rho explicitly and take the quadratic form
        d = len(inst.query)
        rho = [[sum(inst.vecs[x][a] * inst.vecs[x][b] for x in sel)
                / len(sel) for b in range(d)] for a in range(d)]
        quad = sum(inst.vecs[i][a] * rho[a][b] * inst.vecs[i][b]
                   for a in range(d) for b in range(d))
        self.assertAlmostEqual(mean_fid, quad, places=9)

    def test_cos2_loses_sign(self):
        # Antipodal passage: cos = -1 but fidelity cos^2 = 1, so the
        # quantum relevance scores it as a perfect match.
        q = normalize([1.0, 0.0, 0.0])
        anti = normalize([-1.0, 0.0, 0.0])
        self.assertAlmostEqual(cos(q, anti), -1.0)
        self.assertAlmostEqual(cos(q, anti) ** 2, 1.0)

    def test_mean_dilutes_single_duplicate(self):
        # A candidate identical to 1 of k selected: max redundancy = 1
        # for every k, mean redundancy = 1/k (if orthogonal to the rest).
        d = 16
        basis = [[1.0 if j == i else 0.0 for j in range(d)]
                 for i in range(d)]
        cand = basis[0]
        for k in (1, 2, 4, 8):
            sel = basis[:k]
            max_r = max(cos(cand, s) ** 2 for s in sel)
            mean_r = sum(cos(cand, s) ** 2 for s in sel) / k
            self.assertAlmostEqual(max_r, 1.0)
            self.assertAlmostEqual(mean_r, 1.0 / k)


class TestSwapTest(unittest.TestCase):
    def test_exact_when_no_shots(self):
        self.assertEqual(swap_estimate(0.36, None, random.Random(0)), 0.36)

    def test_estimate_unbiased_and_shrinks(self):
        for shots, tol in ((50, 0.06), (1200, 0.02)):
            rng = random.Random(3)
            ests = [swap_estimate(0.36, shots, rng) for _ in range(400)]
            self.assertAlmostEqual(sum(ests) / len(ests), 0.36, delta=tol)

    def test_estimate_variance_matches_binomial(self):
        # Var(2*P_hat - 1) = 4 p(1-p)/shots with p = (1+cos^2)/2,
        # i.e. (1 - cos^4)/shots before clipping.
        rng = random.Random(5)
        shots, c2 = 200, 0.25
        ests = [swap_estimate(c2, shots, rng) for _ in range(2000)]
        mean = sum(ests) / len(ests)
        var = sum((e - mean) ** 2 for e in ests) / len(ests)
        self.assertAlmostEqual(var, (1 - c2 * c2) / shots, delta=0.0015)

    def test_shot_noise_changes_selection(self):
        inst = small_inst(N=36)
        exact = run_strategy(inst, "qmmr-pure", 6, lam=0.6)
        noisy = [run_strategy(inst, "qmmr-pure", 6, lam=0.6, shots=20,
                              rng=random.Random(s)) for s in range(20)]
        self.assertTrue(any(sel != exact for sel in noisy))


class TestPCA(unittest.TestCase):
    def test_jacobi_eigh(self):
        vals, vecs = jacobi_eigh([[2.0, 1.0], [1.0, 2.0]])
        self.assertAlmostEqual(vals[0], 3.0, places=9)
        self.assertAlmostEqual(vals[1], 1.0, places=9)
        self.assertAlmostEqual(abs(vecs[0][0]), 1 / math.sqrt(2), places=9)

    def test_pca_full_dim_preserves_centered_cosines(self):
        inst = small_inst(N=20, d=16)
        q, vecs, explained = pca_project(inst, 16)
        self.assertAlmostEqual(explained, 1.0, places=6)
        self.assertEqual(len(vecs), inst.N)
        for v in vecs + [q]:
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in v)), 1.0,
                                   places=6)

    def test_pca_explained_increases_with_m(self):
        inst = small_inst(N=36)
        ex = [pca_project(inst, m)[2] for m in (2, 4, 8, 16, 32)]
        self.assertEqual(ex, sorted(ex))


class TestOracle(unittest.TestCase):
    def test_oracle_dominates_strategies(self):
        inst = small_inst(N=22)
        o = oracle(inst, 6)
        for name in STRATEGIES:
            sel = run_strategy(inst, name, 6, lam=0.6)
            self.assertGreaterEqual(o["best_h"][0] + 1e-9,
                                    inst.balance(sel))
            self.assertGreaterEqual(o["best_q"][0] + 1e-9,
                                    inst.quality(sel))
            self.assertLessEqual(o["best_r"][0] - 1e-9,
                                 inst.redundancy(sel))

    def test_frontier_is_pareto(self):
        inst = small_inst(N=22)
        frontier = oracle(inst, 6)["frontier"]
        for (q1, r1, _), (q2, r2, _) in itertools.combinations(frontier, 2):
            self.assertFalse(q1 >= q2 and r1 <= r2 and (q1, r1) != (q2, r2))

    def test_greedy_utility_and_local_search(self):
        inst = small_inst(N=24)
        sel = greedy_utility(inst, 6, alpha=0.3)
        self.assertEqual(len(set(sel)), 6)
        improved = local_search_h(inst, sel)
        self.assertGreaterEqual(inst.balance(improved),
                                inst.balance(sel) - 1e-9)


class TestGeneration(unittest.TestCase):
    def test_abstractive_deduplicates(self):
        inst = small_inst(N=36)
        sel = run_strategy(inst, "no-mmr", 6)
        q_abs, r_abs = abstractive(inst, sel, budget_facts=8)
        self.assertLessEqual(q_abs, 1.0)
        # duplicating the whole context changes nothing for the generator
        q2, r2 = abstractive(inst, sel + sel, budget_facts=8)
        self.assertAlmostEqual(q_abs, q2)
        self.assertAlmostEqual(r_abs, r2)

    def test_extractive_truncation(self):
        inst = small_inst(N=36)
        sel = run_strategy(inst, "classical-mmr", 6, lam=0.6)
        q_full, _ = extractive_truncated(inst, sel, 6)
        q_trunc, _ = extractive_truncated(inst, sel, 3)
        self.assertAlmostEqual(q_full, inst.quality(sel))
        self.assertLessEqual(q_trunc, q_full)


class TestComplexity(unittest.TestCase):
    def test_counts(self):
        c = complexity_counts(N=150, K=12, d=768, shots=1200)
        # naive recomputation vs incremental: ratio grows with K
        self.assertGreater(c["naive_evals"], 4 * c["incr_evals"])
        # density-matrix quadratic form is d times the Gram accounting
        self.assertEqual(c["density_flops"], c["density_gram_flops"] * 768)
        self.assertEqual(c["swap_shots"], c["swap_circuits"] * 1200)

    def test_incremental_evals_formula(self):
        c = complexity_counts(N=36, K=6, d=32)
        self.assertEqual(c["incr_evals"], sum(36 - k for k in range(6)))
        self.assertEqual(c["naive_evals"],
                         sum((36 - k) * k for k in range(6)))


if __name__ == "__main__":
    unittest.main()
