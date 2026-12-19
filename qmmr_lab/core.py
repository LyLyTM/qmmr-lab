"""Toy simulation of QMMR (arXiv:2612.28510): quantum-inspired redundancy
control for retrieval-augmented generation.

Generative ground truth: a query weights F latent facts (grouped in topics).
Each candidate passage covers a subset of facts; its embedding is the
normalised sum of covered fact vectors plus a shared "common" component
(so pairwise cosines sit in the positive range real sentence embeddings
occupy) plus noise.  True quality of a selected set is weighted fact
coverage; redundancy is mean pairwise cosine, as in the paper; the
quality-redundancy balance H is their harmonic mean (paper Eq. 8).

Strategies (paper Sec. 3.1), all greedy:
  no-mmr          top-K by cross-encoder ("BGE-like") relevance only
  classical-mmr   lambda*rel_bge - (1-lambda)*max cos        (Eq. 1)
  qmmr-pure       lambda*cos^2(q,i) - (1-lambda)*max cos^2   (Eq. 3)
                  similarities optionally estimated by a SWAP test:
                  P(0) = (1+cos^2)/2 sampled binomially over n_shots
  qmmr-inspired   lambda*cos^2(q,i) - (1-lambda)*mean cos^2  (Eq. 7)
                  (density-matrix expectation = average fidelity)

A generic selector exposes the three ingredients the paper itself lists
as un-isolated (future work, Sec. 6): squared vs raw cosine, max vs mean
aggregation, relevance source (cross-encoder vs embedding fidelity),
plus PCA dimensionality reduction and SWAP shot noise.  An exact oracle
enumerates all K-subsets for the Pareto frontier of (quality, redundancy)
and the H-optimal set.
"""
import itertools
import math
import random


# ---------------------------------------------------------------- vectors
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def normalize(a):
    n = norm(a) or 1.0
    return [x / n for x in a]


def cos(a, b):
    return dot(a, b) / ((norm(a) or 1.0) * (norm(b) or 1.0))


def rand_unit(rng, d):
    return normalize([rng.gauss(0.0, 1.0) for _ in range(d)])


# ---------------------------------------------------------------- instance
class Instance:
    """One query with N candidate passages and latent fact ground truth."""

    def __init__(self, query, vecs, rel_bge, covers, fact_w, fact_vecs,
                 topics, common):
        self.query = query            # unit vector
        self.vecs = vecs              # list of unit vectors
        self.rel_bge = rel_bge        # cross-encoder-like relevance in [0,1]
        self.covers = covers          # list of sets of fact indices
        self.fact_w = fact_w          # query weight per fact (sums to 1)
        self.fact_vecs = fact_vecs
        self.topics = topics          # primary topic per passage
        self.common = common
        self.N = len(vecs)
        self.F = len(fact_w)
        self._cos_q = [cos(query, v) for v in vecs]
        self._cos = [[cos(vecs[i], vecs[j]) for j in range(self.N)]
                     for i in range(self.N)]

    def cos_q(self, i):
        return self._cos_q[i]

    def cos_ij(self, i, j):
        return self._cos[i][j]

    def true_relevance(self, i):
        return sum(self.fact_w[f] for f in self.covers[i])

    def quality(self, sel, strength=0.85):
        """Weighted fact coverage: each covering passage reveals a fact
        with probability `strength`, independently."""
        miss = [1.0] * self.F
        for i in sel:
            for f in self.covers[i]:
                miss[f] *= (1.0 - strength)
        return sum(self.fact_w[f] * (1.0 - miss[f]) for f in range(self.F))

    def redundancy(self, sel):
        if len(sel) < 2:
            return 0.0
        s, c = 0.0, 0
        for a, b in itertools.combinations(sel, 2):
            s += self._cos[a][b]
            c += 1
        return s / c

    def balance(self, sel):
        """Paper Eq. 8: harmonic mean of quality and 1 - redundancy."""
        q = self.quality(sel)
        r = min(max(self.redundancy(sel), 0.0), 0.99)
        return 2.0 * q * (1.0 - r) / (q + (1.0 - r)) if q > 0 else 0.0

    def purity(self, sel):
        """Tr(rho^2) of the equal-weight density matrix of the set:
        (1/K^2) * sum_{a,b} cos^2(a,b), in [1/K, 1]."""
        k = len(sel)
        if k == 0:
            return 0.0
        return sum(self._cos[a][b] ** 2 for a in sel for b in sel) / (k * k)

    def dup_pairs(self, sel, thresh=0.85):
        pairs = list(itertools.combinations(sel, 2))
        if not pairs:
            return 0.0
        return sum(1 for a, b in pairs if self._cos[a][b] > thresh) / len(pairs)

    def topic_coverage(self, sel):
        return len({self.topics[i] for i in sel})


def make_instance(rng, N=36, d=32, topics=6, facts_per_topic=5,
                  common=0.9, noise=0.35, dup_topic_weight=1.0,
                  rel_noise=0.08, cover_p=0.55, off_p=0.04,
                  topic_skew=0.0):
    """Random instance.  `dup_topic_weight` > 1 makes one topic dominate
    the candidate pool (near-duplicate pressure); `topic_skew` skews the
    query's fact weights toward the first topics."""
    T, F = topics, topics * facts_per_topic
    fact_vecs = [rand_unit(rng, d) for _ in range(F)]
    common_vec = rand_unit(rng, d)
    # query fact weights: topic importance decaying with topic_skew
    tw = [math.exp(-topic_skew * t) * rng.uniform(0.7, 1.3) for t in range(T)]
    fact_w = []
    for t in range(T):
        for _ in range(facts_per_topic):
            fact_w.append(tw[t] * rng.uniform(0.6, 1.4))
    s = sum(fact_w)
    fact_w = [w / s for w in fact_w]
    # Query embedding: weighted fact direction.  It does not carry the
    # passages' shared anisotropy component, so query-passage cosines sit
    # lower (~0.2) than passage-passage cosines (~0.5), as in practice.
    query = normalize([sum(fact_w[f] * fact_vecs[f][j] for f in range(F))
                       for j in range(d)])
    topic_probs = [1.0] * T
    topic_probs[0] = dup_topic_weight
    tp_sum = sum(topic_probs)
    topic_probs = [p / tp_sum for p in topic_probs]

    vecs, covers, rel_bge, tops = [], [], [], []
    for _ in range(N):
        r, t = rng.random(), 0
        acc = 0.0
        for tt, p in enumerate(topic_probs):
            acc += p
            if r <= acc:
                t = tt
                break
        cov = set()
        for f in range(F):
            p = cover_p if f // facts_per_topic == t else off_p
            if rng.random() < p:
                cov.add(f)
        if not cov:
            cov.add(t * facts_per_topic + rng.randrange(facts_per_topic))
        v = [common * common_vec[j] + noise * rng.gauss(0.0, 1.0) / math.sqrt(d)
             for j in range(d)]
        for f in cov:
            fv = fact_vecs[f]
            for j in range(d):
                v[j] += fv[j] / math.sqrt(len(cov))
        vecs.append(normalize(v))
        covers.append(cov)
        tops.append(t)
    inst = Instance(query, vecs, [0.0] * N, covers, fact_w, fact_vecs,
                    tops, common)
    # cross-encoder relevance: noisy view of true relevance, rescaled
    raw = [inst.true_relevance(i) for i in range(N)]
    mx = max(raw) or 1.0
    inst.rel_bge = [min(1.0, max(0.0, raw[i] / mx + rng.gauss(0.0, rel_noise)))
                    for i in range(N)]
    return inst


# ---------------------------------------------------------------- selector
def swap_estimate(cos2, shots, rng):
    """SWAP-test estimate of |<psi_i|psi_j>|^2 = cos^2 from `shots`
    circuit executions: P(0) = (1 + cos^2)/2, binomial sampling,
    estimate = 2*P_hat(0) - 1 clipped to [0, 1] (paper Sec. 3.1)."""
    if shots is None:
        return cos2
    p0 = (1.0 + cos2) / 2.0
    # normal approximation is poor for tiny shots; sum Bernoullis when cheap
    if shots <= 400:
        hits = sum(1 for _ in range(shots) if rng.random() < p0)
    else:
        hits = int(round(rng.gauss(shots * p0,
                                   math.sqrt(shots * p0 * (1.0 - p0)))))
        hits = min(max(hits, 0), shots)
    return min(1.0, max(0.0, 2.0 * hits / shots - 1.0))


def select(inst, K, lam=0.6, rel="bge", red="max_cos", shots=None,
           rng=None, vecs=None, query=None, count=None):
    """Greedy MMR-family selection.

    rel: 'bge' | 'cos' | 'cos2'   relevance source
    red: 'none' | 'max_cos' | 'mean_cos' | 'max_cos2' | 'mean_cos2'
    shots: if set, every cos^2 similarity (relevance and redundancy) is
           re-estimated by a SWAP test at each step, as in the paper's
           simulation; `count` (dict) accumulates similarity evaluations.
    vecs/query: optional projected embeddings replacing inst's.
    """
    rng = rng or random.Random(0)
    vecs = vecs if vecs is not None else inst.vecs
    query = query if query is not None else inst.query
    N = inst.N
    cq = [cos(query, v) for v in vecs]
    # pairwise cosines on demand with cache (exact values; shot noise is
    # applied per evaluation, not cached, mirroring re-running circuits)
    cache = {}

    def cij(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in cache:
            cache[key] = cos(vecs[i], vecs[j])
        return cache[key]

    def relevance(i):
        if rel == "bge":
            return inst.rel_bge[i]
        if rel == "cos":
            return cq[i]
        if rel == "cos2":
            if count is not None:
                count["sim_evals"] = count.get("sim_evals", 0) + 1
            return swap_estimate(cq[i] ** 2, shots, rng)
        raise ValueError(rel)

    def redundancy(i, sel):
        if red == "none" or not sel:
            return 0.0
        vals = []
        for j in sel:
            c = cij(i, j)
            if count is not None:
                count["sim_evals"] = count.get("sim_evals", 0) + 1
            if red.endswith("cos2"):
                vals.append(swap_estimate(c * c, shots, rng))
            else:
                vals.append(c)
        return max(vals) if red.startswith("max") else sum(vals) / len(vals)

    sel, remaining = [], set(range(N))
    while len(sel) < K and remaining:
        best, best_score = None, -1e18
        for i in sorted(remaining):
            score = lam * relevance(i) - (1.0 - lam) * redundancy(i, sel)
            if score > best_score:
                best, best_score = i, score
        sel.append(best)
        remaining.remove(best)
    return sel


STRATEGIES = {
    "no-mmr":        dict(rel="bge", red="none"),
    "classical-mmr": dict(rel="bge", red="max_cos"),
    "qmmr-pure":     dict(rel="cos2", red="max_cos2"),
    "qmmr-inspired": dict(rel="cos2", red="mean_cos2"),
}


def run_strategy(inst, name, K, lam=0.6, shots=None, rng=None, **kw):
    return select(inst, K, lam=lam, shots=shots, rng=rng,
                  **STRATEGIES[name], **kw)


# ---------------------------------------------------------------- PCA
def jacobi_eigh(A, sweeps=30, tol=1e-12):
    """Eigen-decomposition of a symmetric matrix by cyclic Jacobi.
    Returns (eigenvalues desc, eigenvectors as columns list)."""
    n = len(A)
    a = [row[:] for row in A]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n)
                            for j in range(n) if i != j))
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    order = sorted(range(n), key=lambda i: -a[i][i])
    vals = [a[i][i] for i in order]
    vecs = [[v[k][i] for k in range(n)] for i in order]
    return vals, vecs


def pca_project(inst, m):
    """Project query + passages onto top-m PCs fitted per query on the
    query and candidate embeddings (paper Sec. 4.1), renormalised.
    Returns (query', vecs', explained_variance_ratio)."""
    pts = [inst.query] + inst.vecs
    d = len(inst.query)
    mean = [sum(p[j] for p in pts) / len(pts) for j in range(d)]
    cov = [[0.0] * d for _ in range(d)]
    for p in pts:
        c = [p[j] - mean[j] for j in range(d)]
        for i in range(d):
            ci = c[i]
            row = cov[i]
            for j in range(d):
                row[j] += ci * c[j]
    vals, vecs = jacobi_eigh(cov)
    total = sum(max(v, 0.0) for v in vals) or 1.0
    basis = vecs[:m]
    proj = []
    for p in pts:
        c = [p[j] - mean[j] for j in range(d)]
        proj.append(normalize([dot(c, b) for b in basis]))
    explained = sum(max(v, 0.0) for v in vals[:m]) / total
    return proj[0], proj[1:], explained


# ---------------------------------------------------------------- oracle
def oracle(inst, K):
    """Exact enumeration of all K-subsets: H-optimal set, quality-optimal
    set, redundancy-minimal set, and the (quality, redundancy) Pareto
    frontier.  Feasible for N <= ~28, K <= ~8."""
    best_h, best_q, best_r = None, None, None
    points = []
    for sel in itertools.combinations(range(inst.N), K):
        q = inst.quality(sel)
        r = inst.redundancy(sel)
        rc = min(max(r, 0.0), 0.99)
        h = 2.0 * q * (1.0 - rc) / (q + (1.0 - rc)) if q > 0 else 0.0
        points.append((q, r, sel))
        if best_h is None or h > best_h[0]:
            best_h = (h, sel)
        if best_q is None or q > best_q[0]:
            best_q = (q, sel)
        if best_r is None or r < best_r[0]:
            best_r = (r, sel)
    # Pareto frontier: maximise q, minimise r
    points.sort(key=lambda x: (-x[0], x[1]))
    frontier, min_r = [], 1e18
    for q, r, sel in points:
        if r < min_r - 1e-12:
            frontier.append((q, r, sel))
            min_r = r
    return dict(best_h=best_h, best_q=best_q, best_r=best_r,
                frontier=frontier, n_subsets=len(points))


def greedy_utility(inst, K, alpha=0.3):
    """Greedy maximisation of true quality - alpha * redundancy-so-far:
    an oracle-informed greedy reference (knows the fact ground truth)."""
    sel, remaining = [], set(range(inst.N))
    while len(sel) < K and remaining:
        best, best_val = None, -1e18
        for i in sorted(remaining):
            cand = sel + [i]
            val = inst.quality(cand) - alpha * inst.redundancy(cand)
            if val > best_val:
                best, best_val = i, val
        sel.append(best)
        remaining.remove(best)
    return sel


def local_search_h(inst, sel):
    """Swap hill-climbing on true H from a starting set."""
    sel = list(sel)
    cur = inst.balance(sel)
    improved = True
    while improved:
        improved = False
        for idx in range(len(sel)):
            for cand in range(inst.N):
                if cand in sel:
                    continue
                trial = sel[:]
                trial[idx] = cand
                h = inst.balance(trial)
                if h > cur + 1e-12:
                    sel, cur, improved = trial, h, True
    return sel


# ---------------------------------------------------------------- generation
def abstractive(inst, sel, budget_facts=8):
    """Toy LLM generator: reads the selected passages, deduplicates facts,
    and writes a summary covering the highest-weight facts it found, up
    to a fact budget.  Returns (quality, redundancy) where redundancy is
    mean pairwise cosine between generated sentences (one per fact,
    sentence vector = fact vector + shared common component)."""
    found = set()
    for i in sel:
        found |= inst.covers[i]
    ranked = sorted(found, key=lambda f: -inst.fact_w[f])[:budget_facts]
    q = sum(inst.fact_w[f] for f in ranked)
    if len(ranked) < 2:
        return q, 0.0
    sent = [normalize([inst.fact_vecs[f][j] + 0.5 * inst.common *
                       inst.query[j] for j in range(len(inst.query))])
            for f in ranked]
    rs = [cos(sent[a], sent[b])
          for a, b in itertools.combinations(range(len(sent)), 2)]
    return q, sum(rs) / len(rs)


def extractive_truncated(inst, sel, word_budget_passages):
    """Extractive summary: passages concatenated in selection order and
    truncated to a word budget, so only the first passages survive."""
    keep = sel[:word_budget_passages]
    return inst.quality(keep), inst.redundancy(keep)


# ---------------------------------------------------------------- complexity
def complexity_counts(N, K, d, shots=1200):
    """Operation counts for the selection step under three accountings.

    naive:    paper Appendix C — MMR recomputes max over selected set
              from scratch each step: sum_k (N-k)*k similarity evals.
    incr:     incremental max / Gram update: each step only compares
              candidates with the newly selected passage: sum_k (N-k).
    density:  QMMR-inspired as written: quadratic form v^T rho v costs
              d^2 multiply-adds per candidate per step.
    swap:     QMMR-pure: every similarity eval is a SWAP test with
              `shots` circuit executions, each needing O(d) state prep.
    """
    naive_evals = sum((N - k) * k for k in range(K))
    incr_evals = sum(N - k for k in range(K))
    return dict(
        naive_evals=naive_evals,
        incr_evals=incr_evals,
        naive_flops=naive_evals * d,
        incr_flops=incr_evals * d,
        density_flops=sum(N - k for k in range(K)) * d * d,
        density_gram_flops=incr_evals * d,
        swap_circuits=naive_evals + sum(N - k for k in range(K)),
        swap_shots=(naive_evals + sum(N - k for k in range(K))) * shots,
    )
