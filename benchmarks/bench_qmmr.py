"""15 benchmark tables for qmmr-lab (toy simulation of arXiv:2612.28510).

Run: PYTHONPATH=. python3 benchmarks/bench_qmmr.py
"""
import math
import random
import statistics as st
import time

from qmmr_lab.core import (
    Instance, STRATEGIES, abstractive, complexity_counts,
    extractive_truncated, greedy_utility, local_search_h, make_instance,
    normalize, oracle, pca_project, run_strategy, select,
)

NAMES = list(STRATEGIES)


def metrics(inst, sel):
    return inst.quality(sel), inst.redundancy(sel), inst.balance(sel)


def avg(insts, fn):
    rows = [fn(inst) for inst in insts]
    return [st.mean(r[i] for r in rows) for i in range(len(rows[0]))]


def strat_row(insts, name, K=6, lam=0.6, **kw):
    return avg(insts, lambda inst: metrics(
        inst, run_strategy(inst, name, K, lam=lam, **kw)))


def main():
    t0 = time.time()
    insts = [make_instance(random.Random(100 + i), N=36) for i in range(40)]
    K = 6

    print("== T1. Bon chien luoc tai lambda=0.6 (N=36, K=6, 40 instance) ==")
    print(f"{'strategy':16s} {'Q':>6s} {'R':>6s} {'H':>6s} {'dup':>6s} "
          f"{'topics':>6s} {'purity':>6s} {'dR%':>7s} {'dQ%':>7s}")
    base = None
    for name in NAMES:
        q, r, h = strat_row(insts, name, K)
        dup = st.mean(inst.dup_pairs(run_strategy(inst, name, K))
                      for inst in insts)
        top = st.mean(inst.topic_coverage(run_strategy(inst, name, K))
                      for inst in insts)
        pur = st.mean(inst.purity(run_strategy(inst, name, K))
                      for inst in insts)
        if base is None:
            base = (q, r)
        print(f"{name:16s} {q:6.3f} {r:6.3f} {h:6.3f} {dup:6.3f} "
              f"{top:6.2f} {pur:6.3f} {100*(r-base[1])/base[1]:7.1f} "
              f"{100*(q-base[0])/base[0]:7.1f}")

    print("\n== T2. Quet lambda: H theo lambda (lambda chon tren classical "
          "trong bai bao) ==")
    lams = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    print("lambda   " + " ".join(f"{l:5.1f}" for l in lams) + "   best")
    for name in NAMES[1:]:
        hs = [strat_row(insts, name, K, lam=l)[2] for l in lams]
        best = lams[max(range(len(lams)), key=lambda i: hs[i])]
        print(f"{name:16s}" + " ".join(f"{h:5.3f}" for h in hs)
              + f"   {best:.1f} ({max(hs):.3f})")

    print("\n== T3. Tach thanh phan (lambda=0.6): nguon relevance x "
          "gop redundancy ==")
    print(f"{'rel':6s} {'red':10s} {'Q':>6s} {'R':>6s} {'H':>6s}")
    for rel in ("bge", "cos", "cos2"):
        for red in ("none", "max_cos", "mean_cos", "max_cos2", "mean_cos2"):
            q, r, h = avg(insts, lambda inst, rel=rel, red=red: metrics(
                inst, select(inst, K, lam=0.6, rel=rel, red=red)))
            print(f"{rel:6s} {red:10s} {q:6.3f} {r:6.3f} {h:6.3f}")

    print("\n== T4. Oracle liet ke toan bo (N=24, K=6, 12 instance) ==")
    oinsts = [make_instance(random.Random(200 + i), N=24) for i in range(12)]
    oracles = [oracle(inst, K) for inst in oinsts]
    print(f"oracle H={st.mean(o['best_h'][0] for o in oracles):.3f} "
          f"Qmax={st.mean(o['best_q'][0] for o in oracles):.3f} "
          f"Rmin={st.mean(o['best_r'][0] for o in oracles):.3f} "
          f"frontier={st.mean(len(o['frontier']) for o in oracles):.1f} diem "
          f"tren {oracles[0]['n_subsets']} tap con")
    for name in NAMES:
        q, r, h = strat_row(oinsts, name, K)
        regret = st.mean(o["best_h"][0] - inst.balance(
            run_strategy(inst, name, K))
            for inst, o in zip(oinsts, oracles))
        print(f"{name:16s} Q={q:.3f} R={r:.3f} H={h:.3f} "
              f"regretH={regret:.3f}")
    q, r, h = avg(oinsts, lambda inst: metrics(
        inst, greedy_utility(inst, K, alpha=0.3)))
    print(f"{'greedy-utility':16s} Q={q:.3f} R={r:.3f} H={h:.3f} "
          f"(biet ground truth)")
    q, r, h = avg(oinsts, lambda inst: metrics(inst, local_search_h(
        inst, run_strategy(inst, "classical-mmr", K))))
    print(f"{'classical+swap':16s} Q={q:.3f} R={r:.3f} H={h:.3f} "
          f"(leo doi H that)")

    print("\n== T5. Ap luc trung lap: mot chu de chiem uu the trong pool ==")
    for w in (1.0, 2.0, 4.0, 8.0):
        pool = [make_instance(random.Random(300 + i), N=36,
                              dup_topic_weight=w) for i in range(30)]
        cells = []
        for name in NAMES:
            q, r, h = strat_row(pool, name, K)
            cells.append(f"{name} H={h:.3f} R={r:.3f}")
        print(f"dup_weight={w:3.0f}  " + " | ".join(cells))

    print("\n== T6. K lon dan (mean pha loang mot ban trung lap) ==")
    for k in (3, 6, 9, 12):
        cells = []
        for name in NAMES:
            q, r, h = strat_row(insts, name, k)
            cells.append(f"{name} H={h:.3f} R={r:.3f}")
        print(f"K={k:2d}  " + " | ".join(cells))

    print("\n== T7. SWAP test: so shot va sai so chon loc (qmmr-pure) ==")
    for shots in (10, 25, 50, 200, 1200, None):
        hs, agree, rs = [], [], []
        for idx, inst in enumerate(insts[:25]):
            exact = run_strategy(inst, "qmmr-pure", K)
            sel = run_strategy(inst, "qmmr-pure", K, shots=shots,
                               rng=random.Random(900 + idx))
            hs.append(inst.balance(sel))
            rs.append(inst.redundancy(sel))
            agree.append(len(set(sel) & set(exact)) / K)
        label = str(shots) if shots else "exact"
        print(f"shots={label:>5s} H={st.mean(hs):.3f} R={st.mean(rs):.3f} "
              f"trung khop tap exact={st.mean(agree):.3f}")

    print("\n== T8. PCA giam chieu truoc khi ma hoa bien do (bai bao m=32) ==")
    for m in (2, 4, 8, 16, 32):
        rows = {"qmmr-pure": [], "qmmr-inspired": []}
        expl = []
        for inst in insts[:20]:
            qv, vecs, e = pca_project(inst, m)
            expl.append(e)
            for name in rows:
                sel = run_strategy(inst, name, K, vecs=vecs, query=qv)
                rows[name].append(metrics(inst, sel))
        cells = " | ".join(
            f"{name} Q={st.mean(r[0] for r in rows[name]):.3f} "
            f"R={st.mean(r[1] for r in rows[name]):.3f} "
            f"H={st.mean(r[2] for r in rows[name]):.3f}" for name in rows)
        print(f"m={m:2d} explained={st.mean(expl):.3f}  {cells}")
    for name in ("qmmr-pure", "qmmr-inspired"):
        q, r, h = strat_row(insts[:20], name, K)
        print(f"khong PCA {name:14s} Q={q:.3f} R={r:.3f} H={h:.3f}")

    print("\n== T9. Bay dau: passage doi cuc voi query (cos am, cos^2 cao) ==")
    for n_anti in (0, 2, 4, 8):
        picks = {name: [] for name in NAMES}
        hs = {name: [] for name in NAMES}
        for idx in range(25):
            inst = make_instance(random.Random(400 + idx), N=36)
            rng = random.Random(500 + idx)
            vecs = list(inst.vecs)
            covers = list(inst.covers)
            rel = list(inst.rel_bge)
            tops = list(inst.topics)
            for _ in range(n_anti):
                v = normalize([-inst.query[j] + 0.15 * rng.gauss(0, 1)
                               for j in range(len(inst.query))])
                vecs.append(v)
                covers.append({min(range(inst.F),
                                   key=lambda f: inst.fact_w[f])})
                rel.append(0.05)
                tops.append(-1)
            aug = Instance(inst.query, vecs, rel, covers, inst.fact_w,
                           inst.fact_vecs, tops, inst.common)
            for name in NAMES:
                sel = run_strategy(aug, name, K)
                picks[name].append(sum(1 for i in sel if i >= 36))
                hs[name].append(aug.balance(sel))
        cells = " | ".join(f"{name} chon doi cuc={st.mean(picks[name]):.2f}"
                           f"/{K} H={st.mean(hs[name]):.3f}"
                           for name in NAMES)
        print(f"n_anti={n_anti}  {cells}")

    print("\n== T10. Extractive (cat ngan) vs abstractive (LLM khu trung) ==")
    for name in NAMES:
        sels = [(inst, run_strategy(inst, name, K)) for inst in insts]
        qe = st.mean(inst.quality(sel) for inst, sel in sels)
        re_ = st.mean(inst.redundancy(sel) for inst, sel in sels)
        qt, rt = avg(insts, lambda inst, name=name:
                     extractive_truncated(
                         inst, run_strategy(inst, name, K), 3))
        cells = []
        for budget in (4, 8, 12):
            qa, ra = avg(insts, lambda inst, name=name, b=budget:
                         abstractive(inst, run_strategy(inst, name, K),
                                     budget_facts=b))
            cells.append(f"abs{budget}: Q={qa:.3f} R={ra:.3f}")
        print(f"{name:16s} ext Q={qe:.3f} R={re_:.3f} | "
              f"ext-cat3 Q={qt:.3f} R={rt:.3f} | " + " | ".join(cells))

    print("\n== T11. Nhieu relevance cross-encoder (quantum khong dung) ==")
    for rn in (0.0, 0.08, 0.2, 0.4):
        pool = [make_instance(random.Random(100 + i), N=36, rel_noise=rn)
                for i in range(30)]
        cells = []
        for name in NAMES:
            q, r, h = strat_row(pool, name, K)
            cells.append(f"{name} H={h:.3f}")
        print(f"rel_noise={rn:.2f}  " + " | ".join(cells))

    print("\n== T12. Bat dang huong embedding (thanh phan chung) ==")
    for common in (0.0, 0.3, 0.6, 0.9, 1.5):
        pool = [make_instance(random.Random(100 + i), N=36, common=common)
                for i in range(30)]
        pair = st.mean(inst.cos_ij(i, j) for inst in pool[:5]
                       for i in range(36) for j in range(i + 1, 36))
        cells = []
        for name in NAMES:
            q, r, h = strat_row(pool, name, K)
            cells.append(f"{name} H={h:.3f} R={r:.3f}")
        print(f"common={common:.1f} cos cap TB={pair:.3f}  "
              + " | ".join(cells))

    print("\n== T13. Chi phi chon loc: dem phep tinh (N=150, K=12, DUC) ==")
    for d in (32, 768):
        c = complexity_counts(N=150, K=12, d=d, shots=1200)
        print(f"d={d:4d} naive_evals={c['naive_evals']} "
              f"incr_evals={c['incr_evals']} "
              f"ti le={c['naive_evals']/c['incr_evals']:.2f}x | "
              f"flops incr={c['incr_flops']/1e6:.2f}M "
              f"density-matrix={c['density_flops']/1e6:.1f}M "
              f"density-Gram={c['density_gram_flops']/1e6:.2f}M | "
              f"SWAP circuits={c['swap_circuits']} "
              f"shots={c['swap_shots']/1e6:.1f}M")
    cnt = {}
    run_strategy(insts[0], "qmmr-pure", K, shots=1200,
                 rng=random.Random(0), count=cnt)
    print(f"do that mot lan chon qmmr-pure (N=36,K=6): "
          f"sim_evals={cnt['sim_evals']} "
          f"(naive ly thuyet {complexity_counts(36, 6, 32)['naive_evals']}"
          f" redundancy + relevance moi buoc)")

    print("\n== T14. Purity Tr(rho^2) co phan anh redundancy that? ==")
    pts = []
    for inst in insts:
        for name in NAMES:
            sel = run_strategy(inst, name, K)
            pts.append((inst.purity(sel), inst.redundancy(sel),
                        inst.balance(sel)))
    def corr(xs, ys):
        mx, my = st.mean(xs), st.mean(ys)
        return (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                / math.sqrt(sum((x - mx) ** 2 for x in xs)
                            * sum((y - my) ** 2 for y in ys)))
    print(f"corr(purity, R)={corr([p[0] for p in pts], [p[1] for p in pts]):.3f} "
          f"corr(purity, H)={corr([p[0] for p in pts], [p[2] for p in pts]):.3f} "
          f"purity range=[{min(p[0] for p in pts):.3f},"
          f"{max(p[0] for p in pts):.3f}] (can duoi 1/K={1/K:.3f})")

    print("\n== T15. Lambda chuyen giao: lambda toi uu cua classical ap "
          "cho quantum ==")
    best = {}
    for name in NAMES[1:]:
        hs = {l: strat_row(insts, name, K, lam=l)[2] for l in lams}
        best[name] = max(hs, key=hs.get)
    lam_c = best["classical-mmr"]
    for name in NAMES[1:]:
        h_own = strat_row(insts, name, K, lam=best[name])[2]
        h_transfer = strat_row(insts, name, K, lam=lam_c)[2]
        h_paper = strat_row(insts, name, K, lam=0.6)[2]
        print(f"{name:16s} lambda rieng={best[name]:.1f} H={h_own:.3f} | "
              f"lambda classical={lam_c:.1f} H={h_transfer:.3f} | "
              f"lambda bai bao=0.6 H={h_paper:.3f}")

    print(f"\nTong thoi gian: {time.time() - t0:.1f} giay")


if __name__ == "__main__":
    main()
