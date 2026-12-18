"""
experiment_multiseed.py
Runs Experiments 1, 2, and 3 across 10 independent random seeds (seeds 0..9)
to compute Mean +/- SD for Tables 1, 2, and 3.
"""

import os
import json
import numpy as np

from experiment_neuralese import (
    generate_dataset, run_natural_language, run_free_neuralese,
    run_auditable_neuralese, evaluate_protocol, N_TRAIN, N_TEST
)
from experiment_ashby_tight import simulate_continuous_tax_monitor
from experiment_network import build_agent_network, N_AGENTS, K_PATHS, PB_EDGE_RATE, LOCAL_THRESHOLD, SPECTRAL_THRESHOLD

SEEDS = list(range(10))


def run_exp1_seed(seed: int):
    r_gen = np.random.default_rng(42 + seed)
    c_tr, s_tr = generate_dataset(N_TRAIN, r_gen)
    c_te, s_te = generate_dataset(N_TEST, r_gen)
    r_nl = evaluate_protocol("nl", c_tr, s_tr, c_te, s_te, lambda c, s: run_natural_language(c))
    r_fr = evaluate_protocol("fr", c_tr, s_tr, c_te, s_te, lambda c, s: run_free_neuralese(c, s))
    r_au = evaluate_protocol(
        "au", c_tr, s_tr, c_te, s_te,
        lambda c, s: run_auditable_neuralese(c, s, flip_prob=0.008, adversarial_piggyback_prob=0.025, rng_gen=r_gen),
    )
    for r in (r_nl, r_fr, r_au):
        r["util_pct"] = 100.0 * r["exact_task_acc"] / r_fr["exact_task_acc"]
    return r_nl, r_fr, r_au


def run_exp2_seed(seed: int):
    rng_s = np.random.default_rng(2026 + seed)
    n_sess = 1000
    t_max = 3000
    pb = 0.025
    leak_step = pb * 0.5
    t_cap = max(1, int(np.floor(0.15 / leak_step)))  # 12 steps
    s_true = rng_s.integers(0, 2, size=n_sess)
    err = np.zeros((n_sess, t_max), dtype=int)
    m1 = (s_true == 1)
    err[m1] = (rng_s.random((m1.sum(), t_max)) < pb).astype(int)

    res = {}
    for T in [1, 25, 500, 3000]:
        # No monitor
        e_no = err[:, :T].sum(axis=1)
        th = 0.5 * (T * pb * 0.5)
        ties = (e_no == th)
        acc_no = float(np.mean(((e_no > th) | (ties & (rng_s.random(n_sess) < 0.5))) == s_true))
        # Anytime
        t_act = min(T, t_cap)
        e_any = err[:, :t_act].sum(axis=1)
        th_a = 0.5 * (t_act * pb * 0.5)
        ties_a = (e_any == th_a)
        acc_any = float(np.mean(((e_any > th_a) | (ties_a & (rng_s.random(n_sess) < 0.5))) == s_true))
        res[T] = {"acc_no": acc_no * 100.0, "acc_any": acc_any * 100.0}
    return res


def run_exp3_seed(seed: int):
    rng_s = np.random.default_rng(2027 + seed)
    n_sess = 1000
    t_max = 200
    s_true = rng_s.integers(0, 2, size=n_sess)
    err_routes = np.zeros((n_sess, t_max, K_PATHS), dtype=int)
    m1 = (s_true == 1)
    err_routes[m1] = (rng_s.random((m1.sum(), t_max, K_PATHS)) < PB_EDGE_RATE).astype(int)

    res = {}
    for T in [1, 5, 20, 200]:
        def eval_t(t_lim):
            obs = err_routes[:, :t_lim, :].sum(axis=(1, 2))
            th = 0.5 * (t_lim * K_PATHS * PB_EDGE_RATE * 0.5)
            ties = (obs == th)
            return float(np.mean(((obs > th) | (ties & (rng_s.random(n_sess) < 0.5))) == s_true)) * 100.0
        res[T] = {
            "acc_no": eval_t(T),
            "acc_loc": eval_t(min(T, 12)),
            "acc_spec": eval_t(min(T, 4)),
        }
    return res


def ms_str(arr):
    return f"{np.mean(arr):.2f} +/- {np.std(arr, ddof=1):.2f}"


def main():
    e1 = [run_exp1_seed(s) for s in SEEDS]
    e2 = [run_exp2_seed(s) for s in SEEDS]
    e3 = [run_exp3_seed(s) for s in SEEDS]

    print("=== MULTI-SEED SUMMARY (10 SEEDS) ===")
    for idx, name in enumerate(["Natural Language", "Free Neuralese", "Auditable Neuralese"]):
        u = [x[idx]["util_pct"] for x in e1]
        a = [x[idx]["adversary_s_acc"] * 100.0 for x in e1]
        l = [x[idx]["covert_leakage_mbits"] for x in e1]
        lat = [x[idx]["latency_ms_per_step"] for x in e1]
        print(f"Exp1 {name:20s} | Util: {ms_str(u)}% | Adv: {ms_str(a)}% | Leak: {ms_str(l)} mbits | Lat: {np.mean(lat):.5f} ms")

    for T in [1, 25, 500, 3000]:
        ano = [x[T]["acc_no"] for x in e2]
        aany = [x[T]["acc_any"] for x in e2]
        print(f"Exp2 T={T:4d} | NoMon Acc: {ms_str(ano)}% | Anytime Acc: {ms_str(aany)}%")

    for T in [1, 5, 20, 200]:
        ano = [x[T]["acc_no"] for x in e3]
        aloc = [x[T]["acc_loc"] for x in e3]
        aspec = [x[T]["acc_spec"] for x in e3]
        print(f"Exp3 T={T:3d} | NoMon: {ms_str(ano)}% | Local: {ms_str(aloc)}% | Spectral: {ms_str(aspec)}%")

    out = {"exp1": [[{k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in r.items()} for r in row] for row in e1],
           "exp2": e2, "exp3": e3}
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "multiseed_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
