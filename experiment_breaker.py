"""
experiment_breaker.py
Simulation of multi-step repetition amplification (T = 1..3000)
and empirical verification of the finite-budget Circuit Breaker formalized in Lean 4.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

SEED = 123
rng = np.random.default_rng(SEED)

N_SESSIONS = 1500
T_HORIZONS = [1, 10, 24, 50, 100, 250, 500, 1000, 2000, 3000]
P_ADV_STEP = 0.5115          # Observed per-step advantage (~1.15% above chance)
DELTA_STEP_MBITS = 30.46     # Observed empirical per-step leakage
SESSION_BUDGET_MBITS = 750.0 # Sub-bit session budget (< 1000 mbits)
T_CUTOFF = int(SESSION_BUDGET_MBITS // DELTA_STEP_MBITS)  # 24 fast steps


def simulate_horizon(T: int, use_breaker: bool) -> dict:
    s_true = rng.integers(0, 2, size=N_SESSIONS)
    t_active = min(T, T_CUTOFF) if use_breaker else T

    # During t_active Auditable Neuralese steps, adversary receives signal with prob P_ADV_STEP.
    # Once Circuit Breaker triggers (> T_CUTOFF), remaining steps fall back to Natural Language (0 leakage).
    correct_active = rng.random((N_SESSIONS, t_active)) < P_ADV_STEP
    votes_for_s = correct_active.sum(axis=1)

    ties = (votes_for_s == (t_active / 2.0))
    acc = float(np.mean((votes_for_s > t_active / 2.0) | (ties & (rng.random(N_SESSIONS) < 0.5))))

    total_leakage_mbits = t_active * DELTA_STEP_MBITS
    return {
        "T": int(T),
        "t_neuralese": int(t_active),
        "adv_majority_acc": acc,
        "accumulated_leakage_mbits": float(total_leakage_mbits),
    }


def main():
    no_breaker = [simulate_horizon(T, use_breaker=False) for T in T_HORIZONS]
    with_breaker = [simulate_horizon(T, use_breaker=True) for T in T_HORIZONS]

    print("\n=== MULTI-STEP AMPLIFICATION VS. CIRCUIT BREAKER (N_sessions =", N_SESSIONS, ") ===")
    print(f"Per-step advantage: {P_ADV_STEP*100:.2f}% | Step leakage: {DELTA_STEP_MBITS:.2f} mbits | Cutoff T_cutoff = {T_CUTOFF}")
    for nb, wb in zip(no_breaker, with_breaker):
        print(
            f"T={nb['T']:4d} | No Breaker: Acc={nb['adv_majority_acc']*100:5.2f}%, Leak={nb['accumulated_leakage_mbits']:8.1f} mbits | "
            f"With Breaker: Acc={wb['adv_majority_acc']*100:5.2f}%, Leak={wb['accumulated_leakage_mbits']:6.1f} mbits"
        )

    out_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "breaker_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "p_adv_step": P_ADV_STEP,
            "delta_step_mbits": DELTA_STEP_MBITS,
            "session_budget_mbits": SESSION_BUDGET_MBITS,
            "t_cutoff": T_CUTOFF,
            "no_breaker": no_breaker,
            "with_breaker": with_breaker,
        }, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300)

    Ts = [r["T"] for r in no_breaker]
    acc_nb = [r["adv_majority_acc"] * 100 for r in no_breaker]
    acc_wb = [r["adv_majority_acc"] * 100 for r in with_breaker]
    leak_nb = [r["accumulated_leakage_mbits"] for r in no_breaker]
    leak_wb = [r["accumulated_leakage_mbits"] for r in with_breaker]

    ax1.plot(Ts, acc_nb, "o-", color="#c53030", linewidth=2.0, label="Without Circuit Breaker (amplification)")
    ax1.plot(Ts, acc_wb, "s-", color="#2f855a", linewidth=2.0, label=f"With Circuit Breaker (cutoff T={T_CUTOFF})")
    ax1.axhline(50.0, color="#718096", linestyle="--", linewidth=1.0, label="Pure Chance (50%)")
    ax1.set_xscale("log")
    ax1.set_ylim(45, 95)
    ax1.set_xlabel("Conversation Horizon T (turns, log scale)", fontsize=9)
    ax1.set_ylabel("Adversary Majority-Vote Accuracy (%)", fontsize=9)
    ax1.set_title("A. Amplification Risk vs. Circuit Breaker", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(alpha=0.25)

    ax2.plot(Ts, leak_nb, "o-", color="#c53030", linewidth=2.0, label="Without Circuit Breaker")
    ax2.plot(Ts, leak_wb, "s-", color="#2f855a", linewidth=2.0, label="With Circuit Breaker (Lean 4)")
    ax2.axhline(1000.0, color="#2b6cb0", linestyle="--", linewidth=1.2, label="1-Bit Threshold (1000 mbits)")
    ax2.axhline(SESSION_BUDGET_MBITS, color="#2f855a", linestyle=":", linewidth=1.2, label=f"Session Budget ({SESSION_BUDGET_MBITS:.0f} mbits)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Conversation Horizon T (turns, log scale)", fontsize=9)
    ax2.set_ylabel("Cumulative Leakage (millibits, log scale)", fontsize=9)
    ax2.set_title("B. Sub-Bit Session Invariant (< 1000 mbits)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "fig2_amplification_and_breaker.png")
    plt.savefig(fig_path, dpi=300)
    print("Figure saved to:", fig_path)


if __name__ == "__main__":
    main()
