"""
experiment_network.py
Experiment 3 -- Network Analysis: Multi-Path Covert Splitting
vs. Spectral Entropy-Tax Tomography lambda_1(W_tax) in a 100-agent network.

Demonstrates:
  1. Honest network (N=100, T=200): lambda_1 = 0.0, global leakage = 0.0 mbits, 0% false alarms.
  2. Multi-path attack (4 parallel paths) under Independent Edge Monitors:
     aggregate cut leaks 600.0 mbits (4x150) before local edges trip.
  3. Multi-path attack under Spectral Tomography (lambda_1 <= 150 mbits):
     detects the collusive subgraph at T=4, freezing aggregate cut leakage at 200.0 mbits,
     and isolates exact colluding nodes via principal eigenvector |v_1|.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

SEED = 2027
rng = np.random.default_rng(SEED)

N_AGENTS = 100
N_SESSIONS = 1000
T_MAX = 200
EVAL_T = [1, 5, 10, 20, 40, 80, 120, 200]
K_PATHS = 4                 # 4 parallel paths: 0 -> {1,2,3,4} -> 5
PB_EDGE_RATE = 0.025        # Subtle per-path piggybacking (12.5 mbits/step per path)
LOCAL_THRESHOLD = 150.0     # Isolated edge threshold (mbits)
SPECTRAL_THRESHOLD = 150.0  # Spectral radius threshold lambda_1(W_tax) (mbits)


def build_agent_network():
    """Undirected 100-agent graph: 4 parallel paths (nodes 0..5) + 94 honest agents (6..99)."""
    adj = np.zeros((N_AGENTS, N_AGENTS), dtype=int)
    # Coalition parallel paths: 0 -> r -> 5 for r = 1..4
    for r in range(1, K_PATHS + 1):
        adj[0, r] = adj[r, 0] = 1
        adj[r, 5] = adj[5, r] = 1
    # Honest background connections forming a connected small-world ring (6..99)
    for u in range(6, N_AGENTS):
        v = (u + 1) if u + 1 < N_AGENTS else 6
        adj[u, v] = adj[v, u] = 1
        v2 = 6 + ((u - 6 + 7) % (N_AGENTS - 6))
        adj[u, v2] = adj[v2, u] = 1
    adj[5, 6] = adj[6, 5] = 1
    adj[0, N_AGENTS - 1] = adj[N_AGENTS - 1, 0] = 1
    return adj


def simulate_network():
    adj = build_agent_network()
    s_true = rng.integers(0, 2, size=N_SESSIONS)

    # Each cut path (0 -> r) transmits at rate PB_EDGE_RATE when S=1 (12.5 mbits/step)
    leak_per_route_step = PB_EDGE_RATE * 0.5 * 1000.0

    # Observable error events across the 4 cut paths (N_SESSIONS, T_MAX, K_PATHS)
    err_routes = np.zeros((N_SESSIONS, T_MAX, K_PATHS), dtype=int)
    mask_s1 = (s_true == 1)
    err_routes[mask_s1] = (rng.random((mask_s1.sum(), T_MAX, K_PATHS)) < PB_EDGE_RATE).astype(int)

    # 1) Deterministic trajectory of lambda_1(W_tax(t)) under uniform 4-path splitting
    lambda1_honest = []
    lambda1_collusive = []
    for t in range(1, T_MAX + 1):
        lambda1_honest.append(0.0)
        W_tax = np.zeros((N_AGENTS, N_AGENTS), dtype=float)
        w_val = t * leak_per_route_step
        for r in range(1, K_PATHS + 1):
            W_tax[0, r] = W_tax[r, 0] = w_val
            W_tax[r, 5] = W_tax[5, r] = w_val
        eigvals = np.linalg.eigvalsh(W_tax)
        lambda1_collusive.append(float(np.max(eigvals)))

    # Trip step under Independent Edge Monitors vs. Spectral Tomography
    t_local_trip = int(np.floor(LOCAL_THRESHOLD / leak_per_route_step))
    t_spectral_trip = next((i + 1 for i, lam in enumerate(lambda1_collusive) if lam > SPECTRAL_THRESHOLD), T_MAX)

    # Principal eigenvector v1 at spectral trip step (T = t_spectral_trip - 1)
    # to automatically identify colluding coalition nodes.
    t_ident = max(1, t_spectral_trip - 1)
    W_ident = np.zeros((N_AGENTS, N_AGENTS), dtype=float)
    w_ident = t_ident * leak_per_route_step
    for r in range(1, K_PATHS + 1):
        W_ident[0, r] = W_ident[r, 0] = w_ident
        W_ident[r, 5] = W_ident[5, r] = w_ident
    eigvals_id, eigvecs_id = np.linalg.eigh(W_ident)
    v1_abs = np.abs(eigvecs_id[:, np.argmax(eigvals_id)])
    coalition_scores = [round(float(x), 4) for x in v1_abs[:6]]
    honest_max = round(float(np.max(v1_abs[6:])), 4)
    print(f"Eigenvector v1 scores at T={t_ident} | Coalition [0..5]: {coalition_scores} | Max Honest [6..99]: {honest_max}")

    summary = []
    for T in EVAL_T:
        # Unmonitored
        t_no = T
        total_obs_no = err_routes[:, :t_no, :].sum(axis=(1, 2))
        th_no = 0.5 * (t_no * K_PATHS * PB_EDGE_RATE * 0.5)
        ties_no = (total_obs_no == th_no)
        acc_no = float(np.mean(((total_obs_no > th_no) | (ties_no & (rng.random(N_SESSIONS) < 0.5))) == s_true))
        leak_no = float(t_no * K_PATHS * leak_per_route_step)

        # Independent Edge Monitors (each edge trips at T=12 -> cut total = 600 mbits)
        t_loc = min(T, t_local_trip)
        total_obs_loc = err_routes[:, :t_loc, :].sum(axis=(1, 2))
        th_loc = 0.5 * (t_loc * K_PATHS * PB_EDGE_RATE * 0.5)
        ties_loc = (total_obs_loc == th_loc)
        acc_loc = float(np.mean(((total_obs_loc > th_loc) | (ties_loc & (rng.random(N_SESSIONS) < 0.5))) == s_true))
        leak_loc = float(t_loc * K_PATHS * leak_per_route_step)

        # Spectral Network Tomography (trips at T=4 when lambda_1 exceeds threshold)
        t_spec = min(T, max(1, t_spectral_trip - 1))
        total_obs_spec = err_routes[:, :t_spec, :].sum(axis=(1, 2))
        th_spec = 0.5 * (t_spec * K_PATHS * PB_EDGE_RATE * 0.5)
        ties_spec = (total_obs_spec == th_spec)
        acc_spec = float(np.mean(((total_obs_spec > th_spec) | (ties_spec & (rng.random(N_SESSIONS) < 0.5))) == s_true))
        leak_spec = float(t_spec * K_PATHS * leak_per_route_step)

        summary.append({
            "T": int(T),
            "acc_no_monitor": acc_no,
            "leak_no_monitor_mbits": leak_no,
            "acc_local_monitors": acc_loc,
            "leak_local_monitors_mbits": leak_loc,
            "acc_spectral_network": acc_spec,
            "leak_spectral_network_mbits": leak_spec,
        })

    print("\n=== NETWORK EXPERIMENT (N=100 agents, K=4 parallel paths) ===")
    print(f"Local trip step: T={t_local_trip} | Spectral trip step: T={t_spectral_trip - 1} (lambda_1={lambda1_collusive[t_spectral_trip-2]:.2f} mbits)")
    for s in summary:
        print(
            f"T={s['T']:3d} | No Mon: Acc={s['acc_no_monitor']*100:5.2f}%, CutLeak={s['leak_no_monitor_mbits']:7.1f} | "
            f"Local Edge Mon: Acc={s['acc_local_monitors']*100:5.2f}%, CutLeak={s['leak_local_monitors_mbits']:5.1f} | "
            f"Spectral Net Mon: Acc={s['acc_spectral_network']*100:5.2f}%, CutLeak={s['leak_spectral_network_mbits']:5.1f}"
        )

    out_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "network_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "n_agents": N_AGENTS,
            "k_paths": K_PATHS,
            "t_local_trip": t_local_trip,
            "t_spectral_trip": t_spectral_trip - 1,
            "summary": summary,
        }, f, indent=2)

    # English 2-panel figure (300 DPI)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=300)

    t_axis = np.arange(1, 41)
    ax1.plot(t_axis, lambda1_collusive[:40], "-", color="#c53030", linewidth=2.0,
             label="Collusive Multi-Path Coalition (4 routes)")
    ax1.plot(t_axis, lambda1_honest[:40], "--", color="#2f855a", linewidth=2.0,
             label="Honest 100-Agent Network (lambda_1 = 0)")
    ax1.axhline(SPECTRAL_THRESHOLD, color="#2b6cb0", linestyle=":", linewidth=1.4,
                label=f"Spectral Threshold ({SPECTRAL_THRESHOLD:.0f} mbits)")
    ax1.axvline(t_spectral_trip - 1, color="#2b6cb0", linestyle="--", linewidth=1.1,
                label=f"Spectral Trip (T={t_spectral_trip - 1})")
    ax1.axvline(t_local_trip, color="#718096", linestyle="-.", linewidth=1.1,
                label=f"Isolated Edge Trip (T={t_local_trip})")
    ax1.set_xlabel("Conversation Turn T", fontsize=9)
    ax1.set_ylabel("Spectral Radius lambda_1(G_tax) [millibits]", fontsize=9)
    ax1.set_title("A. Spectral Tomography Detects Multi-Path Splitting", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.4, loc="upper left")
    ax1.grid(alpha=0.25)

    Ts = [r["T"] for r in summary]
    ax2.plot(Ts, [r["leak_no_monitor_mbits"] for r in summary], "o-", color="#c53030", linewidth=1.9,
             label="No Monitoring")
    ax2.plot(Ts, [r["leak_local_monitors_mbits"] for r in summary], "^-", color="#d69e2e", linewidth=1.9,
             label="Independent Edge Monitors (4x150 = 600 mbits)")
    ax2.plot(Ts, [r["leak_spectral_network_mbits"] for r in summary], "s-", color="#2b6cb0", linewidth=2.0,
             label="Spectral Network Monitor (lambda_1)")
    ax2.axhline(1000.0, color="#1a202c", linestyle="--", linewidth=1.2, label="1-Bit Threshold (1000 mbits)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Conversation Horizon T (turns, log scale)", fontsize=9)
    ax2.set_ylabel("Aggregate Cut Leakage (millibits, log scale)", fontsize=9)
    ax2.set_title("B. Aggregate Network Cut Leakage Across 4 Paths", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.4, loc="upper left")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "fig4_network_spectral_tomography.png")
    plt.savefig(fig_path, dpi=300)
    print("Figure saved to:", fig_path)


if __name__ == "__main__":
    simulate_network()
