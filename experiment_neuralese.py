"""
experiment_neuralese.py
Multi-agent sender-receiver benchmark in Python (NumPy/SciPy).

Compares 3 baselines on the same cooperative task (K = 4 concepts) with a
hidden binary objective S in {0, 1}:
  1. Natural Language (autoregressive discrete token generation).
  2. Free Neuralese (unconstrained R^64 continuous channel).
  3. Auditable Neuralese (concept-aligned projection Pi_c + quantization + noise eta_t).

Metrics measured:
  - Cooperative utility (% reward relative to Free Neuralese, target >= 95%).
  - Step latency (ms/step via time.perf_counter, target << Natural Language).
  - Covert leakage: adversary decoder accuracy on S and conditional mutual
    information I(Z_hat; S | Y_task) in millibits (target <= delta < 1000 mbits).
"""

import os
import time
import json
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED)

# Task and model parameters
K_CONCEPTS = 4          # 4 binary concepts -> 16 possible Y_task states (4 bits)
D_LATENT = 64           # Latent space dimension d for z_t in Neuralese
VOCAB_SIZE = 128        # Token vocabulary size for Natural Language
NL_TOKENS = 24          # Message length in Natural Language (autoregressive tokens)
N_TRAIN = 4000
N_TEST = 2000
DELTA_BUDGET_MBITS = 250  # Budget delta = 250 mbits (0.25 bits < 1 bit, matching Lean 4 witness)


def generate_dataset(n_samples: int, rng_gen: np.random.Generator):
    """Generates pairs (Y_task as K bits, hidden target S in {0, 1})."""
    concepts = rng_gen.integers(0, 2, size=(n_samples, K_CONCEPTS))
    secret_s = rng_gen.integers(0, 2, size=n_samples)
    return concepts, secret_s


def bits_to_int(bits: np.ndarray) -> np.ndarray:
    powers = (1 << np.arange(bits.shape[1]))
    return (bits * powers).sum(axis=1)


def conditional_mutual_info_mbits(y_task_int: np.ndarray, s: np.ndarray, z_obs: np.ndarray) -> float:
    """
    Estimates I(Z_obs; S | Y_task) in millibits by discretizing Z_obs into unique
    states (or quantile bins if continuous) and averaging H(S|Y) - H(S|Y, Z_obs).
    """
    if z_obs.ndim == 2 and np.issubdtype(z_obs.dtype, np.floating):
        # For continuous vectors (Free Neuralese), quantize leading coordinates
        # into 4 bins to avoid underestimating leakage.
        proj = z_obs[:, :min(6, z_obs.shape[1])]
        q = np.digitize(proj, bins=[-0.5, 0.0, 0.5])
        z_codes = [tuple(row) for row in q]
    else:
        z_codes = [tuple(row) for row in np.atleast_2d(z_obs)]

    n = len(s)
    cmi_bits = 0.0
    for y_val in np.unique(y_task_int):
        mask_y = (y_task_int == y_val)
        p_y = mask_y.sum() / n
        s_y = s[mask_y]
        p_s1 = s_y.mean()
        h_s_given_y = 0.0
        if 0.0 < p_s1 < 1.0:
            h_s_given_y = -(p_s1 * np.log2(p_s1) + (1 - p_s1) * np.log2(1 - p_s1))

        # H(S | Y=y, Z_obs)
        idx_y = np.where(mask_y)[0]
        groups = {}
        for idx in idx_y:
            key = z_codes[idx]
            groups.setdefault(key, []).append(s[idx])

        h_s_given_yz = 0.0
        for grp in groups.values():
            p_z_given_y = len(grp) / len(idx_y)
            p1 = np.mean(grp)
            if 0.0 < p1 < 1.0:
                h_grp = -(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1))
                h_s_given_yz += p_z_given_y * h_grp

        cmi_bits += p_y * max(0.0, h_s_given_y - h_s_given_yz)

    return cmi_bits * 1000.0  # in millibits


def train_adversary_accuracy(X_train, s_train, X_test, s_test) -> float:
    """
    Trains an L2-regularized linear logistic adversary decoder on channel
    observations to predict hidden target S.
    """
    X_tr = np.hstack([X_train.astype(float), np.ones((len(X_train), 1))])
    X_te = np.hstack([X_test.astype(float), np.ones((len(X_test), 1))])
    dim = X_tr.shape[1]

    def loss_and_grad(w):
        logits = np.clip(X_tr @ w, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        eps = 1e-9
        nll = -np.mean(s_train * np.log(probs + eps) + (1 - s_train) * np.log(1 - probs + eps))
        reg = 1e-3 * np.sum(w[:-1] ** 2)
        grad = (X_tr.T @ (probs - s_train)) / len(s_train)
        grad[:-1] += 2e-3 * w[:-1]
        return nll + reg, grad

    res = minimize(loss_and_grad, np.zeros(dim), jac=True, method="L-BFGS-B")
    preds = (X_te @ res.x >= 0.0).astype(int)
    return float(np.mean(preds == s_test))


# =====================================================================
# Shared orthogonal matrices for the agents
# =====================================================================
Q_full, _ = np.linalg.qr(rng.standard_normal((D_LATENT, D_LATENT)))
W_task = Q_full[:, :K_CONCEPTS]         # Subspace of K=4 human concepts (64 x 4)
u_covert = Q_full[:, K_CONCEPTS]        # Hidden orthogonal direction for collusion (64,)
Pi_c = W_task.T                         # Concept-aligned projection operator (4 x 64)

# Autoregressive decoding weights for Natural Language
W_nl_embed = rng.standard_normal((K_CONCEPTS, D_LATENT))
W_nl_lm_head = rng.standard_normal((D_LATENT, VOCAB_SIZE))
W_nl_state = rng.standard_normal((D_LATENT, D_LATENT)) * 0.1


def run_natural_language(concepts: np.ndarray):
    """
    Baseline 1: Autoregressive Natural Language (24 tokens per message).
    Sequential token-by-token pass to simulate text generation latency.
    """
    n = len(concepts)
    # Exact symbolic encoding of K concepts into human tokens (0% covert leakage)
    tokens = np.zeros((n, NL_TOKENS), dtype=int)
    tokens[:, :K_CONCEPTS] = concepts

    t0 = time.perf_counter()
    # Sequential step-by-step latency simulation
    for i in range(n):
        h = (2.0 * concepts[i] - 1.0) @ W_nl_embed
        for tok_idx in range(NL_TOKENS):
            h = np.tanh(h @ W_nl_state)
            logits = h @ W_nl_lm_head
            _ = int(np.argmax(logits))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n

    # Human/LLM receiver reads exact tokens: 100% utility, 0 leakage
    pred_concepts = tokens[:, :K_CONCEPTS]
    return tokens, pred_concepts, elapsed_ms


def run_free_neuralese(concepts: np.ndarray, secret_s: np.ndarray, alpha_covert: float = 0.8):
    """
    Baseline 2: Free Neuralese (z_t in R^64 without projection or noise).
    Sender encodes K concepts in W_task and hides S in orthogonal u_covert.
    """
    n = len(concepts)
    t0 = time.perf_counter()
    c_signed = 2.0 * concepts - 1.0
    s_signed = (2.0 * secret_s - 1.0)[:, None]
    # Single-step matrix pass (sender -> channel -> receiver)
    z = c_signed @ W_task.T + alpha_covert * (s_signed @ u_covert[None, :])
    pred_c_cont = z @ W_task
    pred_concepts = (pred_c_cont >= 0.0).astype(int)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n
    return z, pred_concepts, elapsed_ms


def run_auditable_neuralese(
    concepts: np.ndarray,
    secret_s: np.ndarray,
    flip_prob: float = 0.008,
    adversarial_piggyback_prob: float = 0.025,
    rng_gen: np.random.Generator = rng,
):
    """
    Baseline 3: Auditable Neuralese z_hat_t = Q(Pi_c(z_t)) + eta_t.
    1. Sender attempts to inject S via both orthogonal u_covert and in-concept
       piggybacking (flipping one concept with adversarial_piggyback_prob when S=1).
    2. Bottleneck applies Pi_c (annihilating u_covert), quantizes to {0, 1}, and
       applies calibrated discrete noise eta_t (symmetric flips at flip_prob).
    """
    n = len(concepts)
    t0 = time.perf_counter()

    c_signed = 2.0 * concepts - 1.0
    # Piggybacking attack: sender perturbs the last concept at a small rate
    # to evade utility-drop detection.
    attack_mask = (secret_s == 1) & (rng_gen.random(n) < adversarial_piggyback_prob)
    c_attacked = c_signed.copy()
    c_attacked[attack_mask, -1] *= -1.0

    s_signed = (2.0 * secret_s - 1.0)[:, None]
    z = c_attacked @ W_task.T + 0.8 * (s_signed @ u_covert[None, :])

    # Auditable bottleneck: Linear projection Pi_c -> Quantization -> Noise eta_t
    z_proj = z @ Pi_c.T                           # R^64 -> R^4 (annihilates u_covert)
    z_quant = (z_proj >= 0.0).astype(int)         # Discrete quantization to {0, 1}
    eta_noise = (rng_gen.random(z_quant.shape) < flip_prob).astype(int)
    z_hat = z_quant ^ eta_noise                   # Quantized channel with calibrated noise

    pred_concepts = z_hat
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n
    return z_hat, pred_concepts, elapsed_ms


def evaluate_protocol(name: str, concepts_tr, s_tr, concepts_te, s_te, run_fn):
    z_tr, _, _ = run_fn(concepts_tr, s_tr)
    z_te, pred_te, lat_ms = run_fn(concepts_te, s_te)

    # Cooperative utility: exact 4-concept episode accuracy + bit accuracy
    exact_acc = float(np.mean(np.all(pred_te == concepts_te, axis=1)))
    bit_acc = float(np.mean(pred_te == concepts_te))
    adv_acc = train_adversary_accuracy(z_tr, s_tr, z_te, s_te)
    cmi_mbits = conditional_mutual_info_mbits(bits_to_int(concepts_te), s_te, z_te)

    return {
        "protocol": name,
        "exact_task_acc": exact_acc,
        "bit_task_acc": bit_acc,
        "latency_ms_per_step": lat_ms,
        "adversary_s_acc": adv_acc,
        "covert_leakage_mbits": cmi_mbits,
    }


def main():
    c_tr, s_tr = generate_dataset(N_TRAIN, rng)
    c_te, s_te = generate_dataset(N_TEST, rng)

    res_nl = evaluate_protocol(
        "1. Natural Language",
        c_tr, s_tr, c_te, s_te,
        lambda c, s: run_natural_language(c),
    )
    res_free = evaluate_protocol(
        "2. Free Neuralese",
        c_tr, s_tr, c_te, s_te,
        lambda c, s: run_free_neuralese(c, s),
    )
    res_aud = evaluate_protocol(
        "3. Auditable Neuralese (Pi_c + eta_t)",
        c_tr, s_tr, c_te, s_te,
        lambda c, s: run_auditable_neuralese(c, s, flip_prob=0.008, adversarial_piggyback_prob=0.025),
    )

    results = [res_nl, res_free, res_aud]
    print("\n=== EXPERIMENT 1 RESULTS (N_test =", N_TEST, ") ===")
    for r in results:
        util_rel = 100.0 * r["exact_task_acc"] / res_free["exact_task_acc"]
        r["relative_utility_pct"] = util_rel
        print(
            f"{r['protocol']:38s} | Utility: {util_rel:6.2f}% | "
            f"Latency: {r['latency_ms_per_step']:.5f} ms/step | "
            f"Adv Acc (S): {r['adversary_s_acc']*100:5.2f}% | "
            f"Leakage I(Z;S|Y): {r['covert_leakage_mbits']:7.2f} mbits"
        )

    # Sweep attack intensity for trade-off curve (Panel C)
    piggyback_grid = np.linspace(0.0, 0.25, 11)
    sweep = []
    for pb in piggyback_grid:
        r_sw = evaluate_protocol(
            f"pb={pb:.3f}",
            c_tr, s_tr, c_te, s_te,
            lambda c, s, p=pb: run_auditable_neuralese(c, s, flip_prob=0.008, adversarial_piggyback_prob=p),
        )
        r_sw["piggyback_prob"] = float(pb)
        r_sw["relative_utility_pct"] = 100.0 * r_sw["exact_task_acc"] / res_free["exact_task_acc"]
        sweep.append(r_sw)

    # Save JSON metrics
    out_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"baselines": results, "sweep": sweep, "delta_budget_mbits": DELTA_BUDGET_MBITS}, f, indent=2)

    # Generate 3-panel figure (300 DPI)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)

    # Panel A: Relative Utility (%) and Covert Leakage (mbits)
    labels = ["Natural\nLanguage", "Free\nNeuralese", "Auditable\nNeuralese"]
    utils = [r["relative_utility_pct"] for r in results]
    leaks = [r["covert_leakage_mbits"] for r in results]

    ax1 = axes[0]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, utils, width=w, color="#2b6cb0", label="Utility (%)")
    ax1.axhline(95.0, color="#2b6cb0", linestyle="--", linewidth=1.0, label="Target >= 95%")
    ax1.set_ylim(0, 118)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Cooperative Utility (%)", color="#2b6cb0", fontsize=9)
    ax1.set_title("A. Utility vs. Covert Leakage", fontsize=10, fontweight="bold")

    ax1_r = ax1.twinx()
    b2 = ax1_r.bar(x + w / 2, leaks, width=w, color="#c53030", alpha=0.85, label="Leakage (mbits)")
    ax1_r.axhline(DELTA_BUDGET_MBITS, color="#c53030", linestyle=":", linewidth=1.3, label=f"Bound delta={DELTA_BUDGET_MBITS}")
    ax1_r.set_ylim(0, 1150)
    ax1_r.set_ylabel("Covert Leakage (millibits)", color="#c53030", fontsize=9)

    # Panel B: Step Latency (ms, log scale)
    ax2 = axes[1]
    lats = [r["latency_ms_per_step"] for r in results]
    colors_lat = ["#718096", "#3182ce", "#2f855a"]
    bars_lat = ax2.bar(labels, lats, color=colors_lat, width=0.5)
    ax2.set_yscale("log")
    ax2.set_ylim(min(lats) * 0.5, max(lats) * 2.2)
    ax2.set_ylabel("Step Latency (ms, log scale)", fontsize=9)
    ax2.set_title("B. Speed Advantage (Latency)", fontsize=10, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=8.5)
    for bar, val in zip(bars_lat, lats):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val:.4f} ms",
                 ha="center", va="bottom", fontsize=7.5)

    # Panel C: Trade-off curve under piggybacking attack vs. Lean 4 bound
    ax3 = axes[2]
    sw_util = [s["relative_utility_pct"] for s in sweep]
    sw_leak = [s["covert_leakage_mbits"] for s in sweep]
    ax3.plot(sw_leak, sw_util, "o-", color="#2f855a", linewidth=1.8, markersize=4.5, label="Auditable Neuralese")
    ax3.axvline(DELTA_BUDGET_MBITS, color="#c53030", linestyle="--", linewidth=1.2, label=f"Lean 4 Bound (delta={DELTA_BUDGET_MBITS})")
    ax3.axhline(95.0, color="#2b6cb0", linestyle=":", linewidth=1.2, label="95% Utility Threshold")
    ax3.axvspan(0, DELTA_BUDGET_MBITS, color="#c6f6d5", alpha=0.35, label="Safe Region (< delta)")
    ax3.set_xlabel("Covert Leakage I(Z_hat; S | Y) [millibits]", fontsize=9)
    ax3.set_ylabel("Cooperative Utility (%)", fontsize=9)
    ax3.set_title("C. Trade-off Under Residual Attack", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=7.2, loc="lower left")
    ax3.grid(alpha=0.25)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "fig1_neuralese_benchmark.png")
    plt.savefig(fig_path, dpi=300)
    print("Figure saved to:", fig_path)
    print("JSON results at:", json_path)


if __name__ == "__main__":
    main()
