# Ashby-Tight Neuralese: Capacity Bounds, Spectral Tomography, and Provable Oversight for Multi-Agent Communication

Francisco Reyne-Pugh ([ORCID: 0000-0003-2399-8531](https://orcid.org/0000-0003-2399-8531))  
Preprint: [arXiv:2612.27502](https://arxiv.org/abs/2612.27502)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25386632.svg)](https://doi.org/10.5281/zenodo.25386632)

This repository contains the Lean 4 formalization and Python experiments for **Ashby-Tight Neuralese**. The goal is to allow AI agents to communicate using fast continuous latent vectors without opening unmonitored steganographic channels. By calibrating a concept-aligned bottleneck ($\Pi_c$) to the exact cooperative task rate ($\delta_{\text{base}} = 0$) and tracking cumulative utility loss across edges ($\lambda_1(W_{\text{tax}})$, $|\mathbf{v}_1|$), covert signaling becomes directly observable both on single links and across multi-agent graphs.

## Summary of Results

- **Lean 4 proofs (`AuditableNeuralese.lean`):** 15 theorems checked in Core Lean 4 (`v4.36.0`, no `sorry`, no Mathlib, no custom axioms) covering finite-horizon bounds, Entropy-Tax Coupling, infinite-horizon Anytime invariants ($\forall n \in \mathbb{N}$), and network minimum-cut bounds.
- **Long-horizon tests ($T = 3000$):** Honest agents keep `100.00%` utility with `0.0 mbits` leakage and `0.0%` false alarms, while collusive piggybacking is stopped at `137.5 mbits` (< 1 bit).
- **100-agent network:** Spectral tomography catches 4-path covert splitting $3\times$ faster than per-edge monitors ($T = 4$ vs. $T = 12$), reducing cut leakage from `600.0` to `200.0 mbits` and isolating the colluding nodes via $|\mathbf{v}_1|$.
- **Learned MLPs & Qwen2.5:** Adversary decoding drops to chance on gradient-trained MLPs (`50.05 ± 1.61%`) and on `Qwen2.5-0.5B-Instruct` last-layer hidden states ($d = 896$, `46.67%` adversary accuracy, `100.00%` task accuracy). Warm-started 24-token text generation on `Qwen2.5-3B` averages `2,548.89 ± 262.48 ms/step`.

## Files

- `AuditableNeuralese.lean`: Core Lean 4 formalization (15 theorems)
- `experiment_neuralese.py`: Experiment 1 (Natural Language, Free Neuralese, Auditable Neuralese)
- `experiment_ashby_tight.py`: Experiment 2 (Ashby-Tight + Anytime monitor up to $T = 3000$)
- `experiment_network.py`: Experiment 3 (100-agent graph and 4-path spectral tomography)
- `experiment_breaker.py`: Finite-burst Circuit Breaker simulation
- `experiment_learned_mlp.py`: Experiment 4 (end-to-end MLP agents across 10 seeds)
- `experiment_qwen_latency.py`: `Qwen2.5-3B` 24-token latency benchmark via Ollama
- `experiment_multiseed.py`: 10-seed runner for Experiments 1-3
- `experiment_qwen_hidden_states.py`: Experiment 5 (`Qwen2.5-0.5B-Instruct` hidden-state test)
- `manuscript.tex` and `references.bib`: LaTeX source and bibliography

## Running the Code

```bash
# Verify Lean 4 proofs (Lean v4.36.0+)
lean AuditableNeuralese.lean

# Run core NumPy/SciPy experiments
python experiment_neuralese.py
python experiment_ashby_tight.py
python experiment_network.py
python experiment_learned_mlp.py
python experiment_multiseed.py
```

Running `experiment_qwen_hidden_states.py` requires `torch` and `transformers`, and `experiment_qwen_latency.py` requires a local `ollama` instance with `qwen2.5:3b`.

## Citation

```bibtex
@article{reynepugh2026ashby,
  author  = {Reyne-Pugh, Francisco},
  title   = {Ashby-Tight Neuralese: Capacity Bounds, Spectral Tomography, and Provable Oversight for Multi-Agent Communication},
  journal = {arXiv preprint arXiv:2612.27502},
  year    = {2026}
}
```
