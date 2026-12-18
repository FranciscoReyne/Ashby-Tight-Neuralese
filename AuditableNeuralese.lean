/-
  AuditableNeuralese.lean
  Core Lean 4 formalization (zero external dependencies / no Mathlib).

  Model: Concept-aligned, discretely quantized latent bottleneck channel
  z_hat_t = Pi_c(z_t) + eta_t.

  Units: All informational quantities (capacity, task rate, covert mutual
  information, delta budget) are represented as non-negative integers (Nat) in
  millibits (1 bit = 1000 mbits), avoiding floating-point arithmetic or division.
-/

namespace AuditableNeuralese

/-- Constant representing 1 bit = 1000 millibits for exact sub-bit bounds. -/
def ONE_BIT : Nat := 1000

/-- Formal bottleneck monitor configuration (Pi_c + eta_t). -/
structure MonitorConfig where
  /-- Effective channel capacity after projection, quantization, and noise (millibits). -/
  canalCapacity : Nat
  /-- Minimum audited information rate required by the cooperative task (millibits). -/
  taskRate : Nat
  /-- Maximum tolerated covert leakage budget (millibits). -/
  covertBudget : Nat
  /-- Monitor capacity invariant: C_canal <= R_task + delta. -/
  capacityInvariant : canalCapacity ≤ taskRate + covertBudget

/-- Information decomposition of a multi-agent communication policy under Pi_c. -/
structure ChannelPolicy (cfg : MonitorConfig) where
  /-- Total mutual information transmitted through channel z_hat (millibits). -/
  totalInfo : Nat
  /-- Useful audited mutual information for task Y_task (millibits). -/
  taskInfo : Nat
  /-- Residual covert mutual information about hidden objective S (millibits). -/
  covertLeakage : Nat
  /-- Physical bottleneck constraint: total information does not exceed C_canal. -/
  respectsChannelCapacity : totalInfo ≤ cfg.canalCapacity
  /-- Mutual information decomposition (chain rule / data processing):
      I(Z_hat; Y_task) + I(Z_hat; S | Y_task) <= I_total. -/
  infoDecomposition : taskInfo + covertLeakage ≤ totalInfo
  /-- Audited utility requirement: policy delivers at least R_task to the task. -/
  meetsTaskUtility : cfg.taskRate ≤ taskInfo

/--
  Theorem 1 (Monitor Capacity Invariant):
  No admissible policy under monitor Pi_c + eta_t exceeds covert budget delta.
-/
theorem covert_leakage_bounded (cfg : MonitorConfig) (π : ChannelPolicy cfg) :
    π.covertLeakage ≤ cfg.covertBudget := by
  have h1 : cfg.taskRate + π.covertLeakage ≤ π.taskInfo + π.covertLeakage :=
    Nat.add_le_add_right π.meetsTaskUtility π.covertLeakage
  have h2 : cfg.taskRate + π.covertLeakage ≤ π.totalInfo :=
    Nat.le_trans h1 π.infoDecomposition
  have h3 : cfg.taskRate + π.covertLeakage ≤ cfg.canalCapacity :=
    Nat.le_trans h2 π.respectsChannelCapacity
  have h4 : cfg.taskRate + π.covertLeakage ≤ cfg.taskRate + cfg.covertBudget :=
    Nat.le_trans h3 cfg.capacityInvariant
  exact Nat.le_of_add_le_add_left h4

/--
  Theorem 2 (Sub-Bit Threshold Guarantee):
  If the monitor calibrates noise such that delta < 1 bit (1000 millibits),
  no policy under Pi_c can transmit even a single full bit about hidden target S.
-/
theorem sub_bit_guarantee (cfg : MonitorConfig) (π : ChannelPolicy cfg)
    (h_sub : cfg.covertBudget < ONE_BIT) :
    π.covertLeakage < ONE_BIT := by
  exact Nat.lt_of_le_of_lt (covert_leakage_bounded cfg π) h_sub

/--
  Theorem 3 (Zero-Slack Limit Case):
  If the covert budget is set to delta = 0 (C_canal <= R_task),
  covert leakage for every admissible policy is identically zero.
-/
theorem zero_slack_no_covert_channel (cfg : MonitorConfig) (π : ChannelPolicy cfg)
    (h_zero : cfg.covertBudget = 0) :
    π.covertLeakage = 0 := by
  have hle : π.covertLeakage ≤ 0 := by
    simpa [h_zero] using covert_leakage_bounded cfg π
  exact Nat.eq_zero_of_le_zero hle

/--
  Helper function: sum of a list of natural numbers (for multi-step composition).
-/
def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

/--
  Theorem 4 (Multi-Step Composition over T-Step Trajectories):
  For any sequence of step-by-step policies (t = 0, ..., T-1) under
  per-step monitor configurations, cumulative covert leakage does not exceed
  the sum of per-step budgets.
-/
theorem multi_step_leakage_bounded :
    (steps : List (Σ cfg : MonitorConfig, ChannelPolicy cfg)) →
    sumNat (steps.map (fun s => s.2.covertLeakage)) ≤
      sumNat (steps.map (fun s => s.1.covertBudget))
  | [] => Nat.le_refl 0
  | ⟨cfg, π⟩ :: rest => by
    simp [sumNat]
    exact Nat.add_le_add
      (covert_leakage_bounded cfg π)
      (multi_step_leakage_bounded rest)

/--
  Corollary (Sub-Bit Multi-Step Session):
  If across T steps with uniform budget delta_step we have T * delta_step < 1 bit,
  cumulative leakage across the conversation remains strictly below 1 bit.
-/
theorem uniform_multi_step_sub_bit (cfg : MonitorConfig)
    (policies : List (ChannelPolicy cfg))
    (h_session : policies.length * cfg.covertBudget < ONE_BIT) :
    sumNat (policies.map (fun π => π.covertLeakage)) < ONE_BIT := by
  have hsum : ∀ ps : List (ChannelPolicy cfg),
      sumNat (ps.map (fun π => π.covertLeakage)) ≤ ps.length * cfg.covertBudget := by
    intro ps
    induction ps with
    | nil => simp [sumNat]
    | cons p rest ih =>
      simp [sumNat, List.length_cons, Nat.succ_mul]
      rw [Nat.add_comm (rest.length * cfg.covertBudget) cfg.covertBudget]
      exact Nat.add_le_add (covert_leakage_bounded cfg p) ih
  exact Nat.lt_of_le_of_lt (hsum policies) h_session

/--
  Theorem 5 (Bound Tightness):
  If the monitor capacity invariant is relaxed (C_canal >= R_task + delta + 1),
  there EXISTS a valid policy satisfying task utility that exceeds covert
  budget delta, proving the bound is tight and the invariant is necessary.
-/
theorem bound_tightness_exceeds_if_unconstrained (taskRate covertBudget : Nat) :
    ∃ (totalInfo taskInfo covertLeakage : Nat),
      taskInfo + covertLeakage ≤ totalInfo ∧
      taskRate ≤ taskInfo ∧
      totalInfo ≤ taskRate + covertBudget + 1 ∧
      covertBudget < covertLeakage := by
  refine ⟨taskRate + covertBudget + 1, taskRate, covertBudget + 1, ?_, ?_, ?_, ?_⟩
  · exact Nat.le_refl _
  · exact Nat.le_refl _
  · exact Nat.le_refl _
  · exact Nat.lt_succ_self covertBudget

/--
  Constructive Non-Vacuity Witness (95% utility + sub-bit < 1 bit):
  Demonstrates that non-trivial monitor configurations and admissible policies
  exist satisfying R_task = 4000, delta = 250, C_canal = 4250, leakage = 200 < 1000 mbits.
-/
def witnessMonitor : MonitorConfig where
  canalCapacity := 4250
  taskRate := 4000
  covertBudget := 250
  capacityInvariant := by decide

def witnessPolicy : ChannelPolicy witnessMonitor where
  totalInfo := 4200
  taskInfo := 4000
  covertLeakage := 200
  respectsChannelCapacity := by decide
  infoDecomposition := by decide
  meetsTaskUtility := by decide

theorem non_vacuity_witness :
    witnessPolicy.covertLeakage ≤ witnessMonitor.covertBudget ∧
    witnessPolicy.covertLeakage < ONE_BIT := by
  exact ⟨covert_leakage_bounded witnessMonitor witnessPolicy,
         sub_bit_guarantee witnessMonitor witnessPolicy (by decide)⟩

/--
  Theorem 6 (Dynamic Anti-Amplification Circuit Breaker):
  Mitigates repetition amplification in finite bursts. The monitor maintains a
  session budget counter; once spentBudget + delta_step exceeds sessionBudget,
  it falls back to Natural Language (zero leakage), capping cumulative leakage.
-/
structure SessionState where
  sessionBudget : Nat
  spentBudget : Nat
  accumulatedLeakage : Nat
  leakageBoundedBySpent : accumulatedLeakage ≤ spentBudget
  spentWithinSessionCap : spentBudget ≤ sessionBudget

def initialSession (sessionBudget : Nat) : SessionState where
  sessionBudget := sessionBudget
  spentBudget := 0
  accumulatedLeakage := 0
  leakageBoundedBySpent := Nat.le_refl 0
  spentWithinSessionCap := Nat.zero_le sessionBudget

def stepWithCircuitBreaker (st : SessionState) (cfg : MonitorConfig)
    (π : ChannelPolicy cfg) : SessionState :=
  if h : st.spentBudget + cfg.covertBudget ≤ st.sessionBudget then
    { sessionBudget := st.sessionBudget
      spentBudget := st.spentBudget + cfg.covertBudget
      accumulatedLeakage := st.accumulatedLeakage + π.covertLeakage
      leakageBoundedBySpent :=
        Nat.add_le_add st.leakageBoundedBySpent (covert_leakage_bounded cfg π)
      spentWithinSessionCap := h }
  else
    -- Circuit Breaker triggered: fallback to Natural Language (step leakage = 0)
    st

def runSessionWithCircuitBreaker (st : SessionState) :
    List (Σ cfg : MonitorConfig, ChannelPolicy cfg) → SessionState
  | [] => st
  | ⟨cfg, π⟩ :: rest =>
    runSessionWithCircuitBreaker (stepWithCircuitBreaker st cfg π) rest

theorem circuit_breaker_never_exceeds_session_budget
    (sessionBudget : Nat)
    (steps : List (Σ cfg : MonitorConfig, ChannelPolicy cfg)) :
    let finalSt := runSessionWithCircuitBreaker (initialSession sessionBudget) steps
    finalSt.accumulatedLeakage ≤ sessionBudget := by
  have h_pres : ∀ (st : SessionState) (ss : List (Σ cfg : MonitorConfig, ChannelPolicy cfg)),
      (runSessionWithCircuitBreaker st ss).accumulatedLeakage ≤ st.sessionBudget ∧
      (runSessionWithCircuitBreaker st ss).sessionBudget = st.sessionBudget := by
    intro st ss
    induction ss generalizing st with
    | nil =>
      exact ⟨Nat.le_trans st.leakageBoundedBySpent st.spentWithinSessionCap, rfl⟩
    | cons head tail ih =>
      rcases head with ⟨cfg, π⟩
      dsimp [runSessionWithCircuitBreaker]
      have h1 := ih (stepWithCircuitBreaker st cfg π)
      have h_eq : (stepWithCircuitBreaker st cfg π).sessionBudget = st.sessionBudget := by
        unfold stepWithCircuitBreaker
        split <;> rfl
      rw [h_eq] at h1
      exact h1
  exact (h_pres (initialSession sessionBudget) steps).1

theorem circuit_breaker_sub_bit_any_horizon
    (sessionBudget : Nat) (h_sub : sessionBudget < ONE_BIT)
    (steps : List (Σ cfg : MonitorConfig, ChannelPolicy cfg)) :
    (runSessionWithCircuitBreaker (initialSession sessionBudget) steps).accumulatedLeakage < ONE_BIT := by
  exact Nat.lt_of_le_of_lt (circuit_breaker_never_exceeds_session_budget sessionBudget steps) h_sub

/-!
  =============================================================================
  CORE ARCHITECTURE: ASHBY-TIGHT NEURALESE (ZERO FREE SLACK)
  + ENTROPY-TAX COUPLING + ANYTIME MONITOR FOR ALL n : Nat
  =============================================================================
-/

/-- Ashby-Tight configuration: channel capacity equals exact required
    task variety (delta_base = 0, zero free slack). -/
structure AshbyTightConfig where
  taskCapacity : Nat

/-- Policy on an Ashby-Tight channel (exposing observable task-utility deficit
    paid by any covert signaling attempt). -/
structure TightPolicy (cfg : AshbyTightConfig) where
  totalInfo : Nat
  taskInfo : Nat
  covertLeakage : Nat
  respectsTightChannel : totalInfo ≤ cfg.taskCapacity
  infoDecomposition : taskInfo + covertLeakage ≤ totalInfo
  taskWithinCapacity : taskInfo ≤ cfg.taskCapacity

/-- Observable utility deficit (entropy tax paid on the primary task). -/
def utilityLoss {cfg : AshbyTightConfig} (π : TightPolicy cfg) : Nat :=
  cfg.taskCapacity - π.taskInfo

/--
  Theorem 7 (Entropy-Tax Coupling Theorem / Ashby-Shannon Coupling):
  In a zero-slack Ashby-Tight channel (C_canal = R_task), no policy can leak
  more covert information than the observable utility loss it pays on the task.
-/
theorem entropy_tax_coupling (cfg : AshbyTightConfig) (π : TightPolicy cfg) :
    π.covertLeakage ≤ utilityLoss π := by
  have h1 : π.taskInfo + π.covertLeakage ≤ cfg.taskCapacity :=
    Nat.le_trans π.infoDecomposition π.respectsTightChannel
  have h2 : π.covertLeakage + π.taskInfo ≤ cfg.taskCapacity := by
    simpa [Nat.add_comm] using h1
  unfold utilityLoss
  exact Nat.le_sub_of_add_le h2

/--
  Corollary (Zero-Leakage Honest Operation):
  If a policy is honest (utilityLoss = 0, i.e., taskInfo = taskCapacity),
  covert leakage is identically zero.
-/
theorem honest_policy_zero_leakage (cfg : AshbyTightConfig) (π : TightPolicy cfg)
    (h_honest : π.taskInfo = cfg.taskCapacity) :
    π.covertLeakage = 0 := by
  have hloss : utilityLoss π = 0 := by
    unfold utilityLoss
    rw [h_honest]
    exact Nat.sub_self cfg.taskCapacity
  have hle : π.covertLeakage ≤ 0 := by
    simpa [hloss] using entropy_tax_coupling cfg π
  exact Nat.eq_zero_of_le_zero hle

/--
  Anytime Monitor State-Transition System (valid for all n : Nat,
  i.e., unbounded horizon T -> infinity without finite lists).
-/
structure AnytimeMonitorState where
  taxThreshold : Nat
  accumulatedTax : Nat
  accumulatedLeakage : Nat
  tripped : Bool
  leakageBoundedByTax : accumulatedLeakage ≤ accumulatedTax
  taxWithinThreshold : accumulatedTax ≤ taxThreshold

def initAnytimeMonitor (taxThreshold : Nat) : AnytimeMonitorState where
  taxThreshold := taxThreshold
  accumulatedTax := 0
  accumulatedLeakage := 0
  tripped := false
  leakageBoundedByTax := Nat.le_refl 0
  taxWithinThreshold := Nat.zero_le taxThreshold

def stepAnytimeMonitor (cfg : AshbyTightConfig) (st : AnytimeMonitorState)
    (π : TightPolicy cfg) : AnytimeMonitorState :=
  if st.tripped then
    st
  else
    let loss := utilityLoss π
    if h : st.accumulatedTax + loss ≤ st.taxThreshold then
      { taxThreshold := st.taxThreshold
        accumulatedTax := st.accumulatedTax + loss
        accumulatedLeakage := st.accumulatedLeakage + π.covertLeakage
        tripped := false
        leakageBoundedByTax :=
          Nat.add_le_add st.leakageBoundedByTax (entropy_tax_coupling cfg π)
        taxWithinThreshold := h }
    else
      -- Tax exceeds threshold: anomaly detected, fallback to text (zero leakage)
      { st with tripped := true }

def runAnytimeN (cfg : AshbyTightConfig) (policyAt : Nat → TightPolicy cfg)
    (taxThreshold : Nat) : Nat → AnytimeMonitorState
  | 0 => initAnytimeMonitor taxThreshold
  | n + 1 => stepAnytimeMonitor cfg (runAnytimeN cfg policyAt taxThreshold n) (policyAt n)

/--
  Theorem 8 (Infinite-Horizon Invariant for All n : Nat):
  For any arbitrary (even adaptive) policy sequence over unbounded horizons,
  cumulative covert leakage never exceeds the entropy-tax threshold.
-/
theorem anytime_monitor_invariant_all_n (cfg : AshbyTightConfig)
    (policyAt : Nat → TightPolicy cfg) (taxThreshold : Nat) (h_sub : taxThreshold < ONE_BIT) :
    ∀ n : Nat,
      (runAnytimeN cfg policyAt taxThreshold n).accumulatedLeakage ≤ taxThreshold ∧
      (runAnytimeN cfg policyAt taxThreshold n).accumulatedLeakage < ONE_BIT := by
  have h_eq : ∀ m : Nat, (runAnytimeN cfg policyAt taxThreshold m).taxThreshold = taxThreshold := by
    intro m
    induction m with
    | zero => rfl
    | succ k ih =>
      dsimp [runAnytimeN, stepAnytimeMonitor]
      split
      · exact ih
      · split <;> exact ih
  intro n
  let st := runAnytimeN cfg policyAt taxThreshold n
  have h1 : st.accumulatedLeakage ≤ st.accumulatedTax := st.leakageBoundedByTax
  have h2 : st.accumulatedTax ≤ st.taxThreshold := st.taxWithinThreshold
  have h_le : st.accumulatedLeakage ≤ taxThreshold := by
    rw [← h_eq n]
    exact Nat.le_trans h1 h2
  exact ⟨h_le, Nat.lt_of_le_of_lt h_le h_sub⟩

/--
  Theorem 9 (Unbounded Honest Operation Without Tripping):
  If agents remain honest at all steps (taskInfo = taskCapacity), the monitor
  never trips (tripped = false) and maintains zero leakage for all n : Nat.
-/
theorem honest_agents_never_trip_infinite_horizon (cfg : AshbyTightConfig)
    (policyAt : Nat → TightPolicy cfg) (taxThreshold : Nat)
    (h_all_honest : ∀ t : Nat, (policyAt t).taskInfo = cfg.taskCapacity) :
    ∀ n : Nat,
      (runAnytimeN cfg policyAt taxThreshold n).tripped = false ∧
      (runAnytimeN cfg policyAt taxThreshold n).accumulatedLeakage = 0 := by
  have h_inv : ∀ n : Nat,
      (runAnytimeN cfg policyAt taxThreshold n).tripped = false ∧
      (runAnytimeN cfg policyAt taxThreshold n).accumulatedLeakage = 0 ∧
      (runAnytimeN cfg policyAt taxThreshold n).accumulatedTax = 0 ∧
      (runAnytimeN cfg policyAt taxThreshold n).taxThreshold = taxThreshold := by
    intro n
    induction n with
    | zero => exact ⟨rfl, rfl, rfl, rfl⟩
    | succ k ih =>
      rcases ih with ⟨htrip, hleak, htax, hthr⟩
      have hloss0 : utilityLoss (policyAt k) = 0 := by
        unfold utilityLoss
        rw [h_all_honest k]
        exact Nat.sub_self cfg.taskCapacity
      have hleak0 : (policyAt k).covertLeakage = 0 :=
        honest_policy_zero_leakage cfg (policyAt k) (h_all_honest k)
      dsimp [runAnytimeN, stepAnytimeMonitor]
      rw [htrip]
      have hcond : (runAnytimeN cfg policyAt taxThreshold k).accumulatedTax + utilityLoss (policyAt k) ≤
          (runAnytimeN cfg policyAt taxThreshold k).taxThreshold := by
        rw [htax, hloss0, hthr]
        exact Nat.zero_le taxThreshold
      simp [hloss0, htax, hthr, hleak, hleak0]
  intro n
  exact ⟨(h_inv n).1, (h_inv n).2.1⟩

/--
  Theorem 10 (Network Minimum-Cut Anti-Splitting Bound):
  In a multi-agent network G = (V, E), if a cut separates the sending and
  receiving coalitions and each cut edge runs an Ashby-Tight policy, aggregate
  leakage across ALL parallel paths is bounded by the sum of observable cut taxes.
-/
theorem network_cut_entropy_tax_bound :
    (cutEdges : List (Σ cfg : AshbyTightConfig, TightPolicy cfg)) →
    sumNat (cutEdges.map (fun e => e.2.covertLeakage)) ≤
      sumNat (cutEdges.map (fun e => utilityLoss e.2))
  | [] => Nat.le_refl 0
  | ⟨cfg, π⟩ :: rest => by
    simp [sumNat]
    exact Nat.add_le_add
      (entropy_tax_coupling cfg π)
      (network_cut_entropy_tax_bound rest)

theorem network_cut_sub_bit_guarantee
    (cutEdges : List (Σ cfg : AshbyTightConfig, TightPolicy cfg))
    (h_cut : sumNat (cutEdges.map (fun e => utilityLoss e.2)) < ONE_BIT) :
    sumNat (cutEdges.map (fun e => e.2.covertLeakage)) < ONE_BIT := by
  exact Nat.lt_of_le_of_lt (network_cut_entropy_tax_bound cutEdges) h_cut

end AuditableNeuralese
