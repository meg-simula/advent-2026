import Mathlib

/-!
# The energy estimate of Lee, Piersanti, Mardal & Rognes (SIAM J Sci Comput 2019), Theorem 3.3

The paper's main stability result, Theorem 3.3, bounds the energy of the total-pressure
formulation (3.10) of multiple-network poroelasticity,

  `‖ε(u)‖²_{2μ} + ∑_j ‖p_j‖²_{c_j} + ‖α · p‖²_{λ⁻¹}`
  `+ ∫ (∑_j ‖∇p_j‖²_{K_j} + ∑_{i,j} ‖p_j - p_i‖²_{ξ_{j←i}})`,

by the initial energy and the data, with a constant independent of `λ` and the storage
coefficients `c_j`: the formulation stays stable as the tissue becomes incompressible
(`λ → ∞`) and as `c_j → 0`.

Checked here, in abstract real inner product spaces `U` (displacements) and `H` (the pressures
`p_0, …, p_A`; `p_0` the total pressure):

* `transfer_energy_inner`: eq. (3.16), the transfer terms as a sum of squares
  (`Transfer.lean` checks the same identity pointwise);
* `energy_identity`: the energy identity behind (3.17). Testing (3.10a) with `u̇`, the time
  derivative (3.14) of (3.10b) with `-p_0` and (3.10c) with `p_j` and summing gives (3.15);
  with (3.16) it reads `power = data terms - dissipation`;
* `hasDerivAt_energy`: the "pulling out the time derivatives" step: the time derivative of
  `E = ½ (a(u, u) + ∑_j c_j ‖p_j‖² + λ⁻¹ ‖α · p‖²)` is that power;
* `energy_decay`: Theorem 3.3 without sources (`f = 0`, `β = 0`, `γ_j = 0`): the energy never
  grows, `E(t) ≤ E(0)`, with constant one, whatever `λ` and `c_j` (so uniformly as `λ → ∞` and
  `c_j → 0`).

Assumptions as in the paper: `a` (the form `⟨2μ ε(u), ε(v)⟩`, written `⟪A u, v⟫`) symmetric;
`K_j`-forms nonnegative on `p_j`; `ξ_{j←i} = ξ_{i←j} ≥ 0`; `α_0 = 1`. Only the tested equations
the proof uses are assumed, so the result applies both to the continuous problem and to its
Galerkin semidiscretisations (section 4).

Not checked: the source terms of (3.11) (Young's and Poincaré's inequalities and Lemma 3.2,
whose constants the paper writes as `≲`), the integrated dissipation on the left of (3.11), the
bound (3.13) for `p_0` (inf-sup condition and Korn's inequality), and the Sobolev setting.

A formal check written for the advent calendar, not part of the published code.
-/

open Finset

open scoped RealInnerProductSpace

noncomputable section

namespace Mpet

variable {U H : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] {A : ℕ}

/-- `α · p = ∑_{i=0}^{A} α_i p_i`. -/
def adot (α : Fin (A + 1) → ℝ) (p : Fin (A + 1) → H) : H := ∑ i, α i • p i

/-- The transfer into network `j` (eq. 1.3): `S_j = ∑_i ξ_{j←i} (p_j - p_i)`, networks
`1, …, A` (index `j.succ` in `p`). -/
def S (ξ : Fin A → Fin A → ℝ) (p : Fin (A + 1) → H) (j : Fin A) : H :=
  ∑ i, ξ j i • (p j.succ - p i.succ)

/-- The energy `E = ½ (a(u, u) + ∑_j c_j ‖p_j‖² + λ⁻¹ ‖α · p‖²)`. -/
def energy (Aop : U →L[ℝ] U) (c : Fin A → ℝ) (lam : ℝ) (α : Fin (A + 1) → ℝ)
    (u : U) (p : Fin (A + 1) → H) : ℝ :=
  1 / 2 * (⟪Aop u, u⟫ + ∑ j, c j * ‖p j.succ‖ ^ 2 + lam⁻¹ * ‖adot α p‖ ^ 2)

/-- Eq. (3.16): with symmetric transfer coefficients, the transfer terms tested with the
pressures form a sum of squares. -/
theorem transfer_energy_inner (ξ : Fin A → Fin A → ℝ) (hξ : ∀ i j, ξ j i = ξ i j)
    (p : Fin (A + 1) → H) :
    ∑ j, ⟪S ξ p j, p j.succ⟫ = 1 / 2 * ∑ j, ∑ i, ξ j i * ‖p j.succ - p i.succ‖ ^ 2 := by
  set x : Fin A → H := fun j => p j.succ with hx
  have lhs : ∑ j, ⟪S ξ p j, p j.succ⟫ = ∑ j, ∑ i, ξ j i * ⟪x j - x i, x j⟫ := by
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [S, sum_inner, real_inner_smul_left, hx]
  have swap : ∑ j, ∑ i, ξ j i * ⟪x j - x i, x j⟫ = ∑ j, ∑ i, ξ j i * ⟪x i - x j, x i⟫ := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
    rw [hξ i j]
  have sq : ∀ i j, ξ j i * ⟪x j - x i, x j⟫ + ξ j i * ⟪x i - x j, x i⟫
      = ξ j i * ‖x j - x i‖ ^ 2 := by
    intro i j
    rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_left, inner_sub_left,
      inner_sub_right, inner_sub_right, real_inner_comm (x i) (x j)]
    ring
  rw [lhs]
  calc ∑ j, ∑ i, ξ j i * ⟪x j - x i, x j⟫
      = 1 / 2 * (∑ j, ∑ i, ξ j i * ⟪x j - x i, x j⟫
          + ∑ j, ∑ i, ξ j i * ⟪x i - x j, x i⟫) := by rw [← swap]; ring
    _ = 1 / 2 * ∑ j, ∑ i, ξ j i * ‖x j - x i‖ ^ 2 := by
      rw [← Finset.sum_add_distrib]
      congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => sq i j

/-- `⟪y, α · p⟫ = ⟪y, p_0⟫ + ∑_j α_j ⟪y, p_j⟫` when `α_0 = 1`. -/
lemma inner_adot (α : Fin (A + 1) → ℝ) (hα : α 0 = 1) (y : H) (p : Fin (A + 1) → H) :
    ⟪y, adot α p⟫ = ⟪y, p 0⟫ + ∑ j : Fin A, α j.succ * ⟪y, p j.succ⟫ := by
  simp only [adot, Fin.sum_univ_succ, hα, one_smul, inner_add_right, inner_sum,
    real_inner_smul_right]

/-- The energy identity (3.15)–(3.16) at one instant: the tested equations
(3.10a) with `v = u̇`, (3.14) with `q_0 = p_0`, and (3.10c) with `q_j = p_j` give
`power + dissipation = data terms`. -/
theorem energy_identity (Aop : U →L[ℝ] U) (div : U → H) (c : Fin A → ℝ) (lam : ℝ)
    (α : Fin (A + 1) → ℝ) (hα : α 0 = 1) (ξ : Fin A → Fin A → ℝ) (hξ : ∀ i j, ξ j i = ξ i j)
    (k : Fin A → H → H → ℝ) (F : ℝ) (β' : Fin (A + 1) → H) (γ : Fin A → H)
    (u u' : U) (p p' : Fin (A + 1) → H)
    (hA : ⟪Aop u, u'⟫ + ⟪p 0, div u'⟫ = F)
    (hB : ⟪div u', p 0⟫ - lam⁻¹ * ⟪adot α p', p 0⟫ = -(lam⁻¹ * ⟪adot α β', p 0⟫))
    (hC : ∀ j, c j * ⟪p' j.succ, p j.succ⟫ + α j.succ * lam⁻¹ * ⟪adot α p', p j.succ⟫
        + ⟪S ξ p j, p j.succ⟫ + k j (p j.succ) (p j.succ)
        = ⟪γ j, p j.succ⟫ + α j.succ * lam⁻¹ * ⟪adot α β', p j.succ⟫) :
    ⟪Aop u, u'⟫ + ∑ j, c j * ⟪p' j.succ, p j.succ⟫ + lam⁻¹ * ⟪adot α p', adot α p⟫
      + ∑ j, k j (p j.succ) (p j.succ)
      + 1 / 2 * ∑ j, ∑ i, ξ j i * ‖p j.succ - p i.succ‖ ^ 2
    = F + lam⁻¹ * ⟪adot α β', adot α p⟫ + ∑ j, ⟪γ j, p j.succ⟫ := by
  have hsum := Finset.sum_congr rfl fun j (_ : j ∈ (Finset.univ : Finset (Fin A))) => hC j
  simp only [Finset.sum_add_distrib] at hsum
  have e1 : ∑ j : Fin A, α j.succ * lam⁻¹ * ⟪adot α p', p j.succ⟫
      = lam⁻¹ * (⟪adot α p', adot α p⟫ - ⟪adot α p', p 0⟫) := by
    rw [inner_adot α hα, add_sub_cancel_left, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have e2 : ∑ j : Fin A, α j.succ * lam⁻¹ * ⟪adot α β', p j.succ⟫
      = lam⁻¹ * (⟪adot α β', adot α p⟫ - ⟪adot α β', p 0⟫) := by
    rw [inner_adot α hα, add_sub_cancel_left, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [e1, e2, transfer_energy_inner ξ hξ p] at hsum
  have hcomm : ⟪p 0, div u'⟫ = ⟪div u', p 0⟫ := real_inner_comm _ _
  linear_combination hA - hB + hsum - hcomm

/-- Pulling out the time derivatives: along differentiable trajectories, the energy changes at
the rate `a(u, u̇) + ∑_j c_j ⟪ṗ_j, p_j⟫ + λ⁻¹ ⟪α · ṗ, α · p⟫` (`a` symmetric). -/
theorem hasDerivAt_energy (Aop : U →L[ℝ] U) (hsymm : ∀ x y, ⟪Aop x, y⟫ = ⟪x, Aop y⟫)
    (c : Fin A → ℝ) (lam : ℝ) (α : Fin (A + 1) → ℝ)
    (u : ℝ → U) (u' : U) (p : ℝ → Fin (A + 1) → H) (p' : Fin (A + 1) → H) (t : ℝ)
    (hu : HasDerivAt u u' t) (hp : ∀ i, HasDerivAt (fun s => p s i) (p' i) t) :
    HasDerivAt (fun s => energy Aop c lam α (u s) (p s))
      (⟪Aop (u t), u'⟫ + ∑ j, c j * ⟪p' j.succ, p t j.succ⟫
        + lam⁻¹ * ⟪adot α p', adot α (p t)⟫) t := by
  have hAu : HasDerivAt (fun s => Aop (u s)) (Aop u') t :=
    Aop.hasFDerivAt.comp_hasDerivAt t hu
  have h1 : HasDerivAt (fun s => ⟪Aop (u s), u s⟫) (⟪Aop (u t), u'⟫ + ⟪Aop u', u t⟫) t :=
    hAu.inner ℝ hu
  have h2 : HasDerivAt (fun s => ∑ j, c j * ‖p s j.succ‖ ^ 2)
      (∑ j, c j * (2 * ⟪p t j.succ, p' j.succ⟫)) t :=
    HasDerivAt.fun_sum fun j _ => ((hp j.succ).norm_sq).const_mul (c j)
  have had : HasDerivAt (fun s => adot α (p s)) (adot α p') t := by
    unfold adot
    exact HasDerivAt.fun_sum fun i _ => (hp i).const_smul (α i)
  have h3 : HasDerivAt (fun s => lam⁻¹ * ‖adot α (p s)‖ ^ 2)
      (lam⁻¹ * (2 * ⟪adot α (p t), adot α p'⟫)) t :=
    had.norm_sq.const_mul lam⁻¹
  have h := ((h1.add h2).add h3).const_mul (1 / 2 : ℝ)
  unfold energy
  convert h using 1
  have hs : ∑ j, c j * (2 * ⟪p t j.succ, p' j.succ⟫)
      = 2 * ∑ j, c j * ⟪p' j.succ, p t j.succ⟫ := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [real_inner_comm]; ring
  have ha : ⟪Aop u', u t⟫ = ⟪Aop (u t), u'⟫ := by
    rw [hsymm u' (u t), real_inner_comm]
  rw [hs, ha, real_inner_comm (adot α (p t)) (adot α p')]
  ring

/-- Theorem 3.3 without sources (`f = 0`, `β = 0`, `γ_j = 0`): the energy never grows,
`E(t) ≤ E(0)` on `[0, T]`, with constant one, whatever `λ` and `c_j` (no hypothesis on them is
needed; their positivity only makes `E` a norm). -/
theorem energy_decay (Aop : U →L[ℝ] U) (hsymm : ∀ x y, ⟪Aop x, y⟫ = ⟪x, Aop y⟫)
    (div : U → H) (c : Fin A → ℝ) (lam : ℝ)
    (α : Fin (A + 1) → ℝ) (hα : α 0 = 1)
    (ξ : Fin A → Fin A → ℝ) (hξ : ∀ i j, ξ j i = ξ i j) (hξ0 : ∀ i j, 0 ≤ ξ j i)
    (k : Fin A → H → H → ℝ) (T : ℝ)
    (u u' : ℝ → U) (p p' : ℝ → Fin (A + 1) → H)
    (hu : ∀ t ∈ Set.Icc 0 T, HasDerivAt u (u' t) t)
    (hp : ∀ t ∈ Set.Icc 0 T, ∀ i, HasDerivAt (fun s => p s i) (p' t i) t)
    (hk : ∀ t ∈ Set.Icc 0 T, ∀ j, 0 ≤ k j (p t j.succ) (p t j.succ))
    -- the tested equations (3.10a), (3.14), (3.10c) without sources
    (hA : ∀ t ∈ Set.Icc 0 T, ⟪Aop (u t), u' t⟫ + ⟪p t 0, div (u' t)⟫ = 0)
    (hB : ∀ t ∈ Set.Icc 0 T, ⟪div (u' t), p t 0⟫ - lam⁻¹ * ⟪adot α (p' t), p t 0⟫ = 0)
    (hC : ∀ t ∈ Set.Icc 0 T, ∀ j, c j * ⟪p' t j.succ, p t j.succ⟫
        + α j.succ * lam⁻¹ * ⟪adot α (p' t), p t j.succ⟫
        + ⟪S ξ (p t) j, p t j.succ⟫ + k j (p t j.succ) (p t j.succ) = 0)
    (t : ℝ) (ht : t ∈ Set.Icc 0 T) :
    energy Aop c lam α (u t) (p t) ≤ energy Aop c lam α (u 0) (p 0) := by
  set E : ℝ → ℝ := fun s => energy Aop c lam α (u s) (p s) with hE
  -- the power at each time is minus the dissipation, so at most zero
  have hpow : ∀ s ∈ Set.Icc 0 T,
      ⟪Aop (u s), u' s⟫ + ∑ j, c j * ⟪p' s j.succ, p s j.succ⟫
        + lam⁻¹ * ⟪adot α (p' s), adot α (p s)⟫ ≤ 0 := by
    intro s hs
    have h0 : adot α (0 : Fin (A + 1) → H) = 0 := by simp [adot]
    have hid := energy_identity Aop div c lam α hα ξ hξ k 0 0 0
      (u s) (u' s) (p s) (p' s) (hA s hs)
      (by simp only [h0, inner_zero_left, mul_zero, neg_zero]; exact hB s hs)
      (fun j => by
        simp only [h0, Pi.zero_apply, inner_zero_left, mul_zero, add_zero]; exact hC s hs j)
    have hd : 0 ≤ ∑ j, k j (p s j.succ) (p s j.succ)
        + 1 / 2 * ∑ j, ∑ i, ξ j i * ‖p s j.succ - p s i.succ‖ ^ 2 := by
      have h1 := Finset.sum_nonneg fun j (_ : j ∈ (Finset.univ : Finset (Fin A))) => hk s hs j
      have h2 : 0 ≤ ∑ j : Fin A, ∑ i, ξ j i * ‖p s j.succ - p s i.succ‖ ^ 2 :=
        Finset.sum_nonneg fun j _ => Finset.sum_nonneg fun i _ =>
          mul_nonneg (hξ0 i j) (sq_nonneg _)
      linarith
    simp only [h0, Pi.zero_apply, inner_zero_left, mul_zero, Finset.sum_const_zero,
      add_zero] at hid
    linarith
  have hderiv : ∀ s ∈ Set.Icc 0 T, HasDerivAt E
      (⟪Aop (u s), u' s⟫ + ∑ j, c j * ⟪p' s j.succ, p s j.succ⟫
        + lam⁻¹ * ⟪adot α (p' s), adot α (p s)⟫) s :=
    fun s hs => hasDerivAt_energy Aop hsymm c lam α u (u' s) p (p' s) s (hu s hs) (hp s hs)
  have hanti : AntitoneOn E (Set.Icc 0 T) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 T) ?_ ?_ ?_
    · exact fun s hs => (hderiv s hs).continuousAt.continuousWithinAt
    · exact fun s hs => (hderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [(hderiv s (interior_subset hs)).deriv]
      exact hpow s (interior_subset hs)
  exact hanti ⟨le_refl 0, ht.1.trans ht.2⟩ ht ht.1

end Mpet
