import Mathlib

/-!
# One step of Lee, Piersanti, Mardal & Rognes (SIAM J Sci Comput 2019)

The transfer between the fluid networks, `S j = ∑ i, ξ j i * (p j - p i)` (their eq. 1.3),
with symmetric coefficients `ξ j i = ξ i j`, satisfies their eq. (3.16), pointwise:

  `∑ j, S j * p j = 1/2 * ∑ j, ∑ i, ξ j i * (p j - p i)^2`.

This is the step in the proof of their energy estimate (Theorem 3.3) that turns the
transfer terms into a sum of squares. Integrating over the domain gives (3.16) as written
in the paper. A formal check written for the advent calendar, not part of the published code.
-/

open Finset

/-- The paper's eq. (3.16), at a point: `A` networks, pressures `p`, transfer
coefficients `ξ j i` (from network `i` into network `j`), symmetric. -/
theorem transfer_energy {A : ℕ} (ξ : Fin A → Fin A → ℝ) (p : Fin A → ℝ)
    (hξ : ∀ i j, ξ j i = ξ i j) :
    ∑ j, (∑ i, ξ j i * (p j - p i)) * p j
      = 1 / 2 * ∑ j, ∑ i, ξ j i * (p j - p i) ^ 2 := by
  -- the same double sum with the roles of `i` and `j` swapped
  have swap : ∑ j, ∑ i, ξ j i * (p j - p i) * p j
      = ∑ j, ∑ i, ξ j i * (p i - p j) * p i := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
    rw [hξ i j]
  have lhs : ∑ j, (∑ i, ξ j i * (p j - p i)) * p j
      = ∑ j, ∑ i, ξ j i * (p j - p i) * p j := by
    simp_rw [Finset.sum_mul]
  rw [lhs]
  -- half the sum plus half its swapped copy; then a square in each term
  calc ∑ j, ∑ i, ξ j i * (p j - p i) * p j
      = 1 / 2 * (∑ j, ∑ i, ξ j i * (p j - p i) * p j
          + ∑ j, ∑ i, ξ j i * (p i - p j) * p i) := by rw [← swap]; ring
    _ = 1 / 2 * ∑ j, ∑ i, ξ j i * (p j - p i) ^ 2 := by
      rw [← Finset.sum_add_distrib]
      congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
