# MpetLean: part of the analysis of Lee et al. (2019), checked by Lean

Lee, Piersanti, Mardal, Rognes (SIAM J Sci Comput 2019). Written for the
advent calendar; not part of the published code.

## `MpetLean/Energy.lean`: the energy bound of Theorem 3.3

Theorem 3.3 bounds the energy of the total-pressure formulation (3.10),
`‖ε(u)‖²_{2μ} + ∑_j ‖p_j‖²_{c_j} + ‖α·p‖²_{λ⁻¹}` plus the integrated
dissipation, by the initial energy and the data, with a constant independent of
`λ` and the storage coefficients `c_j`.

Checked, in abstract real inner product spaces `U` (displacement) and `H` (the
pressures `p_0, …, p_A`), assuming only the tested equations the proof uses
((3.10a) with `v = u̇`, the time derivative (3.14) of (3.10b) with `q_0 = p_0`,
(3.10c) with `q_j = p_j`), so it covers the continuous problem and its Galerkin
semidiscretisations (section 4):

| Lean | Paper |
|---|---|
| `transfer_energy_inner` | eq. (3.16), with inner products |
| `energy_identity` | (3.15) + (3.16): power + dissipation = data terms |
| `hasDerivAt_energy` | "pulling out the time derivatives" (`a` symmetric) |
| `energy_decay` | the energy bound of Theorem 3.3 without sources: `E(t) ≤ E(0)` on `[0, T]`, constant one, whatever `λ` and `c_j` |

Not checked: the source terms of (3.11) (Young's and Poincaré's inequalities
and Lemma 3.2, with the paper's `≲` constants), the integrated dissipation on the
left of (3.11), the bound (3.13) for `p_0` (inf-sup and Korn), and the Sobolev
setting.

A remark from writing it down (not formalised): Lemma 3.2 bounds `X(t)` by
`𝒢₁(t)` at the same `t`, but its proof works at the first time the maximum is
reached, so it needs `𝒢₁` nondecreasing (or `sup_{s ≤ t} 𝒢₁(s)`). In Theorem
3.3, `𝒢₁(t) = ‖f(t)‖²` and `‖f(s)‖ ≤ ‖f(t)‖ + ∫_s^t ‖ḟ‖`, which (3.11) already
contains, so the theorem's bound is not affected.

## `MpetLean/Transfer.lean`: eq. (3.16), pointwise

States and proves eq. (3.16) pointwise: with symmetric transfer coefficients
ξ, the transfer terms tested with the pressures form a sum of squares,

    ∑ j, (∑ i, ξ j i * (p j - p i)) * p j = 1/2 * ∑ j, ∑ i, ξ j i * (p j - p i)^2

(integrating over the domain gives the paper's identity, used in the energy
estimate, Theorem 3.3).

## Build

Lean 4.36.0 and Mathlib v4.36.0 (`lean-toolchain`, `lakefile.toml`); elan is
installed project-locally in `../../../envs/lean`:

```
export ELAN_HOME=../../../envs/lean/elan PATH=../../../envs/lean/elan/bin:$PATH
lake exe cache get   # Mathlib's prebuilt files (once)
lake build           # Energy.lean: ~6-13 s, ~6.7 GB peak (loading Mathlib)
```

`#print axioms` for `transfer_energy`, `Mpet.transfer_energy_inner`,
`Mpet.energy_identity`, `Mpet.hasDerivAt_energy` and `Mpet.energy_decay` lists
only Lean's standard axioms (propext, Classical.choice, Quot.sound): no `sorry`.
