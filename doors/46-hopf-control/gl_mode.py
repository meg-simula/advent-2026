"""Boullé et al. 2023: the Ginzburg-Landau example's Hopf mode, written out for
the door's opening tile. Runs the published Ginzburg_Landau/MS_system.py up to
its initial guess (the steady state and the eigenpair at the Hopf point for the
initial coefficient), unchanged, and writes the steady state and the real and
imaginary parts of the eigenfunction (gl_mode.pvd) and the frequency.

Run inside the 2023-08 Firedrake image, in a copy of Ginzburg_Landau/:
    python gl_mode.py
"""

from firedrake import File
from MS_system import MS_constraint

p = MS_constraint()
p.compute_guess()
parts = p.u.subfunctions
usol, mu, eig_r, eig_i = parts[0], parts[2], parts[3], parts[4]
usol.rename("steady")
eig_r.rename("eig_r")
eig_i.rename("eig_i")
File("gl_mode.pvd").write(usol, eig_r, eig_i)
with mu.dat.vec_ro as x:
    print("mu (frequency) =", x.norm())
