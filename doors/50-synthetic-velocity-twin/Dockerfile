# Vinje et al., Fluids Barriers CNS 2023: environment for the paper's reduced
# OCD solver (braintransport/optimal_velocity/compute_ocd_reduced.py). The README
# names `quay.io/dolfinadjoint/pyadjoint:2019.1.0` (or :latest); that image has a
# schema-1 manifest which current Docker cannot pull. Equivalent: the legacy FEniCS
# dev image (DOLFIN 2019.2.0.dev0, Python 3.6) + dolfin-adjoint 2019.1.0 from PyPI,
# + nibabel (README: "sudo pip3 install nibabel"). scipy/nibabel: last releases for
# Python 3.6 (dolfin-adjoint needs scipy >= 1.0; the image ships 0.19). pandas:
# imported by the paper's diffusion_reaction_simulations/optimal_ra.py (fit_ra.py).
FROM quay.io/fenicsproject/dev@sha256:513c2ae09da55e1491bbee8c5f37e397c7ff77767b9ef636eaff95f93bac0f95
USER root
RUN pip3 install --no-cache-dir dolfin-adjoint==2019.1.0 scipy==1.5.4 nibabel==3.2.2 meshio==4.4.6 h5py==3.1.0 pandas==1.1.5
