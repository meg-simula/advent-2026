# Daversin-Catty et al., Front Phys 2022: the README's environment,
# "latest FEniCS Docker container (quay.io/fenicsproject/dev) with the last
# version of meshio and h5py installed". The dev image (2020-04-14) has
# Python 3.6; meshio 4.4.6 and h5py 3.1.0 are the last releases for 3.6.
FROM quay.io/fenicsproject/dev@sha256:513c2ae09da55e1491bbee8c5f37e397c7ff77767b9ef636eaff95f93bac0f95
USER root
RUN pip3 install --no-cache-dir meshio==4.4.6 h5py==3.1.0
