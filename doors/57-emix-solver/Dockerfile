# Benedusi et al., SIAM J Sci Comput 2024: EMIx README environment.
# FEniCS image named in the README + multiphenics from GitHub, pinned to the
# head of its master branch at the Zenodo release date (2024-03-06):
# 7b23c85 (2024-01-13, v0.3.0-2, the final legacy release).
# EMIx itself is mounted at run time and put on PYTHONPATH (= `pip install -e .`).
FROM ghcr.io/scientificcomputing/fenics:2023-11-15@sha256:760719c95f6f67add5dbd36805db10ba09a49a920123c330fb7cedb0cfbf9e2d
RUN pip install --no-cache-dir git+https://github.com/multiphenics/multiphenics.git@7b23c85
