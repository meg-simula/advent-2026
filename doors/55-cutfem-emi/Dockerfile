# Berre et al., SIAM J Sci Comput 2024: Julia environment for the
# supplementary code (Zenodo 8068506, 2023-06-22). The code's README lists the
# package versions used; Julia 1.9.1 is the release current at that date.
FROM julia:1.9.1
ENV JULIA_DEPOT_PATH=/opt/julia-depot JULIA_PROJECT=/opt/cutfem-env
RUN julia -e 'using Pkg; Pkg.add([ \
      PackageSpec(name="Gridap", version="0.17.17"), \
      PackageSpec(name="GridapEmbedded", version="0.8.1"), \
      PackageSpec(name="STLCutters", version="0.1.6"), \
      PackageSpec(name="CSV", version="0.10.9"), \
      PackageSpec(name="DataFrames", version="1.5.0")]); \
    Pkg.precompile(); Pkg.status()' && chmod -R a+rX /opt/julia-depot /opt/cutfem-env
# MiniQhull 0.3.0 (a GridapEmbedded dependency) compiles a C wrapper for Qhull at
# install time with CMake + make + a C compiler, which the julia image lacks; without
# them the build fails silently and every cut geometry stops with
# "QHULL WRAPPER is not properly loaded". Add the toolchain and rebuild.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && julia -e 'using Pkg; Pkg.build("MiniQhull"); Pkg.precompile()' \
    && grep -q "QHULL_WRAPPER_FOUND = true" /opt/julia-depot/packages/MiniQhull/*/deps/deps.jl \
    && chmod -R a+rX /opt/julia-depot /opt/cutfem-env
# STLCutters reads an STL through MeshIO/FileIO, which calls `file
# --mime-encoding` to tell ASCII from binary STL (EMI_hh_simulate.jl's neuron);
# the julia image has no `file` command. Add it.
RUN apt-get update && apt-get install -y --no-install-recommends file \
    && rm -rf /var/lib/apt/lists/*
