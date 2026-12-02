# Boullé et al., SIAM J Sci Comput 2023: the environment the code's README
# prescribes, built as written: Firedrake installed from the paper's software record
# (`firedrake-install --doi 10.5281/zenodo.5762538`, Firedrake_20211206.0), then
# ROL (`pip install roltrilinos rol`) and fireshape at 2891d81. Ubuntu 20.04 is
# the LTS current at the record date (Python 3.8, GCC 9).
# STATUS: does not build. The 2021 installer's --doi path queries Zenodo's old
# search API (now HTTP 400) and downloads from legacy /api/files/<bucket>/ links
# (now HTTP 404); it also needs python3-requests. See README.md.
FROM ubuntu:20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential autoconf automake bison flex cmake gfortran git libblas-dev \
      liblapack-dev libmpich-dev libtool mercurial mpich pkg-config python3-dev \
      python3-pip python3-tk python3-venv zlib1g-dev libboost-dev curl ca-certificates \
      libopenblas-dev libssl-dev && rm -rf /var/lib/apt/lists/*
RUN useradd -m fd
USER fd
WORKDIR /home/fd
ARG MAKE_NP=6
RUN curl -sO https://raw.githubusercontent.com/firedrakeproject/firedrake/Firedrake_20211206.0/scripts/firedrake-install \
    && MAKEFLAGS=-j${MAKE_NP} python3 firedrake-install --doi 10.5281/zenodo.5762538 \
       --disable-ssh --no-package-manager --venv-name firedrake \
    || (tail -100 firedrake-install.log; exit 1)
RUN . firedrake/bin/activate && MAKEFLAGS=-j${MAKE_NP} pip install --no-cache-dir roltrilinos rol
RUN . firedrake/bin/activate && git clone https://github.com/fireshape/fireshape.git \
    && cd fireshape && git checkout 2891d813f38ba69c6273ca312177deb5fdb0fe77 && pip install -e .
ENV PATH=/home/fd/firedrake/bin:$PATH VIRTUAL_ENV=/home/fd/firedrake OMP_NUM_THREADS=1
