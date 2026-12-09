# Francis et al., Nat Comput Sci 2024: the authors' SMART v2.2.1 image (the
# release current at the example code's v1.0.0 commit, 2024-05-23) plus the
# upstream one-line fix 0a3a1df (released in SMART 2.2.3); see patches/.
FROM ghcr.io/rangamanilabucsd/smart:v2.2.1@sha256:93580e4b619b3be32c67425ef913435e2db79d6463dfba90428b0ea4c301729b
COPY patches/smart-2.2.1-sym_expr-type.patch /tmp/
RUN cd /usr/lib/python3/dist-packages && patch -p1 < /tmp/smart-2.2.1-sym_expr-type.patch
