"""Read the authors' HDF5 results (one snapshot per second) and write the
fields the door shows, at every mesh vertex and every saved second, to
results/<scenario>.npz. The velocities use the formulas of the authors'
plotter (plotter.py, plot_flow_dynamics / plot_M2_and_M3_fluid_velocities):

  p_i = p_e + K_m (alpha_i - alpha_i_init) + p_m_init
  ICS: u_hyd = -kappa_i grad p_i, u_osm = kappa_i R T grad(a_i / alpha_i)
       (osmotic term only in M2 and M3), superficial = alpha_i * u
  ECS: u_hyd = -kappa_e grad p_e, (M3: + electro-osmosis
       -eps_r eps_0 zeta grad phi_e / mu), superficial = alpha_e * u
  alpha_e = 0.6 - alpha_i

projected to CG1 as the plotter does, in um/min.

Usage (env with fenics-dolfin 2019.1 and ffian; PYTHONNOUSERSITE=1):
    python extract.py <results/data/M2/> <M2> <out.npz> [every] [dt]
every, dt: read every every-th snapshot, dt s apart (default 1 and 1 s; the
fine-output run, fine_run.py, saves one per ms: e.g. 10 0.001).
"""

import fcntl
import sys

import dolfin as df
import numpy as np
from ffian import flow_model

J_IN = {"M1": 8.0e-7, "M2": 9.15e-7, "M3": 9.05e-7}
NAMES = [
    "alpha_i",
    "Na_i",
    "Na_e",
    "K_i",
    "K_e",
    "Cl_i",
    "Cl_e",
    "phi_i",
    "phi_e",
    "p_e",
]


def main():
    path, model_v, out = sys.argv[1], sys.argv[2], sys.argv[3]
    every = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    dt = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    # a short heavy burst: take the shared render lock (render/with_lock.sh)
    lock = open("/tmp/xmas-render.lock", "a")  # noqa: SIM115
    fcntl.flock(lock, fcntl.LOCK_EX)
    print(f"[extract] {model_v}: lock taken", flush=True)
    df.set_log_level(40)
    mesh = df.Mesh()
    h5 = df.HDF5File(df.MPI.comm_world, path + "PDE/results.h5", "r")
    h5.read(mesh, "/mesh", False)
    L = 3.0e-4
    model = flow_model.Model(model_v, mesh, L, df.Constant(0.0), J_IN[model_v], 10, 210)
    prm = model.params
    T, R = float(prm["temperature"]), float(prm["R"])
    a_i = float(prm["a"][0])
    kappa = [float(k) for k in prm["kappa"]]
    K_m, p_m_init = float(prm["K_m"]), float(prm["p_m_init"])
    alpha_i_init = float(model.alpha_i_init)
    eps = (
        float(prm["eps_r"])
        * float(prm["eps_zero"])
        * float(prm["zeta"])
        / float(prm["mu"])
    )

    CG1 = df.FiniteElement("CG", mesh.ufl_cell(), 1)
    Rel = df.FiniteElement("R", mesh.ufl_cell(), 0)
    W = df.FunctionSpace(mesh, df.MixedElement([CG1] * 10 + [Rel]))
    V = df.FunctionSpace(mesh, CG1)
    order = np.argsort(V.tabulate_dof_coordinates()[:, 0])
    x = V.tabulate_dof_coordinates()[order, 0] * 1e6  # um
    w = df.Function(W)
    conv = 1.0e6 * 60  # m/s -> um/min

    data = {k: [] for k in NAMES}
    for k in ("ui_tot", "ui_osm", "ui_hyd", "ue_tot", "ue_hyd", "ue_eof", "p_i"):
        data[k] = []
    n = 0
    while True:
        # a copy of a file still being written may end in an unreadable
        # snapshot: stop there (complete files read to the end)
        try:
            if not h5.has_dataset(f"/solution/vector_{n * every}"):
                break
            h5.read(w, f"/solution/vector_{n * every}")
        except RuntimeError:
            print(f"[extract] snapshot {n} unreadable, stopping", flush=True)
            break
        f = [df.Function(V) for _ in NAMES]
        for i, fi in enumerate(f):
            df.assign(fi, w.split()[i])
        alpha_i, phi_e, p_e = f[0], f[8], f[9]
        alpha_e = 0.6 - alpha_i
        p_i = p_e + K_m * (alpha_i - alpha_i_init) + p_m_init
        ui_hyd = -kappa[0] * df.grad(p_i)[0]
        ui_osm = kappa[0] * R * T * df.grad(a_i / alpha_i)[0]
        ue_hyd = -kappa[1] * df.grad(p_e)[0]
        ue_eof = -eps * df.grad(phi_e)[0]
        osm = model_v in ("M2", "M3")
        eof = model_v == "M3"
        ui_tot = ui_hyd + ui_osm if osm else ui_hyd
        ue_tot = ue_hyd + ue_eof if eof else ue_hyd

        def proj(expr):
            return df.project(expr * conv, V).vector().get_local()[order]

        for name, fi in zip(NAMES, f):
            data[name].append(fi.vector().get_local()[order])
        data["p_i"].append(df.project(p_i, V).vector().get_local()[order])
        data["ui_tot"].append(proj(alpha_i * ui_tot))
        data["ui_osm"].append(proj(alpha_i * ui_osm) if osm else np.zeros_like(x))
        data["ui_hyd"].append(proj(alpha_i * ui_hyd))
        data["ue_tot"].append(proj(alpha_e * ue_tot))
        data["ue_hyd"].append(proj(alpha_e * ue_hyd))
        data["ue_eof"].append(proj(alpha_e * ue_eof) if eof else np.zeros_like(x))
        n += 1
    arrs = {k: np.array(v, dtype=np.float32) for k, v in data.items()}
    np.savez_compressed(
        out,
        x=x,
        t=np.arange(n, dtype=float) * every * dt,
        alpha_i_init=alpha_i_init,
        **arrs,
    )
    if every * dt != 1.0:
        print(f"[extract] {model_v}: {n} snapshots, {every * dt:g} s apart")
        return
    # the paper's Table 1 quantities at t = 200 s
    j = min(200, n - 1)
    ic = int(np.argmin(abs(x - 150.0)))
    ai = arrs["alpha_i"][j]
    print(f"[extract] {model_v}: {n} snapshots; at t = {j} s:")
    print(
        f"  ICS swelling at x=150: {100 * (ai[ic] - alpha_i_init) / alpha_i_init:.2f} %"
    )
    print(
        f"  max |superficial| ICS {abs(arrs['ui_tot'][j]).max():.3g}, ECS {abs(arrs['ue_tot'][j]).max():.3g} um/min"
    )
    print(
        f"  max |intrinsic| ICS {abs(arrs['ui_tot'][j] / ai).max():.3g}, ECS {abs(arrs['ue_tot'][j] / (0.6 - ai)).max():.3g} um/min"
    )
    print(f"  dK_e at x=150: {arrs['K_e'][j][ic] - arrs['K_e'][0][ic]:.3g} mM")


if __name__ == "__main__":
    main()
