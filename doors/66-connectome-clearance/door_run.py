"""The published network model (simulation_core.py, Clearance_Dynamics
v1.0.0) on a public connectome with spatially uniform clearance.

Model computations only. The patient-derived clearance maps (the fit's chain
files, load_clearance_maps.py) are not available and not used: every node
starts at the same clearance rate lambda0 = c * lambda_crit, which is the
paper's own "homogenised" construction (each node at the map's mean rate),
at the clearance levels of the paper's calibration scan (calibrate_gamma.py,
MF_SCAN; the reference cohort mean sits at 0.40 lambda_crit).

One more run (the paper's published cohort-level averages, no individual
data): the six Braak-stage cohort-level rates of the reference cohort
(braak_stage_clearance.csv, from fig3b_values.py), each node
at its stage's rate, nodes in no stage at the node mean, all scaled so the
brain-wide mean equals the uniform reference run, 0.40 lambda_crit:
lambda_i = 0.40 lambda_crit * k_stage(i) / mean_i k. Same total clearance,
arranged by Braak stage. Stages follow the code's own table
(simulation_core.BRAAK, as braak_groupings.py).

Connectome: the paper uses the Lausanne scale-500 graph master-std500.graphml
from braingraph.org's HCP set (behind the HCP terms). Here: the openly linked
braingraph.org group average of the healthy OASIS-3 connectomes, Lausanne
scale 5 (Healthy_Averaged_graph_Scale5.graphml, 1058 nodes). Its node names
carry a "ctx-lh-"/"ctx-rh-" prefix and a trailing space, and its subcortical
nodes carry a generic dn_fsname ("subcortical", "hippocampus") with the
structure in dn_name ("Left-Amygdala", "Left-Hippocampus_CA1"); parse_graphml
is wrapped to normalise them so the code's own parser, seeds and Braak table
apply (hippocampus and its subfields -> Hippocampus, amygdala -> Amygdala).
Nothing else in the model is changed.

Usage: python door_run.py <graphml> <out.npz>
"""

import csv
import os
import re
import sys

import numpy as np

CODE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../external/clearance-dynamics-zenodo/gsbrennan-Clearance_Dynamics-82f886b",
)
sys.path.insert(0, os.path.normpath(CODE))
import simulation_core as C

LEVELS = (0.20, 0.25, 0.283, 0.30, 0.35, 0.40, 0.45, 0.50, 0.566)  # x lambda_crit
KEEP = (0.283, 0.40, 0.566)  # the twofold range (x/sqrt2, x*sqrt2) and the reference
REF = 0.40  # the paper's reference level; the Braak-pattern run's mean
STAGE_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "braak_stage_clearance.csv"
)
STAGE_NUM = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def normalised_parser(orig):
    def parse(path):
        nodes, edges = orig(path)
        for d in nodes.values():
            fs = (d.get("dn_fsname") or "").strip()
            d["dn_fsname"] = re.sub(r"^ctx-(lh|rh)-", "", fs)
            m = re.match(
                r"^(Left|Right)-(Hippocampus|Amygdala)", d.get("dn_name") or ""
            )
            if d.get("dn_region") == "subcortical" and m:
                d["dn_fsname"] = f"{m.group(1)}-{m.group(2)}"
        return nodes, edges

    return parse


def stage_onsets(P, net, t):
    thresh = C.THRESH_FRAC * C.capacity()
    SP = C.stage_means(P, net["Vnode"], net["stage"])
    out = []
    for si in range(6):
        y = SP[:, si]
        w = np.flatnonzero(y >= thresh)
        if w.size == 0:
            out.append(np.nan)
            continue
        j = w[0]
        f = (
            0.0
            if j == 0 or y[j] == y[j - 1]
            else (thresh - y[j - 1]) / (y[j] - y[j - 1])
        )
        out.append(t[0] if j == 0 else t[j - 1] + f * (t[j] - t[j - 1]))
    return np.array(out)


def braak_lambda(net):
    """lambda0 per node from the six published stage rates, mean REF * MU."""
    with open(STAGE_CSV) as f:
        k_stage = {
            STAGE_NUM[r["stage"]]: float(r["k_out_per_h"]) for r in csv.DictReader(f)
        }
    stage = net["stage"]
    k = np.array([k_stage.get(s, np.nan) for s in stage])
    k[np.isnan(k)] = np.nanmean(k)  # nodes in no Braak stage: the node mean
    return REF * C.MU * k / k.mean(), k_stage


def whole_brain_onset(pbar, t):
    thresh = C.THRESH_FRAC * C.capacity()
    return C.time_to_threshold(pbar[None], t, thresh)[0]


def closed_copy(path, out_dir):
    """braingraph.org's averaged graphml ends without its closing
    </graph></graphml> tags (file complete per its Content-Length); parse a
    copy with them added, leaving the download untouched."""
    with open(path, "rb") as f:
        f.seek(-200, os.SEEK_END)
        tail = f.read()
    if b"</graphml>" in tail:
        return path
    fixed = os.path.join(out_dir, os.path.basename(path))
    if not os.path.exists(fixed):
        with open(path, "rb") as src, open(fixed, "wb") as dst:
            dst.write(src.read())
            dst.write(b"</graph>\n</graphml>\n")
    return fixed


def main():
    graphml, out = sys.argv[1], sys.argv[2]
    C.GRAPHML = closed_copy(graphml, os.path.dirname(os.path.abspath(out)))
    C.parse_graphml = normalised_parser(C.parse_graphml)
    net = C.build_network()
    reg = net["reg"]
    seeds = int((net["p0"] > 0).sum())
    print(
        f"[door] nodes {net['N']}, seed nodes {seeds}, "
        f"nodes with a stage {int((net['stage'] > 0).sum())}, "
        f"coords finite {bool(np.isfinite(net['coords']).all())}"
    )
    t = np.linspace(0.0, C.T_MAX, C.N_T)
    res = {
        "t": t,
        "levels": np.array(LEVELS),
        "coords": net["coords"],
        "stage": net["stage"],
        "p0": net["p0"],
        "capacity": C.capacity(),
        "regions": np.array([f"{a}|{b}" for a, b in reg]),
    }
    pbars, onsets = [], []
    for c in LEVELS:
        lam0 = np.full(net["N"], c * C.MU)
        P, LAM = C.run_full(net, lam0, t)
        s = C.summarise(net, P, LAM, t)
        on = stage_onsets(P, net, t)
        pbars.append(s["pbar"])
        onsets.append(on)
        print(
            f"[door] lambda0 = {c:.3f} lambda_crit: stage onsets (yr) "
            + " ".join(f"{x:.1f}" for x in on)
            + f" | whole brain 15 %: {whole_brain_onset(s['pbar'], t):.1f} yr"
        )
        if c in KEEP:
            res[f"P_{c:.3f}"] = P.astype(np.float32)
        if c == REF:
            res["ttt_ref"] = s["ttt"]
    res["pbar"] = np.array(pbars)
    res["onsets"] = np.array(onsets)

    lam0, k_stage = braak_lambda(net)
    P, LAM = C.run_full(net, lam0, t)
    s = C.summarise(net, P, LAM, t)
    on = stage_onsets(P, net, t)
    res.update(
        lam_braak=lam0,
        P_braak=P.astype(np.float32),
        pbar_braak=s["pbar"],
        onsets_braak=on,
        ttt_braak=s["ttt"],
        k_stage=np.array([k_stage[i] for i in range(1, 7)]),
    )
    print(
        f"[door] Braak pattern, mean {lam0.mean() / C.MU:.3f} lambda_crit, "
        f"range {lam0.min() / C.MU:.3f}-{lam0.max() / C.MU:.3f}: stage onsets (yr) "
        + " ".join(f"{x:.1f}" for x in on)
        + f" | whole brain 15 %: {whole_brain_onset(s['pbar'], t):.1f} yr"
    )
    i_ref = list(LEVELS).index(REF)
    u, b = np.array(onsets)[i_ref], on
    print(
        f"[door] pattern minus uniform {REF:.2f}: Braak I {b[0] - u[0]:+.2f} yr, "
        f"Braak VI {b[5] - u[5]:+.2f} yr, I-VI interval {(b[5] - b[0]) - (u[5] - u[0]):+.2f} yr, "
        f"whole brain {whole_brain_onset(s['pbar'], t) - whole_brain_onset(np.array(pbars)[i_ref], t):+.2f} yr, "
        f"last node {np.nanmax(s['ttt']) - np.nanmax(res['ttt_ref']):+.2f} yr "
        f"({np.nanmax(res['ttt_ref']):.1f} -> {np.nanmax(s['ttt']):.1f})"
    )
    np.savez_compressed(out, **res)
    print(f"[door] wrote {out}")


if __name__ == "__main__":
    main()
