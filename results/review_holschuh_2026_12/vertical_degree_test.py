r"""What depth structure of the vertical strain rate does Glen's-law ice give along the ApRES line, once the
vertical basis of the model can hold it?  Part of the answer to Nick Holschuh's question about what the
non-linear vertical velocity means physically (email of 2026-12-17, point 1).

    cd scripts && VV_MESH=thwaites_fixed VV_TAU_SMOOTH=5000 \
        python ../results/review_holschuh_2026_12/vertical_degree_test.py --map apres --vdegree 1 2 3 4

The hybrid inversions of the paper discretise the horizontal velocity with Legendre polynomials of degree 1
in the vertical (problem.py), so their shear is linear in depth, their vertical strain rate is linear in
depth and their vertical velocity is at most quadratic: the model cannot hold the degree 3 and 4 terms the
ApRES fits resolve, whatever the ice does.  This script keeps the MAP fields of an inversion (fluidity,
friction, geometry, boundary values) and solves the same first-order stress balance again with vertical
degree 2, 3 and 4.  Nothing is inverted again: the solves show what the same ice and the same bed imply for
the depth structure when the discretisation no longer fixes it.

The fluidity is uniform in depth (the control is a depth average), so the higher degrees add the shear
profile of Glen's law under a shear stress that grows with depth and an effective stress to which the
longitudinal stretching contributes, not a warmer, softer basal layer.

Writes vertical_degree_<map>.npz next to this script: station names and positions, the zeta grid
(zeta = 0 at the bed, 1 at the surface, icepack's convention), and for every vertical degree
eps[degree, station, zeta] (1/yr) and u[degree, station, zeta, 2] (m/yr).
"""
import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from firedrake import (CheckpointFile, Function, FunctionSpace,          # noqa: E402
                       VectorFunctionSpace, VertexOnlyMesh)

from observations import APRES_FILE                                      # noqa: E402
from plot_map import eps_zz, to_2d, vals                                 # noqa: E402
from problem import build_problem                                        # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd().parent
MAPS = {"apres": "sweep_hybrid_rc_bilap_d4e-04_L3km_thwaites_fixed_tau5km_apresv3",
        "noapres": "sweep_hybrid_rc_noapres_bilap_d4e-04_L3km_thwaites_fixed_tau5km"}
N_ZETA = 81


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--map", choices=list(MAPS), default="apres",
                    help="the hybrid inversion with (apres) or without (noapres) the ApRES strain rates")
    ap.add_argument("--vdegree", type=int, nargs="+", default=[1, 2, 3, 4])
    args = ap.parse_args()
    if 1 not in args.vdegree:
        ap.error("--vdegree must include 1: the higher degrees start from the degree-1 solution")
    name = MAPS[args.map]
    print(f"[{name}] building problem", flush=True)
    P = build_problem("hybrid", "rc", args.map == "apres")
    Q_2d, Q, mesh = P["Q_2d"], P["Q"], P["mesh"]
    with CheckpointFile(str(ROOT / "mesh" / f"map_{name}.h5"), "r") as chk:
        m = chk.load_mesh()
        θ_A_2d = to_2d(chk.load_function(m, "log_fluidity"), Q_2d)
        θ_C_2d = to_2d(chk.load_function(m, "log_friction"), Q_2d)
    θ_A, θ_C = Function(Q), Function(Q)
    θ_A.dat.data[:] = θ_A_2d.dat.data_ro
    θ_C.dat.data[:] = θ_C_2d.dat.data_ro

    with h5py.File(str(APRES_FILE), "r") as f:
        names = np.array([n.decode() for n in f["summary/names"][...]])
        xy = np.column_stack([f["summary/x"][...], f["summary/y"][...]])
    c = P["mesh_2d"].coordinates.dat.data_ro
    inside = ((xy[:, 0] > c[:, 0].min()) & (xy[:, 0] < c[:, 0].max())
              & (xy[:, 1] > c[:, 1].min()) & (xy[:, 1] < c[:, 1].max()))
    names, xy = names[inside], xy[inside]
    # a hair inside the column so that no point sits on the top or bottom facet
    zeta = np.linspace(1e-3, 1 - 1e-3, N_ZETA)
    pts = np.column_stack([np.repeat(xy, N_ZETA, axis=0), np.tile(zeta, len(xy))])
    vom = VertexOnlyMesh(mesh, pts, missing_points_behaviour="error", redundant=False)
    Δ, Δ_in = FunctionSpace(vom, "DG", 0), FunctionSpace(vom.input_ordering, "DG", 0)
    W, W_in = (VectorFunctionSpace(vom, "DG", 0, dim=2),
               VectorFunctionSpace(vom.input_ordering, "DG", 0, dim=2))

    def sample(u):
        e = vals(Function(Δ_in).interpolate(Function(Δ).interpolate(eps_zz(u, P, "hybrid"))))
        uv = Function(W_in).interpolate(Function(W).interpolate(u)).dat.data_ro.copy()
        return e.reshape(len(xy), N_ZETA), uv.reshape(len(xy), N_ZETA, 2)

    A, C = P["fields"](θ_A, θ_C)
    eps, vel, u1 = [], [], None
    for k in sorted(args.vdegree):
        t0 = time.time()
        if k == 1:
            u = u1 = P["forward"](θ_A, θ_C)
        else:
            V = VectorFunctionSpace(mesh, "CG", 1, vfamily="GL", vdegree=k, dim=2)
            # the degree-1 solution in the richer space: the starting point of the solve and, on the
            # inflow boundary, its Dirichlet values (the same ones the inversion used)
            u = P["make_solver"]().diagnostic_solve(velocity=Function(V).interpolate(u1), thickness=P["h"],
                                                    surface=P["s"], fluidity=A, friction=C)
        e, uv = sample(u)
        eps.append(e)
        vel.append(uv)
        speed = np.hypot(*uv[:, -1].T)
        shear = np.hypot(*(uv[:, -1] - uv[:, 0]).T)
        line = (f"[{name}] vertical degree {k}: {u.function_space().dim()} dofs, {time.time() - t0:.0f} s; "
                f"surface speed {speed.min():.0f}-{speed.max():.0f} m/yr, surface minus bed median "
                f"{np.median(shear):.1f}, max {shear.max():.1f} m/yr")
        if k > 1:
            d = np.hypot(*(uv[:, -1] - vel[0][:, -1]).T)
            line += f"; surface speed against degree 1: median |du| {np.median(d):.2f}, max {d.max():.2f} m/yr"
        print(line, flush=True)

    out = HERE / f"vertical_degree_{args.map}.npz"
    np.savez_compressed(str(out), name=name, station=names, xy=xy, zeta=zeta,
                        vdegree=np.array(sorted(args.vdegree)), eps=np.array(eps), u=np.array(vel))
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
