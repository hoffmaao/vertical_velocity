r"""What depth structure of the vertical strain rate does sliding over bed relief give, once the stress
balance is not hydrostatic?  The linear Stokes response of a slab (Nick Holschuh's point 1, email of
2026-12-17; part of the answer to "are we getting more strain near the bed").

    cd scripts && python ../results/review_holschuh_2026_12/stokes_slab.py

A slab of thickness H and uniform viscosity eta slides at speed U over a bed b(x) = b exp(ikx) (flowline;
x along flow, z up from the mean bed).  With the stream function phi(z), u' = phi' exp(ikx) and
w' = -ik phi exp(ikx), the Stokes equations reduce to phi'''' - 2 k^2 phi'' + k^4 phi = 0, solved by
exp(+-kz) and z exp(+-kz), with

  bed       w' = U db/dx  (phi = -U b),  shear stress eta (phi'' + k^2 phi) - beta phi' = 0  (beta = 0: free slip);
  surface   no shear stress (phi'' + k^2 phi = 0) and a normal stress that carries the weight of the surface
            relief the flow builds in steady state (U ds/dx = w'):
            phi''' - 3 k^2 phi' + i k rho g / (eta U) phi = 0.

These are the transfer functions of Gudmundsson (2003, J. Geophys. Res. 108, 2253) evaluated inside the ice
instead of at its surface.  For wavelengths much longer than H the bed's vertical velocity is spread
uniformly over the column (SSA flow: the vertical strain rate is uniform in depth, -U (db/dx) / H); for
wavelengths of a few H and less it decays upward as (1 + kz) exp(-kz), so that the vertical strain is
concentrated toward the bed.  The hydrostatic models (SSA, the hybrid model, first order) cannot hold that
decay: with a sliding bed their horizontal velocity perturbation is uniform in depth at every wavelength.

In three dimensions a bed wave (kx, ky) responds as the flowline solution at |k| with U cos(theta) in place
of U (cos(theta) = kx / |k|): both the forcing U db/dx and the steady surface condition carry kx U.

The strain rates returned are d(w')/dz, the same in the pipeline's convention (w positive downward,
eps_zz = +dw/d(depth)); zeta = depth / H.  Writes stokes_slab.json next to this script.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "figures")]
from apres.legendre import design_matrix                # noqa: E402

HERE = Path(__file__).resolve().parent
RHO_G = 917.0 * 9.81                                    # Pa / m
ETA = 1.0e7                                             # Pa yr: A = 20 MPa^-3 yr^-1 at a strain rate of 2.5e-3 / yr
SHORTEST = 0.3                                          # wavelengths below this many H reach the window as < 1e-5


def basis(k, z, n, H):
    """The n-th z-derivative of exp(k (z - H)), z exp(k (z - H)), exp(-k z), z exp(-k z) at heights z (rows)."""
    out = []
    for kap, z0 in ((k, H), (-k, 0.0)):
        for a, b in ((1.0, 0.0), (0.0, 1.0)):
            for _ in range(n):
                a, b = b + kap * a, kap * b
            out.append((a + b * z) * np.exp(kap * (z - z0)))
    return np.array(out).T


def solve(lam, H, U, forcing="bed", beta=0.0, eta=ETA):
    """Wavenumber and the four coefficients of phi for the wavelength lam (m), per metre of bed amplitude
    (forcing "bed") or per pascal of basal drag perturbation on a flat bed (forcing "traction")."""
    k = 2 * np.pi / lam
    B = lambda z, n: basis(k, np.array([z]), n, H)[0]                       # noqa: E731
    M = np.array([B(0.0, 0),
                  eta * (B(0.0, 2) + k ** 2 * B(0.0, 0)) - beta * B(0.0, 1),
                  B(H, 2) + k ** 2 * B(H, 0),
                  B(H, 3) - 3 * k ** 2 * B(H, 1) + 1j * k * RHO_G / (eta * U) * B(H, 0)], dtype=complex)
    r = np.zeros(4, complex)
    r[0 if forcing == "bed" else 1] = -U if forcing == "bed" else 1.0
    scale = np.abs(M).max(axis=1)
    return k, np.linalg.solve(M / scale[:, None], r / scale)


def strain_profile(lam, zeta, H, U, **kw):
    """Complex amplitude of the vertical strain rate at the depths zeta, per unit forcing."""
    k, c = solve(lam, H, U, **kw)
    return -1j * k * (basis(k, H * (1 - np.atleast_1d(zeta)), 1, H) @ c)


def window_response(lam, window, H, U, **kw):
    """The quantities of depth_structure.py for one wavelength, per unit forcing: the mean strain rate of the
    window (eps), the difference between its lower and upper halves (D), the coefficients of the vertical
    velocity on the paper's basis (c, w positive downward) and the vertical velocity at the surface and bed."""
    k, c = solve(lam, H, U, **kw)
    a, b = window
    m = 0.5 * (a + b)
    w = lambda zeta: -1j * k * (basis(k, H * (1 - np.atleast_1d(zeta)), 0, H) @ c)     # noqa: E731  (upward)
    wa, wm, wb = w(a)[0], w(m)[0], w(b)[0]
    x, wt = np.polynomial.legendre.leggauss(24)
    zq = a + (b - a) * (x + 1) / 2
    return dict(k=k, eps=(wa - wb) / (H * (b - a)), D=(wm - wb) / (H * (b - m)) - (wa - wm) / (H * (m - a)),
                c=(design_matrix(zq, 4, window) * (wt / 2)[:, None]).T @ (-w(zq)), w_surface=w(0.0)[0],
                w_bed=w(1.0)[0])


def transfer(k, window, H, U, **kw):
    """eps and D per metre of bed amplitude at the wavenumbers k (rad/m): zero at k = 0 and where the
    wavelength is shorter than SHORTEST H.  Keywords go to solve (beta, eta)."""
    Te, TD = np.zeros(len(k), complex), np.zeros(len(k), complex)
    for i, ki in enumerate(k):
        if ki > 0 and 2 * np.pi / ki >= SHORTEST * H:
            r = window_response(2 * np.pi / ki, window, H, U, **kw)
            Te[i], TD[i] = r["eps"], r["D"]
    return Te, TD


def wavenumbers(n, dx):
    """Wavenumbers (rad/m) of a profile of n samples every dx metres continued to twice its length (extend)."""
    return 2 * np.pi * np.fft.rfftfreq(2 * n, dx)


def extend(b, beyond="mirror"):
    """A profile continued to twice its length so that it is periodic without a step: by its mirror image
    ("mirror"), or by a half-cosine from its last value back to its first ("level": no relief beyond the ends).
    What lies beyond the ends of a bed profile is not known; the two continuations bound what it does to the
    prediction near the ends (zero padding would put a cliff of the size of the end values there)."""
    n = len(b)
    if beyond == "mirror":
        return np.r_[b, b[::-1]]
    return np.r_[b, b[-1] + (b[0] - b[-1]) * 0.5 * (1 - np.cos(np.pi * (np.arange(n) + 0.5) / n))]


def predict(bed, T, k, band=None, beyond="mirror"):
    """The window-mean strain rate and D (1/yr) along a bed profile sampled in the direction of flow, from the
    transfer functions T = transfer(k, ...), k = wavenumbers(len(bed), dx).  The linear trend of the bed is
    removed (a uniform slope adds the same strain rate everywhere and nothing to D) and the profile continued
    as in extend; ``band`` keeps the wavelengths (m) within it."""
    n = len(bed)
    x = np.arange(n)
    bh = np.fft.rfft(extend(bed - np.polyval(np.polyfit(x, bed, 1), x), beyond))
    if band is not None:
        lam = 2 * np.pi / np.maximum(k, 1e-30)
        bh = np.where((lam >= band[0]) & (lam < band[1]), bh, 0.0)
    return np.fft.irfft(T[0] * bh, 2 * n)[:n], np.fft.irfft(T[1] * bh, 2 * n)[:n]


WINDOW = (0.06, 0.47633986270667267)                    # the paper's window (fit_legendre.choose_window)
H_LINE, U_LINE = 2191.0, 421.0                          # medians of the stations of the line (m, m/yr)
RATIOS = (0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 50.0)
D_REFERENCE = 0.5e-3                                    # the measured median |D| (1/yr)


def main():
    H, U = H_LINE, U_LINE
    print(f"sliding slab, H {H:.0f} m, U {U:.0f} m/yr, viscosity {ETA:.1e} Pa yr, "
          f"window {WINDOW[0]:.3f}-{WINDOW[1]:.3f} H")
    print("bed relief, free slip:\n"
          "  wavelength          mean strain rate   D / eps             |D| per m    bed amplitude    c3/c2   "
          "w surface\n"
          "  (H)    (km)         over SSA flow                          of bed       for |D| = 0.5            / w bed")
    rows = []
    for ratio in RATIOS:
        r = window_response(ratio * H, WINDOW, H, U)
        ssa = -1j * r["k"] * U / H                          # SSA flow: -U (db/dx) / H
        row = dict(wavelength_over_H=ratio, wavelength_km=ratio * H / 1e3,
                   eps_over_ssa_flow=[float((r["eps"] / ssa).real), float((r["eps"] / ssa).imag)],
                   D_over_eps=[float((r["D"] / r["eps"]).real), float((r["D"] / r["eps"]).imag)],
                   abs_D_per_metre_of_bed=float(abs(r["D"])),
                   bed_amplitude_for_reference_D_m=float(D_REFERENCE / abs(r["D"])),
                   c3_over_c2=float((r["c"][3] / r["c"][2]).real), c4_over_c2=float((r["c"][4] / r["c"][2]).real),
                   w_surface_over_w_bed=float(abs(r["w_surface"] / r["w_bed"])))
        # the same with a sliding law (65 kPa at 400 m/yr) and with a viscosity three times larger and smaller
        alt = [window_response(ratio * H, WINDOW, H, U, **kw)
               for kw in (dict(beta=162.0), dict(eta=3 * ETA), dict(eta=ETA / 3))]
        row["D_over_eps_range_sliding_law_and_viscosity"] = [float(min((q["D"] / q["eps"]).real for q in alt)),
                                                             float(max((q["D"] / q["eps"]).real for q in alt))]
        row["eps_over_ssa_flow_viscosity_times_3_and_over_3"] = [float((q["eps"] / ssa).real) for q in alt[1:]]
        q = window_response(ratio * H, WINDOW, H, U, forcing="traction")
        row["traction_abs_eps_per_kPa"] = float(abs(q["eps"]) * 1e3)
        row["traction_abs_D_per_kPa"] = float(abs(q["D"]) * 1e3)
        rows.append(row)
        print(f"  {ratio:4.1f}  {row['wavelength_km']:6.1f}     "
              f"{row['eps_over_ssa_flow'][0]:+.3f} {row['eps_over_ssa_flow'][1]:+.3f}i     "
              f"{row['D_over_eps'][0]:+.3f} {row['D_over_eps'][1]:+.3f}i    {1e3 * row['abs_D_per_metre_of_bed']:.4f}"
              f"     {row['bed_amplitude_for_reference_D_m']:8.1f} m    {row['c3_over_c2']:+.3f}    "
              f"{row['w_surface_over_w_bed']:.3f}")
    change = max(max(abs(v - row["D_over_eps"][0]) for v in row["D_over_eps_range_sliding_law_and_viscosity"])
                 for row in rows)
    print(f"  (|D| per metre in 1e-3/yr; D / eps changes by at most {change:.3f} with a sliding law of 65 kPa at "
          "400 m/yr or a viscosity three times larger or smaller)")
    print("mean strain rate over SSA flow with a viscosity three times larger, three times smaller:")
    for row in rows:
        stiff, soft = row["eps_over_ssa_flow_viscosity_times_3_and_over_3"]
        print(f"  {row['wavelength_over_H']:4.1f}  {row['wavelength_km']:6.1f}     {stiff:+.3f}   {soft:+.3f}")
    print("basal drag perturbation on a flat bed, per kPa (1e-3/yr):")
    for row in rows:
        print(f"  {row['wavelength_over_H']:4.1f}  {row['wavelength_km']:6.1f}     "
              f"|eps| {1e3 * row['traction_abs_eps_per_kPa']:.4f}   |D| {1e3 * row['traction_abs_D_per_kPa']:.4f}")
    units = dict(abs_D_per_metre_of_bed="1/yr per metre of bed amplitude", traction_abs_eps_per_kPa="1/yr per kPa",
                 traction_abs_D_per_kPa="1/yr per kPa", eps_over_ssa_flow="real and imaginary parts",
                 D_over_eps="real and imaginary parts", reference_D_per_yr="1/yr")
    (HERE / "stokes_slab.json").write_text(json.dumps(
        dict(H_m=H, U_m_yr=U, viscosity_Pa_yr=ETA, window=list(WINDOW), reference_D_per_yr=D_REFERENCE,
             units=units, wavelengths=rows), indent=1))
    print(f"Saved {HERE / 'stokes_slab.json'}")


if __name__ == "__main__":
    main()
