"""Along-track englacial layer slopes from CReSIS / OPR radar, sampled at the ApRES sites.

Why this exists
---------------
ApRES takes the range change to an internal layer as w - w_s.  For a layer that
dips at alpha along flow the range actually changes at

    (w - w_s) cos(alpha) + (u_s - u) sin(alpha),

because the antennas ride with the surface.  The correction needs alpha(z) at
each site.  This module estimates it two ways from the airborne/ground radar
that crosses the ApRES line:

1. ``doppler`` - from complex (pulse-compressed, unfocused or lightly
   presummed) records.  A specular layer dipping at alpha returns energy from
   the point where the ray meets it at normal incidence, so the along-track
   phase of that return winds at a horizontal wavenumber

       k_x = 2 k_ice sin(alpha),   k_ice = 2 pi sqrt(eps_r) / lambda_0.

   The horizontal wavenumber is conserved across flat interfaces (Snell), so
   the ice wavelength applies however much air or firn lies above.  In each
   range x along-track window we take the along-track spectrum, find the
   power-weighted peak wavenumber and invert for alpha.  This is the
   delay-Doppler estimate.

2. ``tensor`` - from the posted power echograms (CSARP_standard, CSARP_qlook,
   ...), which carry no phase.  The echogram is converted to elevation and
   the layer orientation is taken from the structure tensor of the log-power
   image.  Coherence (0-1) marks where a single layer orientation dominates.

The two are independent: (1) measures the dip at the scale of the antenna
footprint, (2) the dip of the traced layer over the smoothing window.  Where
both are available they should agree within the window; where they do not,
the layers are not planar over the footprint.

Sign convention
---------------
alpha > 0 means the layer's elevation increases in the direction of increasing
along-track distance.  The sign of the Doppler estimate also depends on the
phase convention of the processor (exp(+j2kR) or exp(-j2kR)); ``phase_sign``
flips it.  Check it once against a feature of known dip (the bed or the
surface) before trusting the sign.  Relate the track direction to the flow
direction before using alpha in the ApRES correction.

Usage
-----
    # posted power echogram frames along the ApRES line
    python scripts/layer_slopes.py tensor \
        --frames ~/data/opr/accum/2019_Antarctica_TObas/CSARP_standard/20191226_01/Data_20191226_01_0*.mat \
        --sites results/sites/site_catalog.csv --out results/layer_slopes

    # complex records from a run on the CReSIS servers
    python scripts/layer_slopes.py doppler --frames .../Data_20191226_01_005.mat \
        --fc 750e6 --sites results/sites/site_catalog.csv --out results/layer_slopes

    # check both estimators on synthetic layers of known dip
    python scripts/layer_slopes.py selftest
"""

from __future__ import annotations

import argparse
import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np

C0 = 299_792_458.0
EPS_ICE = 3.15


# ----------------------------------------------------------------------------- I/O
@dataclass
class Echogram:
    """One or more CReSIS frames, fast time down the rows, traces along columns."""

    data: np.ndarray          # (n_time, n_trace), real power or complex
    time: np.ndarray          # (n_time,) two-way travel time from the platform, s
    lat: np.ndarray
    lon: np.ndarray
    elevation: np.ndarray     # platform elevation, m (WGS84)
    surface: np.ndarray       # two-way time to the ice surface, s


def _read_mat(path: Path) -> dict:
    """Read a CReSIS Data_*.mat, MATLAB v7.3 (HDF5) or earlier."""
    want = ("Data", "Time", "Latitude", "Longitude", "Elevation", "Surface")
    try:
        import h5py

        with h5py.File(path, "r") as f:
            out = {}
            for k in want:
                v = f[k][()]
                if v.dtype.names and {"real", "imag"} <= set(v.dtype.names):
                    v = v["real"] + 1j * v["imag"]
                out[k] = np.asarray(v).T.squeeze()  # HDF5 stores MATLAB arrays transposed
            return out
    except OSError:
        from scipy.io import loadmat

        m = loadmat(path, variable_names=want)
        return {k: np.asarray(m[k]).squeeze() for k in want}


def load_frames(paths: list[Path]) -> Echogram:
    """Concatenate frames along track on the first frame's fast-time axis."""
    parts = [_read_mat(p) for p in sorted(paths)]
    t0 = parts[0]["Time"]
    cols = []
    for p in parts:
        d = p["Data"]
        if d.ndim == 1:
            d = d[:, None]
        if p["Time"].shape != t0.shape or not np.allclose(p["Time"], t0):
            d = np.stack([np.interp(t0, p["Time"], d[:, j]) for j in range(d.shape[1])], axis=1)
        cols.append(d)
    cat = lambda k: np.concatenate([np.atleast_1d(p[k]) for p in parts])  # noqa: E731
    return Echogram(np.concatenate(cols, axis=1), t0, cat("Latitude"), cat("Longitude"),
                    cat("Elevation"), cat("Surface"))


# ---------------------------------------------------------------------- geometry
def polar_stereographic(lat, lon, lat_ts=-71.0, lon0=0.0):
    """EPSG:3031 x, y (m) on WGS84, after Snyder (1987) eqs. 21-33 to 21-35."""
    a, e = 6378137.0, 0.0818191908426215
    phi, lam = np.radians(-np.asarray(lat, float)), np.radians(np.asarray(lon, float) - lon0)
    phic = np.radians(-lat_ts)

    def t(p):
        return np.tan(np.pi / 4 - p / 2) / ((1 - e * np.sin(p)) / (1 + e * np.sin(p))) ** (e / 2)

    mc = np.cos(phic) / np.sqrt(1 - (e * np.sin(phic)) ** 2)
    rho = a * mc * t(phi) / t(phic)
    return rho * np.sin(lam), rho * np.cos(lam)


def along_track_distance(lat, lon):
    x, y = polar_stereographic(lat, lon)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])


def depth_axis(time, surface_twtt, firn_correction_m=10.0):
    """Depth below the surface (m) of each fast-time sample, per trace.

    A constant ice velocity plus a firn correction (the extra depth the
    lower-velocity firn adds, ~10-15 m on Thwaites)."""
    v_ice = C0 / np.sqrt(EPS_ICE)
    d = (time[:, None] - surface_twtt[None, :]) * v_ice / 2 + firn_correction_m
    return np.where(time[:, None] >= surface_twtt[None, :], d, np.nan)


def resample_uniform(s, values, ds):
    """Resample columns of ``values`` from irregular along-track ``s`` onto a uniform grid."""
    keep = np.r_[True, np.diff(s) > 0]
    s, values = s[keep], values[:, keep]
    grid = np.arange(s[0], s[-1], ds)
    if np.iscomplexobj(values):
        out = np.stack([np.interp(grid, s, r.real) + 1j * np.interp(grid, s, r.imag) for r in values])
    else:
        out = np.stack([np.interp(grid, s, r) for r in values])
    return grid, out, keep


# ------------------------------------------------------ estimator 1: delay-Doppler
def doppler_slopes(data, dx, fc, win_x=64, hop_x=16, win_r=16, hop_r=8,
                   pad=8, phase_sign=1.0, remove_mean=True):
    """Layer dip (degrees) from the along-track wavenumber of complex records.

    data : (n_range, n_x) complex, on a uniform along-track grid of spacing dx (m),
           already motion-compensated to a horizontal reference.
    Returns centres (range index, x index), alpha (deg) and the peak-to-mean
    spectral ratio, a quality measure.
    """
    lam_ice = C0 / fc / np.sqrt(EPS_ICE)
    data = np.asarray(data, complex)
    if remove_mean:   # stationary coherent noise sits at k = 0
        data = data - data.mean(axis=1, keepdims=True)
    nr, nx = data.shape
    taper = np.hanning(win_x)
    nfft = pad * win_x
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(nfft, d=dx))
    r0 = np.arange(0, nr - win_r + 1, hop_r)
    x0 = np.arange(0, nx - win_x + 1, hop_x)
    alpha = np.full((r0.size, x0.size), np.nan)
    quality = np.full_like(alpha, np.nan)
    for j, xs in enumerate(x0):
        block = data[:, xs:xs + win_x] * taper
        spec = np.abs(np.fft.fftshift(np.fft.fft(block, n=nfft, axis=1), axes=1)) ** 2
        for i, rs in enumerate(r0):
            p = spec[rs:rs + win_r].sum(axis=0)
            m = int(np.argmax(p))
            if 0 < m < nfft - 1:   # parabolic interpolation of the peak
                a, b, c = np.log(p[m - 1:m + 2] + 1e-300)
                delta = 0.5 * (a - c) / (a - 2 * b + c)
            else:
                delta = 0.0
            kx = phase_sign * (k[m] + delta * (k[1] - k[0]))
            sa = kx * lam_ice / (4 * np.pi)
            if abs(sa) < 1:
                alpha[i, j] = np.degrees(np.arcsin(sa))
            quality[i, j] = p[m] / p.mean()
    return r0 + win_r // 2, x0 + win_x // 2, alpha, quality


def max_unaliased_dip(dx, fc):
    """Largest dip the along-track sampling resolves without wrapping (deg)."""
    lam_ice = C0 / fc / np.sqrt(EPS_ICE)
    return np.degrees(np.arcsin(min(1.0, lam_ice / (4 * dx))))


# --------------------------------------------------- estimator 2: structure tensor
def _gauss_kernel(sigma):
    r = int(np.ceil(3 * sigma))
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return g / g.sum()


def _smooth(img, sz, sx):
    from scipy.ndimage import convolve1d

    out = convolve1d(img, _gauss_kernel(sz), axis=0, mode="nearest")
    return convolve1d(out, _gauss_kernel(sx), axis=1, mode="nearest")


def tensor_slopes(img_db, dz, dx, grad_sigma_m=(3.0, 30.0), avg_sigma_m=(15.0, 300.0)):
    """Layer dip (degrees) and coherence from a log-power image on a regular grid.

    img_db : (n_z, n_x), rows are elevation decreasing downward (row i at
             z_top - i*dz), columns along track (spacing dx).
    The image gradient is normal to the layers; the dominant eigenvector of the
    smoothed tensor gives that normal and the layer runs perpendicular to it.
    """
    img = np.where(np.isfinite(img_db), img_db, np.nanmedian(img_db))
    gz, gx = grad_sigma_m[0] / dz, grad_sigma_m[1] / dx
    s = _smooth(img, gz, gx)
    iz = -np.gradient(s, dz, axis=0)   # d/d(elevation): rows run downward
    ix = np.gradient(s, dx, axis=1)
    az, ax_ = avg_sigma_m[0] / dz, avg_sigma_m[1] / dx
    jxx, jzz, jxz = (_smooth(v, az, ax_) for v in (ix * ix, iz * iz, ix * iz))
    # Normal direction angle from the x axis; layer tangent is perpendicular.
    theta_n = 0.5 * np.arctan2(2 * jxz, jxx - jzz)
    dip = np.degrees(theta_n + np.pi / 2)
    dip = (dip + 90) % 180 - 90
    tr = jxx + jzz
    disc = np.sqrt((jxx - jzz) ** 2 + 4 * jxz ** 2)
    coherence = np.where(tr > 0, (disc / np.where(tr > 0, tr, 1)) ** 2, 0.0)
    return dip, coherence


def echogram_to_elevation(eg: Echogram, dz=1.0, ds=10.0, firn_correction_m=10.0, max_depth=3500.0):
    """Power echogram (dB) on a regular (elevation, along-track) grid."""
    s = along_track_distance(eg.lat, eg.lon)
    depth = depth_axis(eg.time, eg.surface, firn_correction_m)
    surf_elev = eg.elevation - eg.surface * C0 / 2
    p = np.abs(eg.data) ** 2 if np.iscomplexobj(eg.data) else np.asarray(eg.data, float)
    db = 10 * np.log10(np.maximum(p, np.nanmax(p) * 1e-12))
    ztop = np.nanmax(surf_elev)
    z = np.arange(ztop, np.nanmin(surf_elev) - max_depth, -dz)
    grid = np.full((z.size, eg.data.shape[1]), np.nan)
    for j in range(eg.data.shape[1]):
        ok = np.isfinite(depth[:, j])
        if ok.sum() < 2:
            continue
        ze = surf_elev[j] - depth[ok, j]
        grid[:, j] = np.interp(z, ze[::-1], db[ok, j][::-1], left=np.nan, right=np.nan)
    sg, img, keep = resample_uniform(s, grid, ds)
    return z, sg, img, s[keep], surf_elev[keep]


# --------------------------------------------------------------- site sampling
def sample_sites(sites_csv, track_s, track_x, track_y, grid_s, z, dip, coh, surf_elev_track,
                 max_offset_m=500.0):
    """Dip profile (depth, alpha, coherence) at the trace nearest each ApRES site."""
    import csv

    rows = list(csv.DictReader(open(sites_csv)))
    out = []
    for r in rows:
        lat = float(r.get("lat", r.get("latitude")))
        lon = float(r.get("lon", r.get("longitude")))
        sx, sy = polar_stereographic(lat, lon)
        d = np.hypot(track_x - sx, track_y - sy)
        i = int(np.argmin(d))
        if d[i] > max_offset_m:
            continue
        j = int(np.argmin(np.abs(grid_s - track_s[i])))
        depth = surf_elev_track[i] - z
        for k in np.flatnonzero(depth >= 0):
            if np.isfinite(dip[k, j]):
                out.append({"site": r.get("site", ""), "offset_m": round(float(d[i]), 1),
                            "along_track_m": round(float(grid_s[j]), 1),
                            "depth_m": round(float(depth[k]), 1),
                            "alpha_deg": round(float(dip[k, j]), 4),
                            "coherence": round(float(coh[k, j]), 3)})
    return out


# ------------------------------------------------------------------- self-test
def _synthetic(nx=2000, dx=2.0, nz=1500, dz=1.0, fc=750e6, seed=0):
    """Layers whose dip rises from 0 at the surface to 1.5 deg at 1500 m."""
    rng = np.random.default_rng(seed)
    x = np.arange(nx) * dx
    depths = np.sort(rng.uniform(20, nz * dz - 20, 300))
    dips = 1.5 * depths / (nz * dz)
    amps = rng.lognormal(0, 1, depths.size)
    zgrid = np.arange(nz) * dz
    img = np.zeros((nz, nx))
    lam_ice = C0 / fc / np.sqrt(EPS_ICE)
    k_ice = 2 * np.pi / lam_ice
    cplx = np.zeros((nz, nx), complex)
    for d0, a, amp in zip(depths, dips, amps):
        h = d0 - np.tan(np.radians(a)) * (x - x.mean())   # depth below antenna; elevation rises with x
        rng_m = h * np.cos(np.radians(a))                  # normal-incidence range
        img += amp * np.exp(-0.5 * ((zgrid[:, None] - h[None, :]) / 1.5) ** 2)
        cplx += amp * np.sinc((zgrid[:, None] - rng_m[None, :]) / 1.5) * np.exp(
            -2j * k_ice * rng_m)[None, :]
    img += 0.02 * rng.standard_normal(img.shape)
    cplx += 0.05 * (rng.standard_normal(cplx.shape) + 1j * rng.standard_normal(cplx.shape))
    return x, zgrid, img, cplx, depths, dips


def selftest():
    fc, dx, dz = 750e6, 2.0, 1.0
    x, z, img, cplx, depths, dips = _synthetic(dx=dx, dz=dz, fc=fc)
    truth = lambda d: 1.5 * d / z[-1]  # noqa: E731

    db = 10 * np.log10(img - img.min() + 1e-3)
    dip, coh = tensor_slopes(db, dz, dx)
    rows = slice(100, 1400)
    err_t = dip[rows, 200:-200] - truth(z[rows])[:, None]
    print(f"tensor : bias {np.nanmean(err_t):+.3f} deg, rms {np.sqrt(np.nanmean(err_t**2)):.3f} deg, "
          f"median coherence {np.nanmedian(coh[rows]):.2f}")

    # Range-sample-space complex data: phase convention exp(-j2kR), so a
    # layer rising with x shortens R and winds the phase positively.
    rc, xc, a_d, q = doppler_slopes(cplx, dx, fc, win_x=64, hop_x=32, win_r=24, hop_r=12,
                                     phase_sign=1.0)
    err_d = a_d - truth(z[rc])[:, None]
    good = (z[rc] > 100) & (z[rc] < 1400)
    print(f"doppler: bias {np.nanmean(err_d[good]):+.3f} deg, rms {np.sqrt(np.nanmean(err_d[good]**2)):.3f} deg, "
          f"max unaliased dip at dx={dx} m: {max_unaliased_dip(dx, fc):.2f} deg")
    return err_t, err_d[good]


# ------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tensor", "doppler"):
        p = sub.add_parser(name)
        p.add_argument("--frames", nargs="+", required=True)
        p.add_argument("--sites", required=True, help="CSV with site, lat, lon")
        p.add_argument("--out", default="results/layer_slopes")
        p.add_argument("--firn", type=float, default=10.0, help="firn correction, m")
        p.add_argument("--dx", type=float, default=10.0, help="along-track grid, m")
        if name == "doppler":
            p.add_argument("--fc", type=float, required=True, help="centre frequency, Hz")
            p.add_argument("--phase-sign", type=float, default=1.0)
            p.add_argument("--win-x", type=int, default=64)
            p.add_argument("--win-r", type=int, default=16)
    sub.add_parser("selftest")
    args = ap.parse_args()

    if args.cmd == "selftest":
        selftest()
        return

    import csv

    frames = [Path(f) for pat in args.frames for f in sorted(glob.glob(str(Path(pat).expanduser())))]
    eg = load_frames(frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tx, ty = polar_stereographic(eg.lat, eg.lon)

    if args.cmd == "tensor":
        z, sg, img, s_keep, surf = echogram_to_elevation(eg, dz=1.0, ds=args.dx, firn_correction_m=args.firn)
        dip, coh = tensor_slopes(img, 1.0, args.dx)
        np.savez_compressed(out / "tensor_slopes.npz", z=z, s=sg, dip=dip, coherence=coh)
        keep = np.r_[True, np.diff(along_track_distance(eg.lat, eg.lon)) > 0]
        rows = sample_sites(args.sites, s_keep, tx[keep], ty[keep], sg, z, dip, coh, surf)
    else:
        if not np.iscomplexobj(eg.data):
            raise SystemExit("doppler needs complex records; the posted CSARP_* power products have no phase")
        s = along_track_distance(eg.lat, eg.lon)
        # Motion compensation: remove the platform's vertical motion from the phase.
        k0 = 2 * np.pi * args.fc / C0
        data = eg.data * np.exp(-2j * k0 * args.phase_sign * (eg.elevation - eg.elevation.mean()))[None, :]
        sg, data_u, keep = resample_uniform(s, data, args.dx)
        rc, xc, alpha, q = doppler_slopes(data_u, args.dx, args.fc, win_x=args.win_x,
                                          win_r=args.win_r, phase_sign=args.phase_sign)
        print(f"max unaliased dip at dx={args.dx} m: {max_unaliased_dip(args.dx, args.fc):.2f} deg")
        depth = (eg.time[rc] - np.nanmedian(eg.surface)) * C0 / np.sqrt(EPS_ICE) / 2 + args.firn
        np.savez_compressed(out / "doppler_slopes.npz", depth=depth, s=sg[xc], alpha=alpha, quality=q)
        surf = eg.elevation[keep] - eg.surface[keep] * C0 / 2
        zfake = np.nanmedian(surf) - depth
        rows = sample_sites(args.sites, s[keep], tx[keep], ty[keep], sg[xc], zfake, alpha,
                            np.clip(1 - 1 / np.maximum(q, 1), 0, 1), surf)

    with open(out / f"site_layer_slopes_{args.cmd}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["site", "offset_m", "along_track_m", "depth_m",
                                          "alpha_deg", "coherence"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} samples at {len({r['site'] for r in rows})} sites to {out}")


if __name__ == "__main__":
    main()
