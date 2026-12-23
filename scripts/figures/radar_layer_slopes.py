"""Englacial layer slopes along the ApRES line by delay-Doppler analysis of the CReSIS radar depth sounder's
complex SAR images, for the apparent deflection of apparent_deflection.py (paper Fig. S8).

Usage
-----
    python scripts/figures/radar_layer_slopes.py [--workers N]

Data: f-k focused complex SAR images of the 2019-12-26 flight along the whole line (20191226_01, frame 001
chunks 004-009 and frame 002 chunks 001-009) and of the 2019-12-27 repeat flight over 47-68 km (20191227_01,
frame 018 chunks 006-009), season 2019_Antarctica_TObas, in paths.CRESIS_SAR_DIR.  They are not in the public
archive.  Each chunk is 5 km of output lines 2.5 m apart along track; the radar (143.5-156.5 MHz) has 6.5 m
range bins in ice.  Waveform 1 is a 1 us pulse and waveform 2 a 4 us chirp, received on eight channels (ADCs
1-4 and 9-12).

Method.  A layer that slopes along track returns its echo from the point where the ray meets it at normal
incidence, so the phase of that echo winds along track at the wavenumber kx = 2 k sin(theta), theta the
angle of the ray from the normal of the flight track in air.  The wavenumber along surface-parallel
interfaces is conserved (Snell), so for a layer that slopes by alpha relative to the surface
kx = 2 k_ice sin(alpha) + kx_surface, with k_ice = 2 pi f_c sqrt(3.15) / c and kx_surface the wavenumber of the
surface echo itself; the firn does not enter.  In windows of WX output lines (320 m, every HX lines) and WR
range bins (26 m, every bin), which straddle the boundaries between chunks (the SAR images of a segment share
one coordinate system, so their phase runs on across them; where the processor left out the line between two
chunks it is put back as the mean of its neighbours), we take the along-track power spectrum of each channel
(Hann taper, zero padded 8 times), sum it over the range bins and the channels, and locate its peak (parabola
in log power); the surface echo of the same lines (waveform 1, the surface bin and the three below it, whose
firn layers parallel the surface) gives kx_surface, and alpha = asin((kx - kx_surface) / (2 k_ice)).
Waveform 1 is used down to T_SWITCH after the surface (the range sidelobes of the surface echo fill the first
4 us of the chirp) and waveform 2 below, to Z_MAX.  Coherent noise that does not change along track (a line at
kx = 0) is removed by subtracting each range bin's mean over the chunk.  quality = spectral peak / median;
windows below Q_MIN are left blank.  White noise spreads evenly over kx and does not pull the peak towards zero
slope.

The surface of each window is the first bin of the mean waveform-1 power of its central quarter that stands
SURF_DB above the noise in the air above it, then up to the local maximum: a firn layer some 8 bins down is
brighter than the surface echo along parts of the line (frame 001), so the strongest return is not the
surface.  Windows where no bin stands that far above the noise, or where the first bin searched already does,
have no surface echo to refer to and are left out (counted in the JSON).  Depth below the surface is (t -
t_surface) c / (2 sqrt(3.15)).  The surface check compares two measurements of the range rate of the surface:
its Doppler (phase) and the delay of its echo envelope (group delay: the shift that aligns the mean
near-surface power of the last quarter of the window with that of the first), which agree if the phase
convention (SIGN) and the line spacing are right.

The window centres are put onto the along-line distance of the ApRES stations (centres within 2 km of the line
and alongside it), the slope along the line is the slope along track divided by ds/dx, the cosine of the angle
between the window's track and the line at its centre, and the results go into 50 m bins along the line at
relative depths zeta = depth / H, H interpolated from the ApRES stations; positive where the layer rises
downstream.  The smoothed slopes are smoothed along the line with a Gaussian of SMOOTH_KM.

Writes results/layer_slopes/radar_layer_slopes_<segment>.csv (distance_km, zeta, depth_m, slope_deg,
slope_smooth_deg, quality, track_offset_m: the distance of the flight from the line) and
radar_layer_slopes.json (surface check, slopes in the ApRES window, agreement of the two flights).
"""
import argparse
import csv
import json
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import paths                                             # noqa: E402

OUT = paths.RESULTS / "layer_slopes"
FITS = paths.VERTICAL_VELOCITY / "legendre_fits.csv"
CHUNKS = {"20191226_01": [("001", c) for c in ("004", "005", "006", "007", "008", "009")]
                         + [("002", f"{c:03d}") for c in range(1, 10)],
          "20191227_01": [("018", c) for c in ("006", "007", "008", "009")]}
CHANNELS = ("01", "02", "03", "04", "09", "10", "11", "12")
C0 = 299792458.0
N_ICE = np.sqrt(3.15)
C_ICE = C0 / N_ICE
DX_NOMINAL = 2.5                                         # m, the output line spacing (sigma_x of the SAR)
WX, HX, PAD = 128, 10, 8                                 # lines: window (320 m), hop (25 m: two per 50 m bin); zero padding
WR = 4                                                   # range bins in a window (26 m in ice); windows every bin
T_SWITCH = 4.5e-6                                        # s after the surface: waveform 1 above, 2 below
Z_MAX = 3000.0                                           # m below the surface: the deepest window
SURF_SEARCH, SURF_BINS = 6, (0, 3)                       # bins: surface search either side of the SAR surface;
                                                         # the surface window, from the surface bin
SURF_DB = 20.0                                           # dB above the noise in the air: the surface echo
QUARTER = WX // 4                                        # lines: the surface from the central quarter of a window,
                                                         # its range change between the first and the last quarter
SPAN = (-4, 14)                                          # bins around the SAR surface: the surface and the firn below
MAX_SHIFT, FINE = 4.0, 0.02                              # bins: range shift searched across a window, step
Q_MIN = 20.0                                             # spectral peak / median
SIGN = 1.0                                               # phase convention: set by the surface check (main)
TANGENT_KM = 0.1                                         # km either side of a window centre: the direction of the line
DS = 50.0                                                # m, bins along the line
SMOOTH_KM = 1.0                                          # Gaussian sigma along the line for the station slopes
WINDOW = (0.060, 0.476)                                  # relative depths of the ApRES fits
ON_LINE_KM = 0.5                                         # stations farther from the line are not on it
CHECK_ZETAS = (0.15, 0.30, 0.45)                         # where the two flights are compared
ZETAS = np.round(np.arange(0.05, 0.501, 0.01), 2)


def line():
    """ApRES stations on the line, in line order: x, y, distance (km), +1 if distance grows downstream, H."""
    rows = sorted(csv.DictReader(open(paths.PAIR_CATALOG)), key=lambda r: float(r["distance_km"]))
    # the flow direction, from the stations with a velocity in the table (three, flowing the same way)
    flow = np.nanmean([[float(r["vx_m_yr"] or "nan"), float(r["vy_m_yr"] or "nan")] for r in rows], axis=0)
    # the flights follow the main line: a station off it (LTG, 1.6 km) would put a detour in the path
    rows = [r for r in rows if float(r["offline_km"] or 0) < ON_LINE_KM]
    xy = np.array([[float(r["x_ps_m"]), float(r["y_ps_m"])] for r in rows])
    dist = np.array([float(r["distance_km"]) for r in rows])
    downstream = float(np.sign((xy[-1] - xy[0]) @ flow))
    if downstream == 0:
        raise SystemExit("no flow direction: the site table has no velocity")
    H = {}
    for r in csv.DictReader(open(FITS)):
        if r["thickness_m"]:
            H[r["site"]] = float(r["thickness_m"])
    hh = np.array([H.get(r["site"], np.nan) for r in rows])
    ok = np.isfinite(hh)
    return xy, dist, downstream, (dist[ok], hh[ok])


def project(px, py, xy, dist):
    """Along-line distance (km) and offset (m) of points on the station polyline, and whether each point
    lies beyond an end of the line (nearest to an end station, on the far side of it)."""
    p = np.c_[px, py]
    best_s, best_d = np.full(len(p), np.nan), np.full(len(p), np.inf)
    beyond = np.zeros(len(p), bool)
    segs = [i for i in range(len(xy) - 1) if np.any(xy[i + 1] != xy[i])]
    for i in segs:
        a, b = xy[i], xy[i + 1]
        ab = b - a
        raw = ((p - a) @ ab) / (ab @ ab)
        t = np.clip(raw, 0, 1)
        q = a + t[:, None] * ab
        d = np.linalg.norm(p - q, axis=1)
        s = dist[i] + t * (dist[i + 1] - dist[i])
        better = d < best_d
        best_d[better], best_s[better] = d[better], s[better]
        past = (raw < 0) if i == segs[0] else (raw > 1) if i == segs[-1] else np.zeros(len(p), bool)
        beyond[better] = past[better]
    return best_s, best_d, beyond


def nan_smooth(v, sigma):
    """Gaussian smoothing along axis 0 that ignores NaN (normalized convolution); NaN stays NaN."""
    ok = np.isfinite(v)
    num = gaussian_filter1d(np.where(ok, v, 0.0), sigma, axis=0)
    den = gaussian_filter1d(ok.astype(float), sigma, axis=0)
    out = num / np.maximum(den, 1e-12)
    out[~ok] = np.nan
    return out


def read_chunk(seg, frame, chunk, wf):
    """Complex image (channel, time, line) with the chunk's mean along track removed per range bin, the time
    axis, the centre frequency, the SAR surface (twtt) and the latitude and longitude of the lines."""
    imgs = []
    for ch in CHANNELS:
        fn = paths.CRESIS_SAR_DIR / seg / f"fk_data_{frame}_01_01" / f"wf_{int(wf):02d}_adc_{ch}_chk_{chunk}.mat"
        with h5py.File(fn, "r") as f:
            fk = f["fk_data"][()]
            D = (fk["real"] + 1j * fk["imag"]).T.astype(np.complex64)
            ref = lambda name: np.array(f[f["wfs"][name][int(wf) - 1, 0]]).ravel()   # noqa: E731
            t, fc = ref("time"), float(ref("fc")[0])
            surf = f["fcs"]["surface"][()].ravel()
            lat, lon = f["lat"][()].ravel(), f["lon"][()].ravel()
        imgs.append(D - D.mean(axis=1, keepdims=True))
    return np.stack(imgs), t, fc, surf, lat, lon


def line_spacing(lat, lon):
    """Distance between successive output lines (m) on the WGS84 ellipsoid."""
    a, e2 = 6378137.0, 6.69437999014e-3
    phi, lam = np.radians(lat), np.radians(lon)
    w = 1 - e2 * np.sin(phi) ** 2
    M, N = a * (1 - e2) / w ** 1.5, a / np.sqrt(w)
    return np.hypot(np.diff(phi) * M[:-1], np.diff(lam) * N[:-1] * np.cos(phi[:-1]))


def peaks(S, k):
    """For each row of S (power against kx): the wavenumber of the peak (parabola in log power) and the
    peak-to-median ratio."""
    S = np.asarray(S, dtype=np.float64)
    rows = np.arange(len(S))
    m = np.argmax(S, axis=1)
    mm = np.clip(m, 1, S.shape[1] - 2)
    a, b, c = (np.log(S[rows, mm + o] + 1e-300) for o in (-1, 0, 1))
    den = a - 2 * b + c
    inner = (m > 0) & (m < S.shape[1] - 1) & (den < 0)
    frac = np.where(inner, 0.5 * (a - c) / np.where(inner, den, -1.0), 0.0)
    return k[m] + frac * (k[1] - k[0]), S[rows, m] / np.median(S, axis=1)


def surface_bin(P, i0, lines, t):
    """The surface echo in the mean power of ``lines``: the first bin within SURF_SEARCH bins of the SAR surface
    that stands SURF_DB above the noise in the air above it, then up to the local maximum (the surface, not a
    brighter firn layer below it); its bin and its two-way time refined by a parabola in log power.  None where no
    bin stands that far above the noise or the first bin searched already does."""
    dt = t[1] - t[0]
    p = P[:, lines].mean(axis=1)
    base = int(np.median(i0[lines]))
    noise = np.median(p[base - SURF_SEARCH - 6:base - SURF_SEARCH])
    search = np.arange(base - SURF_SEARCH, base + SURF_SEARCH + 1)
    above = np.flatnonzero(p[search] >= noise * 10 ** (SURF_DB / 10))
    if not len(above) or above[0] == 0:
        return None
    j = int(search[above[0]])
    for _ in range(2):
        if p[j + 1] > p[j]:
            j += 1
    a, b, c = np.log(p[j - 1:j + 2])
    den = a - 2 * b + c
    frac = 0.5 * (a - c) / den if den < 0 else 0.0
    return j, t[j] + dt * float(np.clip(frac, -0.5, 0.5))


def envelope_slope(P, i0, sl, dt):
    """The range change of the surface along the lines ``sl`` from its echo envelope (group delay): the shift
    that best aligns the mean near-surface power (dB, SPAN around the SAR surface) of the last quarter of the
    lines with that of the first quarter, over the distance between them; dR/dx and the correlation."""
    base = int(np.median(i0[sl]))
    pad = int(np.ceil(MAX_SHIFT)) + 2
    rows = np.arange(base + SPAN[0] - pad, base + SPAN[1] + pad + 1)
    a = 10 * np.log10(P[rows][:, sl.start:sl.start + QUARTER].mean(axis=1))
    b = 10 * np.log10(P[rows][:, sl.stop - QUARTER:sl.stop].mean(axis=1))
    x = np.arange(len(rows), dtype=float)
    core = x[pad:-pad]
    aa = a[pad:-pad] - a[pad:-pad].mean()
    shifts = np.arange(-MAX_SHIFT, MAX_SHIFT + FINE / 2, FINE)
    bb = np.array([np.interp(core + s, x, b) for s in shifts])
    bb -= bb.mean(axis=1, keepdims=True)
    cc = bb @ aa / np.sqrt((aa @ aa) * (bb ** 2).sum(axis=1))
    m = int(np.argmax(cc))
    return shifts[m] * dt * C0 / 2 / ((sl.stop - sl.start - QUARTER) * DX_NOMINAL), float(cc[m])


def window_spectra(D, sl, nfft):
    """Along-track power spectra of the lines ``sl``, summed over the channels: (time, kx)."""
    w = np.hanning(sl.stop - sl.start).astype(np.float32)
    F = np.fft.fft(D[:, :, sl] * w, n=nfft, axis=2)
    return np.fft.fftshift((np.abs(F) ** 2).sum(axis=0), axes=1)


def range_spectra(D, t, sl, nfft, keep):
    """The spectra of window_spectra summed over WR range bins, for the range windows whose centre times tc
    satisfy keep(tc) (computed for those bins only): their centres and spectra (window, kx)."""
    dt = t[1] - t[0]
    tc = t[:len(t) - WR + 1] + (WR - 1) * dt / 2
    use = np.flatnonzero(keep(tc))
    if not len(use):
        return tc[:0], np.zeros((0, nfft))
    lo, hi = use[0], use[-1] + WR
    S = window_spectra(D[:, lo:hi], sl, nfft)
    return tc[use], np.lib.stride_tricks.sliding_window_view(S, WR, axis=0).sum(axis=-1)[use - lo]


def lines_between(lat0, lon0, lat1, lon1):
    """How many line spacings apart two output lines are (1: neighbours; 2: one line missing between them);
    0 where the distance is not a whole number of spacings."""
    n = line_spacing(np.r_[lat0, lat1], np.r_[lon0, lon1])[0] / DX_NOMINAL
    return int(round(n)) if abs(n - round(n)) < 0.02 else 0


def extended(seg, i, wf):
    """Chunk i of CHUNKS[seg] with WX // 2 lines of each neighbouring chunk added where the two share the time
    axis and lie on the same grid of output lines (the SAR images of a segment share one coordinate system, so
    the phase runs on across the boundary and windows can straddle it; where the processor left one line out
    between two chunks, it is put back as the mean of its neighbours, which keeps the phase progression):
    image, time axis, centre frequency, SAR surface, latitude, longitude, and the first and last of the
    chunk's own lines in the extended image."""
    m = WX // 2
    D, t, fc, surf, lat, lon = read_chunk(seg, *CHUNKS[seg][i], wf)
    parts = [(D, surf, lat, lon)]

    def bridge(a, b):
        """The line between the last of a and the first of b: their mean."""
        return tuple(0.5 * (x[..., -1:] + y[..., :1]) for x, y in zip(a, b))

    if i > 0:
        Dp, tp, _, sp, la, lo = read_chunk(seg, *CHUNKS[seg][i - 1], wf)
        gap = lines_between(la[-1], lo[-1], lat[0], lon[0])
        if np.array_equal(tp, t) and gap in (1, 2):
            left = (Dp[:, :, -m:], sp[-m:], la[-m:], lo[-m:])
            parts = [left] + ([bridge(left, parts[0])] if gap == 2 else []) + parts
    first = sum(p[0].shape[2] for p in parts[:-1])
    if i + 1 < len(CHUNKS[seg]):
        Dn, tn, _, sn, la, lo = read_chunk(seg, *CHUNKS[seg][i + 1], wf)
        gap = lines_between(lat[-1], lon[-1], la[0], lo[0])
        if np.array_equal(tn, t) and gap in (1, 2):
            right = (Dn[:, :, :m], sn[:m], la[:m], lo[:m])
            parts = parts + ([bridge(parts[-1], right)] if gap == 2 else []) + [right]
    cat = [np.concatenate([p[j] for p in parts], axis=-1) for j in range(4)]
    return cat[0], t, fc, cat[1], cat[2], cat[3], first, first + D.shape[2]


def chunk_slopes(seg, i):
    """Delay-Doppler slopes of chunk i of CHUNKS[seg], one record per window centred on its own lines, and the
    number of windows left out because they have no surface echo."""
    frame, chunk = CHUNKS[seg][i]
    D1, t1, fc, surf, lat, lon, own0, own1 = extended(seg, i, 1)
    D2, t2, fc2, _, _, _, o0, o1 = extended(seg, i, 2)
    assert fc2 == fc and (o0, o1) == (own0, own1) and np.isclose(t1[1] - t1[0], t2[1] - t2[0])
    dx = line_spacing(lat, lon)
    if not np.allclose(dx, DX_NOMINAL, rtol=0.01):
        raise ValueError(f"{seg} {frame} {chunk}: line spacing {dx.min():.3f}-{dx.max():.3f} m, not {DX_NOMINAL} m")
    dt = t1[1] - t1[0]
    k_air = 2 * np.pi * fc / C0
    k_ice = k_air * N_ICE
    nfft = PAD * WX
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(nfft, d=DX_NOMINAL))
    P1 = (np.abs(D1) ** 2).sum(axis=0)
    i0 = np.round((surf - t1[0]) / dt).astype(int)
    out, n_no_surface = [], 0
    n_lines = D1.shape[2]
    for c in range(own0 + HX // 2, own1, HX):
        xs = c - WX // 2
        if xs < 0 or xs + WX > n_lines:
            continue
        sl = slice(xs, xs + WX)
        surface = surface_bin(P1, i0, np.arange(c - QUARTER // 2, c + QUARTER // 2), t1)
        if surface is None:
            n_no_surface += 1
            continue
        b, t_s = surface
        drdx, env_cc = envelope_slope(P1, i0, sl, dt)
        kxs, qs = (v[0] for v in peaks(window_spectra(D1[:, b + SURF_BINS[0]:b + SURF_BINS[1] + 1], sl, nfft)
                                       .sum(axis=0)[None], k))
        rec = {"seg": seg, "frame": frame, "chunk": chunk, "line": c - own0, "lat": float(lat[c]), "lon": float(lon[c]),
               "lat_a": float(lat[xs]), "lon_a": float(lon[xs]), "lat_b": float(lat[xs + WX - 1]),
               "lon_b": float(lon[xs + WX - 1]), "t_surface": t_s, "kx_surface": float(kxs), "q_surface": float(qs),
               "envelope_range_slope": drdx, "envelope_correlation": env_cc, "k_air": k_air,
               "depth": [], "alpha_track": [], "quality": [], "wf": []}
        t_bottom = t_s + 2 * Z_MAX / C_ICE
        for (D, t, wf, keep) in ((D1, t1, 1, lambda tc: (tc >= t_s) & (tc - t_s < T_SWITCH)),
                                 (D2, t2, 2, lambda tc: (tc - t_s >= T_SWITCH) & (tc <= t_bottom))):
            tc, S = range_spectra(D, t, sl, nfft, keep)
            kx, q = peaks(S, k)
            sa = SIGN * (kx - kxs) / (2 * k_ice)
            rec["depth"] += ((tc - t_s) * C_ICE / 2).tolist()
            rec["alpha_track"] += np.degrees(np.arcsin(np.clip(sa, -1, 1))).tolist()
            rec["quality"] += q.tolist()
            rec["wf"] += [wf] * len(tc)
        out.append(rec)
    return out, n_no_surface


def _chunk(args):
    return chunk_slopes(*args)


def to_line(recs, xy, dist, downstream):
    """Window centres on the line: distance (m), offset (m), and for each window its depths (m), slope along the
    line (deg, positive where the layer rises downstream) and quality; windows off or beyond the line dropped."""
    T = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    x, y = T.transform([r["lon"] for r in recs], [r["lat"] for r in recs])
    s, off, past = project(np.asarray(x), np.asarray(y), xy, dist)
    ends = [np.column_stack(T.transform([r[f"lon_{e}"] for r in recs], [r[f"lat_{e}"] for r in recs])) for e in "ab"]
    before, after = (np.clip(s + d, 0, dist[-1]) for d in (-TANGENT_KM, TANGENT_KM))
    track = ends[1] - ends[0]
    along = np.column_stack([np.interp(after, dist, v) - np.interp(before, dist, v) for v in xy.T])
    # the cosine of the angle between the window's own track and the line at the window centre
    ds_dx = (track * along).sum(axis=1) / (np.linalg.norm(track, axis=1) * np.linalg.norm(along, axis=1))
    keep = (off < 2e3) & ~past & (np.abs(ds_dx) > 0.5)
    out = []
    for r, sk, o, g, k in zip(recs, s, off, ds_dx, keep):
        if not k:
            continue
        a = np.degrees(np.arctan(np.tan(np.radians(r["alpha_track"])) / g)) * downstream
        out.append((sk * 1e3, o, np.asarray(r["depth"]), a, np.asarray(r["quality"])))
    return out, int((~keep).sum())


def binned(wins, H_of_s):
    """Mean over the windows in each 50 m bin along the line: slope at the relative depths ZETAS, with its
    quality (the smallest of the windows'), and the distance of the flight from the line (m); slopes of quality
    below Q_MIN are left out."""
    s_c = np.array([w[0] for w in wins])
    edges = np.arange(np.floor(s_c.min() / DS) * DS, s_c.max() + DS, DS)
    idx = np.digitize(s_c, edges) - 1
    s_grid = 0.5 * (edges[:-1] + edges[1:])
    offset = np.full(len(s_grid), np.nan)
    grid = np.full((len(s_grid), len(ZETAS)), np.nan)
    qgrid = np.full_like(grid, np.nan)
    H = H_of_s(s_grid / 1e3)
    for i in range(len(s_grid)):
        members = [wins[j] for j in np.flatnonzero(idx == i)]
        if not members:
            continue
        ag, qg = [], []
        offset[i] = np.mean([w[1] for w in members])
        for _, _, d, a, q in members:
            a = np.where(q >= Q_MIN, a, np.nan)
            ag.append(np.interp(ZETAS * H[i], d, a, left=np.nan, right=np.nan))
            qg.append(np.interp(ZETAS * H[i], d, q, left=np.nan, right=np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)             # bins with no slope above Q_MIN
            grid[i] = np.nanmean(ag, axis=0)
            qgrid[i] = np.nanmin(qg, axis=0)
    return s_grid, H, grid, qgrid, offset


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=6, help="chunks processed at the same time")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    xy, dist, downstream, (dH, hH) = line()
    H_of_s = lambda km: np.interp(km, dH, hH)                       # noqa: E731
    tasks = [(seg, i) for seg, lst in CHUNKS.items() for i in range(len(lst))]
    with get_context("spawn").Pool(min(args.workers, len(tasks))) as pool:
        done = pool.map(_chunk, tasks, chunksize=1)
    recs, no_surface = {seg: [] for seg in CHUNKS}, dict.fromkeys(CHUNKS, 0)
    for (seg, _), (r, n) in zip(tasks, done):
        recs[seg] += r
        no_surface[seg] += n
    out, secs = {"channels": list(CHANNELS), "window_lines": WX, "hop_lines": HX, "line_spacing_m": DX_NOMINAL,
                 "window_range_bins": WR, "t_switch_s": T_SWITCH, "surface_db_above_noise": SURF_DB, "q_min": Q_MIN,
                 "smooth_km": SMOOTH_KM}, {}
    for seg in CHUNKS:
        R = recs[seg]
        # the surface check: the range rate of the surface from the Doppler of its echo (phase) against that from
        # the delay of its echo envelope (group delay), both as the sine of the angle from the track's normal
        kd = np.array([r["kx_surface"] / (2 * r["k_air"]) for r in R])
        kg = -np.array([r["envelope_range_slope"] for r in R])
        fit = np.polyfit(kg, kd, 1)
        diff = np.degrees(kd - kg)
        wins, n_off = to_line(R, xy, dist, downstream)
        s, H, grid, qgrid, offset = binned(wins, H_of_s)
        smooth = nan_smooth(grid, SMOOTH_KM * 1e3 / DS)
        secs[seg] = (s, grid, smooth)
        with open(OUT / f"radar_layer_slopes_{seg}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["distance_km", "zeta", "depth_m", "slope_deg", "slope_smooth_deg", "quality",
                        "track_offset_m"])
            fmt = lambda v: "" if not np.isfinite(v) else f"{v:.3f}"          # noqa: E731
            w.writerows([(f"{s[i] / 1e3:.3f}", f"{ZETAS[j]:.2f}", f"{ZETAS[j] * H[i]:.1f}", fmt(grid[i, j]),
                          fmt(smooth[i, j]), fmt(qgrid[i, j]), fmt(offset[i])) for i in range(len(s)) for j in range(len(ZETAS))])
        inwin = (ZETAS >= WINDOW[0]) & (ZETAS <= WINDOW[1])
        g = grid[:, inwin]
        have = np.isfinite(g)
        offs = np.array([wv[1] for wv in wins])
        out[seg] = {"distance_km": [float(s.min() / 1e3), float(s.max() / 1e3)], "windows_used": len(wins),
                    "windows_off_or_beyond_the_line": n_off,
                    "windows_without_surface_echo": no_surface[seg],
                    "window_offset_from_line_m": {"median": float(np.median(offs)), "max": float(offs.max())},
                    "surface_check": {"doppler_vs_envelope_slope": float(fit[0]), "offset_mrad": float(1e3 * fit[1]),
                                      "r": float(np.corrcoef(kg, kd)[0, 1]),
                                      "rms_difference_deg": float(np.std(diff)),
                                      "median_abs_difference_deg": float(np.median(np.abs(diff))),
                                      "n_difference_over_1_deg": int((np.abs(diff) > 1).sum()),
                                      "envelope_correlation_median": float(np.median([r["envelope_correlation"] for r in R])),
                                      "windows": len(R)},
                    "abs_slope_in_window_deg": {"median": float(np.median(np.abs(g[have]))),
                                                "p95": float(np.percentile(np.abs(g[have]), 95)),
                                                "max": float(np.abs(g[have]).max())},
                    "abs_slope_smooth_in_window_deg": {
                        "median": float(np.nanmedian(np.abs(smooth[:, inwin]))),
                        "p95": float(np.nanpercentile(np.abs(smooth[:, inwin]), 95)),
                        "max": float(np.nanmax(np.abs(smooth[:, inwin])))},
                    "valid_fraction_in_window": float(have.mean())}
        print(f"{seg}: {len(wins)} windows on the line ({n_off} off it), {no_surface[seg]} left out without a "
              f"surface echo; surface check: Doppler = "
              f"{fit[0]:.2f} x envelope range slope, r {out[seg]['surface_check']['r']:.2f}, difference median "
              f"{np.median(np.abs(diff)):.2f}, rms {np.std(diff):.2f} deg, over 1 deg at {int((np.abs(diff) > 1).sum())} "
              f"of {len(R)} windows; |slope| in the ApRES window median "
              f"{out[seg]['abs_slope_in_window_deg']['median']:.2f}, 95th percentile "
              f"{out[seg]['abs_slope_in_window_deg']['p95']:.2f}, max {out[seg]['abs_slope_in_window_deg']['max']:.2f} deg "
              f"({100 * have.mean():.0f}% of the window above the quality threshold)")
    # the two flights where they overlap, per bin and smoothed
    (s1, g1, m1), (s2, g2, m2) = secs["20191226_01"], secs["20191227_01"]
    comp = {}
    for j, zeta in enumerate(ZETAS):
        if not np.any(np.isclose(zeta, CHECK_ZETAS)):
            continue
        rec = {}
        for tag, (p, q) in (("", (g1[:, j], g2[:, j])), ("_smooth", (m1[:, j], m2[:, j]))):
            pi = np.interp(s2, s1, p, left=np.nan, right=np.nan)
            ok = np.isfinite(pi) & np.isfinite(q)
            rec[f"n{tag}"] = int(ok.sum())
            rec[f"r{tag}"] = float(np.corrcoef(pi[ok], q[ok])[0, 1]) if ok.sum() > 3 else None
            rec[f"rms_diff{tag}_deg"] = float(np.sqrt(np.mean((pi[ok] - q[ok]) ** 2))) if ok.any() else None
        comp[f"{zeta:.2f}"] = rec
    out["repeat_flight_agreement"] = comp
    for k, v in comp.items():
        print(f"the two flights at {k} H on their overlap: r {v['r']:.2f}, rms difference {v['rms_diff_deg']:.2f} deg "
              f"per {DS:.0f} m bin; r {v['r_smooth']:.2f}, {v['rms_diff_smooth_deg']:.2f} deg smoothed over "
              f"{SMOOTH_KM:g} km")
    (OUT / "radar_layer_slopes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
