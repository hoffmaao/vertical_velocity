r"""Is the layer-advection correction with the real radar slopes (layer_advection.py --slopes) larger where the
radar did not fly over the stations?  A check on Nick Holschuh's point 1b (email of 2026-12-17).

    cd scripts && python ../results/review_holschuh_2026_12/layer_advection_by_track.py

The radar flight 20191226_01 joins the ApRES line only 11.6 km along it; over the first stations its track is
0.3 to 1.5 km to the side (radar_bed.py), so the layer slopes that radar_layer_slopes.py assigns to those
stations are those of other ice.  This script splits the result of layer_advection_radar_stations.csv by the
distance of the track from each station: on the line with the track within NEAR_M, on the line with the track
farther, and off the line (LTG, Lake1).  For each set: the fake degree 2-4 amplitude that the advection of
sloping layers would add (median, and its median ratio to the measured amplitude A_s), the number of stations
where it is at least half the measured amplitude, and the number where shear is resolved before and after
the correction.

Needs layer_advection_radar_stations.csv (layer_advection.py), radar_bed_20191226_01.csv (radar_bed.py) and
depth_structure_stations.csv (depth_structure.py) next to this script.  Writes layer_advection_by_track.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NEAR_M = 200.0                                              # a station is under the radar where the track is this close
HALF = 0.5                                                  # "at least half the measured amplitude"


def summary(q):
    """The numbers of one station set."""
    return dict(n=len(q), distance_km=[float(q.distance_km.min()), float(q.distance_km.max())],
                track_offset_m=[float(q.track_offset_m.min()), float(q.track_offset_m.max())],
                fake_amplitude_median_m_yr=float(np.median(q.bias_A_s_radar)),
                fake_over_measured_median=float(np.median(q.ratio)),
                n_fake_at_least_half_the_measured=int((q.ratio >= HALF).sum()),
                n_resolved=int(q.shear_resolved.sum()),
                n_resolved_after_correction=int(q.corrected_resolved_radar.sum()),
                no_longer_resolved=q.site[q.shear_resolved & ~q.corrected_resolved_radar].tolist())


def main():
    s = pd.read_csv(HERE / "layer_advection_radar_stations.csv")
    s = s.merge(pd.read_csv(HERE / "depth_structure_stations.csv")[["site", "online"]], on="site", validate="1:1")
    track = pd.read_csv(HERE / "radar_bed_20191226_01.csv")
    s["track_offset_m"] = np.interp(s.distance_km, track.distance_km, track.track_offset_m)
    s["ratio"] = s.bias_A_s_radar / s.A_s
    near = s.track_offset_m <= NEAR_M
    sets = {f"on the line, track within {NEAR_M:.0f} m": s.online & near,
            "on the line, track farther": s.online & ~near, "off the line": ~s.online, "all": s.online | ~s.online}
    out = {"near_m": NEAR_M, "sets": {name: summary(s[m]) for name, m in sets.items()},
           "fake_at_least_half_the_measured": [
               dict(site=r.site, distance_km=float(r.distance_km), track_offset_m=float(r.track_offset_m),
                    fake_over_measured=float(r.ratio), on_the_line=bool(r.online))
               for r in s[s.ratio >= HALF].sort_values("distance_km").itertuples()]}
    for name, r in out["sets"].items():
        print(f"{name}: {r['n']} stations, {r['distance_km'][0]:.2f} to {r['distance_km'][1]:.2f} km; fake amplitude "
              f"median {r['fake_amplitude_median_m_yr']:.4f} m/yr, {r['fake_over_measured_median']:.3f} of the "
              f"measured; at least half the measured at {r['n_fake_at_least_half_the_measured']}; resolved "
              f"{r['n_resolved']} -> {r['n_resolved_after_correction']} "
              f"({', '.join(r['no_longer_resolved']) or 'none lost'})")
    for r in out["fake_at_least_half_the_measured"]:
        print(f"  {r['site']:10s} {r['distance_km']:6.2f} km  track {r['track_offset_m']:6.0f} m  "
              f"fake / measured {r['fake_over_measured']:.2f}")
    (HERE / "layer_advection_by_track.json").write_text(json.dumps(out, indent=1))
    print(f"Saved {HERE / 'layer_advection_by_track.json'}")


if __name__ == "__main__":
    main()
