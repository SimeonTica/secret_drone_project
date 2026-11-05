"""Confirm detections over time and across cameras. Milestone D7.

Plan (Person_Detection_Technical.md, section 9.2):
  - v1: DBSCAN clustering of geolocated detections (radius ~5–10 m, min 2 frames),
        scored by frame count, mean confidence, thermal + visible agreement.
  - v2: log-odds probability grid over the search area, with negative evidence
        ("looked and didn't see") weighted by detection probability per terrain.
"""


def cluster_detections(ground_points, radius_m=7.5, min_frames=2):
    raise NotImplementedError("D7")
