"""Full-frame evaluation (never on tiles). Milestone D2.

Metrics (Person_Detection_Plan.md → Metrics):
  - recall overall, by size (<20, 20–40, >40 px), by condition and by pose
  - false alarms per km² (frame ground area from altitude + field of view)
  - main number: recall at a fixed false-alarm rate (e.g. ≤5 FA/km²), via a
    confidence-threshold sweep
  - standard AP for comparison with papers
Matching: IoU ≥ 0.3 (tiny objects) or ground centre distance.
"""


def evaluate(detector, test_set, tile_src=None, overlap=0.2):
    raise NotImplementedError("D2")
