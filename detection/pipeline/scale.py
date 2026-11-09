"""Expected person size per frame, which picks the tile scale (tiler.SMALL_PERSON_TARGET).

On the drone the size follows from altitude above ground and the camera; for datasets
(training tiles, test scoring) it is estimated from the labels, which stands in for the
altitude the drone knows. Both give "how big will a person be in this frame", not where.
"""

import math
import statistics
from collections import defaultdict
from pathlib import PurePosixPath


def person_px_from_altitude(altitude_m: float, hfov_deg: float, width_px: int, person_m: float = 0.6) -> float:
    """Expected person size, sqrt(w*h) in pixels, seen from `altitude_m` above ground.

    `person_m` is the person's footprint side seen from above (sqrt of box area in metres);
    ~0.6 m for a standing or walking adult in a near-nadir view. Calibrate it on own flights.
    """
    gsd = 2 * altitude_m * math.tan(math.radians(hfov_deg) / 2) / width_px   # metres per pixel
    return person_m / gsd


def person_px_from_labels(images: list[dict], annotations: list[dict]) -> dict[int, float | None]:
    """Per image id: median sqrt(w*h) of its labelled people.

    Frames without people take the median of the frames in the same folder (= same flight,
    roughly the same altitude), so empty frames are scored at the same scale as their
    neighbours; None if the folder has no labels either (no scaling).
    """
    sizes = defaultdict(list)
    for a in annotations:
        sizes[a["image_id"]].append(math.sqrt(a["bbox"][2] * a["bbox"][3]))
    per_frame = {i["id"]: statistics.median(sizes[i["id"]]) if sizes[i["id"]] else None for i in images}
    folder = defaultdict(list)
    for i in images:
        if per_frame[i["id"]] is not None:
            folder[str(PurePosixPath(i["file_name"]).parent)].append(per_frame[i["id"]])
    out = {}
    for i in images:
        v = per_frame[i["id"]]
        if v is None:
            f = folder.get(str(PurePosixPath(i["file_name"]).parent))
            v = statistics.median(f) if f else None
        out[i["id"]] = v
    return out
