"""Rule-based guess of what a zone might be. Always a hint for the drone visit, never a diagnosis."""
from __future__ import annotations

CAUSES = {
    "sudden": "Sudden drop since the last image: hail, storm-flattened crop, flooding or spray damage.",
    "stripe": "Straight stripe: sprayer/spreader skip or overlap, blocked nozzle, or a drainage line.",
    "emergence": "Weak since the start of the season: sowing problem, poor emergence, crusting or waterlogging.",
    "water": "Leaves losing water (NDMI low too): drought stress, light soil or root problem.",
    "chlorophyll": "Less chlorophyll while plant cover looks normal (NDRE low, NDVI ok): nitrogen shortage or early disease.",
    "spreading": "Zone growing from image to image: disease, pests or spreading drought.",
    "weak": "Weaker than the rest of the field: needs a drone check to say why.",
}


def guess(track: dict, storm: dict | None = None) -> tuple[str, str]:
    """track: summary of a zone over dates (see monitor.Track.summary). Returns (code, plain-language text)."""
    s = track["last_stats"]
    if track.get("sudden"):
        code = "sudden"
    elif track["elongation"] >= 5.0:
        code = "stripe"
    elif track.get("first_active"):
        code = "emergence"
    elif s.get("z_ndmi", 0.0) < -1.5 and s.get("z_ndmi", 0.0) < s.get("z_ndvi", 0.0) - 1.0:
        # water is low clearly beyond what the thinner cover explains (any weak patch has lower NDMI too)
        code = "water"
    elif s.get("z_ndre", 0.0) < -1.5 and s.get("z_ndvi", 0.0) > -1.0:
        code = "chlorophyll"
    elif track.get("growth", 1.0) >= 1.3:
        code = "spreading"
    else:
        code = "weak"
    text = CAUSES[code]
    if storm:
        text += f" Weather: {storm['text']}."
    return code, text
