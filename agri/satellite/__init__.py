"""Sentinel-2 crop watch: find zones in a field that are doing worse than they should.

Pipeline (see docs/agri/Satellite_Watch.md):
    fields.py   field outlines -> 10 m pixel grid and masks
    stac.py     search the free Sentinel-2 L2A catalogue (AWS Earth Search)
    fetch.py    download the field windows once and cache them locally
    indices.py  reflectance, cloud mask, NDVI / NDRE / NDMI
    anomaly.py  the tests: worse than own field, sudden drop, new vs history, patches
    phenology.py crop stage from the field's own curve
    cause.py    rule-based cause hints
    weather.py  optional storm check (Open-Meteo archive)
    monitor.py  runs everything for a season and tracks zones over dates
    report.py   GeoJSON / KML (for DJI Pilot) / CSV / PNG / Markdown outputs
"""
