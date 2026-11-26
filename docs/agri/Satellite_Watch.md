# Satellite Crop Watch (Plan 1, and the trigger for Plan 2)

Code: `agri/satellite/`, CLI `scripts/agri/sat_watch.py`, tests `tests/test_agri_satellite.py`.
It finds zones of a field that are doing worse than they should, and writes a drone flight area for each one.

## Data
- **Sentinel-2 L2A** (surface reflectance) from AWS Earth Search, collection `sentinel-2-c1-l2a`. It is free and needs no account. Scale and offset are read from the metadata, so the 2022 offset change is handled.
- **Licence:** free for commercial use. Reports must say "Contains modified Copernicus Sentinel data [years]"; the report writes this line.
- **Collections:** `sentinel-2-c1-l2a` first. Gaps (2022 is almost empty there) are filled from the older `sentinel-2-l2a`, which carries the same per-band scale/offset.
- **Bands:**
  - B4 red, B8 NIR (10 m);
  - B5 red-edge, B8A, B11 SWIR (20 m, resampled to 10 m);
  - SCL scene classification (clouds);
  - the 8-bit true-colour image, used only for pictures.
- **Cache:** `data/agri/s2cache/<field>/<scene>.npz`, about 0.1 MB per field per scene. One read per band covers all fields of a file.

## Steps
1. **Field outline → 10 m grid.** Shrink the outline by 15 m (edge pixels mix in roads and the neighbour's crop).
2. **Clear pixels:**
   - keep only SCL 4 (vegetation) and 5 (bare soil);
   - grow cloud, cloud-shadow, cirrus and snow by 40 m (thin haze around clouds is often missed);
   - drop a date if less than 70 % of the field is clear;
   - keep one scene per day (the clearest).
3. **Indices:**
   - NDVI (plant cover);
   - NDRE (chlorophyll; used instead of NDVI when the field median NDVI is above 0.75, where NDVI saturates);
   - NDMI (leaf water).
4. **Crop stage** from the field's own median curve: `bare` → `active` → `ripening` (more than 0.10 below the peak) → `harvested`. Only `active` dates are tested, because uneven ripening is normal. **Crop type guess:** already green (NDVI ≥ 0.4) in March to mid-April = winter crop; bare then and peaking from June = summer crop.
5. **Tests on each active date:**
   - **A. Worse than its own field:**
     - robust z = (x − median) / (1.4826·MAD) < −2;
     - at least 0.05 below the median.
   - **B. Sudden drop:**
     - change since the last clear image (≤ 20 days earlier), minus the field's median change;
     - the drop must be < −0.08, its z < −2.5, and the pixel itself must go down by > 0.05 (slower growth than the rest is not a drop).
   - **C. New this year:** z minus the pixel's average z in past seasons must be < −1.5. This silences soil and slope zones that are weak every year. **Only past years with the same crop type are used:** rotation makes maize years look different from wheat years.
   - **D. Field below its neighbours:**
     - the field median is compared with fields of the same crop group (needs ≥ 4 fields);
     - z < −2 on 2 dates.
   - **E. Whole-field sudden drop** (`fielddrop.py`). Tests A–D cannot see damage that covers the whole field, and a hail swath can be 10–15 km wide. Two checks on the field's median NDVI between two clear images, only when the field was `active` at the first one:
     - *neighbours:* the drop is compared with same-crop-type fields within 50 km between the same two images (≥ 6 fields; robust z < −2.5, at least 0.10 more than their median change, own drop > 0.08). Swaths are narrow compared with 50 km, so most neighbours are untouched. The neighbours can be any outlines in the area (`--reference`), not only customers' fields.
     - *own history:* the drop is compared with this field's own past changes at the same time of year (±15 days), from past seasons with the same crop type (z < −3, at least 0.10 below the expected change). Works even if the whole area was hit.
     - the drop must still be there on the next clear image (haze recovers, hail damage does not). With no next image yet, it counts only when no cloud was near the field on either image.
     - crops cut several times a year (alfalfa, hay, grass) are skipped.
     - fields dropping on the same image within 25 km are grouped into one event ("likely one storm swath"). The flight area is the whole field.
6. **Zones:** opening (1 px), then 8-connected patches of at least 0.2 ha.
7. **Tracking and confirmation:**
   - a zone continues an earlier one if they overlap by ≥ 30 %;
   - it becomes an **alert** when seen on 2 clear dates, or at once if the sudden drop is larger than 0.25 and there is no cloud anywhere near the field that day;
   - a "zone" covering more than 25 % of the field is not an alert: it means two crops or sowing dates inside the outline (or a wrong outline), and is written as a note;
   - single-date flags are only counted. They are usually haze the cloud mask missed.
8. **Cause hint** (rules, in `cause.py`):

   | Code | Pattern |
   |---|---|
   | `sudden` | sudden drop |
   | `stripe` | elongation ≥ 5 |
   | `emergence` | zone already present on the first 2 active dates, after a bare phase (so not for winter crops already green in March) |
   | `water` | NDMI low too |
   | `chlorophyll` | NDRE low, NDVI normal |
   | `spreading` | area grew ≥ 30 % |
   | `weak` | none of the above |

   With `--weather`, the Open-Meteo archive adds hail, heavy rain or gusts between the image dates. Only a location rounded to ~5 km is sent. **The free Open-Meteo API is for non-commercial use only**; a paying product needs its paid plan or another source.
9. **Outputs:**

   | File | Contents |
   |---|---|
   | `report.md` | the report |
   | `alerts.geojson` | zones, flight areas (zone + 20 m), weak-every-year zones |
   | `flights.kml` | DJI Pilot 2 → area route → import KML |
   | `timeline.csv` | per field per date: clear %, stage, medians, number of zones |
   | PNGs | per field and per alert |

All thresholds are in `anomaly.Params`. They are starting values, to be tuned on past seasons against events farmers remember.

## Running it
```bash
conda activate drone   # needs rasterio (agri/requirements.txt)
python scripts/agri/sat_watch.py fetch --fields agri/fields/test_fields_baragan.geojson --start 2019-03-01 --end 2025-09-30
python scripts/agri/sat_watch.py analyze --fields agri/fields/test_fields_baragan.geojson \
    --season 2024-03-01:2024-09-30 --history 2019:2023 --weather --out outputs/agri/baragan_2024
```
Field files are GeoJSON polygons in WGS84 with `id`, `name` and `crop` properties. Real farms export their parcels from the APIA declaration. The test fields in `agri/fields/test_fields_baragan.geojson` were drawn by hand near Slobozia (Ialomița) from 2024 images.

## Known limits
- **Size:** 10 m pixels mean the smallest zone is about 0.2 ha. A field under about 3 ha has too few clean pixels.
- **Clouds:** in a wet spring there are only 2–4 clear dates a month. Sentinel-1 radar (flooding, flattened crop) is not added yet.
- **Changing boundaries:** if a parcel is split between two crops in some year, that year adds noise to the history test.
- **No diagnosis:** the cause is a hint. The drone visit (Plan 2) says what it is.

## First test (2026-11-23): 8 hand-drawn fields near Slobozia, about 480 ha

| Season | History | Alerts | Single-date flags | Notes |
|---|---|---|---|---|
| 2024 | 2019–2023 | 24 (13 in the 230 ha wheat field BR-01) | 19 | the cloud-haze false alarm was fixed by the cloud rule |
| 2025 | 2019–2024 | 30 | 27 | crop rotation detected (BR-05 summer → winter) |

That is roughly 1 alert per 16–18 ha per season, which is too many for a paying product.

**Lessons:**
- **Most early false alarms were wrong outlines.** Two parcels in one rectangle, or a road inside a field. The guard for large zones catches the worst case. Real APIA parcels are needed.
- **The 2024 BR-01 spring alerts are real patterns, but probably not new.** They are diagonal low streaks in the north part (old channels or wet lines), and may stay even with the same-crop history.
- **No ground truth yet.** Next: ask a farmer which zones and dates they remember, then tune the thresholds. Also add a priority ranking (area × severity) so a farmer sees the top few zones each week.
