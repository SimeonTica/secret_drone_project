"""Decode FLIR radiometric JPEGs (FFF record in APP1, e.g. DJI Zenmuse XT/XT2, FLIR Vue Pro R) to degrees Celsius.

Pure Python/numpy, following the record layout documented by ExifTool (FLIR.pm) and the raw-to-temperature
formula of the Thermimage R package (Planck constants + emissivity + reflected temperature + atmosphere).

    from flir_rjpeg import decode
    t, meta = decode(open("DJI_0001_R.JPG", "rb").read())     # t: float32 (H, W) degC
"""
import io
import math
import struct

import numpy as np
from PIL import Image


def _fff(jpeg: bytes) -> bytes:
    """Concatenate the FLIR APP1 segments (b'FLIR\\0' + 3 header bytes) into the FFF blob."""
    i, parts = 2, {}
    while i < len(jpeg) - 4 and jpeg[i] == 0xFF:
        marker = jpeg[i + 1]
        if marker in (0xD9, 0xDA):
            break
        n = struct.unpack(">H", jpeg[i + 2:i + 4])[0]
        seg = jpeg[i + 4:i + 2 + n]
        if marker == 0xE1 and seg[:5] == b"FLIR\x00":
            parts[seg[6]] = seg[8:]
        i += 2 + n
    if not parts:
        raise ValueError("no FLIR APP1 segments (not a FLIR radiometric JPEG)")
    return b"".join(parts[k] for k in sorted(parts))


def _records(fff: bytes):
    if fff[:4] not in (b"FFF\x00", b"AFF\x00"):
        raise ValueError("bad FFF header")
    for bo in (">", "<"):
        ver = struct.unpack(bo + "I", fff[20:24])[0]
        if 100 <= ver < 200:
            break
    off, n = struct.unpack(bo + "II", fff[24:32])
    recs = {}
    for k in range(n):
        e = fff[off + 32 * k: off + 32 * (k + 1)]
        typ = struct.unpack(bo + "H", e[0:2])[0]
        r_off, r_len = struct.unpack(bo + "II", e[12:20])
        if typ and typ not in recs:
            recs[typ] = fff[r_off:r_off + r_len]
    return recs


def _bo(rec: bytes) -> str:
    return "<" if struct.unpack("<H", rec[:2])[0] == 2 else ">"


def raw_image(rec: bytes) -> np.ndarray:
    bo = _bo(rec)
    w, h = struct.unpack(bo + "HH", rec[2:6])
    data = rec[0x20:]
    if data[:4] == b"\x89PNG":
        a = np.array(Image.open(io.BytesIO(data))).astype(np.uint16)
        a = (a >> 8) | ((a & 0xFF) << 8)          # FLIR stores PNG raw data byte-swapped
    else:
        a = np.frombuffer(data[:w * h * 2], dtype=bo + "u2").reshape(h, w)
    return a.astype(np.float64)


def camera_info(rec: bytes) -> dict:
    bo = _bo(rec)
    f = lambda o: struct.unpack(bo + "f", rec[o:o + 4])[0]
    return dict(
        emissivity=f(0x20), distance=f(0x24), refl_temp_k=f(0x28), atm_temp_k=f(0x2C),
        ir_win_temp_k=f(0x30), ir_win_trans=f(0x34), rh=f(0x3C),
        R1=f(0x58), B=f(0x5C), F=f(0x60), alpha1=f(0x70), alpha2=f(0x74), beta1=f(0x78), beta2=f(0x7C), X=f(0x80),
        O=struct.unpack(bo + "i", rec[0x308:0x30C])[0], R2=f(0x30C),
    )


def raw_to_celsius(raw: np.ndarray, m: dict, emissivity=None, refl_c=None, distance=None) -> np.ndarray:
    E = m["emissivity"] if emissivity is None else emissivity
    Tr = m["refl_temp_k"] if refl_c is None else refl_c + 273.15
    D = m["distance"] if distance is None else distance
    Ta, RH = m["atm_temp_k"], m["rh"]
    R1, R2, B, F, O = m["R1"], m["R2"], m["B"], m["F"], m["O"]
    # atmospheric transmission (Thermimage raw2temp)
    h2o = (RH if RH <= 1 else RH / 100) * math.exp(1.5587 + 0.06939 * (Ta - 273.15) - 0.00027816 * (Ta - 273.15) ** 2 + 0.00000068455 * (Ta - 273.15) ** 3)
    tau = m["X"] * math.exp(-math.sqrt(D / 2) * (m["alpha1"] + m["beta1"] * math.sqrt(h2o))) + \
        (1 - m["X"]) * math.exp(-math.sqrt(D / 2) * (m["alpha2"] + m["beta2"] * math.sqrt(h2o)))
    planck = lambda T: R1 / (R2 * (math.exp(B / T) - F)) - O
    raw_refl, raw_atm = planck(Tr), planck(Ta)
    raw_obj = raw / E / tau - (1 - E) / E * raw_refl - (1 - tau) / E / tau * raw_atm
    return (B / np.log(R1 / (R2 * (raw_obj + O)) + F) - 273.15).astype(np.float32)


def decode(jpeg: bytes, **override):
    recs = _records(_fff(jpeg))
    if 1 not in recs or 32 not in recs:
        raise ValueError("FFF has no RawData (1) or CameraInfo (32) record")
    m = camera_info(recs[32])
    return raw_to_celsius(raw_image(recs[1]), m, **override), m
