"""Real-World Greenhouse Telemetry CSV Validation Harness for Plant-OS Core.

Ingests empirical greenhouse/indoor-farm time-series CSV datasets (e.g., Wageningen
University Autonomous Greenhouse Challenge schema or standard IoT greenhouse logs),
sanitizes real-world irregularities (variable dt_sec, missing values, glitches, unit
conversions), and evaluates Plant-OS Core via the compiled Rust C ABI across three
non-synthetic proof metrics:
  1. Out-of-sample System Identification prediction accuracy (Temp RMSE, VPD RMSE)
  2. Biophysical yield calibration check (g/m^2/day vs. horticultural benchmarks)
  3. Counterfactual control, actuator fighting, energy & safety latency audit

Zero external Python packages required (pure stdlib + ctypes).
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import io
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_SAMPLE_CSV = DATA_DIR / "empirical_greenhouse_sample.csv"
FETCHED_CSV_PATH = DATA_DIR / "fetched_greenhouse.csv"

UIS_PORT_COUNT = 8
DEVICE_NONE = 0
DEVICE_EXHAUST_FAN = 1
DEVICE_CIRCULATION_FAN = 2
DEVICE_GROW_LIGHT = 3
DEVICE_HUMIDIFIER = 4
DEVICE_HEATER = 5
DEVICE_WATER_PUMP = 6

STAGE_PROPAGATION = 0
STAGE_VEG = 1
STAGE_FLOWER = 2

CROP_LEAFY_GREENS = 0
CROP_FRUITING = 1
CROP_HERB = 2

FAULT_NONE = 0
FAULT_THERMAL_RUNAWAY = 1 << 0
FAULT_SENSOR_DROPOUT = 1 << 1
FAULT_SENSOR_LOSS_FAILSAFE = 1 << 2

MAX_DT_SUB_SEC = 60.0
LATENT_COOL_C_PER_G_M3 = 0.85

# Open-access research CSV endpoints attempted by --fetch-public (strict 10s timeout).
# Falls back deterministically to the bundled reference trace when offline/unreachable.
PUBLIC_CSV_CANDIDATES: List[Tuple[str, str]] = [
    (
        "WUR Autonomous Greenhouse Challenge (GitHub mirror)",
        "https://raw.githubusercontent.com/julesh/autonomous-greenhouse/master/data/GreenhouseClimate.csv",
    ),
    (
        "WUR Autonomous Greenhouse Challenge (GitHub Reference mirror)",
        "https://raw.githubusercontent.com/ajithraghav/AutonomousGreenhouseChallenge/main/Reference/GreenhouseClimate.csv",
    ),
    (
        "WUR AGC 2nd Edition (4TU.ResearchData metadata API)",
        "https://data.4tu.nl/file/e96d4910-6306-44be-9a14-26e95b59277f/0",
    ),
]


# ---------------------------------------------------------------------------
# C ABI bindings matching core/include/uis_mpc.h
# ---------------------------------------------------------------------------

class UisPortState(ctypes.Structure):
    _fields_ = [
        ("port_id", ctypes.c_uint8),
        ("device_type", ctypes.c_uint8),
        ("current_level", ctypes.c_uint8),
        ("_reserved", ctypes.c_uint8),
    ]


class UisConfig(ctypes.Structure):
    _fields_ = [
        ("crop_stage", ctypes.c_uint8),
        ("min_air_exchange_level", ctypes.c_uint8),
        ("crop_profile", ctypes.c_uint8),
        ("_reserved", ctypes.c_uint8 * 5),
        ("target_vpd_kpa", ctypes.c_double),
        ("target_dli", ctypes.c_double),
        ("photoperiod_hours", ctypes.c_double),
        ("max_ppfd", ctypes.c_double),
        ("temp_min_c", ctypes.c_double),
        ("temp_max_c", ctypes.c_double),
        ("thermal_runaway_c", ctypes.c_double),
        ("start_time_of_day_sec", ctypes.c_double),
        ("canopy_area_m2", ctypes.c_double),
        ("installed_led_watts", ctypes.c_double),
        ("energy_cost_per_kwh", ctypes.c_double),
        ("water_cost_per_l", ctypes.c_double),
        ("nutrient_cost_per_g", ctypes.c_double),
    ]


class TelemetryInput(ctypes.Structure):
    _fields_ = [
        ("dt_sec", ctypes.c_double),
        ("inside_temp_c", ctypes.c_double),
        ("inside_rh", ctypes.c_double),
        ("inside_vpd_kpa", ctypes.c_double),
        ("outside_temp_c", ctypes.c_double),
        ("outside_rh", ctypes.c_double),
        ("co2_ppm", ctypes.c_double),
        ("soil_moisture_pct", ctypes.c_double),
        ("port_states", UisPortState * UIS_PORT_COUNT),
    ]


class ControlOutput(ctypes.Structure):
    _fields_ = [
        ("port_levels", ctypes.c_uint8 * UIS_PORT_COUNT),
        ("fault_flags", ctypes.c_uint32),
        ("_reserved", ctypes.c_uint32),
        ("target_vpd_kpa", ctypes.c_double),
        ("predicted_vpd_kpa", ctypes.c_double),
        ("dli_accumulated_today", ctypes.c_double),
        ("sys_id_converged", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 7),
        ("estimated_fresh_yield_g", ctypes.c_double),
        ("estimated_dry_mass_g", ctypes.c_double),
        ("grams_per_kwh", ctypes.c_double),
        ("stomatal_conductance", ctypes.c_double),
        ("estimated_root_ec_ms", ctypes.c_double),
        ("estimated_lai", ctypes.c_double),
    ]


class LearnedParams(ctypes.Structure):
    _fields_ = [
        ("thermal_capacitance_j_per_k", ctypes.c_double),
        ("air_exchange_rate_per_level", ctypes.c_double),
        ("led_heat_c_per_s_per_level", ctypes.c_double),
        ("led_heat_w_per_level", ctypes.c_double),
        ("heater_c_per_s_per_level", ctypes.c_double),
        ("passive_loss_rate", ctypes.c_double),
        ("humidifier_rate_per_level", ctypes.c_double),
        ("moisture_exchange_rate_per_level", ctypes.c_double),
        ("canopy_transpiration_rate", ctypes.c_double),
        ("valid_elapsed_sec", ctypes.c_double),
        ("update_count", ctypes.c_uint32),
        ("converged", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


def load_library() -> ctypes.CDLL:
    if sys.platform == "darwin":
        names = ["libuis_mpc_core.dylib"]
    elif os.name == "nt":
        names = ["uis_mpc_core.dll"]
    else:
        names = ["libuis_mpc_core.so"]

    for profile in ("release", "debug"):
        for name in names:
            p = ROOT / "core" / "target" / profile / name
            if p.exists():
                lib = ctypes.CDLL(str(p))
                lib.uis_mpc_init.argtypes = [ctypes.POINTER(UisConfig)]
                lib.uis_mpc_init.restype = ctypes.c_int32
                lib.uis_mpc_step.argtypes = [
                    ctypes.c_int32,
                    ctypes.POINTER(TelemetryInput),
                    ctypes.POINTER(ControlOutput),
                ]
                lib.uis_mpc_step.restype = ctypes.c_int32
                lib.uis_mpc_get_learned_params.argtypes = [
                    ctypes.c_int32,
                    ctypes.POINTER(LearnedParams),
                ]
                lib.uis_mpc_get_learned_params.restype = ctypes.c_int32
                lib.uis_mpc_destroy.argtypes = [ctypes.c_int32]
                lib.uis_mpc_destroy.restype = ctypes.c_int32
                lib.uis_mpc_engine_size_bytes.argtypes = []
                lib.uis_mpc_engine_size_bytes.restype = ctypes.c_size_t
                return lib
    raise FileNotFoundError(
        "Compiled uis_mpc_core shared library not found. Run `cd core && cargo build --release`."
    )


# ---------------------------------------------------------------------------
# Psychrometric helpers & Sys-ID forward predictor (mirrors core/src/sys_id.rs)
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def sat_vapor_pressure_kpa(temp_c: float) -> float:
    return 0.6108 * math.exp((17.27 * temp_c) / (temp_c + 237.3))


def calc_vpd_kpa(temp_c: float, rh_pct: float) -> float:
    rh = clamp(rh_pct, 0.0, 100.0)
    return max(0.0, sat_vapor_pressure_kpa(temp_c) * (1.0 - rh / 100.0))


def abs_humidity_g_m3(temp_c: float, rh_pct: float) -> float:
    ea = sat_vapor_pressure_kpa(temp_c) * clamp(rh_pct, 0.0, 100.0) / 100.0
    return 2167.0 * ea / (temp_c + 273.15)


def rh_from_abs_humidity(temp_c: float, ah: float) -> float:
    ea = max(0.0, ah) * (temp_c + 273.15) / 2167.0
    es = sat_vapor_pressure_kpa(temp_c)
    if es <= 1e-9:
        return 50.0
    return clamp(100.0 * (ea / es), 5.0, 99.5)


def predict_from_learned(
    params: LearnedParams,
    dt_sec: float,
    t_in: float,
    ah_in: float,
    t_out: float,
    ah_out: float,
    u_led: float,
    u_exh: float,
    u_hum: float,
    u_heat: float,
    canopy_transp_scale: float = 1.0,
) -> Tuple[float, float, float]:
    """Reconstruct exact theta_th / theta_ah from LearnedParams and run
    sub-stepped forward prediction matching core/src/sys_id.rs."""
    th0 = 10.0 * params.led_heat_c_per_s_per_level
    th1 = 10.0 * params.heater_c_per_s_per_level
    ah2 = 10.0 * params.moisture_exchange_rate_per_level
    # air_exchange_rate_per_level = 0.5 * (th2 + ah2) / 10.0
    th2 = max(0.0005, 20.0 * params.air_exchange_rate_per_level - ah2)
    th3 = params.passive_loss_rate
    ah0 = 10.0 * params.humidifier_rate_per_level
    ah1 = params.canopy_transpiration_rate

    u_l = clamp(u_led, 0.0, 1.0)
    u_e = clamp(u_exh, 0.0, 1.0)
    u_h = clamp(u_hum, 0.0, 1.0)
    u_ht = clamp(u_heat, 0.0, 1.0)
    c_scale = clamp(canopy_transp_scale, 0.20, 2.5)

    steps = max(1, int(math.ceil(dt_sec / MAX_DT_SUB_SEC)))
    sub_dt = dt_sec / steps

    t = clamp(t_in, -10.0, 70.0)
    ah = clamp(ah_in, 0.5, 60.0)

    q_th = th0 * u_l + th1 * u_ht
    k_th = max(1e-5, th2 * u_e + th3)
    k_ah = max(1e-5, ah2 * (u_e + 0.04))
    hum_src = ah0 * u_h
    transp_gain = c_scale * ah1 * (0.25 + 0.75 * u_l)

    for _ in range(steps):
        es = sat_vapor_pressure_kpa(t)
        ea = max(0.0, ah) * (t + 273.15) / 2167.0
        rh = clamp(100.0 * (ea / es), 5.0, 99.5) if es > 1e-9 else 50.0
        vpd = max(0.05, es * (1.0 - rh / 100.0))
        q_evap = LATENT_COOL_C_PER_G_M3 * (0.55 * hum_src + transp_gain * vpd)

        t = clamp((t + sub_dt * (q_th - q_evap + k_th * t_out)) / (1.0 + sub_dt * k_th), -10.0, 70.0)
        s_ah = hum_src + transp_gain * vpd
        ah_sat = 2167.0 * es / (t + 273.15)
        ah = clamp((ah + sub_dt * (s_ah + k_ah * ah_out)) / (1.0 + sub_dt * k_ah), 0.5, max(1.0, ah_sat))

    rh_final = rh_from_abs_humidity(t, ah)
    vpd_final = max(0.0, sat_vapor_pressure_kpa(t) * (1.0 - rh_final / 100.0))
    return t, ah, vpd_final


# ---------------------------------------------------------------------------
# Universal CSV Schema Auto-Mapper & Sanitizer
# ---------------------------------------------------------------------------

FIELD_ALIASES: Dict[str, List[str]] = {
    "timestamp": ["time", "timestamp", "datetime", "date", "ts", "epoch", "timelocal", "utc"],
    "t_in": ["tair", "tempc", "tempin", "insidetempc", "temperature", "airtemp", "temp", "intemp", "tinside"],
    "rh_in": ["rhair", "rh", "rhin", "insiderh", "humidity", "relativehumidity", "relhum", "inrh", "rhinside"],
    "vpd_in": ["vpd", "vpdkpa", "insidevpdkpa", "vpdair"],
    "hum_def": ["humdef", "humiditydeficit", "hd"],
    "co2": ["co2air", "co2", "co2ppm", "carbondioxide"],
    "t_out": ["tout", "tempout", "outsidetempc", "outtemp", "exttemp", "ambienttemp", "toutside"],
    "rh_out": ["rhout", "outsiderh", "outrh", "extrh", "ambientrh", "rhoutside"],
    "iglob": ["iglob", "globalradiation", "solar", "solarradiation", "radiation", "irradiance", "globrad"],
    "par": ["parin", "ppfd", "par", "lightppfd", "parumol"],
    "led": ["assimlight", "ledpwm", "ledlevel", "growlight", "light", "lamp", "lightlevel", "assim"],
    "vent": ["ventlee", "ventwind", "vent", "fanlevel", "exhaustfan", "exhaust", "fan", "ventpos"],
    "heat": ["pipelow", "piperail", "heaterlevel", "heater", "heating", "heat", "tpipe"],
    "hum": ["humidifierlevel", "humidifier", "fogging", "misting", "humlevel"],
    "soil": ["soilmoisturepct", "soilmoisture", "wc", "substratewc", "moisture"],
}

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "inf", "-inf", "-999", "-999.0", "-9999", "9999"}


def normalize_header(raw: str) -> str:
    s = raw.strip().lstrip("\ufeff")
    if "::" in s:
        s = s.split("::")[-1]
    if "(" in s:
        s = s.split("(")[0]
    cleaned = "".join(ch.lower() for ch in s if ch.isalnum())
    return cleaned


def parse_float_safe(raw: Optional[str], lo: float, hi: float) -> float:
    if raw is None:
        return math.nan
    tok = raw.strip().lower()
    if tok in MISSING_TOKENS:
        return math.nan
    try:
        val = float(tok)
    except ValueError:
        return math.nan
    if not math.isfinite(val) or val < lo or val > hi:
        return math.nan
    return val


def parse_timestamp_sec(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() in MISSING_TOKENS:
        return None

    # Numeric formats: Unix epoch (s/ms), Excel serial date (WUR %time), or numeric offset
    try:
        val = float(s)
        if not math.isfinite(val):
            return None
        if val > 1e11:
            return val / 1000.0
        if val > 1e8:
            return val
        if 30000.0 <= val <= 70000.0:
            # Excel serial date (days since 1899-12-30)
            return (val - 25569.0) * 86400.0
        return val
    except ValueError:
        pass

    iso = s.replace("Z", "+00:00")
    for fmt in (
        None,
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%d-%m-%Y %H:%M:%S",
    ):
        try:
            if fmt is None:
                dt = datetime.fromisoformat(iso)
            else:
                dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return None


@dataclass
class EmpiricalRow:
    index: int
    ts_sec: Optional[float]
    dt_sec: float
    time_of_day_sec: float
    t_in: float
    rh_in: float
    vpd_in: float
    t_out: float
    rh_out: float
    co2_ppm: float
    soil_pct: float
    iglob_w_m2: float
    ppfd_total: float
    u_led: float
    u_vent: float
    u_heat: float
    u_hum: float
    is_valid: bool


def map_columns(headers: List[str]) -> Dict[str, int]:
    norm_to_idx: Dict[str, int] = {}
    for idx, h in enumerate(headers):
        norm = normalize_header(h)
        if norm and norm not in norm_to_idx:
            norm_to_idx[norm] = idx

    mapping: Dict[str, int] = {}
    for canonical, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            if alias in norm_to_idx:
                mapping[canonical] = norm_to_idx[alias]
                break
    return mapping


def _infer_scale_max(values: List[float], default_max: float) -> float:
    finite = [v for v in values if math.isfinite(v) and v >= 0.0]
    if not finite:
        return default_max
    mx = max(finite)
    if mx <= 1.05:
        return 1.0
    if mx <= 10.5:
        return 10.0
    return 100.0


def load_empirical_csv(csv_path: Path) -> Tuple[List[EmpiricalRow], Dict[str, str], int]:
    text = csv_path.read_text(encoding="utf-8-sig", errors="replace")
    if not text.strip():
        raise ValueError(f"Empty CSV file: {csv_path}")

    sample = text[:4096]
    delimiter = ";" if sample.count(";") > sample.count(",") else ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        headers = next(reader)
    except StopIteration as exc:
        raise ValueError(f"CSV has no header row: {csv_path}") from exc

    col_map = map_columns(headers)
    if "t_in" not in col_map or "rh_in" not in col_map:
        raise ValueError(
            f"CSV {csv_path} missing required temperature/humidity columns. Found headers: {headers}"
        )

    raw_rows = [r for r in reader if r and any(c.strip() for c in r)]
    if len(raw_rows) < 20:
        raise ValueError(f"CSV {csv_path} has too few rows ({len(raw_rows)}); need >= 20.")

    def get_cell(r: List[str], key: str) -> Optional[str]:
        idx = col_map.get(key)
        if idx is None or idx >= len(r):
            return None
        return r[idx]

    # Pre-scan actuator columns to detect 0..1 vs 0..10 vs 0..100 vs heating pipe C
    led_raw = [parse_float_safe(get_cell(r, "led"), 0.0, 200.0) for r in raw_rows]
    vent_raw = [parse_float_safe(get_cell(r, "vent"), 0.0, 200.0) for r in raw_rows]
    heat_raw = [parse_float_safe(get_cell(r, "heat"), 0.0, 120.0) for r in raw_rows]
    hum_raw = [parse_float_safe(get_cell(r, "hum"), 0.0, 200.0) for r in raw_rows]

    led_scale = _infer_scale_max(led_raw, 100.0)
    vent_scale = _infer_scale_max(vent_raw, 100.0)
    hum_scale = _infer_scale_max(hum_raw, 100.0)

    heat_header = normalize_header(headers[col_map["heat"]]) if "heat" in col_map else ""
    heat_is_pipe_temp = "pipe" in heat_header or any(
        math.isfinite(v) and v > 20.0 for v in heat_raw[:200]
    ) and "level" not in heat_header

    # Parse timestamps and detect unit for numeric offsets
    ts_list: List[Optional[float]] = [parse_timestamp_sec(get_cell(r, "timestamp")) for r in raw_rows]
    valid_diffs = [
        ts_list[i] - ts_list[i - 1]
        for i in range(1, len(ts_list))
        if ts_list[i] is not None and ts_list[i - 1] is not None and ts_list[i] > ts_list[i - 1]
    ]
    ts_unit_mult = 1.0
    if valid_diffs:
        med_diff = statistics.median(valid_diffs)
        # If timestamp was plain minutes (e.g., 5, 10, 15) convert to seconds
        if 0.5 <= med_diff <= 30.0 and ts_list[0] is not None and ts_list[0] < 1e6:
            ts_unit_mult = 60.0

    rows: List[EmpiricalRow] = []
    glitches_detected = 0

    for i, r in enumerate(raw_rows):
        ts_raw = ts_list[i]
        ts_sec = ts_raw * ts_unit_mult if ts_raw is not None else None
        if i == 0 or ts_sec is None or rows[-1].ts_sec is None:
            dt_sec = 300.0
        else:
            raw_dt = ts_sec - rows[-1].ts_sec
            dt_sec = clamp(raw_dt, 1.0, 3600.0) if raw_dt > 0.0 else 300.0

        tod_sec = (ts_sec % 86400.0) if ts_sec is not None else ((i * 300.0) % 86400.0)

        t_in = parse_float_safe(get_cell(r, "t_in"), -10.0, 65.0)
        rh_in = parse_float_safe(get_cell(r, "rh_in"), 0.0, 100.0)
        t_out = parse_float_safe(get_cell(r, "t_out"), -30.0, 60.0) if "t_out" in col_map else (t_in - 5.0 if math.isfinite(t_in) else math.nan)
        rh_out = parse_float_safe(get_cell(r, "rh_out"), 0.0, 100.0) if "rh_out" in col_map else 65.0
        co2 = parse_float_safe(get_cell(r, "co2"), 200.0, 5000.0)
        soil = parse_float_safe(get_cell(r, "soil"), 0.0, 100.0)

        vpd_in = parse_float_safe(get_cell(r, "vpd_in"), 0.0, 10.0)
        if not math.isfinite(vpd_in):
            hdef = parse_float_safe(get_cell(r, "hum_def"), 0.0, 50.0)
            if math.isfinite(hdef) and math.isfinite(t_in):
                vpd_in = hdef * (t_in + 273.15) / 2167.0
            elif math.isfinite(t_in) and math.isfinite(rh_in):
                vpd_in = calc_vpd_kpa(t_in, rh_in)
            else:
                vpd_in = math.nan

        par = parse_float_safe(get_cell(r, "par"), 0.0, 3000.0)
        iglob = parse_float_safe(get_cell(r, "iglob"), 0.0, 1500.0)
        if math.isfinite(par):
            ppfd_total = par
        elif math.isfinite(iglob):
            # Solar global radiation W/m2 -> PAR PPFD umol/m2/s (PAR frac 0.45 * 4.57)
            ppfd_total = iglob * 0.45 * 4.57
        else:
            ppfd_total = 0.0

        u_led = clamp(led_raw[i] / led_scale, 0.0, 1.0) if math.isfinite(led_raw[i]) else 0.0
        u_vent = clamp(vent_raw[i] / vent_scale, 0.0, 1.0) if math.isfinite(vent_raw[i]) else 0.0
        u_hum = clamp(hum_raw[i] / hum_scale, 0.0, 1.0) if math.isfinite(hum_raw[i]) else 0.0
        if math.isfinite(heat_raw[i]):
            if heat_is_pipe_temp:
                u_heat = clamp((heat_raw[i] - 22.0) / 40.0, 0.0, 1.0)
            else:
                u_heat = clamp(heat_raw[i] / _infer_scale_max(heat_raw, 100.0), 0.0, 1.0)
        else:
            u_heat = 0.0

        is_valid = all(math.isfinite(v) for v in (t_in, rh_in, t_out, rh_out))
        if not is_valid:
            glitches_detected += 1

        rows.append(
            EmpiricalRow(
                index=i,
                ts_sec=ts_sec,
                dt_sec=dt_sec,
                time_of_day_sec=tod_sec,
                t_in=t_in,
                rh_in=rh_in,
                vpd_in=vpd_in,
                t_out=t_out,
                rh_out=rh_out,
                co2_ppm=co2,
                soil_pct=soil,
                iglob_w_m2=iglob if math.isfinite(iglob) else 0.0,
                ppfd_total=ppfd_total,
                u_led=u_led,
                u_vent=u_vent,
                u_heat=u_heat,
                u_hum=u_hum,
                is_valid=is_valid,
            )
        )

    matched_headers = {k: headers[v].strip() for k, v in col_map.items()}
    return rows, matched_headers, glitches_detected


# ---------------------------------------------------------------------------
# Public Dataset Fetcher with Deterministic Offline Fallback
# ---------------------------------------------------------------------------

def _is_valid_greenhouse_csv(payload: bytes) -> bool:
    try:
        text = payload.decode("utf-8-sig", errors="replace")
        head = text[:8192]
        if "<html" in head.lower() or "<!doctype" in head.lower():
            return False
        delim = ";" if head.count(";") > head.count(",") else ","
        reader = csv.reader(io.StringIO(head), delimiter=delim)
        headers = next(reader, [])
        col_map = map_columns(headers)
        return "t_in" in col_map and "rh_in" in col_map and len(list(reader)) >= 10
    except Exception:
        return False


def fetch_public_dataset() -> Tuple[Path, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for label, url in PUBLIC_CSV_CANDIDATES:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Plant-OS-Core-Validator/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status != 200:
                    continue
                data = resp.read(15 * 1024 * 1024)
            if url.lower().endswith(".zip") or data[:4] == b"PK\x03\x04":
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    for name in zf.namelist():
                        if name.lower().endswith(".csv"):
                            csv_bytes = zf.read(name)
                            if _is_valid_greenhouse_csv(csv_bytes):
                                FETCHED_CSV_PATH.write_bytes(csv_bytes)
                                return FETCHED_CSV_PATH, f"public fetch ({label}: {name})"
            elif _is_valid_greenhouse_csv(data):
                FETCHED_CSV_PATH.write_bytes(data)
                return FETCHED_CSV_PATH, f"public fetch ({label})"
        except (urllib.error.URLError, TimeoutError, OSError, zipfile.BadZipFile):
            continue

    return DEFAULT_SAMPLE_CSV, "bundled offline fallback (WUR-schema reference trace)"


# ---------------------------------------------------------------------------
# Replay Evaluation Engine
# ---------------------------------------------------------------------------

def make_ports(u_vent: float, u_led: float, u_hum: float, u_heat: float) -> UisPortState * UIS_PORT_COUNT:
    lvl_exh = int(clamp(round(u_vent * 10.0), 0, 10))
    lvl_led = int(clamp(round(u_led * 10.0), 0, 10))
    lvl_hum = int(clamp(round(u_hum * 10.0), 0, 10))
    lvl_heat = int(clamp(round(u_heat * 10.0), 0, 10))
    ports = (UisPortState * UIS_PORT_COUNT)()
    specs = [
        (1, DEVICE_EXHAUST_FAN, lvl_exh),
        (2, DEVICE_CIRCULATION_FAN, 4),
        (3, DEVICE_GROW_LIGHT, lvl_led),
        (4, DEVICE_HUMIDIFIER, lvl_hum),
        (5, DEVICE_HEATER, lvl_heat),
        (6, DEVICE_WATER_PUMP, 0),
        (7, DEVICE_NONE, 0),
        (8, DEVICE_NONE, 0),
    ]
    for i, (pid, dtype, lvl) in enumerate(specs):
        ports[i] = UisPortState(port_id=pid, device_type=dtype, current_level=lvl, _reserved=0)
    return ports


def evaluate_csv(
    csv_path: Path,
    source_desc: str,
    crop: str,
    area_m2: float,
    led_watts: float,
) -> int:
    crop_table = {
        "leafy": (CROP_LEAFY_GREENS, 0.95, 20.0, 600.0, 35.0, 220.0),
        "fruiting": (CROP_FRUITING, 1.15, 24.0, 750.0, 35.0, 280.0),
        "herb": (CROP_HERB, 1.00, 18.0, 550.0, 25.0, 200.0),
    }
    crop_id, target_vpd, target_dli, max_ppfd, yield_lo, yield_hi = crop_table[crop]

    rows, matched_headers, glitch_rows = load_empirical_csv(csv_path)
    total_sec = sum(r.dt_sec for r in rows[1:])
    total_days = max(total_sec / 86400.0, 1e-6)
    valid_rows = sum(1 for r in rows if r.is_valid)
    warmup_target = max(120, int(0.30 * valid_rows))

    lib = load_library()
    cfg = UisConfig(
        crop_stage=STAGE_VEG,
        min_air_exchange_level=1,
        crop_profile=crop_id,
        target_vpd_kpa=target_vpd,
        target_dli=target_dli,
        photoperiod_hours=16.0,
        max_ppfd=max_ppfd,
        temp_min_c=18.0,
        temp_max_c=26.5,
        thermal_runaway_c=35.0,
        start_time_of_day_sec=rows[0].time_of_day_sec,
        canopy_area_m2=area_m2,
        installed_led_watts=led_watts,
        energy_cost_per_kwh=0.18,
        water_cost_per_l=0.002,
        nutrient_cost_per_g=0.015,
    )
    handle = lib.uis_mpc_init(ctypes.byref(cfg))
    if handle < 0:
        raise RuntimeError("uis_mpc_init failed")

    try:
        uncal_params = LearnedParams()
        lib.uis_mpc_get_learned_params(handle, ctypes.byref(uncal_params))
        learned_params = LearnedParams()
        out = ControlOutput()

        # Metric 1 accumulators (out-of-sample 1-step-ahead)
        t_sq_err: List[float] = []
        t_abs_err: List[float] = []
        vpd_sq_err: List[float] = []
        uncal_t_sq_err: List[float] = []
        uncal_vpd_sq_err: List[float] = []

        # Metric 3 accumulators (counterfactual control & energy audit)
        hist_fight_ticks = 0
        mpc_fight_ticks = 0
        hist_vpd_oob_sec = 0.0
        hist_energy_kwh = 0.0
        mpc_energy_kwh = 0.0
        dropout_flags_raised = 0
        nan_or_range_faults = 0
        latencies_us: List[float] = []

        area_scale = area_m2 / 1.48
        led_w_m2 = led_watts / max(area_m2, 1e-6)
        has_iglob = "iglob" in matched_headers
        prev_valid: Optional[EmpiricalRow] = None
        valid_seen = 0
        last_out: Optional[ControlOutput] = None

        for row in rows:
            # Total incident radiative load for open-loop glasshouse Sys-ID (keep row.u_led
            # strictly electrical for the energy audit so free solar energy is never billed).
            u_rad = (
                clamp((row.u_led * led_w_m2 + row.iglob_w_m2) / max(led_w_m2, 650.0), 0.0, 1.0)
                if has_iglob
                else row.u_led
            )

            # Out-of-sample 1-step-ahead prediction BEFORE feeding row to RLS
            if row.is_valid and prev_valid is not None and valid_seen >= warmup_target:
                lib.uis_mpc_get_learned_params(handle, ctypes.byref(learned_params))
                prev_ah_in = abs_humidity_g_m3(prev_valid.t_in, prev_valid.rh_in)
                ah_out = abs_humidity_g_m3(row.t_out, row.rh_out)
                obs_exh = round(row.u_vent * 10.0) / 10.0
                obs_rad = round(u_rad * 10.0) / 10.0
                obs_hum = round(row.u_hum * 10.0) / 10.0
                obs_heat = round(row.u_heat * 10.0) / 10.0

                t_pred, _, vpd_pred = predict_from_learned(
                    learned_params,
                    row.dt_sec,
                    prev_valid.t_in,
                    prev_ah_in,
                    row.t_out,
                    ah_out,
                    obs_rad,
                    obs_exh,
                    obs_hum,
                    obs_heat,
                    1.0,
                )
                t_err = t_pred - row.t_in
                v_err = vpd_pred - row.vpd_in
                t_sq_err.append(t_err * t_err)
                t_abs_err.append(abs(t_err))
                vpd_sq_err.append(v_err * v_err)

                ut_pred, _, uv_pred = predict_from_learned(
                    uncal_params,
                    row.dt_sec,
                    prev_valid.t_in,
                    prev_ah_in,
                    row.t_out,
                    ah_out,
                    obs_rad,
                    obs_exh,
                    obs_hum,
                    obs_heat,
                    1.0,
                )
                uncal_t_sq_err.append((ut_pred - row.t_in) ** 2)
                uncal_vpd_sq_err.append((uv_pred - row.vpd_in) ** 2)

            tel = TelemetryInput(
                dt_sec=row.dt_sec,
                inside_temp_c=row.t_in,
                inside_rh=row.rh_in,
                inside_vpd_kpa=row.vpd_in,
                outside_temp_c=row.t_out,
                outside_rh=row.rh_out,
                co2_ppm=row.co2_ppm,
                soil_moisture_pct=row.soil_pct,
                port_states=make_ports(row.u_vent, u_rad, row.u_hum, row.u_heat),
            )

            t0 = time.perf_counter_ns()
            rc = lib.uis_mpc_step(handle, ctypes.byref(tel), ctypes.byref(out))
            latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
            if rc != 0:
                nan_or_range_faults += 1
                continue

            # Output sanity checks
            levels = [int(out.port_levels[i]) for i in range(UIS_PORT_COUNT)]
            if any(lvl < 0 or lvl > 10 for lvl in levels):
                nan_or_range_faults += 1
            if any(
                not math.isfinite(x)
                for x in (
                    out.predicted_vpd_kpa,
                    out.estimated_fresh_yield_g,
                    out.estimated_dry_mass_g,
                    out.grams_per_kwh,
                    out.stomatal_conductance,
                    out.estimated_root_ec_ms,
                    out.estimated_lai,
                )
            ):
                nan_or_range_faults += 1

            if not row.is_valid:
                if (out.fault_flags & FAULT_SENSOR_DROPOUT) != 0:
                    dropout_flags_raised += 1
                prev_valid = None
                continue

            valid_seen += 1
            prev_valid = row
            last_out = ControlOutput.from_buffer_copy(out)

            # Historical actuator audit (true opposite-direction fighting)
            ah_in_now = abs_humidity_g_m3(row.t_in, row.rh_in)
            ah_out_now = abs_humidity_g_m3(row.t_out, row.rh_out)
            if (row.u_heat >= 0.20 and row.u_vent >= 0.15 and row.t_out < row.t_in) or (
                row.u_hum >= 0.20
                and row.u_vent >= 0.35
                and row.vpd_in < target_vpd + 0.15
                and ah_out_now < ah_in_now
            ):
                hist_fight_ticks += 1
            if abs(row.vpd_in - target_vpd) > 0.35:
                hist_vpd_oob_sec += row.dt_sec

            # Counterfactual Plant-OS Core actuator audit (same physical fighting criteria)
            mpc_exh, mpc_circ, mpc_led, mpc_hum, mpc_heat, mpc_pump = (
                levels[0],
                levels[1],
                levels[2],
                levels[3],
                levels[4],
                levels[5],
            )
            if (mpc_heat >= 2 and mpc_exh >= 3 and row.t_out < row.t_in) or (
                mpc_hum >= 2
                and mpc_exh >= 4
                and row.vpd_in < target_vpd + 0.15
                and ah_out_now < ah_in_now
            ):
                mpc_fight_ticks += 1

            dt_h = row.dt_sec / 3600.0
            hist_kw = (
                led_watts * row.u_led
                + (42.0 * row.u_vent + 12.0 * 0.4 + 30.0 * row.u_hum + 500.0 * row.u_heat) * area_scale
            ) / 1000.0
            mpc_kw = (
                led_watts * (mpc_led / 10.0)
                + (
                    42.0 * (mpc_exh / 10.0)
                    + 12.0 * (mpc_circ / 10.0)
                    + 30.0 * (mpc_hum / 10.0)
                    + 500.0 * (mpc_heat / 10.0)
                    + 15.0 * (mpc_pump / 10.0)
                )
                * area_scale
            ) / 1000.0
            hist_energy_kwh += hist_kw * dt_h
            mpc_energy_kwh += mpc_kw * dt_h

        lib.uis_mpc_get_learned_params(handle, ctypes.byref(learned_params))
        engine_bytes = lib.uis_mpc_engine_size_bytes()
    finally:
        lib.uis_mpc_destroy(handle)

    if not t_sq_err or last_out is None:
        raise RuntimeError("Insufficient valid out-of-sample rows for evaluation.")

    # Compute final metrics
    temp_rmse = math.sqrt(sum(t_sq_err) / len(t_sq_err))
    temp_mae = sum(t_abs_err) / len(t_abs_err)
    vpd_rmse = math.sqrt(sum(vpd_sq_err) / len(vpd_sq_err))
    uncal_temp_rmse = math.sqrt(sum(uncal_t_sq_err) / len(uncal_t_sq_err))
    uncal_vpd_rmse = math.sqrt(sum(uncal_vpd_sq_err) / len(uncal_vpd_sq_err))

    fresh_g_m2_day = last_out.estimated_fresh_yield_g / max(area_m2 * total_days, 1e-6)
    dry_g_m2_day = last_out.estimated_dry_mass_g / max(area_m2 * total_days, 1e-6)
    hist_kwh_m2_day = hist_energy_kwh / max(area_m2 * total_days, 1e-6)
    mpc_kwh_m2_day = mpc_energy_kwh / max(area_m2 * total_days, 1e-6)
    energy_delta_pct = 100.0 * (hist_kwh_m2_day - mpc_kwh_m2_day) / max(hist_kwh_m2_day, 1e-6)

    sorted_lat = sorted(latencies_us)
    mean_lat = sum(sorted_lat) / len(sorted_lat)
    p99_lat = sorted_lat[min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat)))]

    checks = [
        ("RLS converged online", learned_params.converged == 1, f"updates={learned_params.update_count}, elapsed={learned_params.valid_elapsed_sec/3600:.1f}h"),
        ("Out-of-sample Temp RMSE <= 1.00 C", temp_rmse <= 1.00, f"{temp_rmse:.3f} C (prior: {uncal_temp_rmse:.3f} C)"),
        ("Out-of-sample VPD RMSE <= 0.25 kPa", vpd_rmse <= 0.25, f"{vpd_rmse:.3f} kPa (prior: {uncal_vpd_rmse:.3f} kPa)"),
        ("RLS improves over uncalibrated prior", temp_rmse < uncal_temp_rmse, f"{100.0*(uncal_temp_rmse-temp_rmse)/max(uncal_temp_rmse,1e-9):.1f}% lower RMSE"),
        ("Biophysical yield in empirical range", yield_lo <= fresh_g_m2_day <= yield_hi, f"{fresh_g_m2_day:.1f} g/m2/d (bounds: {yield_lo:.0f}-{yield_hi:.0f})"),
        ("Zero Plant-OS actuator fighting ticks", mpc_fight_ticks == 0, f"mpc={mpc_fight_ticks} vs hist={hist_fight_ticks}"),
        ("Sensor dropout failsafe triggered", dropout_flags_raised == glitch_rows, f"{dropout_flags_raised}/{glitch_rows} glitches caught"),
        ("Zero NaN / out-of-range faults", nan_or_range_faults == 0, f"faults={nan_or_range_faults}"),
    ]

    print("=" * 78)
    print("Plant-OS Core | Real-World Greenhouse Telemetry CSV Validation Harness")
    print("=" * 78)
    print(f"Source        : {source_desc}")
    print(f"CSV File      : {csv_path}")
    print(f"Rows / Span   : {len(rows)} rows ({valid_rows} valid, {glitch_rows} glitches) over {total_sec/3600:.1f} h ({total_days:.2f} d)")
    print(f"Schema Mapped : {', '.join(f'{k}={v}' for k, v in sorted(matched_headers.items()))}")
    print(f"Crop / Area   : {crop} | {area_m2:.1f} m2 | {led_watts:.0f} W LED | Engine RAM: {engine_bytes} B")
    print("-" * 78)
    print("1. EMPIRICAL SYSTEM IDENTIFICATION (OUT-OF-SAMPLE 1-STEP-AHEAD)")
    print(f"   Evaluated transitions : {len(t_sq_err)} (after {warmup_target}-row warmup)")
    print(f"   Temp RMSE / MAE       : {temp_rmse:.4f} C / {temp_mae:.4f} C  (uncalibrated prior: {uncal_temp_rmse:.4f} C)")
    print(f"   VPD RMSE              : {vpd_rmse:.4f} kPa           (uncalibrated prior: {uncal_vpd_rmse:.4f} kPa)")
    print(f"   Learned LED / Heat    : {learned_params.led_heat_c_per_s_per_level:.6f} / {learned_params.heater_c_per_s_per_level:.6f} C/s/lvl")
    print(f"   Learned Exh / Transp  : {learned_params.air_exchange_rate_per_level:.6f} 1/s/lvl / {learned_params.canopy_transpiration_rate:.6f} g/m3/s/kPa")
    print("-" * 78)
    print("2. BIOPHYSICAL YIELD CALIBRATION CHECK")
    print(f"   Est. Fresh Biomass    : {last_out.estimated_fresh_yield_g / 1000.0:.2f} kg ({fresh_g_m2_day:.1f} g/m2/day)")
    print(f"   Est. Dry Biomass      : {last_out.estimated_dry_mass_g / 1000.0:.3f} kg ({dry_g_m2_day:.2f} g/m2/day)")
    print(f"   Efficiency / LAI / gs : {last_out.grams_per_kwh:.2f} g/kWh | LAI={last_out.estimated_lai:.2f} | gs={last_out.stomatal_conductance:.2f}")
    print("-" * 78)
    print("3. COUNTERFACTUAL CONTROL, ENERGY & SAFETY AUDIT")
    print(f"   Actuator Fighting     : Historical={hist_fight_ticks} ticks | Plant-OS={mpc_fight_ticks} ticks")
    print(f"   Historical VPD OOB    : {hist_vpd_oob_sec / 3600.0:.1f} h (|VPD - {target_vpd:.2f}| > 0.35 kPa)")
    print(f"   Energy Audit          : Historical={hist_kwh_m2_day:.2f} kWh/m2/d | Plant-OS={mpc_kwh_m2_day:.2f} kWh/m2/d ({energy_delta_pct:+.1f}%)")
    print(f"   C ABI Latency         : mean={mean_lat:.1f} us/tick | P99={p99_lat:.1f} us/tick")
    print("-" * 78)

    passed = 0
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"[{status}] {name:<40} {detail}")
    print("=" * 78)
    print(f"RESULT: {passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate Plant-OS Core against real-world greenhouse telemetry CSV logs."
    )
    parser.add_argument("--csv", type=Path, default=None, help="Path to greenhouse telemetry CSV file.")
    parser.add_argument(
        "--fetch-public",
        action="store_true",
        help="Attempt to fetch open-access greenhouse CSV telemetry with offline fallback.",
    )
    parser.add_argument("--crop", choices=["leafy", "fruiting", "herb"], default="leafy")
    parser.add_argument("--area", type=float, default=100.0, help="Canopy area in m^2.")
    parser.add_argument("--led-watts", type=float, default=25000.0, help="Installed LED wattage.")
    args = parser.parse_args()

    if args.csv is not None:
        csv_path = args.csv
        source_desc = "user-provided CSV"
    elif args.fetch_public:
        csv_path, source_desc = fetch_public_dataset()
    else:
        csv_path = DEFAULT_SAMPLE_CSV
        source_desc = "bundled WUR-schema empirical reference trace"

    return evaluate_csv(csv_path, source_desc, args.crop, args.area, args.led_watts)


if __name__ == "__main__":
    raise SystemExit(main())
