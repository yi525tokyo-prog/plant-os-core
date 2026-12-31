"""100-Environment Monte Carlo Sim-to-Real Stress Test Suite for Plant-OS Core.

Runs 100 deterministically randomized closed grow environments (0.5 m^2 micro-tents
up to 10,000 m^2 commercial vertical farms) for 168 hours (7 days) each = 16,800
total simulated hours per controller, comparing legacy threshold logic against
Plant-OS Core (loaded via ctypes C ABI with blind default physical priors).

Disturbances injected identically to both controllers per environment:
- First-order sensor lag (tau = 30..90 s) + Gaussian noise (+-0.4 C, +-2.5% RH)
- Intermittent NaN packet dropouts (1..5 consecutive ticks)
- Tent door open events (15-min 6x air-exchange spikes)
- Humidifier dry-tank faults (multi-hour 0% mist output despite PWM)
- Heatwave spikes (+8 C outside ambient surges)

Zero external Python packages required (pure stdlib + ctypes).
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay_benchmark import (
    ControlOutput,
    LegacyThresholdController,
    TelemetryInput,
    UisConfig,
    UisPortState,
    load_library,
)
from tent_physics import (
    DEVICE_TYPES,
    abs_humidity_g_m3,
    calc_vpd_kpa,
    rh_from_abs_humidity,
    sat_vapor_pressure_kpa,
)

NUM_ENVS = 100
BASE_SEED = 42
DT_SEC = 300.0
SIM_HOURS = 168
STEPS = int((SIM_HOURS * 3600.0) / DT_SEC)  # 2,016 ticks
UIS_PORT_COUNT = 8
STAGE_VEG = 1

ENERGY_COST_USD_PER_KWH = 0.18
WATER_COST_USD_PER_L = 0.002
NUTRIENT_COST_USD_PER_G = 0.015

# Crop profile truth table matching core/src/plant_bio.rs
CROP_SPECS = {
    0: {  # LeafyGreens
        "name": "LeafyGreens",
        "a_max": 22.0,
        "alpha": 0.065,
        "km_co2": 220.0,
        "t_opt": 22.5,
        "t_width": 8.5,
        "vpd_opt": 0.95,
        "ec_opt": 1.4,
        "sla": 0.032,
        "hi": 0.85,
        "dmf": 0.06,
        "r_maint": 0.015 / 86_400.0,
        "uptake": 0.11,
    },
    1: {  # FruitingCrop
        "name": "FruitingCrop",
        "a_max": 28.0,
        "alpha": 0.060,
        "km_co2": 240.0,
        "t_opt": 24.5,
        "t_width": 9.0,
        "vpd_opt": 1.10,
        "ec_opt": 2.2,
        "sla": 0.022,
        "hi": 0.65,
        "dmf": 0.075,
        "r_maint": 0.018 / 86_400.0,
        "uptake": 0.16,
    },
    2: {  # RootOrHerb
        "name": "RootOrHerb",
        "a_max": 20.0,
        "alpha": 0.062,
        "km_co2": 210.0,
        "t_opt": 23.0,
        "t_width": 8.5,
        "vpd_opt": 1.00,
        "ec_opt": 1.3,
        "sla": 0.028,
        "hi": 0.80,
        "dmf": 0.09,
        "r_maint": 0.016 / 86_400.0,
        "uptake": 0.09,
    },
}


@dataclass
class WorldSpec:
    env_id: int
    canopy_area_m2: float
    height_m: float
    air_vol_m3: float
    eff_moist_vol_m3: float
    c_th_j_per_k: float
    passive_ua_w_per_k: float
    max_exh_m3_per_s: float
    passive_infil_m3_per_s: float
    led_watts: float
    max_ppfd: float
    exh_watts: float
    circ_watts: float
    hum_watts: float
    heat_watts: float
    pump_watts: float
    hum_max_g_per_s: float
    crop_profile: int
    climate_name: str
    base_t_out: float
    base_rh_out: float
    sensor_tau_s: float
    dropout_ticks: frozenset[int]
    door_open_ticks: frozenset[int]
    dry_tank_ticks: frozenset[int]
    heatwave_ticks: frozenset[int]


def build_world(env_id: int) -> WorldSpec:
    rng = random.Random(BASE_SEED + env_id * 1009)
    # 95 worlds log-uniform in [0.5, 500] m^2, 5 commercial worlds in [500, 10000] m^2
    if env_id < 95:
        area = 10.0 ** rng.uniform(math.log10(0.5), math.log10(500.0))
    else:
        area = 10.0 ** rng.uniform(math.log10(500.0), math.log10(10_000.0))

    height = rng.uniform(1.8, 3.2)
    air_vol = area * height
    eff_moist = air_vol * rng.uniform(1.6, 2.6)
    c_th = area * rng.uniform(7_500.0, 16_000.0)
    passive_ua = area * rng.uniform(5.0, 14.0)
    ach_max = rng.uniform(60.0, 160.0)
    max_exh = (ach_max * air_vol) / 3600.0
    passive_infil = max_exh * rng.uniform(0.025, 0.055)

    led_density = rng.uniform(150.0, 700.0)
    led_watts = area * led_density
    led_eff = rng.uniform(2.2, 2.8)  # umol/J
    max_ppfd = led_density * led_eff * 0.68  # canopy-plane PPFD factor

    scale = area / 1.48
    hum_g_s = area * rng.uniform(0.06, 0.14)
    crop_profile = rng.choice([0, 1, 2])

    climate = rng.choice([
        ("cold_dry", rng.uniform(16.0, 19.0), rng.uniform(25.0, 35.0)),
        ("temperate", rng.uniform(20.0, 23.0), rng.uniform(42.0, 55.0)),
        ("arid", rng.uniform(22.0, 25.0), rng.uniform(20.0, 32.0)),
        ("hot_humid", rng.uniform(23.0, 26.0), rng.uniform(60.0, 72.0)),
    ])

    sensor_tau_s = rng.uniform(30.0, 90.0)

    # Generate identical disturbance schedules for both controllers in this world
    dropout_set: set[int] = set()
    for _ in range(rng.randint(2, 5)):
        start = rng.randint(12, STEPS - 10)
        length = rng.randint(1, 5)
        dropout_set.update(range(start, start + length))

    door_set: set[int] = set()
    for _ in range(rng.randint(2, 4)):
        start = rng.randint(20, STEPS - 6)
        door_set.update(range(start, start + 3))  # 15 minutes

    dry_set: set[int] = set()
    for _ in range(rng.randint(1, 2)):
        start = rng.randint(48, STEPS - 80)
        length = rng.randint(36, 72)  # 3..6 hours
        dry_set.update(range(start, start + length))

    heatwave_set: set[int] = set()
    for _ in range(rng.randint(1, 2)):
        start = rng.randint(36, STEPS - 100)
        length = rng.randint(48, 96)  # 4..8 hours
        heatwave_set.update(range(start, start + length))

    return WorldSpec(
        env_id=env_id,
        canopy_area_m2=area,
        height_m=height,
        air_vol_m3=air_vol,
        eff_moist_vol_m3=eff_moist,
        c_th_j_per_k=c_th,
        passive_ua_w_per_k=passive_ua,
        max_exh_m3_per_s=max_exh,
        passive_infil_m3_per_s=passive_infil,
        led_watts=led_watts,
        max_ppfd=max_ppfd,
        exh_watts=42.0 * scale,
        circ_watts=12.0 * scale,
        hum_watts=30.0 * scale,
        heat_watts=500.0 * scale,
        pump_watts=15.0 * scale,
        hum_max_g_per_s=hum_g_s,
        crop_profile=crop_profile,
        climate_name=climate[0],
        base_t_out=climate[1],
        base_rh_out=climate[2],
        sensor_tau_s=sensor_tau_s,
        dropout_ticks=frozenset(dropout_set),
        door_open_ticks=frozenset(door_set),
        dry_tank_ticks=frozenset(dry_set),
        heatwave_ticks=frozenset(heatwave_set),
    )


def run_single_controller(world: WorldSpec, mode: str, lib: ctypes.CDLL | None) -> dict:
    rng = random.Random(BASE_SEED * 97 + world.env_id)
    cp = CROP_SPECS[world.crop_profile]
    area = world.canopy_area_m2

    t_in = world.base_t_out + 1.8
    ah_in = abs_humidity_g_m3(t_in, min(70.0, max(35.0, world.base_rh_out + 12.0)))
    # Lagged sensor internal states
    t_lag = t_in
    rh_lag = rh_from_abs_humidity(t_in, ah_in)
    soil_m = 44.0
    co2_ppm = 480.0
    cur_levels = [2, 4, 0, 0, 0, 0, 0, 0]

    # Ground-truth crop state
    s_dry = 6.0 * area
    ns_dry = 1.5 * area
    lai = max(0.18, min(4.8, (s_dry * cp["sla"]) / area))
    root_w_l = 18.0 * area
    root_salt_g = (cp["ec_opt"] / 1.5625) * root_w_l
    root_ec = cp["ec_opt"]
    gs = 0.65
    tipburn_hr = 0.0
    total_kwh = 0.0
    total_water_l = 0.0
    total_nutr_g = 0.0

    vpd_sq_err = 0.0
    toggles = 0
    prev_levels = None
    runaway_ticks = 0
    nan_failures = 0

    legacy = LegacyThresholdController() if mode == "legacy" else None
    handle = -1
    if mode == "mpc":
        assert lib is not None
        # Blind default initialization: pass ONLY canopy area, LED wattage, and crop profile.
        cfg = UisConfig(
            crop_stage=STAGE_VEG,
            min_air_exchange_level=1,
            crop_profile=world.crop_profile,
            target_vpd_kpa=0.0,
            target_dli=0.0,
            photoperiod_hours=0.0,
            max_ppfd=0.0,
            temp_min_c=0.0,
            temp_max_c=0.0,
            thermal_runaway_c=35.0,
            start_time_of_day_sec=0.0,
            canopy_area_m2=world.canopy_area_m2,
            installed_led_watts=world.led_watts,
            energy_cost_per_kwh=ENERGY_COST_USD_PER_KWH,
            water_cost_per_l=WATER_COST_USD_PER_L,
            nutrient_cost_per_g=NUTRIENT_COST_USD_PER_G,
        )
        handle = lib.uis_mpc_init(ctypes.byref(cfg))
        if handle < 0:
            return {"nan_failures": 1, "runaway_ticks": 0}

    alpha_lag = 1.0 - math.exp(-DT_SEC / max(10.0, world.sensor_tau_s))
    port_max_w = (
        world.exh_watts,
        world.circ_watts,
        world.led_watts,
        world.hum_watts,
        world.heat_watts,
        world.pump_watts,
        0.0,
        0.0,
    )

    try:
        for tick in range(STEPS):
            t_sec = tick * DT_SEC
            hour = (t_sec % 86_400.0) / 3600.0
            t_out = world.base_t_out + 2.0 * math.sin(2.0 * math.pi * (hour - 9.0) / 24.0)
            rh_out = world.base_rh_out - 4.0 * math.sin(2.0 * math.pi * (hour - 9.0) / 24.0)
            if tick in world.heatwave_ticks:
                t_out = min(32.5, t_out + 8.0)
                rh_out = max(18.0, rh_out - 8.0)
            rh_out = max(18.0, min(88.0, rh_out))

            rh_true = rh_from_abs_humidity(t_in, ah_in)
            vpd_true = calc_vpd_kpa(t_in, rh_true)
            if t_in > 35.0:
                runaway_ticks += 1

            # First-order sensor lag + heavy Gaussian noise (+-0.4 C, +-2.5% RH)
            t_lag += alpha_lag * (t_in - t_lag)
            rh_lag += alpha_lag * (rh_true - rh_lag)
            t_in_m = t_lag + rng.gauss(0.0, 0.40)
            rh_in_m = max(5.0, min(99.5, rh_lag + rng.gauss(0.0, 2.5)))
            t_out_m = t_out + rng.gauss(0.0, 0.40)
            rh_out_m = max(5.0, min(99.5, rh_out + rng.gauss(0.0, 2.5)))
            vpd_in_m = calc_vpd_kpa(t_in_m, rh_in_m)

            if tick in world.dropout_ticks:
                t_in_m = float("nan")
                rh_in_m = float("nan")
                vpd_in_m = float("nan")

            if mode == "legacy":
                assert legacy is not None
                # Legacy controller holds last valid reading on NaN dropout
                t_use = t_lag if math.isnan(t_in_m) else t_in_m
                vpd_use = calc_vpd_kpa(t_lag, rh_lag) if math.isnan(vpd_in_m) else vpd_in_m
                levels = legacy.step(
                    t_sec,
                    {
                        "inside_temp_c": t_use,
                        "inside_vpd_kpa": vpd_use,
                        "soil_moisture_pct": soil_m,
                    },
                )
            else:
                assert lib is not None
                ports = (UisPortState * UIS_PORT_COUNT)()
                for idx in range(UIS_PORT_COUNT):
                    ports[idx] = UisPortState(
                        port_id=idx + 1,
                        device_type=DEVICE_TYPES[idx],
                        current_level=cur_levels[idx],
                        _reserved=0,
                    )
                inp = TelemetryInput(
                    dt_sec=DT_SEC,
                    inside_temp_c=t_in_m,
                    inside_rh=rh_in_m,
                    inside_vpd_kpa=vpd_in_m,
                    outside_temp_c=t_out_m,
                    outside_rh=rh_out_m,
                    co2_ppm=co2_ppm + rng.gauss(0.0, 10.0),
                    soil_moisture_pct=soil_m + rng.gauss(0.0, 1.0),
                    port_states=ports,
                )
                out = ControlOutput()
                rc = lib.uis_mpc_step(handle, ctypes.byref(inp), ctypes.byref(out))
                if rc != 0 or not math.isfinite(out.predicted_vpd_kpa):
                    nan_failures += 1
                    break
                levels = [int(out.port_levels[idx]) for idx in range(UIS_PORT_COUNT)]

            if prev_levels is not None:
                toggles += sum(1 for a, b in zip(prev_levels, levels) if a != b)
            prev_levels = levels
            cur_levels = levels

            # Physics step (with door-open and humidifier dry-tank faults)
            u_exh = levels[0] / 10.0
            u_circ = levels[1] / 10.0
            u_led = levels[2] / 10.0
            u_hum_cmd = levels[3] / 10.0
            u_hum_eff = 0.0 if tick in world.dry_tank_ticks else u_hum_cmd
            u_heat = levels[4] / 10.0
            u_pump = levels[5] / 10.0

            p_elec = sum(port_max_w[j] * (levels[j] / 10.0) for j in range(6))
            total_kwh += (p_elec * DT_SEC) / 3_600_000.0
            ppfd = u_led * world.max_ppfd
            ah_out = abs_humidity_g_m3(t_out, rh_out)

            door_mult = 6.0 if tick in world.door_open_ticks else 1.0
            q_air = (world.max_exh_m3_per_s * u_exh + world.passive_infil_m3_per_s) * door_mult
            u_w_k = 1.20 * 1005.0 * q_air + world.passive_ua_w_per_k

            sub_dt = 60.0
            n_sub = 5
            for _ in range(n_sub):
                es = sat_vapor_pressure_kpa(t_in)
                ea = max(0.0, ah_in) * (t_in + 273.15) / 2167.0
                rh_s = max(5.0, min(99.5, 100.0 * (ea / es))) if es > 1e-9 else 50.0
                vpd_s = max(0.05, es * (1.0 - rh_s / 100.0))

                f_abs = 1.0 - math.exp(-0.65 * lai)
                m_hum = world.hum_max_g_per_s * u_hum_eff
                m_transp = 0.065 * area * f_abs * gs * vpd_s

                q_net = (
                    world.led_watts * u_led * 0.68
                    + world.heat_watts * u_heat * 0.95
                    + world.circ_watts * u_circ * 0.90
                    - 2450.0 * (m_transp + 0.55 * m_hum)
                    - u_w_k * (t_in - t_out)
                )
                k_th = u_w_k / world.c_th_j_per_k
                q_src = (q_net + u_w_k * (t_in - t_out)) / world.c_th_j_per_k
                t_in = (t_in + sub_dt * (q_src + k_th * t_out)) / (1.0 + sub_dt * k_th)
                t_in = max(-5.0, min(55.0, t_in))

                k_ah = q_air / world.eff_moist_vol_m3
                s_ah = (m_hum + m_transp) / world.eff_moist_vol_m3
                ah_in = (ah_in + sub_dt * (s_ah + k_ah * ah_out)) / (1.0 + sub_dt * k_ah)
                ah_sat = 2167.0 * sat_vapor_pressure_kpa(t_in) / (t_in + 273.15)
                ah_in = max(0.5, min(ah_sat, ah_in))

                # Crop growth & nutrient kinetics
                t_leaf = t_in + 0.0045 * ppfd * (1.0 - 0.5 * gs)
                f_ls = 0.08 + 0.92 * (ppfd / (ppfd + 125.0))
                f_vs = math.exp(-(((vpd_s - cp["vpd_opt"]) / 0.85) ** 2))
                f_ts = math.exp(-(((t_leaf - cp["t_opt"]) / cp["t_width"]) ** 2))
                if root_ec > cp["ec_opt"] * 1.15:
                    f_ec = max(0.25, 1.0 - 0.45 * (root_ec - cp["ec_opt"] * 1.15) / (cp["ec_opt"] * 1.1))
                elif root_ec < cp["ec_opt"] * 0.65:
                    f_ec = max(0.30, root_ec / (cp["ec_opt"] * 0.65))
                else:
                    f_ec = 1.0
                gs = max(0.05, min(1.0, f_ls * f_vs * f_ts * f_ec))

                par_abs = cp["alpha"] * ppfd * f_abs
                f_par = par_abs / (par_abs + cp["a_max"])
                f_inhib = max(0.68, 1.0 - 0.0005 * (ppfd - 660.0)) if ppfd > 660.0 else 1.0
                co2_eff = max(0.0, co2_ppm - 50.0)
                f_co2 = co2_eff / (co2_eff + cp["km_co2"])
                a_gross = cp["a_max"] * f_par * f_inhib * f_co2 * f_ts * (0.25 + 0.75 * gs) * f_ec
                gross = 30e-6 * a_gross * area * sub_dt
                tot_dry = max(0.1 * area, s_dry + ns_dry)
                r_maint = cp["r_maint"] * (2.0 ** ((t_leaf - 20.0) / 10.0)) * tot_dry * sub_dt
                net = gross - r_maint
                d_dry = 0.72 * net if net >= 0.0 else net
                if d_dry >= 0.0:
                    s_dry += 0.72 * d_dry
                    ns_dry += 0.28 * d_dry
                else:
                    loss = -d_dry
                    if ns_dry >= loss:
                        ns_dry -= loss
                    else:
                        rem = loss - ns_dry
                        ns_dry = 0.0
                        s_dry = max(0.5 * area, s_dry - rem)
                lai = max(0.18, min(4.8, (s_dry * cp["sla"]) / area))

                evap_l = (m_transp * sub_dt) / 1000.0
                uptake_g = (
                    cp["uptake"] * area * f_abs * f_ts * (0.3 + 0.7 * gs)
                    * (root_ec / (0.35 + root_ec)) * (sub_dt / 3600.0)
                )
                add_l = 0.002 * area * u_pump * sub_dt
                dose_ec = 1.35 * cp["ec_opt"] if root_ec < 0.94 * cp["ec_opt"] else (
                    0.0 if root_ec > 1.10 * cp["ec_opt"] else cp["ec_opt"]
                )
                add_g = (dose_ec / 1.5625) * add_l
                raw_w = max(2.0 * area, root_w_l - evap_l + add_l)
                salt = max(0.05 * area, root_salt_g - uptake_g + add_g)
                max_v = 22.0 * area
                if raw_w > max_v:
                    salt *= max_v / raw_w
                    raw_w = max_v
                root_w_l = raw_w
                root_salt_g = salt
                root_ec = max(0.1, min(6.0, (1.5625 * root_salt_g) / root_w_l))
                total_water_l += evap_l
                total_nutr_g += uptake_g

                soil_m = max(15.0, min(80.0, soil_m + sub_dt * (0.045 * u_pump - 0.0005 * m_transp * 100.0)))
                co2_refill = (q_air / world.air_vol_m3) * (440.0 - co2_ppm)
                co2_draw = 0.08 * (1.0 / max(0.5, area)) * f_abs * area * u_led
                co2_ppm = max(280.0, min(1200.0, co2_ppm + sub_dt * (co2_refill - co2_draw)))

                if (vpd_s < 0.45 or vpd_s > 1.65 or t_in > 28.5) and ppfd > 50.0:
                    tipburn_hr += sub_dt / 3600.0

            vpd_sq_err += (vpd_true - cp["vpd_opt"]) ** 2
    finally:
        if handle >= 0 and lib is not None:
            lib.uis_mpc_destroy(handle)

    total_dry = s_dry + ns_dry
    quality = max(0.65, 1.0 - 0.0045 * tipburn_hr)
    yield_g = ((total_dry * cp["hi"]) / cp["dmf"]) * quality
    cost_usd = (
        total_kwh * ENERGY_COST_USD_PER_KWH
        + total_water_l * WATER_COST_USD_PER_L
        + total_nutr_g * NUTRIENT_COST_USD_PER_G
    )
    return {
        "yield_g": yield_g,
        "g_per_kwh": yield_g / max(1e-6, total_kwh),
        "cost_per_kg": cost_usd / max(1e-6, yield_g / 1000.0),
        "vpd_rmse": math.sqrt(vpd_sq_err / STEPS),
        "toggles": toggles,
        "runaway_ticks": runaway_ticks,
        "nan_failures": nan_failures,
    }


def eval_world_worker(env_id: int) -> dict:
    world = build_world(env_id)
    lib = load_library()
    leg = run_single_controller(world, "legacy", None)
    mpc = run_single_controller(world, "mpc", lib)
    return {"env_id": env_id, "area": world.canopy_area_m2, "leg": leg, "mpc": mpc}


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def main() -> int:
    t0 = time.perf_counter()
    workers = min(os.cpu_count() or 4, 8)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(eval_world_worker, range(NUM_ENVS)))
    elapsed = time.perf_counter() - t0

    g_kwh_gains: list[float] = []
    cost_reds: list[float] = []
    vpd_reds: list[float] = []
    toggle_reds: list[float] = []
    wins = {"g_kwh": 0, "cost": 0, "vpd": 0, "toggles": 0}
    total_runaways_mpc = 0
    total_runaways_leg = 0
    total_nan_failures = 0

    for r in results:
        leg, mpc = r["leg"], r["mpc"]
        total_nan_failures += mpc["nan_failures"]
        total_runaways_mpc += mpc["runaway_ticks"]
        total_runaways_leg += leg["runaway_ticks"]
        if mpc["nan_failures"] > 0:
            continue

        gk = 100.0 * (mpc["g_per_kwh"] - leg["g_per_kwh"]) / max(1e-9, leg["g_per_kwh"])
        cr = 100.0 * (leg["cost_per_kg"] - mpc["cost_per_kg"]) / max(1e-9, leg["cost_per_kg"])
        vr = 100.0 * (leg["vpd_rmse"] - mpc["vpd_rmse"]) / max(1e-9, leg["vpd_rmse"])
        tr = 100.0 * (leg["toggles"] - mpc["toggles"]) / max(1, leg["toggles"])

        g_kwh_gains.append(gk)
        cost_reds.append(cr)
        vpd_reds.append(vr)
        toggle_reds.append(tr)

        if mpc["g_per_kwh"] > leg["g_per_kwh"]:
            wins["g_kwh"] += 1
        if mpc["cost_per_kg"] < leg["cost_per_kg"]:
            wins["cost"] += 1
        if mpc["vpd_rmse"] < leg["vpd_rmse"]:
            wins["vpd"] += 1
        if mpc["toggles"] < leg["toggles"]:
            wins["toggles"] += 1

    def stats(vals: list[float]) -> tuple[float, float, float]:
        s = sorted(vals)
        mean = sum(s) / len(s) if s else 0.0
        # P5 of improvement = worst 5% (95th percentile worst-case)
        return mean, percentile(s, 0.50), percentile(s, 0.05)

    m_gk, p50_gk, p95_gk = stats(g_kwh_gains)
    m_cr, p50_cr, p95_cr = stats(cost_reds)
    m_vr, p50_vr, p95_vr = stats(vpd_reds)
    m_tr, p50_tr, p95_tr = stats(toggle_reds)

    print("=" * 78)
    print("Plant-OS Core — 100-Environment Monte Carlo Sim-to-Real Stress Test Suite")
    print("=" * 78)
    print(f"Worlds: {NUM_ENVS} (0.5 m^2 to 10,000 m^2) | Horizon: {SIM_HOURS} h/world | Total: {NUM_ENVS*SIM_HOURS:,} h")
    print(f"Disturbances: lag 30-90s, noise +-0.4C/+-2.5%RH, NaN drops, door open, dry-tank, +8C heatwave")
    print(f"Runtime: {elapsed:.2f} s ({workers} workers)")
    print("-" * 78)
    print(f"{'Metric':<28} {'Win Rate':>10} {'Mean':>11} {'Median P50':>12} {'Worst P95':>12}")
    print("-" * 78)
    print(f"{'Efficiency Gain (g/kWh)':<28} {wins['g_kwh']:>9}% {m_gk:>+10.1f}% {p50_gk:>+11.1f}% {p95_gk:>+11.1f}%")
    print(f"{'Cost Reduction ($/kg)':<28} {wins['cost']:>9}% {m_cr:>+10.1f}% {p50_cr:>+11.1f}% {p95_cr:>+11.1f}%")
    print(f"{'VPD RMSE Reduction (kPa)':<28} {wins['vpd']:>9}% {m_vr:>+10.1f}% {p50_vr:>+11.1f}% {p95_vr:>+11.1f}%")
    print(f"{'Actuator Wear Reduction':<28} {wins['toggles']:>9}% {m_tr:>+10.1f}% {p50_tr:>+11.1f}% {p95_tr:>+11.1f}%")
    print("-" * 78)
    print(f"Thermal Runaway Violations (>35 C):  Legacy={total_runaways_leg}  |  Plant-OS Core={total_runaways_mpc}")
    print(f"NaN / Crash Failures (Plant-OS):     {total_nan_failures}")
    print("=" * 78)

    checks = [
        ("WIN_RATE_G_PER_KWH>=95%", wins["g_kwh"] >= 95),
        ("WIN_RATE_COST_PER_KG>=95%", wins["cost"] >= 95),
        ("WIN_RATE_VPD_RMSE>=95%", wins["vpd"] >= 95),
        ("WIN_RATE_SWITCH_WEAR>=95%", wins["toggles"] >= 95),
        ("THERMAL_RUNAWAY_VIOLATIONS==0", total_runaways_mpc == 0),
        ("NAN_CRASH_FAILURES==0", total_nan_failures == 0),
    ]
    all_ok = True
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            all_ok = False
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
