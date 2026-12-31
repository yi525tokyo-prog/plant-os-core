"""Headless 720-hour (30-day) seed-to-harvest bio-economic replay benchmark
comparing legacy AC Infinity Controller 69 Pro threshold/VPD-trigger logic
against Plant-OS Core (loaded directly via Rust C ABI).

Zero external Python packages required (pure stdlib + ctypes).
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tent_physics import (
    DEVICE_TYPES,
    GrowTentSim,
    TentConfig,
)

UIS_PORT_COUNT = 8
STAGE_VEG = 1
CROP_LEAFY_GREENS = 0
DT_SEC = 300.0
HOURS = 720
STEPS = int((HOURS * 3600.0) / DT_SEC)  # 8,640 ticks
TARGET_VPD = 1.00
TARGET_DLI = 28.0
PHOTOPERIOD_HOURS = 18.0
CANOPY_AREA_M2 = 1.48
ENERGY_COST_USD_PER_KWH = 0.18
WATER_COST_USD_PER_L = 0.002
NUTRIENT_COST_USD_PER_G = 0.015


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
    raise FileNotFoundError("Compiled uis_mpc_core shared library not found. Run `cargo build --release`.")


# ---------------------------------------------------------------------------
# Legacy AC Infinity Controller 69 Pro Threshold / VPD-Trigger Emulator
# ---------------------------------------------------------------------------

class LegacyThresholdController:
    """Typical uncoupled AC Infinity Controller 69 Pro automation rules:
    - GrowLight: fixed 18h schedule at level 6 (540 PPFD)
    - ExhaustFan: independent High-Temp (>26.5 C) and Low-VPD (<0.92 kPa) triggers
    - Humidifier: independent High-VPD (>1.08 kPa) trigger
    - Heater: independent Low-Temp (<21.0 C) trigger
    - CirculationFan: fixed level 5
    """

    def __init__(self) -> None:
        self.exh_lvl = 2
        self.hum_lvl = 0
        self.heat_lvl = 0
        self.pump_on = False

    def step(self, time_sec: float, tel: dict) -> list[int]:
        hour = (time_sec % 86_400.0) / 3600.0
        t_in = tel["inside_temp_c"]
        vpd = tel["inside_vpd_kpa"]
        soil = tel["soil_moisture_pct"]

        led_lvl = 6 if hour < PHOTOPERIOD_HOURS else 0

        # Independent Exhaust Fan trigger (Temp & Low-VPD)
        if t_in > 26.8:
            self.exh_lvl = min(10, 4 + int((t_in - 26.8) * 3.0))
        elif vpd < 0.90:
            self.exh_lvl = min(10, 4 + int((0.90 - vpd) * 18.0))
        elif t_in < 25.4 and vpd > 0.98:
            self.exh_lvl = 1
        else:
            # Typical VPD auto-ramp creates mild overlap with humidifier
            self.exh_lvl = max(1, min(6, int(round(2 + (26.5 - t_in) * -0.5 + (1.0 - vpd) * 6.0))))

        # Independent Humidifier trigger (uncoupled from exhaust fan!)
        if vpd > 1.08:
            self.hum_lvl = min(10, max(2, int(round((vpd - 1.00) * 14.0))))
        elif vpd < 0.96:
            self.hum_lvl = 0

        # Independent Heater trigger
        if t_in < 20.8:
            self.heat_lvl = min(10, max(3, int(round((21.5 - t_in) * 3.0))))
        elif t_in > 22.0:
            self.heat_lvl = 0

        if soil < 35.0:
            self.pump_on = True
        elif soil > 50.0:
            self.pump_on = False

        return [
            self.exh_lvl,
            5,
            led_lvl,
            self.hum_lvl,
            self.heat_lvl,
            5 if self.pump_on else 0,
            0,
            0,
        ]


def run_simulation(mode: str, lib: ctypes.CDLL | None = None) -> dict:
    sim = GrowTentSim(TentConfig(seed=42))
    legacy = LegacyThresholdController() if mode == "legacy" else None

    handle = -1
    if mode == "mpc":
        assert lib is not None
        cfg = UisConfig(
            crop_stage=STAGE_VEG,
            min_air_exchange_level=1,
            crop_profile=CROP_LEAFY_GREENS,
            target_vpd_kpa=TARGET_VPD,
            target_dli=TARGET_DLI,
            photoperiod_hours=PHOTOPERIOD_HOURS,
            max_ppfd=900.0,
            temp_min_c=21.0,
            temp_max_c=27.5,
            thermal_runaway_c=35.0,
            start_time_of_day_sec=0.0,
            canopy_area_m2=CANOPY_AREA_M2,
            installed_led_watts=500.0,
            energy_cost_per_kwh=ENERGY_COST_USD_PER_KWH,
            water_cost_per_l=WATER_COST_USD_PER_L,
            nutrient_cost_per_g=NUTRIENT_COST_USD_PER_G,
        )
        handle = lib.uis_mpc_init(ctypes.byref(cfg))
        if handle < 0:
            raise RuntimeError("uis_mpc_init failed")

    vpd_sq_err = 0.0
    total_kwh = 0.0
    toggles = 0
    fighting_steps = 0
    critical_faults = 0
    max_temp_c = -100.0
    prev_levels = None
    daily_dlis: list[float] = []
    cur_dli = 0.0
    step_latencies_us: list[float] = []
    last_out: ControlOutput | None = None

    try:
        for i in range(STEPS):
            tel = sim.read_telemetry()
            t_in_true = tel["true_temp_c"]
            vpd_true = tel["true_vpd_kpa"]
            ah_in = tel["true_ah_in"]
            ah_out = tel["true_ah_out"]
            max_temp_c = max(max_temp_c, t_in_true)

            if mode == "legacy":
                assert legacy is not None
                levels = legacy.step(sim.time_sec, tel)
            else:
                assert lib is not None
                ports = (UisPortState * UIS_PORT_COUNT)()
                for idx in range(UIS_PORT_COUNT):
                    ports[idx] = UisPortState(
                        port_id=idx + 1,
                        device_type=DEVICE_TYPES[idx],
                        current_level=tel["port_levels"][idx],
                        _reserved=0,
                    )
                inp = TelemetryInput(
                    dt_sec=DT_SEC,
                    inside_temp_c=tel["inside_temp_c"],
                    inside_rh=tel["inside_rh"],
                    inside_vpd_kpa=tel["inside_vpd_kpa"],
                    outside_temp_c=tel["outside_temp_c"],
                    outside_rh=tel["outside_rh"],
                    co2_ppm=tel["co2_ppm"],
                    soil_moisture_pct=tel["soil_moisture_pct"],
                    port_states=ports,
                )
                out = ControlOutput()
                t0 = time.perf_counter_ns()
                rc = lib.uis_mpc_step(handle, ctypes.byref(inp), ctypes.byref(out))
                step_latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
                if rc != 0:
                    raise RuntimeError(f"uis_mpc_step failed with code {rc}")
                if out.fault_flags != 0:
                    critical_faults += 1
                last_out = out
                levels = [int(out.port_levels[idx]) for idx in range(UIS_PORT_COUNT)]

            if prev_levels is not None:
                toggles += sum(1 for a, b in zip(prev_levels, levels) if a != b)
            prev_levels = levels

            # Fighting: exhaust above floor while humidifier actively runs in drier outside air,
            # or exhaust above floor while heater runs in cooler outside air.
            if (levels[0] > 1 and levels[3] > 0 and ah_out < ah_in) or (
                levels[0] > 1 and levels[4] > 0 and tel["outside_temp_c"] < t_in_true
            ):
                fighting_steps += 1

            phys = sim.step(levels, DT_SEC)
            total_kwh += phys["energy_kwh"]
            cur_dli += phys["dli_delta"]
            vpd_sq_err += (vpd_true - TARGET_VPD) ** 2

            if (i + 1) % int(86_400.0 / DT_SEC) == 0:
                daily_dlis.append(cur_dli)
                cur_dli = 0.0

        learned = None
        if mode == "mpc":
            assert lib is not None
            p = LearnedParams()
            if lib.uis_mpc_get_learned_params(handle, ctypes.byref(p)) == 0:
                learned = p
    finally:
        if handle >= 0 and lib is not None:
            lib.uis_mpc_destroy(handle)

    dli_mean = sum(daily_dlis) / len(daily_dlis) if daily_dlis else 0.0
    dli_mae = sum(abs(x - TARGET_DLI) for x in daily_dlis) / len(daily_dlis) if daily_dlis else 0.0
    vpd_rmse = math.sqrt(vpd_sq_err / STEPS)
    avg_lat_us = sum(step_latencies_us) / len(step_latencies_us) if step_latencies_us else 0.0

    yield_g = sim.marketable_yield_g()
    water_l = max(1e-6, sim.total_water_l)
    nutr_g = sim.total_nutrient_g
    total_cost_usd = (
        total_kwh * ENERGY_COST_USD_PER_KWH
        + water_l * WATER_COST_USD_PER_L
        + nutr_g * NUTRIENT_COST_USD_PER_G
    )
    grams_per_kwh = yield_g / max(1e-6, total_kwh)
    grams_per_l = yield_g / water_l
    cost_per_kg = total_cost_usd / max(1e-6, yield_g / 1000.0)

    return {
        "vpd_rmse": vpd_rmse,
        "total_kwh": total_kwh,
        "water_l": water_l,
        "nutrient_g": nutr_g,
        "yield_g": yield_g,
        "grams_per_kwh": grams_per_kwh,
        "grams_per_l": grams_per_l,
        "cost_per_kg": cost_per_kg,
        "tipburn_hours": sim.tipburn_stress_hours,
        "true_lai": sim.true_lai,
        "true_root_ec_ms": sim.true_root_ec_ms,
        "toggles": toggles,
        "fighting_steps": fighting_steps,
        "fighting_hours": fighting_steps * DT_SEC / 3600.0,
        "dli_mean": dli_mean,
        "dli_mae": dli_mae,
        "max_temp_c": max_temp_c,
        "critical_faults": critical_faults,
        "avg_latency_us": avg_lat_us,
        "learned": learned,
        "last_out": last_out,
    }


def main() -> int:
    lib = load_library()
    engine_bytes = int(lib.uis_mpc_engine_size_bytes())

    leg = run_simulation("legacy")
    mpc = run_simulation("mpc", lib)

    toggle_reduction_pct = (
        100.0 * (leg["toggles"] - mpc["toggles"]) / leg["toggles"] if leg["toggles"] > 0 else 0.0
    )
    kwh_saved = leg["total_kwh"] - mpc["total_kwh"]
    energy_saved_pct = 100.0 * kwh_saved / leg["total_kwh"] if leg["total_kwh"] > 0 else 0.0
    fight_reduction_pct = (
        100.0 * (leg["fighting_steps"] - mpc["fighting_steps"]) / leg["fighting_steps"]
        if leg["fighting_steps"] > 0
        else 100.0
    )
    g_kwh_gain_pct = 100.0 * (mpc["grams_per_kwh"] - leg["grams_per_kwh"]) / max(1e-6, leg["grams_per_kwh"])
    cost_red_pct = 100.0 * (leg["cost_per_kg"] - mpc["cost_per_kg"]) / max(1e-6, leg["cost_per_kg"])

    p = mpc["learned"]
    lo = mpc["last_out"]
    assert p is not None and lo is not None

    print("=" * 74)
    print("Plant-OS Core — 720-Hour (30-Day) Seed-to-Harvest Bio-Economic Scorecard")
    print("=" * 74)
    print(f"{'Metric':<36} {'Legacy 69 Pro':>17} {'Plant-OS Core':>17}")
    print("-" * 74)
    print(f"{'Marketable Fresh Yield (g)':<36} {leg['yield_g']:>17.1f} {mpc['yield_g']:>17.1f}")
    print(f"{'Resource Eff: Grams / kWh':<36} {leg['grams_per_kwh']:>17.2f} {mpc['grams_per_kwh']:>17.2f}")
    print(f"{'Resource Eff: Grams / L Water':<36} {leg['grams_per_l']:>17.1f} {mpc['grams_per_l']:>17.1f}")
    print(f"{'Production Cost (USD / kg)':<36} {leg['cost_per_kg']:>17.2f} {mpc['cost_per_kg']:>17.2f}")
    print(f"{'Total Energy Consumed (kWh)':<36} {leg['total_kwh']:>17.2f} {mpc['total_kwh']:>17.2f}")
    print(f"{'Total Water Evap (L)':<36} {leg['water_l']:>17.2f} {mpc['water_l']:>17.2f}")
    print(f"{'Total Nutrient Uptake (g)':<36} {leg['nutrient_g']:>17.2f} {mpc['nutrient_g']:>17.2f}")
    print(f"{'Tipburn / VPD Stress Hours':<36} {leg['tipburn_hours']:>17.2f} {mpc['tipburn_hours']:>17.2f}")
    print(f"{'VPD RMSE (kPa, target 1.00)':<36} {leg['vpd_rmse']:>17.4f} {mpc['vpd_rmse']:>17.4f}")
    print(f"{'DLI Mean (mol/m^2/day, tgt 28.0)':<36} {leg['dli_mean']:>17.2f} {mpc['dli_mean']:>17.2f}")
    print(f"{'Actuator Level Changes (30d)':<36} {leg['toggles']:>17d} {mpc['toggles']:>17d}")
    print(f"{'Actuator Fighting Hours (30d)':<36} {leg['fighting_hours']:>17.2f} {mpc['fighting_hours']:>17.2f}")
    print(f"{'Critical Fault Ticks':<36} {leg['critical_faults']:>17d} {mpc['critical_faults']:>17d}")
    print("-" * 74)
    print(f"Grams / kWh Gain:             {g_kwh_gain_pct:+.1f}%")
    print(f"Cost / kg Reduction:          {cost_red_pct:+.1f}%")
    print(f"Toggle Count Reduction:       {toggle_reduction_pct:+.1f}%")
    print(f"Actuator Fighting Reduction:  {fight_reduction_pct:+.1f}%")
    print(f"Energy Saved:                 {kwh_saved:.2f} kWh ({energy_saved_pct:+.1f}%)")
    print(f"Mean Step Latency (C ABI):    {mpc['avg_latency_us']:.1f} us/tick")
    print(f"Engine RAM Footprint:         {engine_bytes} bytes")
    print("-" * 74)
    print("Soft-Sensed vs Ground-Truth Final Crop State:")
    print(f"  Fresh Yield (est / true):   {lo.estimated_fresh_yield_g:.1f} g / {mpc['yield_g']:.1f} g")
    print(f"  LAI (est / true):           {lo.estimated_lai:.2f} / {mpc['true_lai']:.2f}")
    print(f"  Root EC (est / true):       {lo.estimated_root_ec_ms:.2f} / {mpc['true_root_ec_ms']:.2f} mS/cm")
    print(f"  Stomatal Conductance (gs):  {lo.stomatal_conductance:.3f}")
    print(f"  RLS Sys-ID Converged:       {bool(p.converged)} ({p.update_count} updates)")
    print("=" * 74)

    checks = [
        ("GRAMS_PER_KWH_IMPROVEMENT", mpc["grams_per_kwh"] >= 1.20 * leg["grams_per_kwh"]),
        ("COST_PER_KG_REDUCTION", mpc["cost_per_kg"] <= 0.85 * leg["cost_per_kg"]),
        ("GRAMS_PER_LITER_IMPROVEMENT", mpc["grams_per_l"] >= leg["grams_per_l"]),
        ("VPD_RMSE", mpc["vpd_rmse"] <= 0.12 and mpc["vpd_rmse"] < leg["vpd_rmse"]),
        ("TOGGLE_REDUCTION", toggle_reduction_pct >= 35.0),
        ("ANTI_FIGHTING", mpc["fighting_steps"] < leg["fighting_steps"]),
        ("SYS_ID_CONVERGENCE", bool(p.converged)),
        ("ZERO_CRITICAL_FAULTS", mpc["critical_faults"] == 0),
    ]

    all_ok = True
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            all_ok = False
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
