"""Coupled psychrometric and thermodynamic closed-tent simulator.

Models an indoor 4x4x6.5 ft grow tent wired to an AC Infinity Controller 69 Pro
(8 UIS ports, integer PWM levels 0..=10). Pure Python standard library only.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

# UIS Device type constants matching core/include/uis_mpc.h
DEVICE_NONE = 0
DEVICE_EXHAUST_FAN = 1
DEVICE_CIRCULATION_FAN = 2
DEVICE_GROW_LIGHT = 3
DEVICE_HUMIDIFIER = 4
DEVICE_HEATER = 5
DEVICE_WATER_PUMP = 6

DEVICE_TYPES = (
    DEVICE_EXHAUST_FAN,
    DEVICE_CIRCULATION_FAN,
    DEVICE_GROW_LIGHT,
    DEVICE_HUMIDIFIER,
    DEVICE_HEATER,
    DEVICE_WATER_PUMP,
    DEVICE_NONE,
    DEVICE_NONE,
)

# Max electrical power draw per port (Watts) at PWM level 10
PORT_MAX_WATTS = (
    42.0,   # Port 1: ExhaustFan (CLOUDLINE T6, 200 CFM effective ducted)
    12.0,   # Port 2: CirculationFan (CLOUDRAY S6)
    500.0,  # Port 3: GrowLight (IONFRAME EVO6, 900 umol/m^2/s)
    30.0,   # Port 4: Humidifier (CLOUDFORGE T3, 0.50 L/hr max mist)
    500.0,  # Port 5: Heater (THERMOFORGE T3)
    15.0,   # Port 6: WaterPump
    0.0,    # Port 7: Empty
    0.0,    # Port 8: Empty
)


def sat_vapor_pressure_kpa(temp_c: float) -> float:
    t = max(-30.0, min(70.0, temp_c))
    return 0.61078 * math.exp((17.27 * t) / (t + 237.3))


def calc_vpd_kpa(temp_c: float, rh_pct: float) -> float:
    rh = max(0.0, min(100.0, rh_pct))
    return max(0.0, sat_vapor_pressure_kpa(temp_c) * (1.0 - rh / 100.0))


def abs_humidity_g_m3(temp_c: float, rh_pct: float) -> float:
    t = max(-30.0, min(70.0, temp_c))
    rh = max(0.0, min(100.0, rh_pct))
    ea = sat_vapor_pressure_kpa(t) * (rh / 100.0)
    return 2167.0 * ea / (t + 273.15)


def rh_from_abs_humidity(temp_c: float, ah_g_m3: float) -> float:
    t = max(-30.0, min(70.0, temp_c))
    ea = max(0.0, ah_g_m3) * (t + 273.15) / 2167.0
    es = sat_vapor_pressure_kpa(t)
    if es <= 1e-9:
        return 50.0
    return max(5.0, min(99.5, 100.0 * (ea / es)))


@dataclass
class TentConfig:
    air_volume_m3: float = 2.95
    eff_moisture_vol_m3: float = 6.0
    thermal_capacitance_j_per_k: float = 15_000.0
    max_exhaust_m3_per_s: float = 0.0944  # ~200 CFM ducted
    passive_ua_w_per_k: float = 11.5
    passive_infil_m3_per_s: float = 0.0038
    led_sensible_frac: float = 0.68
    heater_sensible_frac: float = 0.95
    circ_fan_heat_frac: float = 0.90
    max_ppfd: float = 900.0
    humidifier_max_g_per_s: float = 0.135  # ~0.486 L/hr
    latent_heat_j_per_g: float = 2450.0
    air_density_kg_m3: float = 1.20
    air_cp_j_kg_k: float = 1005.0
    seed: int = 42
    canopy_area_m2: float = 1.48


class GrowTentSim:
    """Closed-tent thermodynamic, psychrometric, and ground-truth crop simulator."""

    def __init__(self, config: TentConfig | None = None) -> None:
        self.cfg = config or TentConfig()
        self.rng = random.Random(self.cfg.seed)
        self.time_sec = 0.0
        self.temp_in = 22.8
        self.ah_in = abs_humidity_g_m3(22.8, 56.0)
        self.soil_moisture_pct = 44.0
        self.co2_ppm = 520.0
        self.current_levels = [2, 4, 0, 0, 0, 0, 0, 0]

        # Independent ground-truth crop physiology (seed-to-harvest leafy greens)
        area = self.cfg.canopy_area_m2
        self.true_struct_dry_g = 6.0 * area
        self.true_non_struct_dry_g = 1.5 * area
        self.true_lai = max(0.18, min(4.8, (self.true_struct_dry_g * 0.032) / area))
        self.true_root_water_l = 18.0 * area
        self.true_root_salt_g = (1.40 / 1.5625) * self.true_root_water_l
        self.true_root_ec_ms = 1.40
        self.true_gs = 0.65
        self.total_water_l = 0.0
        self.total_nutrient_g = 0.0
        self.tipburn_stress_hours = 0.0

    def outside_env(self, time_sec: float | None = None) -> tuple[float, float]:
        t = self.time_sec if time_sec is None else time_sec
        day = t / 86_400.0
        hour = (t % 86_400.0) / 3600.0

        # Base diurnal room cycle (cool night, warm afternoon)
        t_out = 21.2 + 2.2 * math.sin(2.0 * math.pi * (hour - 9.0) / 24.0)
        rh_out = 46.0 - 5.5 * math.sin(2.0 * math.pi * (hour - 9.0) / 24.0)

        # Realistic warm spells (days 8..10, 21..23)
        if 8.0 <= day < 10.5 or 21.0 <= day < 23.0:
            t_out += 3.2
            rh_out -= 4.0

        # Realistic dry winter-like spell (days 14..16.5)
        if 14.0 <= day < 16.5:
            t_out -= 2.2
            rh_out -= 11.0

        # Subtle humid spell (days 26..27.5)
        if 26.0 <= day < 27.5:
            rh_out += 12.0

        return t_out, max(22.0, min(80.0, rh_out))

    def read_telemetry(self) -> dict:
        t_out, rh_out = self.outside_env()
        rh_in = rh_from_abs_humidity(self.temp_in, self.ah_in)

        # Realistic sensor noise
        t_in_m = self.temp_in + self.rng.gauss(0.0, 0.06)
        rh_in_m = max(5.0, min(99.5, rh_in + self.rng.gauss(0.0, 0.25)))
        t_out_m = t_out + self.rng.gauss(0.0, 0.06)
        rh_out_m = max(5.0, min(99.5, rh_out + self.rng.gauss(0.0, 0.25)))
        vpd_in_m = calc_vpd_kpa(t_in_m, rh_in_m)

        return {
            "inside_temp_c": t_in_m,
            "inside_rh": rh_in_m,
            "inside_vpd_kpa": vpd_in_m,
            "outside_temp_c": t_out_m,
            "outside_rh": rh_out_m,
            "co2_ppm": self.co2_ppm + self.rng.gauss(0.0, 5.0),
            "soil_moisture_pct": self.soil_moisture_pct + self.rng.gauss(0.0, 0.3),
            "true_vpd_kpa": calc_vpd_kpa(self.temp_in, rh_in),
            "true_temp_c": self.temp_in,
            "true_rh": rh_in,
            "true_ah_in": self.ah_in,
            "true_ah_out": abs_humidity_g_m3(t_out, rh_out),
            "true_lai": self.true_lai,
            "true_root_ec_ms": self.true_root_ec_ms,
            "port_levels": list(self.current_levels),
        }

    def marketable_yield_g(self) -> float:
        total_dry = self.true_struct_dry_g + self.true_non_struct_dry_g
        gross_fresh = (total_dry * 0.85) / 0.06
        # Prolonged VPD/heat violations induce bolting and calcium tipburn, degrading marketable yield.
        quality = max(0.65, 1.0 - 0.0045 * self.tipburn_stress_hours)
        return gross_fresh * quality

    def step(self, port_levels: list[int], dt_sec: float = 300.0) -> dict:
        """Advance tent physics over `dt_sec` with fixed sub-stepping."""
        levels = [max(0, min(10, int(lv))) for lv in port_levels]
        self.current_levels = levels

        u_exh = levels[0] / 10.0
        u_circ = levels[1] / 10.0
        u_led = levels[2] / 10.0
        u_hum = levels[3] / 10.0
        u_heat = levels[4] / 10.0
        u_pump = levels[5] / 10.0

        cfg = self.cfg
        sub_dt = 10.0
        n_sub = max(1, int(round(dt_sec / sub_dt)))
        h = dt_sec / n_sub

        # Canopy growth multiplier over 30-day Veg window (0.65 -> 1.35)
        day = self.time_sec / 86_400.0
        canopy_mult = 0.65 + 0.70 / (1.0 + math.exp(-0.18 * (day - 15.0)))

        # Electrical power (Watts)
        p_elec = sum(PORT_MAX_WATTS[i] * (levels[i] / 10.0) for i in range(8))
        energy_kwh = (p_elec * dt_sec) / 3_600_000.0
        ppfd = u_led * cfg.max_ppfd
        dli_delta = (ppfd * dt_sec) / 1_000_000.0

        for _ in range(n_sub):
            t_out, rh_out = self.outside_env(self.time_sec)
            ah_out = abs_humidity_g_m3(t_out, rh_out)

            rh_in = rh_from_abs_humidity(self.temp_in, self.ah_in)
            vpd = max(0.05, calc_vpd_kpa(self.temp_in, rh_in))

            # Moisture sources (g/s)
            m_hum = cfg.humidifier_max_g_per_s * u_hum
            m_transp = 0.032 * canopy_mult * (0.25 + 0.75 * u_led) * vpd

            # Air exchange flow (m^3/s)
            q_air = cfg.max_exhaust_m3_per_s * u_exh + cfg.passive_infil_m3_per_s
            u_exh_w_k = cfg.air_density_kg_m3 * cfg.air_cp_j_kg_k * q_air + cfg.passive_ua_w_per_k

            # Sensible heat (W) minus evaporative latent cooling from transpiration & misting
            q_led = PORT_MAX_WATTS[2] * u_led * cfg.led_sensible_frac
            q_heat = PORT_MAX_WATTS[4] * u_heat * cfg.heater_sensible_frac
            q_circ = PORT_MAX_WATTS[1] * u_circ * cfg.circ_fan_heat_frac
            q_latent = cfg.latent_heat_j_per_g * (m_transp + 0.55 * m_hum)

            q_net = q_led + q_heat + q_circ - q_latent - u_exh_w_k * (self.temp_in - t_out)
            self.temp_in += h * (q_net / cfg.thermal_capacitance_j_per_k)
            self.temp_in = max(-5.0, min(55.0, self.temp_in))

            # Moisture balance (g/m^3/s) in effective buffered volume
            m_exh = q_air * (self.ah_in - ah_out)
            d_ah = (m_hum + m_transp - m_exh) / cfg.eff_moisture_vol_m3
            self.ah_in += h * d_ah

            ah_sat = 2167.0 * sat_vapor_pressure_kpa(self.temp_in) / (self.temp_in + 273.15)
            self.ah_in = max(0.5, min(ah_sat, self.ah_in))

            # Soil moisture & CO2 gentle dynamics
            self.soil_moisture_pct += h * (0.045 * u_pump - 0.0005 * m_transp * 100.0)
            self.soil_moisture_pct = max(15.0, min(80.0, self.soil_moisture_pct))

            co2_draw = 0.09 * canopy_mult * u_led
            co2_refill = (q_air / cfg.air_volume_m3) * (430.0 - self.co2_ppm)
            self.co2_ppm = max(280.0, min(1200.0, self.co2_ppm + h * (co2_refill - co2_draw)))

            # Independent ground-truth crop growth, root kinetics & tipburn stress
            area = cfg.canopy_area_m2
            t_leaf = self.temp_in + 0.0048 * ppfd * (1.0 - 0.48 * self.true_gs)
            f_light_s = 0.08 + 0.92 * (ppfd / (ppfd + 125.0))
            f_vpd_s = math.exp(-(((vpd - 0.95) / 0.82) ** 2))
            f_temp_s = math.exp(-(((t_leaf - 22.5) / 8.5) ** 2))
            if self.true_root_ec_ms > 1.65:
                f_ec = max(0.25, 1.0 - 0.42 * (self.true_root_ec_ms - 1.65) / 1.5)
            elif self.true_root_ec_ms < 0.90:
                f_ec = max(0.30, self.true_root_ec_ms / 0.90)
            else:
                f_ec = 1.0
            f_soil = 1.0 if self.soil_moisture_pct >= 30.0 else max(0.25, self.soil_moisture_pct / 30.0)
            self.true_gs = max(0.05, min(1.0, f_light_s * f_vpd_s * f_temp_s * f_ec * f_soil))

            f_abs = 1.0 - math.exp(-0.65 * self.true_lai)
            par_abs = 0.064 * ppfd * f_abs
            f_par = par_abs / (par_abs + 22.5)
            f_inhib = max(0.68, 1.0 - 0.0005 * (ppfd - 660.0)) if ppfd > 660.0 else 1.0
            co2_eff = max(0.0, self.co2_ppm - 50.0)
            f_co2 = co2_eff / (co2_eff + 225.0)
            a_gross = 22.5 * f_par * f_inhib * f_co2 * f_temp_s * (0.25 + 0.75 * self.true_gs) * f_ec
            gross_ch2o = 30e-6 * a_gross * area * h

            total_dry = max(0.1 * area, self.true_struct_dry_g + self.true_non_struct_dry_g)
            r_maint = (0.015 / 86_400.0) * (2.0 ** ((t_leaf - 20.0) / 10.0)) * total_dry * h
            net_ch2o = gross_ch2o - r_maint
            d_dry = 0.72 * net_ch2o if net_ch2o >= 0.0 else net_ch2o
            if d_dry >= 0.0:
                self.true_struct_dry_g += 0.72 * d_dry
                self.true_non_struct_dry_g += 0.28 * d_dry
            else:
                loss = -d_dry
                if self.true_non_struct_dry_g >= loss:
                    self.true_non_struct_dry_g -= loss
                else:
                    rem = loss - self.true_non_struct_dry_g
                    self.true_non_struct_dry_g = 0.0
                    self.true_struct_dry_g = max(0.5 * area, self.true_struct_dry_g - rem)
            self.true_lai = max(0.18, min(4.8, (self.true_struct_dry_g * 0.032) / area))

            # Water & nutrient balance (mass-conserving overflow drain + pure-water flush)
            evap_l = (0.065 * area * f_abs * self.true_gs * vpd * h) / 1000.0
            uptake_g = (
                0.11
                * area
                * f_abs
                * f_temp_s
                * (0.3 + 0.7 * self.true_gs)
                * (self.true_root_ec_ms / (0.35 + self.true_root_ec_ms))
                * (h / 3600.0)
            )
            add_l = 0.002 * area * u_pump * h
            dose_ec = 1.89 if self.true_root_ec_ms < 1.32 else (0.0 if self.true_root_ec_ms > 1.54 else 1.40)
            add_g = (dose_ec / 1.5625) * add_l
            raw_water_l = max(2.0 * area, self.true_root_water_l - evap_l + add_l)
            salt_g = max(0.05 * area, self.true_root_salt_g - uptake_g + add_g)
            max_vol_l = 22.0 * area
            if raw_water_l > max_vol_l:
                salt_g *= max_vol_l / raw_water_l
                raw_water_l = max_vol_l
            self.true_root_water_l = raw_water_l
            self.true_root_salt_g = salt_g
            self.true_root_ec_ms = max(0.1, min(6.0, (1.5625 * self.true_root_salt_g) / self.true_root_water_l))
            self.total_water_l += evap_l
            self.total_nutrient_g += uptake_g

            if (vpd < 0.45 or vpd > 1.65 or self.temp_in > 28.5) and ppfd > 50.0:
                self.tipburn_stress_hours += h / 3600.0

            self.time_sec += h

        return {
            "energy_kwh": energy_kwh,
            "power_w": p_elec,
            "dli_delta": dli_delta,
        }
