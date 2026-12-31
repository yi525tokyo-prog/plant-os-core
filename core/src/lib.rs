// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-PlantOS-Commercial
//! Plant-OS Core: Biophysical crop growth, thermodynamic, and bio-economic
//! Model Predictive Control engine (upgraded from UIS-MPC-Core).
//!
//! - Zero external dependencies.
//! - `#![no_std]` compatible (disable default `std` feature).
//! - Zero heap allocations in the C ABI path (static fixed-size instance pool).

#![cfg_attr(not(feature = "std"), no_std)]

pub mod math;
pub mod mpc;
pub mod plant_bio;
pub mod sys_id;

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

use math::{abs_humidity_g_m3, calc_vpd_kpa, clamp, max_f64};
use mpc::{
    MpcController, MpcSettings, StageDefaults, DEVICE_CIRCULATION_FAN, DEVICE_EXHAUST_FAN,
    DEVICE_GROW_LIGHT, DEVICE_HEATER, DEVICE_HUMIDIFIER, DEVICE_WATER_PUMP, STAGE_VEG,
    UIS_PORT_COUNT,
};
use plant_bio::{CropParams, PlantBioState, CROP_LEAFY_GREENS};
use sys_id::SysIdState;

pub const FAULT_NONE: u32 = 0;
pub const FAULT_THERMAL_RUNAWAY: u32 = 1 << 0;
pub const FAULT_SENSOR_DROPOUT: u32 = 1 << 1;
pub const FAULT_SENSOR_LOSS_FAILSAFE: u32 = 1 << 2;

const MAX_INSTANCES: usize = 16;
const DROPOUT_FAILSAFE_STEPS: u32 = 6;
const DEFAULT_MAX_PPFD: f64 = 900.0;
const DEFAULT_THERMAL_RUNAWAY_C: f64 = 35.0;
const DEFAULT_CANOPY_AREA_M2: f64 = 1.48;
const DEFAULT_LED_WATTS: f64 = 500.0;
const DEFAULT_ENERGY_COST_PER_KWH: f64 = 0.18;
const DEFAULT_WATER_COST_PER_L: f64 = 0.002;
const DEFAULT_NUTRIENT_COST_PER_G: f64 = 0.015;

/// Single UIS port state matching AC Infinity Controller 69 Pro (`port_id: 1..=8`, `current_level: 0..=10`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct UisPortState {
    pub port_id: u8,
    pub device_type: u8,
    pub current_level: u8,
    pub _reserved: u8,
}

/// Rust-native typed telemetry mirroring the exact UIS Controller 69 Pro model.
#[derive(Clone, Copy, Debug)]
pub struct Telemetry {
    pub dt_sec: f64,
    pub inside_temp_c: f64,
    pub inside_rh: f64,
    pub inside_vpd_kpa: f64,
    pub outside_temp_c: f64,
    pub outside_rh: f64,
    pub co2_ppm: Option<f64>,
    pub soil_moisture_pct: Option<f64>,
    pub port_states: [UisPortState; UIS_PORT_COUNT],
}

/// C ABI configuration structure passed to `uis_mpc_init`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UisConfig {
    pub crop_stage: u8,
    pub min_air_exchange_level: u8,
    pub crop_profile: u8,
    pub _reserved: [u8; 5],
    pub target_vpd_kpa: f64,
    pub target_dli: f64,
    pub photoperiod_hours: f64,
    pub max_ppfd: f64,
    pub temp_min_c: f64,
    pub temp_max_c: f64,
    pub thermal_runaway_c: f64,
    pub start_time_of_day_sec: f64,
    pub canopy_area_m2: f64,
    pub installed_led_watts: f64,
    pub energy_cost_per_kwh: f64,
    pub water_cost_per_l: f64,
    pub nutrient_cost_per_g: f64,
}

impl Default for UisConfig {
    fn default() -> Self {
        let d = StageDefaults::for_stage(STAGE_VEG);
        Self {
            crop_stage: STAGE_VEG,
            min_air_exchange_level: 1,
            crop_profile: CROP_LEAFY_GREENS,
            _reserved: [0; 5],
            target_vpd_kpa: d.target_vpd_kpa,
            target_dli: d.target_dli,
            photoperiod_hours: d.photoperiod_hours,
            max_ppfd: DEFAULT_MAX_PPFD,
            temp_min_c: d.temp_min_c,
            temp_max_c: d.temp_max_c,
            thermal_runaway_c: DEFAULT_THERMAL_RUNAWAY_C,
            start_time_of_day_sec: 0.0,
            canopy_area_m2: DEFAULT_CANOPY_AREA_M2,
            installed_led_watts: DEFAULT_LED_WATTS,
            energy_cost_per_kwh: DEFAULT_ENERGY_COST_PER_KWH,
            water_cost_per_l: DEFAULT_WATER_COST_PER_L,
            nutrient_cost_per_g: DEFAULT_NUTRIENT_COST_PER_G,
        }
    }
}

/// C ABI per-tick telemetry input. Use `NaN` for absent optional sensors.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TelemetryInput {
    pub dt_sec: f64,
    pub inside_temp_c: f64,
    pub inside_rh: f64,
    pub inside_vpd_kpa: f64,
    pub outside_temp_c: f64,
    pub outside_rh: f64,
    pub co2_ppm: f64,
    pub soil_moisture_pct: f64,
    pub port_states: [UisPortState; UIS_PORT_COUNT],
}

impl From<&TelemetryInput> for Telemetry {
    fn from(raw: &TelemetryInput) -> Self {
        Self {
            dt_sec: raw.dt_sec,
            inside_temp_c: raw.inside_temp_c,
            inside_rh: raw.inside_rh,
            inside_vpd_kpa: raw.inside_vpd_kpa,
            outside_temp_c: raw.outside_temp_c,
            outside_rh: raw.outside_rh,
            co2_ppm: if raw.co2_ppm.is_finite() {
                Some(raw.co2_ppm)
            } else {
                None
            },
            soil_moisture_pct: if raw.soil_moisture_pct.is_finite() {
                Some(raw.soil_moisture_pct)
            } else {
                None
            },
            port_states: raw.port_states,
        }
    }
}

/// C ABI control output containing integer PWM levels (`0..=10`) for UIS ports 1..=8
/// plus real-time bio-economic state estimates.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ControlOutput {
    pub port_levels: [u8; UIS_PORT_COUNT],
    pub fault_flags: u32,
    pub _reserved: u32,
    pub target_vpd_kpa: f64,
    pub predicted_vpd_kpa: f64,
    pub dli_accumulated_today: f64,
    pub sys_id_converged: u8,
    pub _pad: [u8; 7],
    pub estimated_fresh_yield_g: f64,
    pub estimated_dry_mass_g: f64,
    pub grams_per_kwh: f64,
    pub stomatal_conductance: f64,
    pub estimated_root_ec_ms: f64,
    pub estimated_lai: f64,
}

/// C ABI learned system-identification parameters structure.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LearnedParams {
    pub thermal_capacitance_j_per_k: f64,
    pub air_exchange_rate_per_level: f64,
    pub led_heat_c_per_s_per_level: f64,
    pub led_heat_w_per_level: f64,
    pub heater_c_per_s_per_level: f64,
    pub passive_loss_rate: f64,
    pub humidifier_rate_per_level: f64,
    pub moisture_exchange_rate_per_level: f64,
    pub canopy_transpiration_rate: f64,
    pub valid_elapsed_sec: f64,
    pub update_count: u32,
    pub converged: u8,
    pub _pad: [u8; 3],
}

/// Core stateful Bio-Economic MPC + Online RLS + Plant Physiology engine instance.
#[derive(Clone, Copy, Debug)]
pub struct UisMpcEngine {
    settings: MpcSettings,
    thermal_runaway_c: f64,
    sys_id: SysIdState,
    mpc: MpcController,
    bio: PlantBioState,
    has_prev_sample: bool,
    last_valid_t_in: f64,
    last_valid_rh_in: f64,
    last_valid_vpd_in: f64,
    last_valid_t_out: f64,
    last_valid_rh_out: f64,
    last_valid_ah_in: f64,
    last_applied_levels: [u8; UIS_PORT_COUNT],
    consecutive_dropout_steps: u32,
    last_fault_flags: u32,
}

impl UisMpcEngine {
    pub fn new(config: UisConfig) -> Self {
        let d = StageDefaults::for_stage(config.crop_stage);
        let cp = CropParams::for_profile(config.crop_profile);
        let min_air_exchange = config.min_air_exchange_level.clamp(1, 10);
        let target_vpd = if config.target_vpd_kpa.is_finite() && config.target_vpd_kpa > 0.0 {
            clamp(config.target_vpd_kpa, 0.25, 2.5)
        } else {
            cp.vpd_opt_kpa
        };
        let target_dli = if config.target_dli.is_finite() && config.target_dli > 0.0 {
            clamp(config.target_dli, 4.0, 65.0)
        } else {
            d.target_dli
        };
        let photoperiod = if config.photoperiod_hours.is_finite() && config.photoperiod_hours > 0.0
        {
            clamp(config.photoperiod_hours, 4.0, 24.0)
        } else {
            d.photoperiod_hours
        };
        let max_ppfd = if config.max_ppfd.is_finite() && config.max_ppfd > 0.0 {
            clamp(config.max_ppfd, 100.0, 2500.0)
        } else {
            DEFAULT_MAX_PPFD
        };
        let temp_min = if config.temp_min_c.is_finite() && config.temp_min_c > 0.0 {
            clamp(config.temp_min_c, 10.0, 32.0)
        } else {
            d.temp_min_c
        };
        let temp_max = if config.temp_max_c.is_finite() && config.temp_max_c > temp_min {
            clamp(config.temp_max_c, temp_min + 1.0, 34.0)
        } else {
            d.temp_max_c
        };
        let thermal_runaway =
            if config.thermal_runaway_c.is_finite() && config.thermal_runaway_c > 25.0 {
                clamp(config.thermal_runaway_c, 28.0, 45.0)
            } else {
                DEFAULT_THERMAL_RUNAWAY_C
            };
        let start_tod = if config.start_time_of_day_sec.is_finite() {
            clamp(config.start_time_of_day_sec, 0.0, 86_399.0)
        } else {
            0.0
        };

        let canopy_area_m2 = if config.canopy_area_m2.is_finite() && config.canopy_area_m2 > 0.0 {
            clamp(config.canopy_area_m2, 0.25, 10_000.0)
        } else {
            DEFAULT_CANOPY_AREA_M2
        };
        let installed_led_watts =
            if config.installed_led_watts.is_finite() && config.installed_led_watts > 0.0 {
                clamp(config.installed_led_watts, 10.0, 5_000_000.0)
            } else {
                DEFAULT_LED_WATTS * (canopy_area_m2 / DEFAULT_CANOPY_AREA_M2)
            };
        let energy_cost_per_kwh =
            if config.energy_cost_per_kwh.is_finite() && config.energy_cost_per_kwh > 0.0 {
                clamp(config.energy_cost_per_kwh, 0.001, 20.0)
            } else {
                DEFAULT_ENERGY_COST_PER_KWH
            };
        let water_cost_per_l =
            if config.water_cost_per_l.is_finite() && config.water_cost_per_l > 0.0 {
                clamp(config.water_cost_per_l, 0.0001, 1.0)
            } else {
                DEFAULT_WATER_COST_PER_L
            };
        let nutrient_cost_per_g =
            if config.nutrient_cost_per_g.is_finite() && config.nutrient_cost_per_g > 0.0 {
                clamp(config.nutrient_cost_per_g, 0.0001, 5.0)
            } else {
                DEFAULT_NUTRIENT_COST_PER_G
            };

        let settings = MpcSettings {
            target_vpd_kpa: target_vpd,
            target_dli,
            photoperiod_hours: photoperiod,
            max_ppfd,
            temp_min_c: temp_min,
            temp_max_c: temp_max,
            min_air_exchange_level: min_air_exchange,
            canopy_area_m2,
            installed_led_watts,
            energy_cost_per_kwh,
            water_cost_per_l,
            nutrient_cost_per_g,
        };

        Self {
            settings,
            thermal_runaway_c: thermal_runaway,
            sys_id: SysIdState::new_with_led_density(installed_led_watts / canopy_area_m2),
            mpc: MpcController::new(start_tod, min_air_exchange),
            bio: PlantBioState::new(config.crop_profile, canopy_area_m2),
            has_prev_sample: false,
            last_valid_t_in: 24.0,
            last_valid_rh_in: 60.0,
            last_valid_vpd_in: calc_vpd_kpa(24.0, 60.0),
            last_valid_t_out: 21.0,
            last_valid_rh_out: 45.0,
            last_valid_ah_in: abs_humidity_g_m3(24.0, 60.0),
            last_applied_levels: [0; UIS_PORT_COUNT],
            consecutive_dropout_steps: 0,
            last_fault_flags: FAULT_NONE,
        }
    }

    pub fn step(&mut self, telemetry: &Telemetry) -> ControlOutput {
        let dt_sec = if telemetry.dt_sec.is_finite() && telemetry.dt_sec >= 1.0 {
            clamp(telemetry.dt_sec, 1.0, 3600.0)
        } else {
            300.0
        };

        // Extract device types and observed actuator levels indexed by port slot (port_id 1..=8 mapped safely).
        let mut port_types = [0u8; UIS_PORT_COUNT];
        let mut observed_levels = [0u8; UIS_PORT_COUNT];
        for (idx, p) in telemetry.port_states.iter().enumerate() {
            let slot = if p.port_id >= 1 && (p.port_id as usize) <= UIS_PORT_COUNT {
                (p.port_id - 1) as usize
            } else {
                idx
            };
            port_types[slot] = p.device_type;
            observed_levels[slot] = p.current_level.min(10);
        }

        let in_temp_ok = telemetry.inside_temp_c.is_finite()
            && telemetry.inside_temp_c >= -10.0
            && telemetry.inside_temp_c <= 70.0;
        let in_rh_ok = telemetry.inside_rh.is_finite()
            && telemetry.inside_rh >= 0.0
            && telemetry.inside_rh <= 100.0;
        let out_temp_ok = telemetry.outside_temp_c.is_finite()
            && telemetry.outside_temp_c >= -30.0
            && telemetry.outside_temp_c <= 65.0;
        let out_rh_ok = telemetry.outside_rh.is_finite()
            && telemetry.outside_rh >= 0.0
            && telemetry.outside_rh <= 100.0;

        let mut fault_flags = FAULT_NONE;
        let sensors_valid = in_temp_ok && in_rh_ok && out_temp_ok && out_rh_ok;

        let (eff_t_in, eff_rh_in, eff_vpd_in, eff_t_out, eff_rh_out) = if sensors_valid {
            self.consecutive_dropout_steps = 0;
            let vpd = if telemetry.inside_vpd_kpa.is_finite() && telemetry.inside_vpd_kpa >= 0.0 {
                telemetry.inside_vpd_kpa
            } else {
                calc_vpd_kpa(telemetry.inside_temp_c, telemetry.inside_rh)
            };
            (
                telemetry.inside_temp_c,
                telemetry.inside_rh,
                vpd,
                telemetry.outside_temp_c,
                telemetry.outside_rh,
            )
        } else {
            self.consecutive_dropout_steps = self.consecutive_dropout_steps.saturating_add(1);
            fault_flags |= FAULT_SENSOR_DROPOUT;
            if self.consecutive_dropout_steps > DROPOUT_FAILSAFE_STEPS {
                fault_flags |= FAULT_SENSOR_LOSS_FAILSAFE;
            }
            // Mark prev sample invalid so RLS skips the first recovery tick cleanly.
            self.has_prev_sample = false;
            (
                if in_temp_ok { telemetry.inside_temp_c } else { self.last_valid_t_in },
                if in_rh_ok { telemetry.inside_rh } else { self.last_valid_rh_in },
                self.last_valid_vpd_in,
                if out_temp_ok { telemetry.outside_temp_c } else { self.last_valid_t_out },
                if out_rh_ok { telemetry.outside_rh } else { self.last_valid_rh_out },
            )
        };

        let eff_ah_in = abs_humidity_g_m3(eff_t_in, eff_rh_in);
        let eff_ah_out = abs_humidity_g_m3(eff_t_out, eff_rh_out);

        // Update online RLS system identification only on clean consecutive samples.
        if sensors_valid && self.has_prev_sample {
            let (u_led, u_exh, u_hum, u_heat) =
                aggregate_normalized_actuators(&port_types, &observed_levels);
            self.sys_id.update(
                dt_sec,
                self.last_valid_t_in,
                eff_t_in,
                eff_t_out,
                self.last_valid_ah_in,
                eff_ah_in,
                eff_ah_out,
                self.last_valid_vpd_in,
                u_led,
                u_exh,
                u_hum,
                u_heat,
                self.bio.canopy_transp_scale(),
            );
        }

        if sensors_valid {
            self.has_prev_sample = true;
            self.last_valid_t_in = eff_t_in;
            self.last_valid_rh_in = eff_rh_in;
            self.last_valid_vpd_in = eff_vpd_in;
            self.last_valid_t_out = eff_t_out;
            self.last_valid_rh_out = eff_rh_out;
            self.last_valid_ah_in = eff_ah_in;
        }

        // Solve receding-horizon bio-economic MPC.
        let mut res = self.mpc.solve_step(
            dt_sec,
            eff_t_in,
            eff_rh_in,
            eff_t_out,
            eff_rh_out,
            telemetry.co2_ppm,
            telemetry.soil_moisture_pct,
            &port_types,
            &self.settings,
            &self.sys_id,
            &self.bio,
        );

        // Apply hard production safety overrides:
        // 1a. Conservative thermal guard during any sensor dropout tick so high-wattage
        //     rigs cannot overheat while operating blind on dead-reckoned predictions.
        if (fault_flags & FAULT_SENSOR_DROPOUT) != 0 {
            for i in 0..UIS_PORT_COUNT {
                res.port_levels[i] = match port_types[i] {
                    DEVICE_EXHAUST_FAN => res.port_levels[i].max(6),
                    DEVICE_GROW_LIGHT => res.port_levels[i].min(3),
                    DEVICE_HEATER => 0,
                    _ => res.port_levels[i],
                };
            }
        }

        // 1b. Extended sensor loss degraded safe mode
        if (fault_flags & FAULT_SENSOR_LOSS_FAILSAFE) != 0 {
            for i in 0..UIS_PORT_COUNT {
                res.port_levels[i] = match port_types[i] {
                    DEVICE_EXHAUST_FAN => res.port_levels[i].max(3),
                    DEVICE_CIRCULATION_FAN => res.port_levels[i].max(4),
                    DEVICE_GROW_LIGHT => res.port_levels[i].min(4),
                    DEVICE_HUMIDIFIER | DEVICE_HEATER | DEVICE_WATER_PUMP => 0,
                    _ => 0,
                };
            }
        }

        // 2. Thermal runaway protection (> 35.0 C by default, checked against raw temp for zero lag)
        let runaway_check_t = if in_temp_ok {
            max_f64(eff_t_in, telemetry.inside_temp_c)
        } else {
            eff_t_in
        };
        if runaway_check_t > self.thermal_runaway_c {
            fault_flags |= FAULT_THERMAL_RUNAWAY;
            for i in 0..UIS_PORT_COUNT {
                res.port_levels[i] = match port_types[i] {
                    DEVICE_EXHAUST_FAN => 10,
                    DEVICE_CIRCULATION_FAN => 10,
                    DEVICE_GROW_LIGHT | DEVICE_HEATER => 0,
                    DEVICE_HUMIDIFIER => res.port_levels[i].min(2),
                    _ => res.port_levels[i],
                };
            }
        }

        // 3. Enforce minimum air-exchange floor on all exhaust ports.
        let floor = self.settings.min_air_exchange_level.clamp(1, 10);
        for i in 0..UIS_PORT_COUNT {
            if port_types[i] == DEVICE_EXHAUST_FAN && res.port_levels[i] < floor {
                res.port_levels[i] = floor;
            }
            res.port_levels[i] = res.port_levels[i].min(10);
        }

        // Advance biophysical crop growth model using applied actuator levels.
        let (app_led, app_exh, app_hum, app_heat) =
            aggregate_normalized_actuators(&port_types, &res.port_levels);
        let mut app_pump = 0.0;
        let mut app_circ = 0.0;
        for i in 0..UIS_PORT_COUNT {
            let u = (res.port_levels[i] as f64) / 10.0;
            match port_types[i] {
                DEVICE_WATER_PUMP if u > app_pump => app_pump = u,
                DEVICE_CIRCULATION_FAN if u > app_circ => app_circ = u,
                _ => {}
            }
        }
        let area_scale = self.settings.canopy_area_m2 / DEFAULT_CANOPY_AREA_M2;
        let step_power_kw = (self.settings.installed_led_watts * app_led
            + (42.0 * app_exh + 12.0 * app_circ + 30.0 * app_hum + 500.0 * app_heat + 15.0 * app_pump)
                * area_scale)
            / 1000.0;
        let step_energy_kwh = step_power_kw * (dt_sec / 3600.0);
        self.bio.advance(
            dt_sec,
            app_led * self.settings.max_ppfd,
            eff_t_in,
            eff_vpd_in,
            telemetry.co2_ppm,
            telemetry.soil_moisture_pct,
            app_pump,
            step_energy_kwh,
        );

        self.last_applied_levels = res.port_levels;
        self.last_fault_flags = fault_flags;

        ControlOutput {
            port_levels: res.port_levels,
            fault_flags,
            _reserved: 0,
            target_vpd_kpa: self.settings.target_vpd_kpa,
            predicted_vpd_kpa: res.predicted_vpd_kpa,
            dli_accumulated_today: res.dli_accumulated_today,
            sys_id_converged: if self.sys_id.converged { 1 } else { 0 },
            _pad: [0; 7],
            estimated_fresh_yield_g: self.bio.estimated_fresh_yield_g(),
            estimated_dry_mass_g: self.bio.total_dry_mass_g(),
            grams_per_kwh: self.bio.grams_per_kwh(),
            stomatal_conductance: self.bio.stomatal_conductance,
            estimated_root_ec_ms: self.bio.root_ec_ms,
            estimated_lai: self.bio.lai,
        }
    }

    pub fn learned_params(&self) -> LearnedParams {
        LearnedParams {
            thermal_capacitance_j_per_k: self.sys_id.thermal_capacitance_j_per_k(),
            air_exchange_rate_per_level: self.sys_id.air_exchange_rate_per_level(),
            led_heat_c_per_s_per_level: self.sys_id.led_heat_c_per_s_per_level(),
            led_heat_w_per_level: self.sys_id.led_heat_w_per_level(),
            heater_c_per_s_per_level: self.sys_id.heater_c_per_s_per_level(),
            passive_loss_rate: self.sys_id.passive_loss_rate(),
            humidifier_rate_per_level: self.sys_id.humidifier_rate_per_level(),
            moisture_exchange_rate_per_level: self.sys_id.moisture_exchange_rate_per_level(),
            canopy_transpiration_rate: self.sys_id.canopy_transpiration_rate(),
            valid_elapsed_sec: self.sys_id.valid_elapsed_sec,
            update_count: self.sys_id.update_count,
            converged: if self.sys_id.converged { 1 } else { 0 },
            _pad: [0; 3],
        }
    }
}

fn aggregate_normalized_actuators(
    port_types: &[u8; UIS_PORT_COUNT],
    levels: &[u8; UIS_PORT_COUNT],
) -> (f64, f64, f64, f64) {
    let mut led = 0.0;
    let mut exh = 0.0;
    let mut hum = 0.0;
    let mut heat = 0.0;
    for i in 0..UIS_PORT_COUNT {
        let u = (levels[i].min(10) as f64) / 10.0;
        match port_types[i] {
            DEVICE_GROW_LIGHT if u > led => led = u,
            DEVICE_EXHAUST_FAN if u > exh => exh = u,
            DEVICE_HUMIDIFIER if u > hum => hum = u,
            DEVICE_HEATER if u > heat => heat = u,
            _ => {}
        }
    }
    (led, exh, hum, heat)
}

// ---------------------------------------------------------------------------
// Static zero-allocation instance pool for C ABI (no_std safe)
// ---------------------------------------------------------------------------

struct EngineSlot {
    occupied: AtomicBool,
    cell: UnsafeCell<Option<UisMpcEngine>>,
}

// Safety: callers must serialize access per handle, matching standard embedded C ABI contracts.
unsafe impl Sync for EngineSlot {}

const fn empty_slot() -> EngineSlot {
    EngineSlot {
        occupied: AtomicBool::new(false),
        cell: UnsafeCell::new(None),
    }
}

static POOL: [EngineSlot; MAX_INSTANCES] = [
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
    empty_slot(),
];

#[no_mangle]
pub extern "C" fn uis_mpc_init(config: *const UisConfig) -> i32 {
    if config.is_null() {
        return -1;
    }
    let cfg = unsafe { *config };
    for (idx, slot) in POOL.iter().enumerate() {
        if slot
            .occupied
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            unsafe {
                *slot.cell.get() = Some(UisMpcEngine::new(cfg));
            }
            return idx as i32;
        }
    }
    -1
}

#[no_mangle]
pub extern "C" fn uis_mpc_step(
    handle: i32,
    telemetry: *const TelemetryInput,
    output: *mut ControlOutput,
) -> i32 {
    if handle < 0 || (handle as usize) >= MAX_INSTANCES || telemetry.is_null() || output.is_null() {
        return -1;
    }
    let slot = &POOL[handle as usize];
    if !slot.occupied.load(Ordering::Acquire) {
        return -1;
    }
    let tel: Telemetry = unsafe { (&*telemetry).into() };
    let res = unsafe {
        match (*slot.cell.get()).as_mut() {
            Some(engine) => engine.step(&tel),
            None => return -1,
        }
    };
    unsafe {
        *output = res;
    }
    0
}

#[no_mangle]
pub extern "C" fn uis_mpc_get_learned_params(handle: i32, out: *mut LearnedParams) -> i32 {
    if handle < 0 || (handle as usize) >= MAX_INSTANCES || out.is_null() {
        return -1;
    }
    let slot = &POOL[handle as usize];
    if !slot.occupied.load(Ordering::Acquire) {
        return -1;
    }
    let params = unsafe {
        match (*slot.cell.get()).as_ref() {
            Some(engine) => engine.learned_params(),
            None => return -1,
        }
    };
    unsafe {
        *out = params;
    }
    0
}

#[no_mangle]
pub extern "C" fn uis_mpc_destroy(handle: i32) -> i32 {
    if handle < 0 || (handle as usize) >= MAX_INSTANCES {
        return -1;
    }
    let slot = &POOL[handle as usize];
    if !slot.occupied.load(Ordering::Acquire) {
        return -1;
    }
    unsafe {
        *slot.cell.get() = None;
    }
    slot.occupied.store(false, Ordering::Release);
    0
}

#[no_mangle]
pub extern "C" fn uis_mpc_engine_size_bytes() -> usize {
    core::mem::size_of::<UisMpcEngine>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpc::DEVICE_NONE;

    fn sample_ports() -> [UisPortState; UIS_PORT_COUNT] {
        [
            UisPortState { port_id: 1, device_type: DEVICE_EXHAUST_FAN, current_level: 2, _reserved: 0 },
            UisPortState { port_id: 2, device_type: DEVICE_CIRCULATION_FAN, current_level: 4, _reserved: 0 },
            UisPortState { port_id: 3, device_type: DEVICE_GROW_LIGHT, current_level: 5, _reserved: 0 },
            UisPortState { port_id: 4, device_type: DEVICE_HUMIDIFIER, current_level: 0, _reserved: 0 },
            UisPortState { port_id: 5, device_type: DEVICE_HEATER, current_level: 0, _reserved: 0 },
            UisPortState { port_id: 6, device_type: DEVICE_WATER_PUMP, current_level: 0, _reserved: 0 },
            UisPortState { port_id: 7, device_type: DEVICE_NONE, current_level: 0, _reserved: 0 },
            UisPortState { port_id: 8, device_type: DEVICE_NONE, current_level: 0, _reserved: 0 },
        ]
    }

    #[test]
    fn c_abi_full_lifecycle_and_safety() {
        let cfg = UisConfig::default();
        let h = uis_mpc_init(&cfg);
        assert!(h >= 0);

        let mut tel = TelemetryInput {
            dt_sec: 300.0,
            inside_temp_c: 24.5,
            inside_rh: 62.0,
            inside_vpd_kpa: 1.16,
            outside_temp_c: 21.0,
            outside_rh: 45.0,
            co2_ppm: 620.0,
            soil_moisture_pct: 42.0,
            port_states: sample_ports(),
        };
        let mut out = ControlOutput::default();
        assert_eq!(uis_mpc_step(h, &tel, &mut out), 0);
        assert_eq!(out.fault_flags, FAULT_NONE);
        assert!(out.port_levels[0] >= 1);

        let mut params = LearnedParams::default();
        assert_eq!(uis_mpc_get_learned_params(h, &mut params), 0);
        assert!(params.thermal_capacitance_j_per_k > 0.0);

        // Thermal runaway > 35 C
        tel.inside_temp_c = 36.5;
        assert_eq!(uis_mpc_step(h, &tel, &mut out), 0);
        assert!((out.fault_flags & FAULT_THERMAL_RUNAWAY) != 0);
        assert_eq!(out.port_levels[0], 10);
        assert_eq!(out.port_levels[1], 10);
        assert_eq!(out.port_levels[2], 0);
        assert_eq!(out.port_levels[4], 0);

        assert_eq!(uis_mpc_destroy(h), 0);
        assert_eq!(uis_mpc_destroy(h), -1);
    }

    #[test]
    fn sensor_dropout_and_extended_failsafe() {
        let mut engine = UisMpcEngine::new(UisConfig::default());
        let ports = sample_ports();
        let ok_tel = Telemetry {
            dt_sec: 300.0,
            inside_temp_c: 24.0,
            inside_rh: 60.0,
            inside_vpd_kpa: 1.19,
            outside_temp_c: 21.0,
            outside_rh: 45.0,
            co2_ppm: None,
            soil_moisture_pct: None,
            port_states: ports,
        };
        let _ = engine.step(&ok_tel);

        let bad_tel = Telemetry {
            inside_temp_c: f64::NAN,
            inside_rh: f64::NAN,
            ..ok_tel
        };
        let out_short = engine.step(&bad_tel);
        assert!((out_short.fault_flags & FAULT_SENSOR_DROPOUT) != 0);
        assert!((out_short.fault_flags & FAULT_SENSOR_LOSS_FAILSAFE) == 0);

        let mut out_long = out_short;
        for _ in 0..8 {
            out_long = engine.step(&bad_tel);
        }
        assert!((out_long.fault_flags & FAULT_SENSOR_LOSS_FAILSAFE) != 0);
        assert!(out_long.port_levels[0] >= 3);
        assert!(out_long.port_levels[2] <= 4);
        assert_eq!(out_long.port_levels[3], 0);
        assert_eq!(out_long.port_levels[4], 0);

        let out_rec = engine.step(&ok_tel);
        assert_eq!(out_rec.fault_flags, FAULT_NONE);
    }

    #[test]
    fn minimum_air_exchange_floor_enforced() {
        let cfg = UisConfig {
            min_air_exchange_level: 2,
            ..UisConfig::default()
        };
        let mut engine = UisMpcEngine::new(cfg);
        let tel = Telemetry {
            dt_sec: 300.0,
            inside_temp_c: 25.0,
            inside_rh: 30.0,
            inside_vpd_kpa: 2.22,
            outside_temp_c: 22.0,
            outside_rh: 25.0,
            co2_ppm: Some(450.0),
            soil_moisture_pct: Some(40.0),
            port_states: sample_ports(),
        };
        let out = engine.step(&tel);
        assert!(out.port_levels[0] >= 2);
    }

    #[test]
    fn null_pointers_and_invalid_handles_fail_safely() {
        assert_eq!(uis_mpc_init(core::ptr::null()), -1);
        let mut out = ControlOutput::default();
        assert_eq!(uis_mpc_step(-1, core::ptr::null(), &mut out), -1);
        assert_eq!(uis_mpc_get_learned_params(99, core::ptr::null_mut()), -1);
        assert_eq!(uis_mpc_destroy(99), -1);
    }

    #[test]
    fn bio_economic_scale_invariance_home_to_commercial() {
        let mut small = UisMpcEngine::new(UisConfig {
            canopy_area_m2: 0.25,
            installed_led_watts: 85.0,
            ..UisConfig::default()
        });
        let mut large = UisMpcEngine::new(UisConfig {
            canopy_area_m2: 10_000.0,
            installed_led_watts: 3_400_000.0,
            ..UisConfig::default()
        });
        let tel = Telemetry {
            dt_sec: 300.0,
            inside_temp_c: 23.0,
            inside_rh: 62.0,
            inside_vpd_kpa: 1.07,
            outside_temp_c: 21.0,
            outside_rh: 48.0,
            co2_ppm: Some(500.0),
            soil_moisture_pct: Some(44.0),
            port_states: sample_ports(),
        };
        let os = small.step(&tel);
        let ol = large.step(&tel);
        assert_eq!(os.fault_flags, FAULT_NONE);
        assert_eq!(ol.fault_flags, FAULT_NONE);
        assert!(os.estimated_fresh_yield_g > 0.0);
        assert!(os.grams_per_kwh > 0.0);
        assert!(os.stomatal_conductance > 0.0 && os.stomatal_conductance <= 1.0);
        assert!(os.estimated_root_ec_ms > 0.0);
        let ratio = ol.estimated_fresh_yield_g / os.estimated_fresh_yield_g;
        assert!(ratio > 30_000.0 && ratio < 50_000.0, "ratio was {}", ratio);
    }
}
