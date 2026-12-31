//! Multi-variable Bio-Economic Model Predictive Controller (MPC) for
//! Plant-OS Core (AC Infinity UIS Controller 69 Pro, ports 1..=8, integer PWM 0..=10).

use crate::math::{
    abs_humidity_g_m3, calc_vpd_kpa, clamp, clamp_level_u8, fabs, max_f64, min_f64, round_i64,
};
use crate::plant_bio::PlantBioState;
use crate::sys_id::SysIdState;

pub const HORIZON: usize = 6;
pub const UIS_PORT_COUNT: usize = 8;

pub const DEVICE_NONE: u8 = 0;
pub const DEVICE_EXHAUST_FAN: u8 = 1;
pub const DEVICE_CIRCULATION_FAN: u8 = 2;
pub const DEVICE_GROW_LIGHT: u8 = 3;
pub const DEVICE_HUMIDIFIER: u8 = 4;
pub const DEVICE_HEATER: u8 = 5;
pub const DEVICE_WATER_PUMP: u8 = 6;

pub const STAGE_PROPAGATION: u8 = 0;
pub const STAGE_VEG: u8 = 1;
pub const STAGE_FLOWER: u8 = 2;

const SECONDS_PER_DAY: f64 = 86_400.0;
const HYSTERESIS_BAND: f64 = 0.65;
const PG_ITERS: usize = 16;
const BLOCKS: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct StageDefaults {
    pub target_vpd_kpa: f64,
    pub target_dli: f64,
    pub photoperiod_hours: f64,
    pub temp_min_c: f64,
    pub temp_max_c: f64,
}

impl StageDefaults {
    pub fn for_stage(stage: u8) -> Self {
        match stage {
            STAGE_PROPAGATION => Self {
                target_vpd_kpa: 0.65,
                target_dli: 12.0,
                photoperiod_hours: 18.0,
                temp_min_c: 22.0,
                temp_max_c: 26.5,
            },
            STAGE_FLOWER => Self {
                target_vpd_kpa: 1.30,
                target_dli: 38.0,
                photoperiod_hours: 12.0,
                temp_min_c: 19.5,
                temp_max_c: 26.5,
            },
            _ => Self {
                // Veg default
                target_vpd_kpa: 1.00,
                target_dli: 28.0,
                photoperiod_hours: 18.0,
                temp_min_c: 21.0,
                temp_max_c: 27.5,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MpcSettings {
    pub target_vpd_kpa: f64,
    pub target_dli: f64,
    pub photoperiod_hours: f64,
    pub max_ppfd: f64,
    pub temp_min_c: f64,
    pub temp_max_c: f64,
    pub min_air_exchange_level: u8,
    pub canopy_area_m2: f64,
    pub installed_led_watts: f64,
    pub energy_cost_per_kwh: f64,
    pub water_cost_per_l: f64,
    pub nutrient_cost_per_g: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MpcStepResult {
    pub port_levels: [u8; UIS_PORT_COUNT],
    pub predicted_vpd_kpa: f64,
    pub dli_accumulated_today: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MpcController {
    pub time_of_day_sec: f64,
    pub dli_accumulated_today: f64,
    pub prev_u_exh: f64,
    pub prev_u_led: f64,
    pub prev_u_hum: f64,
    pub prev_u_heat: f64,
    pub prev_port_levels: [u8; UIS_PORT_COUNT],
    pub was_dark: bool,
    pub pump_active: bool,
    pub circ_boost: bool,
}

impl MpcController {
    pub fn new(start_time_of_day_sec: f64, min_air_exchange_level: u8) -> Self {
        let floor_u = (min_air_exchange_level.max(1) as f64) / 10.0;
        let tod = clamp(start_time_of_day_sec, 0.0, SECONDS_PER_DAY - 1.0);
        Self {
            time_of_day_sec: tod,
            dli_accumulated_today: 0.0,
            prev_u_exh: max_f64(0.2, floor_u),
            prev_u_led: 0.0,
            prev_u_hum: 0.0,
            prev_u_heat: 0.0,
            prev_port_levels: [0; UIS_PORT_COUNT],
            was_dark: false,
            pump_active: false,
            circ_boost: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_step(
        &mut self,
        dt_sec: f64,
        inside_temp_c: f64,
        inside_rh: f64,
        outside_temp_c: f64,
        outside_rh: f64,
        co2_ppm: Option<f64>,
        soil_moisture_pct: Option<f64>,
        port_types: &[u8; UIS_PORT_COUNT],
        settings: &MpcSettings,
        sys_id: &SysIdState,
        bio: &PlantBioState,
    ) -> MpcStepResult {
        let has_hum = port_types.iter().any(|&d| d == DEVICE_HUMIDIFIER);
        let has_heat = port_types.iter().any(|&d| d == DEVICE_HEATER)
            && inside_temp_c < settings.temp_min_c - 0.2;
        let has_led = port_types.iter().any(|&d| d == DEVICE_GROW_LIGHT);

        let min_exh_lvl = settings.min_air_exchange_level.clamp(1, 10);
        let u_exh_floor = (min_exh_lvl as f64) / 10.0;
        let photoperiod_sec = clamp(settings.photoperiod_hours, 4.0, 24.0) * 3600.0;
        let is_dark = self.time_of_day_sec >= photoperiod_sec;

        // Compute ideal LED fraction to finish remaining DLI across remaining light period.
        let u_led_ref = if is_dark || !has_led {
            0.0
        } else {
            let rem_sec = max_f64(dt_sec, photoperiod_sec - self.time_of_day_sec);
            let rem_dli = max_f64(0.0, settings.target_dli - self.dli_accumulated_today);
            let target_ppfd = (rem_dli * 1_000_000.0) / rem_sec;
            clamp(target_ppfd / max_f64(settings.max_ppfd, 100.0), 0.0, 1.0)
        };

        let ah_in = abs_humidity_g_m3(inside_temp_c, inside_rh);
        let ah_out = abs_humidity_g_m3(outside_temp_c, outside_rh);

        // 2-block move-blocking over HORIZON=6: block 0 = step 0, block 1 = steps 1..5.
        let mut b_exh = [max_f64(self.prev_u_exh, u_exh_floor); BLOCKS];
        let mut b_led = [
            if is_dark || !has_led {
                0.0
            } else if self.was_dark {
                u_led_ref
            } else {
                clamp(0.5 * self.prev_u_led + 0.5 * u_led_ref, 0.0, 1.0)
            };
            BLOCKS
        ];
        let mut b_hum = [if has_hum { self.prev_u_hum } else { 0.0 }; BLOCKS];
        let mut b_heat = [if has_heat { self.prev_u_heat } else { 0.0 }; BLOCKS];
        let mut u_led_refs = [0.0; HORIZON];

        for k in 0..HORIZON {
            let tod_k = (self.time_of_day_sec + (k as f64) * dt_sec) % SECONDS_PER_DAY;
            let dark_k = tod_k >= photoperiod_sec || !has_led;
            u_led_refs[k] = if dark_k { 0.0 } else { u_led_ref };
        }

        let eval_blocks = |be: &[f64; BLOCKS],
                           bl: &[f64; BLOCKS],
                           bh: &[f64; BLOCKS],
                           bht: &[f64; BLOCKS]|
         -> f64 {
            let mut u_exh = [be[1]; HORIZON];
            u_exh[0] = be[0];
            let mut u_hum = [bh[1]; HORIZON];
            u_hum[0] = bh[0];
            let mut u_heat = [bht[1]; HORIZON];
            u_heat[0] = bht[0];
            let mut u_led = [0.0; HORIZON];
            for k in 0..HORIZON {
                if u_led_refs[k] > 0.0 {
                    u_led[k] = if k == 0 { bl[0] } else { bl[1] };
                }
            }
            evaluate_cost(
                dt_sec,
                inside_temp_c,
                ah_in,
                outside_temp_c,
                ah_out,
                co2_ppm,
                soil_moisture_pct,
                u_exh_floor,
                &u_led_refs,
                &u_exh,
                &u_led,
                &u_hum,
                &u_heat,
                self.prev_u_exh,
                self.prev_u_led,
                self.prev_u_hum,
                self.prev_u_heat,
                settings,
                sys_id,
                bio,
            )
        };

        let eps = 1e-3;
        let mut step_size = 0.04;
        let mut base_cost = eval_blocks(&b_exh, &b_led, &b_hum, &b_heat);

        for _ in 0..PG_ITERS {
            let mut g_exh = [0.0; BLOCKS];
            let mut g_led = [0.0; BLOCKS];
            let mut g_hum = [0.0; BLOCKS];
            let mut g_heat = [0.0; BLOCKS];

            for b in 0..BLOCKS {
                let orig = b_exh[b];
                let pert = boundary_perturb(orig, eps, u_exh_floor, 1.0);
                let delta = pert - orig;
                if fabs(delta) > 1e-6 {
                    b_exh[b] = pert;
                    g_exh[b] = (eval_blocks(&b_exh, &b_led, &b_hum, &b_heat) - base_cost) / delta;
                }
                b_exh[b] = orig;

                let led_active = if b == 0 {
                    u_led_refs[0] > 0.0
                } else {
                    (1..HORIZON).any(|k| u_led_refs[k] > 0.0)
                };
                if led_active {
                    let orig_l = b_led[b];
                    let pert_l = boundary_perturb(orig_l, eps, 0.0, 1.0);
                    let dl = pert_l - orig_l;
                    if fabs(dl) > 1e-6 {
                        b_led[b] = pert_l;
                        g_led[b] = (eval_blocks(&b_exh, &b_led, &b_hum, &b_heat) - base_cost) / dl;
                    }
                    b_led[b] = orig_l;
                }

                if has_hum {
                    let orig_h = b_hum[b];
                    let pert_h = boundary_perturb(orig_h, eps, 0.0, 1.0);
                    let dh = pert_h - orig_h;
                    if fabs(dh) > 1e-6 {
                        b_hum[b] = pert_h;
                        g_hum[b] = (eval_blocks(&b_exh, &b_led, &b_hum, &b_heat) - base_cost) / dh;
                    }
                    b_hum[b] = orig_h;
                }

                if has_heat {
                    let orig_ht = b_heat[b];
                    let pert_ht = boundary_perturb(orig_ht, eps, 0.0, 1.0);
                    let dht = pert_ht - orig_ht;
                    if fabs(dht) > 1e-6 {
                        b_heat[b] = pert_ht;
                        g_heat[b] =
                            (eval_blocks(&b_exh, &b_led, &b_hum, &b_heat) - base_cost) / dht;
                    }
                    b_heat[b] = orig_ht;
                }
            }

            let mut alpha = step_size;
            let mut accepted = false;
            for _ in 0..5 {
                let mut ne = b_exh;
                let mut nl = b_led;
                let mut nh = b_hum;
                let mut nht = b_heat;
                for b in 0..BLOCKS {
                    ne[b] = clamp(b_exh[b] - alpha * g_exh[b], u_exh_floor, 1.0);
                    nl[b] = clamp(b_led[b] - alpha * g_led[b], 0.0, 1.0);
                    if has_hum {
                        nh[b] = clamp(b_hum[b] - alpha * g_hum[b], 0.0, 1.0);
                    }
                    if has_heat {
                        nht[b] = clamp(b_heat[b] - alpha * g_heat[b], 0.0, 1.0);
                    }
                }
                let cand_cost = eval_blocks(&ne, &nl, &nh, &nht);
                if cand_cost < base_cost {
                    b_exh = ne;
                    b_led = nl;
                    b_hum = nh;
                    b_heat = nht;
                    base_cost = cand_cost;
                    accepted = true;
                    break;
                }
                alpha *= 0.45;
            }
            if !accepted {
                step_size *= 0.5;
                if step_size < 1e-4 {
                    break;
                }
            }
        }

        // Convert optimal first control action to integer UIS levels (0..=10) with hysteresis.
        let prev_exh_lvl = clamp_level_u8(self.prev_u_exh * 10.0);
        let prev_led_lvl = clamp_level_u8(self.prev_u_led * 10.0);
        let prev_hum_lvl = clamp_level_u8(self.prev_u_hum * 10.0);
        let prev_heat_lvl = clamp_level_u8(self.prev_u_heat * 10.0);

        let mut exh_lvl = apply_hysteresis(b_exh[0] * 10.0, prev_exh_lvl, min_exh_lvl, 10);
        let mut led_lvl = if is_dark || !has_led {
            0
        } else if self.was_dark {
            clamp_level_u8(b_led[0] * 10.0)
        } else {
            apply_hysteresis(b_led[0] * 10.0, prev_led_lvl, 0, 10)
        };
        let inside_vpd_kpa = calc_vpd_kpa(inside_temp_c, inside_rh);
        let mut hum_lvl = if has_hum {
            if inside_vpd_kpa < settings.target_vpd_kpa - 0.06 && b_hum[0] < 0.08 {
                0
            } else {
                apply_hysteresis(b_hum[0] * 10.0, prev_hum_lvl, 0, 10)
            }
        } else {
            0
        };
        let heat_lvl = if has_heat {
            apply_hysteresis(b_heat[0] * 10.0, prev_heat_lvl, 0, 10)
        } else {
            0
        };

        // Predictive anti-fighting interlocks (run FIRST so thermal safety always takes precedence).
        if hum_lvl > 0
            && ah_out < ah_in
            && inside_temp_c < settings.temp_max_c
            && inside_temp_c < outside_temp_c + 5.5
            && inside_vpd_kpa > settings.target_vpd_kpa - 0.12
        {
            let (t_pred_floor, _, _) = sys_id.predict_step(
                dt_sec,
                inside_temp_c,
                ah_in,
                outside_temp_c,
                ah_out,
                (led_lvl as f64) / 10.0,
                u_exh_floor,
                (hum_lvl as f64) / 10.0,
                (heat_lvl as f64) / 10.0,
                bio.canopy_transp_scale(),
            );
            if t_pred_floor < settings.temp_max_c + 1.0 {
                exh_lvl = min_exh_lvl;
            }
        }
        if heat_lvl > 0
            && outside_temp_c < inside_temp_c
            && inside_temp_c < settings.temp_min_c + 1.5
        {
            exh_lvl = min_exh_lvl;
        }

        // In warm/humid climates where outside air is drier than canopy air, flush humidity cleanly.
        if outside_temp_c > 22.5
            && outside_rh > 58.0
            && inside_vpd_kpa < settings.target_vpd_kpa - 0.12
            && ah_out < ah_in
        {
            hum_lvl = 0;
            exh_lvl = exh_lvl.max(9);
        }

        // Predictive proactive thermal derating ramp (27.0 C -> 31.0 C), applied LAST so it
        // strictly overrides any interlock when high LED density or heatwaves threaten >35 C.
        let (t_pred_curr, _, _) = sys_id.predict_step(
            dt_sec,
            inside_temp_c,
            ah_in,
            outside_temp_c,
            ah_out,
            (led_lvl as f64) / 10.0,
            (exh_lvl as f64) / 10.0,
            (hum_lvl as f64) / 10.0,
            (heat_lvl as f64) / 10.0,
            bio.canopy_transp_scale(),
        );
        let t_guard = max_f64(inside_temp_c, t_pred_curr);
        if t_guard > 27.0 {
            let frac = clamp((31.0 - t_guard) / 4.0, 0.0, 1.0);
            let led_cap = round_i64(frac * 10.0).clamp(0, 10) as u8;
            let exh_floor_hot =
                round_i64(3.0 + 7.0 * (1.0 - frac)).clamp(min_exh_lvl as i64, 10) as u8;
            led_lvl = led_lvl.min(led_cap);
            exh_lvl = exh_lvl.max(exh_floor_hot);
            if t_guard > 29.5 {
                hum_lvl = 0;
            }
        }

        // Circulation fan & water pump hysteresis control.
        if inside_rh > 72.0 {
            self.circ_boost = true;
        } else if inside_rh < 64.0 {
            self.circ_boost = false;
        }
        let circ_lvl = if self.circ_boost {
            5
        } else if is_dark {
            3
        } else {
            4
        };

        let pump_lvl = bio.irrigation_level(soil_moisture_pct, self.pump_active);
        self.pump_active = pump_lvl > 0;

        let mut port_levels = [0u8; UIS_PORT_COUNT];
        for i in 0..UIS_PORT_COUNT {
            port_levels[i] = match port_types[i] {
                DEVICE_EXHAUST_FAN => exh_lvl,
                DEVICE_CIRCULATION_FAN => circ_lvl,
                DEVICE_GROW_LIGHT => led_lvl,
                DEVICE_HUMIDIFIER => hum_lvl,
                DEVICE_HEATER => heat_lvl,
                DEVICE_WATER_PUMP => pump_lvl,
                _ => 0,
            };
        }

        let applied_exh = (exh_lvl as f64) / 10.0;
        let applied_led = (led_lvl as f64) / 10.0;
        let applied_hum = (hum_lvl as f64) / 10.0;
        let applied_heat = (heat_lvl as f64) / 10.0;

        let (_, _, pred_vpd) = sys_id.predict_step(
            dt_sec,
            inside_temp_c,
            ah_in,
            outside_temp_c,
            ah_out,
            applied_led,
            applied_exh,
            applied_hum,
            applied_heat,
            bio.canopy_transp_scale(),
        );

        // Advance DLI accumulator & diurnal clock.
        self.dli_accumulated_today += (applied_led * settings.max_ppfd * dt_sec) / 1_000_000.0;
        let next_tod = self.time_of_day_sec + dt_sec;
        if next_tod >= SECONDS_PER_DAY {
            self.time_of_day_sec = next_tod - SECONDS_PER_DAY;
            self.dli_accumulated_today = 0.0;
        } else {
            self.time_of_day_sec = next_tod;
        }

        self.prev_u_exh = applied_exh;
        self.prev_u_led = applied_led;
        self.prev_u_hum = applied_hum;
        self.prev_u_heat = applied_heat;
        self.prev_port_levels = port_levels;
        self.was_dark = is_dark;

        MpcStepResult {
            port_levels,
            predicted_vpd_kpa: pred_vpd,
            dli_accumulated_today: self.dli_accumulated_today,
        }
    }
}

#[inline]
fn boundary_perturb(orig: f64, eps: f64, lo: f64, hi: f64) -> f64 {
    if orig + eps <= hi {
        orig + eps
    } else {
        max_f64(lo, orig - eps)
    }
}

#[inline]
fn apply_hysteresis(u_cont_10: f64, prev_lvl: u8, min_lvl: u8, max_lvl: u8) -> u8 {
    let clamped = clamp(u_cont_10, min_lvl as f64, max_lvl as f64);
    let prev_f = prev_lvl as f64;
    if fabs(clamped - prev_f) < HYSTERESIS_BAND && prev_lvl >= min_lvl && prev_lvl <= max_lvl {
        prev_lvl
    } else {
        let r = round_i64(clamped);
        (r.clamp(min_lvl as i64, max_lvl as i64)) as u8
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_cost(
    dt_sec: f64,
    t0: f64,
    ah0: f64,
    t_out: f64,
    ah_out: f64,
    co2_ppm: Option<f64>,
    soil_moisture_pct: Option<f64>,
    u_exh_floor: f64,
    u_led_refs: &[f64; HORIZON],
    u_exh: &[f64; HORIZON],
    u_led: &[f64; HORIZON],
    u_hum: &[f64; HORIZON],
    u_heat: &[f64; HORIZON],
    prev_exh: f64,
    prev_led: f64,
    prev_hum: f64,
    prev_heat: f64,
    settings: &MpcSettings,
    sys_id: &SysIdState,
    bio: &PlantBioState,
) -> f64 {
    const W_BIO: f64 = 16.0;
    const W_ECON: f64 = 1_600.0;
    const W_STOMATA: f64 = 6.0;
    const W_VPD: f64 = 165.0;
    const W_TEMP: f64 = 20.0;
    const W_TEMP_HIGH: f64 = 55.0;
    const W_DLI_PACE: f64 = 120.0;
    const W_FIGHT_HUM: f64 = 55.0;
    const W_FIGHT_HEAT: f64 = 35.0;
    const W_HEAT_OVER: f64 = 60.0;
    const W_SWITCH: f64 = 2.2;

    let mut t = t0;
    let mut ah = ah0;
    let mut cost = 0.0;

    let inv_area = 1.0 / max_f64(settings.canopy_area_m2, 0.25);
    let area_scale = settings.canopy_area_m2 / 1.48;
    let c_scale = bio.canopy_transp_scale();
    let step_hr = dt_sec / 3600.0;

    let mut pe = prev_exh;
    let mut pl = prev_led;
    let mut ph = prev_hum;
    let mut pht = prev_heat;

    for k in 0..HORIZON {
        let (t_next, ah_next, vpd_next) = sys_id.predict_step(
            dt_sec, t, ah, t_out, ah_out, u_led[k], u_exh[k], u_hum[k], u_heat[k], c_scale,
        );
        t = t_next;
        ah = ah_next;

        // Coupled biophysical forecast (scale-invariant per m^2 of canopy).
        let ppfd_k = u_led[k] * settings.max_ppfd;
        let bio_prev = bio.predict_step(
            dt_sec,
            ppfd_k,
            t_next,
            vpd_next,
            co2_ppm,
            soil_moisture_pct,
            0.0,
        );

        // 1. Bio-economic objective: maximize fresh yield minus resource costs.
        let p_elec_kw = (settings.installed_led_watts * u_led[k]
            + (42.0 * u_exh[k] + 30.0 * u_hum[k] + 500.0 * u_heat[k]) * area_scale)
            / 1000.0;
        let elec_kwh = p_elec_kw * step_hr;
        let resource_cost_usd = elec_kwh * settings.energy_cost_per_kwh
            + bio_prev.water_evap_l * settings.water_cost_per_l
            + bio_prev.nutrient_uptake_g * settings.nutrient_cost_per_g;

        cost -= W_BIO * (bio_prev.delta_fresh_g * inv_area);
        cost += W_ECON * (resource_cost_usd * inv_area);

        // 2. VPD tracking & stomatal closure stress during light period
        let vpd_err = vpd_next - settings.target_vpd_kpa;
        cost += W_VPD * vpd_err * vpd_err;
        if u_led_refs[k] > 0.0 {
            let gs_def = 1.0 - bio_prev.stomatal_conductance;
            cost += W_STOMATA * gs_def * gs_def;
        }

        // 3. Temperature comfort band
        let over_t = max_f64(0.0, t_next - settings.temp_max_c);
        let under_t = max_f64(0.0, settings.temp_min_c - t_next);
        let hot_t = max_f64(0.0, t_next - 30.0);
        cost += W_TEMP * (over_t * over_t + under_t * under_t) + W_TEMP_HIGH * hot_t * hot_t;

        // 4. Soft DLI pace anchor (allows bio-economic trimming past saturation knee)
        if u_led_refs[k] > 0.0 {
            let dli_err = u_led[k] - u_led_refs[k];
            cost += W_DLI_PACE * dli_err * dli_err;
        }

        // 5. Anti-fighting cross penalties & disallow heater above comfort floor
        let exh_excess = max_f64(0.0, u_exh[k] - u_exh_floor);
        cost += W_FIGHT_HUM * exh_excess * u_hum[k];
        cost += W_FIGHT_HEAT * exh_excess * u_heat[k];
        let heat_excess_t = max_f64(0.0, t_next - (settings.temp_min_c + 1.0));
        cost += W_HEAT_OVER * u_heat[k] * heat_excess_t * heat_excess_t;

        // 6. Actuator switching / wear penalty
        let de = u_exh[k] - pe;
        let dl = u_led[k] - pl;
        let dh = u_hum[k] - ph;
        let dht = u_heat[k] - pht;
        cost += W_SWITCH * (de * de + dl * dl + dh * dh + dht * dht);

        pe = u_exh[k];
        pl = u_led[k];
        ph = u_hum[k];
        pht = u_heat[k];
    }

    cost += min_f64(0.05, 0.001 * (u_exh[0] + u_hum[0]));
    cost
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_ports() -> [u8; UIS_PORT_COUNT] {
        [
            DEVICE_EXHAUST_FAN,
            DEVICE_CIRCULATION_FAN,
            DEVICE_GROW_LIGHT,
            DEVICE_HUMIDIFIER,
            DEVICE_HEATER,
            DEVICE_WATER_PUMP,
            DEVICE_NONE,
            DEVICE_NONE,
        ]
    }

    fn veg_settings() -> MpcSettings {
        let d = StageDefaults::for_stage(STAGE_VEG);
        MpcSettings {
            target_vpd_kpa: d.target_vpd_kpa,
            target_dli: d.target_dli,
            photoperiod_hours: d.photoperiod_hours,
            max_ppfd: 900.0,
            temp_min_c: d.temp_min_c,
            temp_max_c: d.temp_max_c,
            min_air_exchange_level: 1,
            canopy_area_m2: 1.48,
            installed_led_watts: 500.0,
            energy_cost_per_kwh: 0.18,
            water_cost_per_l: 0.002,
            nutrient_cost_per_g: 0.015,
        }
    }

    #[test]
    fn dark_period_forces_grow_light_off() {
        let mut mpc = MpcController::new(19.0 * 3600.0, 1);
        let sys_id = SysIdState::new();
        let bio = PlantBioState::new(crate::plant_bio::CROP_LEAFY_GREENS, 1.48);
        let res = mpc.solve_step(
            300.0,
            22.0,
            58.0,
            20.0,
            45.0,
            Some(450.0),
            Some(42.0),
            &standard_ports(),
            &veg_settings(),
            &sys_id,
            &bio,
        );
        assert_eq!(res.port_levels[2], 0);
        assert!(res.port_levels[0] >= 1);
    }

    #[test]
    fn anti_fighting_caps_exhaust_when_humidifying_dry_air() {
        let mut mpc = MpcController::new(8.0 * 3600.0, 1);
        let sys_id = SysIdState::new();
        let bio = PlantBioState::new(crate::plant_bio::CROP_LEAFY_GREENS, 1.48);
        // High VPD (26 C, 35% RH => VPD ~2.18 kPa) with dry outside air (22 C, 30% RH).
        let res = mpc.solve_step(
            300.0,
            26.0,
            35.0,
            22.0,
            30.0,
            Some(450.0),
            None,
            &standard_ports(),
            &veg_settings(),
            &sys_id,
            &bio,
        );
        if res.port_levels[3] > 0 {
            assert_eq!(res.port_levels[0], 1, "exhaust should hold at floor during humidification");
        }
    }

    #[test]
    fn high_electricity_cost_dims_led() {
        let mut mpc_cheap = MpcController::new(6.0 * 3600.0, 1);
        let mut mpc_exp = MpcController::new(6.0 * 3600.0, 1);
        let sys_id = SysIdState::new();
        let bio = PlantBioState::new(crate::plant_bio::CROP_LEAFY_GREENS, 1.48);

        let cheap = veg_settings();
        let mut expensive = veg_settings();
        expensive.energy_cost_per_kwh = 4.0;

        let r_cheap = mpc_cheap.solve_step(
            300.0, 23.0, 62.0, 21.0, 48.0, Some(450.0), None, &standard_ports(), &cheap, &sys_id, &bio,
        );
        let r_exp = mpc_exp.solve_step(
            300.0, 23.0, 62.0, 21.0, 48.0, Some(450.0), None, &standard_ports(), &expensive, &sys_id, &bio,
        );
        assert!(r_exp.port_levels[2] <= r_cheap.port_levels[2]);
    }

    #[test]
    fn hysteresis_prevents_small_chatter() {
        assert_eq!(apply_hysteresis(5.4, 5, 1, 10), 5);
        assert_eq!(apply_hysteresis(4.5, 5, 1, 10), 5);
        assert_eq!(apply_hysteresis(5.8, 5, 1, 10), 6);
        assert_eq!(apply_hysteresis(0.0, 1, 1, 10), 1);
    }
}
