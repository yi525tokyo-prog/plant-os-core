//! Biophysical crop growth, stomatal conductance, and root-zone nutrient kinetics
//! engine for Plant-OS Core.
//!
//! - Zero external dependencies, `#![no_std]` compatible, zero heap allocations.
//! - Couples Farquhar-style rectangular hyperbola assimilation, Jarvis-Stewart
//!   stomatal conductance, Beer-Lambert interception, Michaelis-Menten nutrient
//!   uptake, and Q10 respiration to thermodynamic HVAC/LED control.

use crate::math::{clamp, exp, ln, max_f64};

pub const CROP_LEAFY_GREENS: u8 = 0;
pub const CROP_FRUITING: u8 = 1;
pub const CROP_ROOT_OR_HERB: u8 = 2;
pub const CROP_CUSTOM: u8 = 3;

const K_EC_PER_G_PER_L: f64 = 1.5625;
const KM_EC_MS: f64 = 0.35;
const K_EXT_BEER: f64 = 0.65;
const LAI_MIN: f64 = 0.15;
const LAI_MAX: f64 = 5.0;
const PHOTO_INHIB_PPFD: f64 = 680.0;
const DEFAULT_CO2_PPM: f64 = 450.0;

#[derive(Clone, Copy, Debug)]
pub struct CropParams {
    pub a_max: f64,
    pub alpha_qe: f64,
    pub km_co2: f64,
    pub t_opt_c: f64,
    pub t_width_c: f64,
    pub vpd_opt_kpa: f64,
    pub ec_opt_ms: f64,
    pub sla_m2_per_g: f64,
    pub harvest_index: f64,
    pub dry_matter_frac: f64,
    pub r_maint_20_per_s: f64,
    pub q10: f64,
    pub yg_conv: f64,
    pub base_uptake_g_per_m2_hr: f64,
}

impl CropParams {
    pub fn for_profile(profile: u8) -> Self {
        match profile {
            CROP_FRUITING => Self {
                a_max: 28.0,
                alpha_qe: 0.060,
                km_co2: 240.0,
                t_opt_c: 24.5,
                t_width_c: 9.0,
                vpd_opt_kpa: 1.10,
                ec_opt_ms: 2.2,
                sla_m2_per_g: 0.022,
                harvest_index: 0.65,
                dry_matter_frac: 0.075,
                r_maint_20_per_s: 0.018 / 86_400.0,
                q10: 2.0,
                yg_conv: 0.70,
                base_uptake_g_per_m2_hr: 0.16,
            },
            CROP_ROOT_OR_HERB => Self {
                a_max: 20.0,
                alpha_qe: 0.062,
                km_co2: 210.0,
                t_opt_c: 23.0,
                t_width_c: 8.5,
                vpd_opt_kpa: 1.00,
                ec_opt_ms: 1.3,
                sla_m2_per_g: 0.028,
                harvest_index: 0.80,
                dry_matter_frac: 0.09,
                r_maint_20_per_s: 0.016 / 86_400.0,
                q10: 2.0,
                yg_conv: 0.72,
                base_uptake_g_per_m2_hr: 0.09,
            },
            _ => Self {
                // LeafyGreens default (and base template for Custom)
                a_max: 22.0,
                alpha_qe: 0.065,
                km_co2: 220.0,
                t_opt_c: 22.5,
                t_width_c: 8.5,
                vpd_opt_kpa: 0.95,
                ec_opt_ms: 1.4,
                sla_m2_per_g: 0.032,
                harvest_index: 0.85,
                dry_matter_frac: 0.06,
                r_maint_20_per_s: 0.015 / 86_400.0,
                q10: 2.0,
                yg_conv: 0.72,
                base_uptake_g_per_m2_hr: 0.11,
            },
        }
    }
}

/// Stateless preview result returned by `PlantBioState::predict_step`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BioStepPreview {
    pub leaf_temp_c: f64,
    pub stomatal_conductance: f64,
    pub a_net_umol_m2_s: f64,
    pub delta_dry_g: f64,
    pub delta_fresh_g: f64,
    pub water_evap_l: f64,
    pub water_added_l: f64,
    pub nutrient_uptake_g: f64,
    pub nutrient_added_g: f64,
    pub next_water_l: f64,
    pub next_salt_mass_g: f64,
    pub next_root_ec_ms: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct PlantBioState {
    pub params: CropParams,
    pub canopy_area_m2: f64,
    pub struct_dry_mass_g: f64,
    pub non_struct_dry_mass_g: f64,
    pub lai: f64,
    pub root_ec_ms: f64,
    pub root_water_l: f64,
    pub root_salt_mass_g: f64,
    pub stomatal_conductance: f64,
    pub cumulative_water_l: f64,
    pub cumulative_nutrient_g: f64,
    pub cumulative_energy_kwh: f64,
}

impl PlantBioState {
    pub fn new(crop_profile: u8, canopy_area_m2: f64) -> Self {
        let params = CropParams::for_profile(crop_profile);
        let area = clamp(canopy_area_m2, 0.25, 10_000.0);
        let struct_dry = 6.0 * area;
        let non_struct_dry = 1.5 * area;
        let init_lai = clamp((struct_dry * params.sla_m2_per_g) / area, LAI_MIN, LAI_MAX);
        let root_water_l = 18.0 * area;
        let root_salt_mass_g = (params.ec_opt_ms / K_EC_PER_G_PER_L) * root_water_l;

        Self {
            params,
            canopy_area_m2: area,
            struct_dry_mass_g: struct_dry,
            non_struct_dry_mass_g: non_struct_dry,
            lai: init_lai,
            root_ec_ms: params.ec_opt_ms,
            root_water_l,
            root_salt_mass_g,
            stomatal_conductance: 0.65,
            cumulative_water_l: 0.0,
            cumulative_nutrient_g: 0.0,
            cumulative_energy_kwh: 0.0,
        }
    }

    #[inline]
    pub fn total_dry_mass_g(&self) -> f64 {
        self.struct_dry_mass_g + self.non_struct_dry_mass_g
    }

    #[inline]
    pub fn estimated_fresh_yield_g(&self) -> f64 {
        (self.total_dry_mass_g() * self.params.harvest_index) / self.params.dry_matter_frac
    }

    #[inline]
    pub fn grams_per_kwh(&self) -> f64 {
        if self.cumulative_energy_kwh <= 1e-6 {
            return 0.0;
        }
        self.estimated_fresh_yield_g() / self.cumulative_energy_kwh
    }

    /// Normalized transpiration multiplier feeding dynamic canopy LAI expansion
    /// back into `sys_id.rs` and `mpc.rs`.
    #[inline]
    pub fn canopy_transp_scale(&self) -> f64 {
        let f_abs = 1.0 - exp(-K_EXT_BEER * self.lai);
        clamp(f_abs * (0.35 + 0.65 * self.stomatal_conductance) * 2.2, 0.20, 2.5)
    }

    /// Recommend irrigation/dosing pump PWM level (0..=10) from soil moisture
    /// and soft-sensed root-zone EC drift.
    pub fn irrigation_level(&self, soil_moisture_pct: Option<f64>, was_active: bool) -> u8 {
        let ec_low = self.root_ec_ms < 0.78 * self.params.ec_opt_ms;
        let ec_high = self.root_ec_ms > 1.24 * self.params.ec_opt_ms;
        let ec_ok = self.root_ec_ms >= 0.92 * self.params.ec_opt_ms
            && self.root_ec_ms <= 1.12 * self.params.ec_opt_ms;

        let moisture_low = match soil_moisture_pct {
            Some(m) if m.is_finite() => m < 36.0,
            _ => self.root_water_l < 11.0 * self.canopy_area_m2,
        };
        let moisture_high = match soil_moisture_pct {
            Some(m) if m.is_finite() => m > 50.0,
            _ => self.root_water_l > 16.5 * self.canopy_area_m2,
        };

        let active = if was_active {
            !(moisture_high && ec_ok)
        } else {
            moisture_low || ec_low || ec_high
        };
        if active { 5 } else { 0 }
    }

    /// Pure prediction of biophysical response over `dt_sec` without mutating state.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_step(
        &self,
        dt_sec: f64,
        ppfd: f64,
        t_air_c: f64,
        vpd_kpa: f64,
        co2_ppm: Option<f64>,
        soil_moisture_pct: Option<f64>,
        u_pump: f64,
    ) -> BioStepPreview {
        let p = &self.params;
        let dt = clamp(dt_sec, 0.0, 3600.0);
        let par = clamp(ppfd, 0.0, 2500.0);
        let vpd = max_f64(0.02, vpd_kpa);
        let pump = clamp(u_pump, 0.0, 1.0);

        // Leaf temperature from air temperature + radiative LED load - evaporative cooling.
        let t_leaf = t_air_c + 0.0045 * par * (1.0 - 0.5 * self.stomatal_conductance);

        // Jarvis-Stewart stomatal conductance (0.05..=1.0).
        let f_light_s = 0.08 + 0.92 * (par / (par + 120.0));
        let dvpd = (vpd - p.vpd_opt_kpa) / 0.85;
        let f_vpd = exp(-(dvpd * dvpd));
        let dt_opt = (t_leaf - p.t_opt_c) / p.t_width_c;
        let f_temp = exp(-(dt_opt * dt_opt));

        // Osmotic stress at excessive EC and starvation at very low EC.
        let f_ec = if self.root_ec_ms > p.ec_opt_ms * 1.15 {
            let over = (self.root_ec_ms - p.ec_opt_ms * 1.15) / (p.ec_opt_ms * 1.1);
            clamp(1.0 - 0.45 * over, 0.25, 1.0)
        } else if self.root_ec_ms < p.ec_opt_ms * 0.65 {
            clamp(self.root_ec_ms / (p.ec_opt_ms * 0.65), 0.30, 1.0)
        } else {
            1.0
        };

        let f_soil = match soil_moisture_pct {
            Some(m) if m.is_finite() => {
                if m < 30.0 {
                    clamp(m / 30.0, 0.25, 1.0)
                } else {
                    1.0
                }
            }
            _ => 1.0,
        };

        let gs = clamp(f_light_s * f_vpd * f_temp * f_ec * f_soil, 0.05, 1.0);

        // Beer-Lambert canopy light interception & Farquhar/hyperbola assimilation.
        let f_abs = 1.0 - exp(-K_EXT_BEER * self.lai);
        let par_abs = p.alpha_qe * par * f_abs;
        let f_par = par_abs / (par_abs + p.a_max);
        let f_inhib = if par > PHOTO_INHIB_PPFD {
            clamp(1.0 - 0.00045 * (par - PHOTO_INHIB_PPFD), 0.70, 1.0)
        } else {
            1.0
        };

        let co2 = match co2_ppm {
            Some(c) if c.is_finite() => clamp(c, 150.0, 2000.0),
            _ => DEFAULT_CO2_PPM,
        };
        let co2_eff = max_f64(0.0, co2 - 50.0);
        let f_co2 = co2_eff / (co2_eff + p.km_co2);

        let a_gross = p.a_max * f_par * f_inhib * f_co2 * f_temp * (0.25 + 0.75 * gs) * f_ec;
        let gross_ch2o_g = 30e-6 * a_gross * self.canopy_area_m2 * dt;

        // Q10 maintenance respiration + growth conversion efficiency.
        let total_dry = max_f64(0.1 * self.canopy_area_m2, self.total_dry_mass_g());
        let q10_factor = exp(ln(p.q10) * (t_leaf - 20.0) / 10.0);
        let r_maint_g = p.r_maint_20_per_s * q10_factor * total_dry * dt;

        let net_ch2o_g = gross_ch2o_g - r_maint_g;
        let delta_dry_g = if net_ch2o_g >= 0.0 {
            p.yg_conv * net_ch2o_g
        } else {
            net_ch2o_g
        };
        let delta_fresh_g = (delta_dry_g * p.harvest_index) / p.dry_matter_frac;
        let a_net = if dt > 1e-6 {
            net_ch2o_g / (30e-6 * self.canopy_area_m2 * dt)
        } else {
            0.0
        };

        // Canopy transpiration & Michaelis-Menten root-zone nutrient uptake.
        let transp_g_s = 0.065 * self.canopy_area_m2 * f_abs * gs * max_f64(vpd_kpa, 0.05);
        let water_evap_l = (transp_g_s * dt) / 1000.0;
        let mm_ec = self.root_ec_ms / (KM_EC_MS + max_f64(0.0, self.root_ec_ms));
        let nutrient_uptake_g = p.base_uptake_g_per_m2_hr
            * self.canopy_area_m2
            * f_abs
            * f_temp
            * (0.3 + 0.7 * gs)
            * mm_ec
            * (dt / 3600.0);

        // Smart dosing irrigation pulse (pure water flush when EC is elevated;
        // mass-conserving overflow drain prevents unbounded salt accumulation).
        let water_added_l = 0.002 * self.canopy_area_m2 * pump * dt;
        let dose_ec = if self.root_ec_ms < 0.94 * p.ec_opt_ms {
            1.35 * p.ec_opt_ms
        } else if self.root_ec_ms > 1.10 * p.ec_opt_ms {
            0.0
        } else {
            p.ec_opt_ms
        };
        let nutrient_added_g = (dose_ec / K_EC_PER_G_PER_L) * water_added_l;

        let min_vol = 2.0 * self.canopy_area_m2;
        let max_vol = 22.0 * self.canopy_area_m2;
        let raw_water_l = max_f64(min_vol, self.root_water_l - water_evap_l + water_added_l);
        let mut next_salt_mass_g = max_f64(
            0.05 * self.canopy_area_m2,
            self.root_salt_mass_g - nutrient_uptake_g + nutrient_added_g,
        );
        let next_water_l = if raw_water_l > max_vol {
            // Excess solution overflows/drains at the mixed tank concentration.
            next_salt_mass_g *= max_vol / raw_water_l;
            max_vol
        } else {
            raw_water_l
        };
        let next_root_ec_ms = clamp((K_EC_PER_G_PER_L * next_salt_mass_g) / next_water_l, 0.1, 6.0);

        BioStepPreview {
            leaf_temp_c: t_leaf,
            stomatal_conductance: gs,
            a_net_umol_m2_s: a_net,
            delta_dry_g,
            delta_fresh_g,
            water_evap_l,
            water_added_l,
            nutrient_uptake_g,
            nutrient_added_g,
            next_water_l,
            next_salt_mass_g,
            next_root_ec_ms,
        }
    }

    /// Commit one control interval's biophysical state transition and energy usage.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        dt_sec: f64,
        ppfd: f64,
        t_air_c: f64,
        vpd_kpa: f64,
        co2_ppm: Option<f64>,
        soil_moisture_pct: Option<f64>,
        u_pump: f64,
        step_energy_kwh: f64,
    ) -> BioStepPreview {
        let prev = self.predict_step(
            dt_sec,
            ppfd,
            t_air_c,
            vpd_kpa,
            co2_ppm,
            soil_moisture_pct,
            u_pump,
        );

        // Partition assimilates: 72% structural, 28% non-structural reserves.
        // Dark respiration draws from non-structural reserves first.
        if prev.delta_dry_g >= 0.0 {
            self.struct_dry_mass_g += 0.72 * prev.delta_dry_g;
            self.non_struct_dry_mass_g += 0.28 * prev.delta_dry_g;
        } else {
            let loss = -prev.delta_dry_g;
            if self.non_struct_dry_mass_g >= loss {
                self.non_struct_dry_mass_g -= loss;
            } else {
                let rem = loss - self.non_struct_dry_mass_g;
                self.non_struct_dry_mass_g = 0.0;
                self.struct_dry_mass_g = max_f64(0.5 * self.canopy_area_m2, self.struct_dry_mass_g - rem);
            }
        }

        self.lai = clamp(
            (self.struct_dry_mass_g * self.params.sla_m2_per_g) / self.canopy_area_m2,
            LAI_MIN,
            LAI_MAX,
        );
        self.root_water_l = prev.next_water_l;
        self.root_salt_mass_g = prev.next_salt_mass_g;
        self.root_ec_ms = prev.next_root_ec_ms;
        self.stomatal_conductance = prev.stomatal_conductance;

        self.cumulative_water_l += prev.water_evap_l;
        self.cumulative_nutrient_g += prev.nutrient_uptake_g;
        self.cumulative_energy_kwh += max_f64(0.0, step_energy_kwh);

        prev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_saturation_and_photoinhibition() {
        let bio = PlantBioState::new(CROP_LEAFY_GREENS, 1.48);
        let p_low = bio.predict_step(300.0, 200.0, 22.5, 0.95, Some(450.0), None, 0.0);
        let p_mid = bio.predict_step(300.0, 600.0, 22.5, 0.95, Some(450.0), None, 0.0);
        let p_high = bio.predict_step(300.0, 1200.0, 22.5, 0.95, Some(450.0), None, 0.0);
        assert!(p_mid.delta_dry_g > p_low.delta_dry_g);
        let gain_low = (p_mid.delta_dry_g - p_low.delta_dry_g) / 400.0;
        let gain_high = (p_high.delta_dry_g - p_mid.delta_dry_g) / 600.0;
        assert!(gain_high < gain_low, "marginal gain should decline past saturation");
    }

    #[test]
    fn stomatal_conductance_responds_to_vpd_and_ec_stress() {
        let mut bio = PlantBioState::new(CROP_LEAFY_GREENS, 1.48);
        let ok = bio.predict_step(300.0, 450.0, 22.5, 0.95, Some(450.0), None, 0.0);
        let dry = bio.predict_step(300.0, 450.0, 22.5, 2.40, Some(450.0), None, 0.0);
        assert!(dry.stomatal_conductance < ok.stomatal_conductance * 0.5);

        bio.root_ec_ms = 3.5;
        let salty = bio.predict_step(300.0, 450.0, 22.5, 0.95, Some(450.0), None, 0.0);
        assert!(salty.stomatal_conductance < ok.stomatal_conductance);
    }

    #[test]
    fn diurnal_growth_and_dark_respiration() {
        let mut bio = PlantBioState::new(CROP_LEAFY_GREENS, 1.48);
        let start_yield = bio.estimated_fresh_yield_g();
        let dark = bio.predict_step(300.0, 0.0, 21.0, 0.90, Some(450.0), None, 0.0);
        assert!(dark.delta_dry_g < 0.0, "dark period should respire dry mass");

        for _ in 0..(288 * 10) {
            let ppfd = 450.0;
            bio.advance(300.0, ppfd, 23.0, 0.95, Some(500.0), None, 0.0, 0.02);
        }
        assert!(bio.estimated_fresh_yield_g() > start_yield * 2.0);
        assert!(bio.lai > 0.4);
    }
}
