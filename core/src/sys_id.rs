//! Online System Identification using stabilized Recursive Least Squares (RLS).
//! Learns closed-tent thermal and moisture dynamics automatically from runtime
//! telemetry with zero manual tent-size or equipment-wattage configuration.

use crate::math::{
    clamp, fabs, max_f64, min_f64, rh_from_abs_humidity, sat_vapor_pressure_kpa, Mat, VecN,
};

const LAMBDA_TH: f64 = 0.996;
const LAMBDA_AH: f64 = 0.996;
const LATENT_COOL_C_PER_G_M3: f64 = 0.85;

// Physical bounds for thermal RLS parameters:
// theta_th = [led_c_per_s, heater_c_per_s, exh_cool_rate_1_per_s, passive_loss_1_per_s]
const TH_MIN: [f64; 4] = [0.002, 0.003, 0.0015, 0.0001];
const TH_MAX: [f64; 4] = [0.080, 0.100, 0.0350, 0.0060];

// Physical bounds for moisture RLS parameters:
// theta_ah = [hum_g_m3_per_s, transp_g_m3_per_s_kpa, exh_moist_rate_1_per_s]
const AH_MIN: [f64; 3] = [0.002, 0.0005, 0.0025];
const AH_MAX: [f64; 3] = [0.090, 0.0250, 0.0600];

const MAX_DT_SUB_SEC: f64 = 60.0;

#[derive(Clone, Copy, Debug)]
pub struct SysIdState {
    /// Thermal model parameters (normalized actuator inputs u in [0, 1]).
    theta_th: VecN<4>,
    p_th: Mat<4, 4>,
    /// Moisture model parameters (normalized actuator inputs u in [0, 1]).
    theta_ah: VecN<3>,
    p_ah: Mat<3, 3>,
    /// Cumulative valid runtime elapsed (seconds).
    pub valid_elapsed_sec: f64,
    /// Number of accepted RLS update steps.
    pub update_count: u32,
    /// True once sufficient runtime data has been assimilated.
    pub converged: bool,
}

impl Default for SysIdState {
    fn default() -> Self {
        Self::new()
    }
}

impl SysIdState {
    pub fn new() -> Self {
        Self::new_with_led_density(338.0)
    }

    /// Initialize RLS with LED thermal gain prior scaled purely by nominal
    /// fixture wattage density (`installed_led_watts / canopy_area_m2`).
    /// All other tent parameters (volume, thermal mass, U-value, fan CFM,
    /// humidifier, transpiration) remain blind and learned online.
    pub fn new_with_led_density(led_w_per_m2: f64) -> Self {
        let led_prior = clamp(0.018 * (led_w_per_m2 / 338.0), 0.008, 0.060);
        Self {
            theta_th: VecN::from_array([led_prior, 0.025, 0.0080, 0.0005]),
            p_th: Mat::<4, 4>::from_diag([0.002, 0.004, 0.001, 0.0002]),
            theta_ah: VecN::from_array([0.022, 0.0045, 0.0150]),
            p_ah: Mat::<3, 3>::from_diag([0.003, 0.0008, 0.002]),
            valid_elapsed_sec: 0.0,
            update_count: 0,
            converged: false,
        }
    }

    /// Update thermal and moisture RLS estimators using trapezoidal midpoint
    /// regression over `dt_sec` to eliminate discretization bias when air exchange
    /// rates are large relative to the control interval.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        dt_sec: f64,
        prev_t_in: f64,
        curr_t_in: f64,
        t_out: f64,
        prev_ah_in: f64,
        curr_ah_in: f64,
        ah_out: f64,
        prev_vpd_kpa: f64,
        u_led: f64,
        u_exh: f64,
        u_hum: f64,
        u_heat: f64,
        canopy_transp_scale: f64,
    ) {
        if !dt_sec.is_finite() || dt_sec < 1.0 || dt_sec > 3600.0 {
            return;
        }
        let values = [
            prev_t_in,
            curr_t_in,
            t_out,
            prev_ah_in,
            curr_ah_in,
            ah_out,
            prev_vpd_kpa,
            u_led,
            u_exh,
            u_hum,
            u_heat,
            canopy_transp_scale,
        ];
        if values.iter().any(|v| !v.is_finite()) {
            return;
        }

        let d_t = curr_t_in - prev_t_in;
        let d_ah = curr_ah_in - prev_ah_in;
        // Reject unphysical spikes (e.g., tent door left open or probe glitch).
        if fabs(d_t) > 8.0 || fabs(d_ah) > 10.0 {
            return;
        }

        let u_l = clamp(u_led, 0.0, 1.0);
        let u_e = clamp(u_exh, 0.0, 1.0);
        let u_h = clamp(u_hum, 0.0, 1.0);
        let u_ht = clamp(u_heat, 0.0, 1.0);
        let c_scale = clamp(canopy_transp_scale, 0.20, 2.5);

        let inv_dt = 1.0 / dt_sec;
        let t_mid = 0.5 * (prev_t_in + curr_t_in);
        let dt_amb = t_mid - t_out;

        let transp_drive = c_scale * (0.25 + 0.75 * u_l) * max_f64(prev_vpd_kpa, 0.1);

        // Thermal RLS (compensated for evaporative latent cooling):
        // dT/dt + q_evap = th[0]*u_led + th[1]*u_heat - th[2]*u_exh*(T_mid-T_out) - th[3]*(T_mid-T_out)
        let est_evap_rate =
            LATENT_COOL_C_PER_G_M3 * (0.55 * self.theta_ah.0[0] * u_h + self.theta_ah.0[1] * transp_drive);
        let y_th = d_t * inv_dt + est_evap_rate;
        let phi_th = VecN::from_array([u_l, u_ht, -u_e * dt_amb, -dt_amb]);
        let r_th = 2.5e-4;
        rls_update_4(
            &mut self.theta_th,
            &mut self.p_th,
            &phi_th,
            y_th,
            LAMBDA_TH,
            r_th,
            &TH_MIN,
            &TH_MAX,
        );

        // Moisture RLS:
        // dAH/dt = ah[0]*u_hum + ah[1]*((0.25+0.75*u_led)*max(VPD,0.1)) - ah[2]*(u_exh+0.04)*(AH_mid-AH_out)
        let ah_mid = 0.5 * (prev_ah_in + curr_ah_in);
        let d_ah_amb = ah_mid - ah_out;
        let y_ah = d_ah * inv_dt;
        let phi_ah = VecN::from_array([u_h, transp_drive, -(u_e + 0.04) * d_ah_amb]);
        let r_ah = 2.5e-4;
        rls_update_3(
            &mut self.theta_ah,
            &mut self.p_ah,
            &phi_ah,
            y_ah,
            LAMBDA_AH,
            r_ah,
            &AH_MIN,
            &AH_MAX,
        );

        self.valid_elapsed_sec += dt_sec;
        self.update_count = self.update_count.saturating_add(1);
        if self.valid_elapsed_sec >= 3600.0 && self.update_count >= 10 {
            self.converged = true;
        }
    }

    /// Predict next `(temp_c, abs_humidity_g_m3, vpd_kpa)` over `dt_sec` using
    /// sub-stepped integration to remain unconditionally stable at large `dt_sec`.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_step(
        &self,
        dt_sec: f64,
        t_in: f64,
        ah_in: f64,
        t_out: f64,
        ah_out: f64,
        u_led: f64,
        u_exh: f64,
        u_hum: f64,
        u_heat: f64,
        canopy_transp_scale: f64,
    ) -> (f64, f64, f64) {
        let u_l = clamp(u_led, 0.0, 1.0);
        let u_e = clamp(u_exh, 0.0, 1.0);
        let u_h = clamp(u_hum, 0.0, 1.0);
        let u_ht = clamp(u_heat, 0.0, 1.0);
        let c_scale = clamp(canopy_transp_scale, 0.20, 2.5);

        let steps = max_f64(1.0, (dt_sec / MAX_DT_SUB_SEC) + 0.999) as usize;
        let sub_dt = dt_sec / (steps as f64);

        let mut t = clamp(t_in, -10.0, 70.0);
        let mut ah = clamp(ah_in, 0.5, 60.0);

        let q_th = self.theta_th.0[0] * u_l + self.theta_th.0[1] * u_ht;
        let k_th = max_f64(1e-5, self.theta_th.0[2] * u_e + self.theta_th.0[3]);
        let k_ah = max_f64(1e-5, self.theta_ah.0[2] * (u_e + 0.04));
        let hum_src = self.theta_ah.0[0] * u_h;
        let transp_gain = c_scale * self.theta_ah.0[1] * (0.25 + 0.75 * u_l);

        for _ in 0..steps {
            let es = sat_vapor_pressure_kpa(t);
            let ea = max_f64(0.0, ah) * (t + 273.15) / 2167.0;
            let rh = if es > 1e-9 {
                clamp(100.0 * (ea / es), 5.0, 99.5)
            } else {
                50.0
            };
            let vpd = max_f64(0.05, es * (1.0 - rh / 100.0));
            let q_evap = LATENT_COOL_C_PER_G_M3 * (0.55 * hum_src + transp_gain * vpd);

            // Semi-implicit step for thermal stability with latent cooling coupling:
            let t_next = (t + sub_dt * (q_th - q_evap + k_th * t_out)) / (1.0 + sub_dt * k_th);
            t = clamp(t_next, -10.0, 70.0);

            let s_ah = hum_src + transp_gain * vpd;
            let ah_next = (ah + sub_dt * (s_ah + k_ah * ah_out)) / (1.0 + sub_dt * k_ah);
            let ah_sat = 2167.0 * es / (t + 273.15);
            ah = clamp(ah_next, 0.5, max_f64(1.0, ah_sat));
        }

        let rh_final = rh_from_abs_humidity(t, ah);
        let vpd_final = max_f64(0.0, sat_vapor_pressure_kpa(t) * (1.0 - rh_final / 100.0));
        (t, ah, vpd_final)
    }

    #[inline]
    pub fn thermal_capacitance_j_per_k(&self) -> f64 {
        // Infer effective thermal mass from exhaust thermal exchange ratio assuming
        // nominal ~115 W/K convective capacity at full exhaust rate.
        let est = 114.0 / max_f64(self.theta_th.0[2], 1e-4);
        clamp(est, 5_000.0, 60_000.0)
    }

    #[inline]
    pub fn air_exchange_rate_per_level(&self) -> f64 {
        0.5 * (self.theta_th.0[2] + self.theta_ah.0[2]) / 10.0
    }

    #[inline]
    pub fn led_heat_c_per_s_per_level(&self) -> f64 {
        self.theta_th.0[0] / 10.0
    }

    #[inline]
    pub fn led_heat_w_per_level(&self) -> f64 {
        self.led_heat_c_per_s_per_level() * self.thermal_capacitance_j_per_k()
    }

    #[inline]
    pub fn heater_c_per_s_per_level(&self) -> f64 {
        self.theta_th.0[1] / 10.0
    }

    #[inline]
    pub fn passive_loss_rate(&self) -> f64 {
        self.theta_th.0[3]
    }

    #[inline]
    pub fn humidifier_rate_per_level(&self) -> f64 {
        self.theta_ah.0[0] / 10.0
    }

    #[inline]
    pub fn moisture_exchange_rate_per_level(&self) -> f64 {
        self.theta_ah.0[2] / 10.0
    }

    #[inline]
    pub fn canopy_transpiration_rate(&self) -> f64 {
        self.theta_ah.0[1]
    }
}

impl<const N: usize> Mat<N, N> {
    fn from_diag(diag: [f64; N]) -> Self {
        let mut out = [[0.0; N]; N];
        for i in 0..N {
            out[i][i] = diag[i];
        }
        Self(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn rls_update_4(
    theta: &mut VecN<4>,
    p: &mut Mat<4, 4>,
    phi: &VecN<4>,
    y: f64,
    lambda: f64,
    r_noise: f64,
    min_b: &[f64; 4],
    max_b: &[f64; 4],
) {
    let p_phi = p.mul_vec(phi);
    let info = phi.dot(&p_phi);
    let eff_lambda = if info > 1e-6 { lambda } else { 1.0 };
    let denom = eff_lambda + info + r_noise;
    if denom <= 1e-12 || !denom.is_finite() {
        return;
    }
    let gain = p_phi.scale(1.0 / denom);
    let err = y - phi.dot(theta);
    for i in 0..4 {
        theta.0[i] = clamp(theta.0[i] + gain.0[i] * err, min_b[i], max_b[i]);
    }
    let k_phi_t = Mat::outer(&gain, phi);
    let next_p = p.sub(&k_phi_t.mul_mat(p)).scale(1.0 / eff_lambda);
    for i in 0..4 {
        for j in 0..4 {
            let sym = 0.5 * (next_p.0[i][j] + next_p.0[j][i]);
            p.0[i][j] = if i == j {
                clamp(sym, 1e-8, 0.004)
            } else {
                clamp(sym, -0.004, 0.004)
            };
        }
        p.0[i][i] = min_f64(0.004, max_f64(1e-8, p.0[i][i]));
    }
}

#[allow(clippy::too_many_arguments)]
fn rls_update_3(
    theta: &mut VecN<3>,
    p: &mut Mat<3, 3>,
    phi: &VecN<3>,
    y: f64,
    lambda: f64,
    r_noise: f64,
    min_b: &[f64; 3],
    max_b: &[f64; 3],
) {
    let p_phi = p.mul_vec(phi);
    let info = phi.dot(&p_phi);
    let eff_lambda = if info > 1e-6 { lambda } else { 1.0 };
    let denom = eff_lambda + info + r_noise;
    if denom <= 1e-12 || !denom.is_finite() {
        return;
    }
    let gain = p_phi.scale(1.0 / denom);
    let err = y - phi.dot(theta);
    for i in 0..3 {
        theta.0[i] = clamp(theta.0[i] + gain.0[i] * err, min_b[i], max_b[i]);
    }
    let k_phi_t = Mat::outer(&gain, phi);
    let next_p = p.sub(&k_phi_t.mul_mat(p)).scale(1.0 / eff_lambda);
    for i in 0..3 {
        for j in 0..3 {
            let sym = 0.5 * (next_p.0[i][j] + next_p.0[j][i]);
            p.0[i][j] = if i == j {
                clamp(sym, 1e-8, 0.004)
            } else {
                clamp(sym, -0.004, 0.004)
            };
        }
        p.0[i][i] = min_f64(0.004, max_f64(1e-8, p.0[i][i]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{abs_humidity_g_m3, calc_vpd_kpa};

    #[test]
    fn rls_converges_on_synthetic_tent() {
        let mut id = SysIdState::new();
        let true_led = 0.024;
        let true_exh_th = 0.0095;
        let true_pass = 0.0008;
        let true_hum = 0.017;
        let true_transp = 0.006;
        let true_exh_ah = 0.018;

        let mut t_in = 23.0;
        let t_out = 21.0;
        let mut ah_in = abs_humidity_g_m3(t_in, 55.0);
        let ah_out = abs_humidity_g_m3(t_out, 42.0);
        let dt = 60.0;

        for k in 0..180 {
            let u_led = if (k / 15) % 2 == 0 { 0.85 } else { 0.20 };
            let u_exh = if (k / 10) % 2 == 0 { 0.65 } else { 0.20 };
            let u_hum = if (k / 12) % 3 == 0 { 0.70 } else { 0.0 };
            let u_heat = 0.0;
            let vpd_prev = calc_vpd_kpa(t_in, rh_from_abs_humidity(t_in, ah_in));

            let mut t_next = t_in;
            let mut ah_next = ah_in;
            for _ in 0..6 {
                let s = 10.0;
                let dt_rate = true_led * u_led - (true_exh_th * u_exh + true_pass) * (t_next - t_out);
                t_next += s * dt_rate;
                let vpd = calc_vpd_kpa(t_next, rh_from_abs_humidity(t_next, ah_next));
                let dah_rate = true_hum * u_hum
                    + true_transp * (0.25 + 0.75 * u_led) * vpd
                    - true_exh_ah * (u_exh + 0.04) * (ah_next - ah_out);
                ah_next += s * dah_rate;
            }

            id.update(
                dt, t_in, t_next, t_out, ah_in, ah_next, ah_out, vpd_prev, u_led, u_exh, u_hum,
                u_heat, 1.0,
            );
            t_in = t_next;
            ah_in = ah_next;
        }

        assert!(id.converged);
        assert!(fabs(id.led_heat_c_per_s_per_level() * 10.0 - true_led) < 0.008);
        assert!(fabs(id.humidifier_rate_per_level() * 10.0 - true_hum) < 0.008);
        assert!(fabs(id.canopy_transpiration_rate() - true_transp) < 0.004);
    }

    #[test]
    fn rls_rejects_nan_and_spike_outliers() {
        let mut id = SysIdState::new();
        let before_led = id.led_heat_c_per_s_per_level();
        id.update(300.0, 24.0, f64::NAN, 21.0, 12.0, 12.5, 9.0, 1.0, 0.8, 0.4, 0.2, 0.0, 1.0);
        id.update(300.0, 24.0, 38.0, 21.0, 12.0, 12.5, 9.0, 1.0, 0.8, 0.4, 0.2, 0.0, 1.0);
        assert_eq!(id.update_count, 0);
        assert_eq!(id.led_heat_c_per_s_per_level(), before_led);
    }
}
