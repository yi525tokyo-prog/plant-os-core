//! Pure `core`-only math, fixed-size linear algebra, and psychrometric routines.
//! Zero external dependencies and full `no_std` compatibility.

pub const LN_2: f64 = 0.693_147_180_559_945_3_f64;

#[inline]
pub fn fabs(x: f64) -> f64 {
    if x < 0.0 {
        -x
    } else if x == 0.0 {
        0.0
    } else {
        x
    }
}

#[inline]
pub fn min_f64(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
pub fn max_f64(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
pub fn round_i64(x: f64) -> i64 {
    if x >= 0.0 {
        (x + 0.5) as i64
    } else {
        (x - 0.5) as i64
    }
}

#[inline]
pub fn clamp_level_u8(x: f64) -> u8 {
    let r = round_i64(clamp(x, 0.0, 10.0));
    if r < 0 {
        0
    } else if r > 10 {
        10
    } else {
        r as u8
    }
}

/// Square root using IEEE-754 half-exponent initial guess and Newton-Raphson refinement.
pub fn sqrt(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let bits = x.to_bits();
    let guess_bits = (bits >> 1) + 0x1ff8_0000_0000_0000_u64;
    let mut y = f64::from_bits(guess_bits);
    for _ in 0..7 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Natural exponential using range reduction by `ln(2)` and a degree-9 Horner polynomial.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= -708.0 {
        return 0.0;
    }
    if x >= 709.0 {
        return f64::INFINITY;
    }

    let k = round_i64(x / LN_2);
    let r = x - (k as f64) * LN_2;

    // Horner evaluation of sum_{i=0}^{9} r^i / i!
    let mut p = 1.0 / 362_880.0;
    p = p * r + 1.0 / 40_320.0;
    p = p * r + 1.0 / 5_040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;

    let scale_exp = k + 1023;
    if scale_exp <= 0 {
        return 0.0;
    }
    if scale_exp >= 2047 {
        return f64::INFINITY;
    }
    let scale = f64::from_bits((scale_exp as u64) << 52);
    p * scale
}

/// Natural logarithm using IEEE-754 mantissa normalization and an odd-power series.
pub fn ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant_bits = (bits & 0x000f_ffff_ffff_ffff_u64) | (1023_u64 << 52);
    let mut m = f64::from_bits(mant_bits);

    // Normalize m into [sqrt(0.5), sqrt(2)] for rapid series convergence.
    const SQRT_2: f64 = 1.414_213_562_373_095_1_f64;
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }

    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let mut term = u;
    let mut sum = u;
    // Odd powers up to u^15 give < 1e-13 accuracy on [sqrt(0.5), sqrt(2)].
    for denom in [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0] {
        term *= u2;
        sum += term / denom;
    }
    2.0 * sum + (e as f64) * LN_2
}

// ---------------------------------------------------------------------------
// Psychrometric Utilities (Tetens formulation)
// ---------------------------------------------------------------------------

/// Saturation vapor pressure in kPa for air temperature `temp_c` (°C).
#[inline]
pub fn sat_vapor_pressure_kpa(temp_c: f64) -> f64 {
    let t = clamp(temp_c, -30.0, 70.0);
    0.61078 * exp((17.27 * t) / (t + 237.3))
}

/// Vapor Pressure Deficit (kPa) from air temperature (°C) and relative humidity (%).
#[inline]
pub fn calc_vpd_kpa(temp_c: f64, rh_pct: f64) -> f64 {
    let rh = clamp(rh_pct, 0.0, 100.0);
    max_f64(0.0, sat_vapor_pressure_kpa(temp_c) * (1.0 - rh / 100.0))
}

/// Absolute humidity (g/m^3) from air temperature (°C) and relative humidity (%).
#[inline]
pub fn abs_humidity_g_m3(temp_c: f64, rh_pct: f64) -> f64 {
    let t = clamp(temp_c, -30.0, 70.0);
    let rh = clamp(rh_pct, 0.0, 100.0);
    let ea_kpa = sat_vapor_pressure_kpa(t) * (rh / 100.0);
    2167.0 * ea_kpa / (t + 273.15)
}

/// Relative humidity (%) from air temperature (°C) and absolute humidity (g/m^3).
#[inline]
pub fn rh_from_abs_humidity(temp_c: f64, ah_g_m3: f64) -> f64 {
    let t = clamp(temp_c, -30.0, 70.0);
    let ea_kpa = max_f64(0.0, ah_g_m3) * (t + 273.15) / 2167.0;
    let es_kpa = sat_vapor_pressure_kpa(t);
    if es_kpa <= 1e-9 {
        return 50.0;
    }
    clamp(100.0 * (ea_kpa / es_kpa), 5.0, 99.5)
}

// ---------------------------------------------------------------------------
// Fixed-size Stack-allocated Linear Algebra
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct VecN<const N: usize>(pub [f64; N]);

impl<const N: usize> VecN<N> {
    #[inline]
    pub const fn zeros() -> Self {
        Self([0.0; N])
    }

    #[inline]
    pub const fn from_array(data: [f64; N]) -> Self {
        Self(data)
    }

    #[inline]
    pub fn dot(&self, other: &Self) -> f64 {
        let mut s = 0.0;
        for i in 0..N {
            s += self.0[i] * other.0[i];
        }
        s
    }

    #[inline]
    pub fn add(&self, other: &Self) -> Self {
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = self.0[i] + other.0[i];
        }
        Self(out)
    }

    #[inline]
    pub fn sub(&self, other: &Self) -> Self {
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = self.0[i] - other.0[i];
        }
        Self(out)
    }

    #[inline]
    pub fn scale(&self, k: f64) -> Self {
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = self.0[i] * k;
        }
        Self(out)
    }

    #[inline]
    pub fn norm(&self) -> f64 {
        sqrt(self.dot(self))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Mat<const R: usize, const C: usize>(pub [[f64; C]; R]);

impl<const R: usize, const C: usize> Mat<R, C> {
    #[inline]
    pub const fn zeros() -> Self {
        Self([[0.0; C]; R])
    }

    pub fn transpose(&self) -> Mat<C, R> {
        let mut out = [[0.0; R]; C];
        for r in 0..R {
            for c in 0..C {
                out[c][r] = self.0[r][c];
            }
        }
        Mat(out)
    }

    pub fn mul_mat<const K: usize>(&self, other: &Mat<C, K>) -> Mat<R, K> {
        let mut out = [[0.0; K]; R];
        for r in 0..R {
            for c in 0..C {
                let a = self.0[r][c];
                for k in 0..K {
                    out[r][k] += a * other.0[c][k];
                }
            }
        }
        Mat(out)
    }

    pub fn mul_vec(&self, v: &VecN<C>) -> VecN<R> {
        let mut out = [0.0; R];
        for r in 0..R {
            let mut s = 0.0;
            for c in 0..C {
                s += self.0[r][c] * v.0[c];
            }
            out[r] = s;
        }
        VecN(out)
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut out = [[0.0; C]; R];
        for r in 0..R {
            for c in 0..C {
                out[r][c] = self.0[r][c] + other.0[r][c];
            }
        }
        Self(out)
    }

    pub fn sub(&self, other: &Self) -> Self {
        let mut out = [[0.0; C]; R];
        for r in 0..R {
            for c in 0..C {
                out[r][c] = self.0[r][c] - other.0[r][c];
            }
        }
        Self(out)
    }

    pub fn scale(&self, k: f64) -> Self {
        let mut out = [[0.0; C]; R];
        for r in 0..R {
            for c in 0..C {
                out[r][c] = self.0[r][c] * k;
            }
        }
        Self(out)
    }

    pub fn outer(a: &VecN<R>, b: &VecN<C>) -> Self {
        let mut out = [[0.0; C]; R];
        for r in 0..R {
            for c in 0..C {
                out[r][c] = a.0[r] * b.0[c];
            }
        }
        Self(out)
    }
}

impl<const N: usize> Mat<N, N> {
    pub fn identity() -> Self {
        let mut out = [[0.0; N]; N];
        for i in 0..N {
            out[i][i] = 1.0;
        }
        Self(out)
    }

    pub fn diagonal(diag: f64) -> Self {
        let mut out = [[0.0; N]; N];
        for i in 0..N {
            out[i][i] = diag;
        }
        Self(out)
    }
}

/// Matrix inversion via Gauss-Jordan elimination with partial pivoting.
pub fn inv_nxn<const N: usize>(m: &Mat<N, N>) -> Option<Mat<N, N>> {
    let mut a = m.0;
    let mut inv = Mat::<N, N>::identity().0;

    for col in 0..N {
        let mut pivot_row = col;
        let mut max_val = fabs(a[col][col]);
        for row in (col + 1)..N {
            let v = fabs(a[row][col]);
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if max_val < 1e-12 || !max_val.is_finite() {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            inv.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        let inv_pivot = 1.0 / pivot;
        for c in 0..N {
            a[col][c] *= inv_pivot;
            inv[col][c] *= inv_pivot;
        }

        for row in 0..N {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            for c in 0..N {
                a[row][c] -= factor * a[col][c];
                inv[row][c] -= factor * inv[col][c];
            }
        }
    }

    Some(Mat(inv))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_math_accuracy() {
        for x in [0.0, 0.25, 1.0, 2.0, 9.0, 123.456] {
            assert!(fabs(sqrt(x) - x.sqrt()) < 1e-10);
        }
        for x in [-10.0, -2.5, -0.1, 0.0, 0.1, 1.5, 5.0, 10.0] {
            let rel = fabs(exp(x) - x.exp()) / max_f64(1.0, x.exp());
            assert!(rel < 1e-10, "exp({}) rel err {}", x, rel);
        }
        for x in [0.01, 0.25, 0.5, 1.0, 1.4, 2.0, 10.0, 100.0] {
            assert!(fabs(ln(x) - x.ln()) < 1e-10, "ln({}) err", x);
        }
    }

    #[test]
    fn matrix_inverse_identity() {
        let m = Mat([
            [4.0, 1.0, 0.5, 0.0],
            [1.0, 3.0, 0.2, 0.1],
            [0.5, 0.2, 2.5, 0.3],
            [0.0, 0.1, 0.3, 5.0],
        ]);
        let inv = inv_nxn(&m).expect("matrix should be invertible");
        let prod = m.mul_mat(&inv);
        for r in 0..4 {
            for c in 0..4 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(fabs(prod.0[r][c] - expected) < 1e-10);
            }
        }
        let singular = Mat([[1.0, 2.0], [2.0, 4.0]]);
        assert!(inv_nxn(&singular).is_none());
    }

    #[test]
    fn psychrometric_round_trip() {
        for &(t, rh) in &[(18.0, 45.0), (24.0, 62.0), (28.0, 55.0), (22.0, 75.0)] {
            let ah = abs_humidity_g_m3(t, rh);
            let rh_back = rh_from_abs_humidity(t, ah);
            assert!(fabs(rh_back - rh) < 1e-6);
            let vpd = calc_vpd_kpa(t, rh);
            assert!(vpd > 0.0 && vpd < sat_vapor_pressure_kpa(t));
        }
    }
}
