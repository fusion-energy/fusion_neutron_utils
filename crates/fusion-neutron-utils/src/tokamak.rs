//! The shape of a tokamak plasma.
//!
//! It is the one in C. Fausser et al., Fusion Eng. Des. 87, 787 (2012).

use std::f64::consts::{PI, TAU};

use crate::{check_finite, Error};

/// Poloidal points on a flux surface for its volume and peak.
const POLOIDAL_POINTS: usize = 256;
/// Allowance on the peak for what lies between those points and between the
/// surfaces of a shell.
pub(crate) const PEAK_MARGIN: f64 = 1.01;

/// A tokamak plasma shape: nested flux surfaces with elongation,
/// triangularity and a Shafranov shift. Lengths in cm, angles in radians.
///
/// The flux surface at normalised radius `rho` in [0, 1] -- 0 on the
/// magnetic axis, 1 on the plasma boundary -- has minor radius
/// `a = rho * minor_radius`, and at poloidal angle `theta` lies at
///
/// ```text
/// R = major_radius + a cos(theta + triangularity sin(theta)) + shafranov_factor (1 - rho^2)
/// Z = elongation a sin(theta) + vertical_shift
/// ```
///
/// The Shafranov shift moves the magnetic axis out by `shafranov_factor` and
/// falls off quadratically to zero on the boundary.
///
/// [`TokamakShape::new`] checks the parameters, and deserialising does the
/// same, so every shape is a valid one.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "TokamakShapeData"))]
pub struct TokamakShape {
    major_radius: f64,
    minor_radius: f64,
    elongation: f64,
    triangularity: f64,
    shafranov_factor: f64,
    vertical_shift: f64,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct TokamakShapeData {
    major_radius: f64,
    minor_radius: f64,
    elongation: f64,
    triangularity: f64,
    shafranov_factor: f64,
    #[serde(default)]
    vertical_shift: f64,
}

#[cfg(feature = "serde")]
impl TryFrom<TokamakShapeData> for TokamakShape {
    type Error = Error;

    fn try_from(d: TokamakShapeData) -> Result<Self, Error> {
        Self::new(d.major_radius, d.minor_radius, d.elongation, d.triangularity, d.shafranov_factor, d.vertical_shift)
    }
}

impl TokamakShape {
    /// Build and check a shape: every parameter finite, a positive major
    /// radius, minor radius and elongation, the minor radius below the major
    /// radius, the triangularity in [-1, 1] and the Shafranov factor less than
    /// half the minor radius either way.
    pub fn new(
        major_radius: f64,
        minor_radius: f64,
        elongation: f64,
        triangularity: f64,
        shafranov_factor: f64,
        vertical_shift: f64,
    ) -> Result<Self, Error> {
        for (name, value) in [
            ("major_radius", major_radius),
            ("minor_radius", minor_radius),
            ("elongation", elongation),
            ("triangularity", triangularity),
            ("shafranov_factor", shafranov_factor),
            ("vertical_shift", vertical_shift),
        ] {
            check_finite(name, value)?;
        }
        if major_radius <= 0.0 {
            return Err(Error::new(format!("major_radius must be positive (got {major_radius})")));
        }
        if minor_radius <= 0.0 {
            return Err(Error::new(format!("minor_radius must be positive (got {minor_radius})")));
        }
        if minor_radius >= major_radius {
            return Err(Error::new(format!(
                "minor_radius must be less than major_radius (got {minor_radius} >= \
                 {major_radius})"
            )));
        }
        if elongation <= 0.0 {
            return Err(Error::new(format!("elongation must be positive (got {elongation})")));
        }
        if !(-1.0..=1.0).contains(&triangularity) {
            return Err(Error::new(format!("triangularity must be between -1 and 1 (got {triangularity})")));
        }
        if shafranov_factor.abs() >= 0.5 * minor_radius {
            return Err(Error::new(format!(
                "abs(shafranov_factor) must be less than half the minor radius (got {} >= {})",
                shafranov_factor.abs(),
                0.5 * minor_radius
            )));
        }
        Ok(Self { major_radius, minor_radius, elongation, triangularity, shafranov_factor, vertical_shift })
    }

    /// Plasma major radius (cm).
    pub fn major_radius(&self) -> f64 {
        self.major_radius
    }

    /// Plasma minor radius (cm).
    pub fn minor_radius(&self) -> f64 {
        self.minor_radius
    }

    /// Plasma elongation (dimensionless).
    pub fn elongation(&self) -> f64 {
        self.elongation
    }

    /// Plasma triangularity (dimensionless).
    pub fn triangularity(&self) -> f64 {
        self.triangularity
    }

    /// Shafranov factor (cm): the outward radial shift of the magnetic axis.
    pub fn shafranov_factor(&self) -> f64 {
        self.shafranov_factor
    }

    /// Height of the magnetic axis above `Z = 0` (cm).
    pub fn vertical_shift(&self) -> f64 {
        self.vertical_shift
    }

    /// `(R, Z)` in cm on the flux surface at normalised radius `rho` (0 on
    /// the magnetic axis, 1 on the boundary), at poloidal angle `theta`.
    pub fn point(&self, rho: f64, theta: f64) -> (f64, f64) {
        let (r, z, _) = self.point_and_volume(rho, theta);
        (r, z)
    }

    /// [`TokamakShape::point`] and the volume element there per
    /// `drho dtheta dphi` (cm^3), `R |d(R, Z)/d(rho, theta)|`.
    pub(crate) fn point_and_volume(&self, rho: f64, theta: f64) -> (f64, f64, f64) {
        let a = rho * self.minor_radius;
        let (sin, cos) = theta.sin_cos();
        // The poloidal angle after triangularity.
        let (sin_t, cos_t) = (theta + self.triangularity * sin).sin_cos();
        let r = self.major_radius + a * cos_t + self.shafranov_factor * (1.0 - rho * rho);
        let z = self.elongation * a * sin + self.vertical_shift;

        let r_rho = self.minor_radius * cos_t - 2.0 * self.shafranov_factor * rho;
        let r_theta = -a * sin_t * (1.0 + self.triangularity * cos);
        let z_rho = self.elongation * self.minor_radius * sin;
        let z_theta = self.elongation * a * cos;
        (r, z, r * (r_rho * z_theta - r_theta * z_rho).abs())
    }

    /// At `rho`: the volume derivative `dV/drho` over a toroidal `angle`, and
    /// the largest volume element over `rho` on the surface.
    pub(crate) fn surface_volume_and_peak(&self, rho: f64, angle: f64) -> (f64, f64) {
        // Periodic and analytic in theta, so the trapezoid rule is exact to
        // rounding.
        let step = TAU / POLOIDAL_POINTS as f64;
        let (sum, peak) = (0..POLOIDAL_POINTS)
            .map(|i| self.point_and_volume(rho, i as f64 * step).2)
            .fold((0.0, 0.0_f64), |(sum, peak), v| (sum + v, peak.max(v)));
        (sum * step * angle, peak / rho)
    }

    /// The flux surface `rho` as a Fourier series in `theta`: `(m, n)` modes
    /// and coefficients (cm) for `R` and for `Z`, in the convention of
    /// [`StellaratorShape::surface_modes`](crate::StellaratorShape::surface_modes)
    /// with one field period. The shape is axisymmetric, so every mode has
    /// `n = 0`: `R` takes the cosines (`m >= 0`) and `Z` the one sine
    /// (`m = -1`), and a constant if there is a vertical shift.
    ///
    /// With `d` the triangularity, the Jacobi-Anger expansion
    /// `exp(i d sin t) = sum_k J_k(d) exp(i k t)` gives
    /// `cos(t + d sin t) = -J_1(d) + sum_(m >= 1) (J_(m-1)(d) - (-1)^m J_(m+1)(d)) cos(m t)`.
    /// For `|d| <= 1`, `|J_k(d)| <= (|d| / 2)^k / k!`, so the coefficients
    /// fall off factorially, and the series stops where the modes left out
    /// add up to less than 1e-16 of the major radius: by `m = 15` for any
    /// valid shape.
    #[allow(clippy::type_complexity)]
    pub fn surface_modes(&self, rho: f64) -> (Vec<[i32; 2]>, Vec<f64>, Vec<[i32; 2]>, Vec<f64>) {
        let a = rho * self.minor_radius;
        let bessel: Vec<f64> = (0..=MAX_SURFACE_MODE + 1).map(|k| bessel_j(k, self.triangularity)).collect();
        let mut r_mn: Vec<f64> = (0..=MAX_SURFACE_MODE)
            .map(|m| match m {
                0 => -a * bessel[1],
                _ if m % 2 == 0 => a * (bessel[m - 1] - bessel[m + 1]),
                _ => a * (bessel[m - 1] + bessel[m + 1]),
            })
            .collect();
        let mut left_out = 0.0;
        while let Some(&last) = r_mn.last() {
            if r_mn.len() <= 2 || left_out + last.abs() >= 1e-16 * self.major_radius {
                break;
            }
            left_out += last.abs();
            r_mn.pop();
        }
        r_mn[0] += self.major_radius + self.shafranov_factor * (1.0 - rho * rho);
        let r_modes = (0..r_mn.len() as i32).map(|m| [m, 0]).collect();
        let (mut z_modes, mut z_mn) = (vec![[-1, 0]], vec![self.elongation * a]);
        if self.vertical_shift != 0.0 {
            z_modes.push([0, 0]);
            z_mn.push(self.vertical_shift);
        }
        (r_modes, r_mn, z_modes, z_mn)
    }

    /// Plasma volume (cm^3): the volume inside the boundary `rho = 1`.
    pub fn volume(&self) -> f64 {
        // Green's theorem turns the integral of R over the cross-section into
        // the boundary integral of R^2 / 2 dZ, so the volume 2 pi int R dA is
        // pi times the boundary integral of R^2 dZ. The Shafranov shift is
        // zero on the boundary, where R = R0 + a cos(t + d sin t) and
        // Z = k a sin t. The integrand is periodic and analytic in t, so the
        // trapezoid rule converges exponentially: it is exact for every
        // Fourier mode below POINTS, and the modes of R^2 fall off like the
        // Bessel functions J_n(2 d), as 1 / n! for |d| <= 1.
        const POINTS: usize = 64;
        let step = TAU / POINTS as f64;
        let sum: f64 = (0..POINTS)
            .map(|i| {
                let t = step * i as f64;
                let (r, _) = self.point(1.0, t);
                r * r * t.cos()
            })
            .sum();
        PI * self.elongation * self.minor_radius * step * sum
    }
}

/// Highest poloidal mode [`TokamakShape::surface_modes`] computes. Its
/// series has converged well before this for any valid triangularity.
const MAX_SURFACE_MODE: usize = 24;

/// Bessel function `J_k(x)` for `|x| <= 1`, by its power series
/// `sum_j (-1)^j (x/2)^(2j+k) / (j! (j+k)!)`. Each term is at most a quarter
/// of the one before and opposite in sign, so nothing cancels, and a dozen
/// terms reach round-off.
fn bessel_j(k: usize, x: f64) -> f64 {
    let half = 0.5 * x;
    let mut term = (1..=k).fold(1.0, |t, j| t * half / j as f64);
    let mut sum = term;
    for j in 1..=12 {
        term *= -half * half / (j * (j + k)) as f64;
        sum += term;
    }
    sum
}
