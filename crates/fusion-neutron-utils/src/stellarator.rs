//! The shape of a stellarator plasma.
//!
//! It is a Fourier-Zernike series in DESC's conventions:
//!
//! ```text
//! R(rho, theta, zeta) = sum R_lmn Z_l^m(rho, theta) F_n(zeta)
//! Z(rho, theta, zeta) = sum Z_lmn Z_l^m(rho, theta) F_n(zeta)
//! ```
//!
//! with `Z_l^m = R_l^|m|(rho) cos(m theta)` for `m >= 0` and
//! `R_l^|m|(rho) sin(|m| theta)` for `m < 0`, and `F_n = cos(n N zeta)` for
//! `n >= 0` and `sin(|n| N zeta)` for `n < 0`, `N` the number of field
//! periods. `R_l^m` is the unnormalised Zernike radial polynomial
//! (`R_l^m(1) = 1`), `rho` the square root of the normalised toroidal flux and
//! `zeta` the cylindrical toroidal angle. DESC's `R_lmn` / `Z_lmn` (times 100,
//! for cm) are these coefficients as they stand.
//!
//! The plasma volume element is `R * tau drho dtheta dzeta` with
//! `tau = R_rho Z_theta - R_theta Z_rho`, evaluated analytically.
//!
//! [`StellaratorShape::from_vmec`] fits a shape to the flux surfaces of a
//! VMEC equilibrium.

mod vmec;

use std::f64::consts::TAU;

use crate::flux_shell::{shell_bounds, GAUSS};
use crate::{check_finite, Error};

/// Radial intervals the volume is integrated over.
const SHELLS: usize = 50;
/// Allowance on the rejection majorant for peaks between grid points.
pub(crate) const MAJORANT_MARGIN: f64 = 1.15;
/// Largest toroidal mode number |n| accepted, sizing the stack tables used
/// while sampling.
const MAX_N: usize = 64;

/// A stellarator plasma shape as a Fourier-Zernike series (see the module
/// docs for the conventions). Lengths in cm.
///
/// [`StellaratorShape::new`] checks the geometry: `R > 0` everywhere and a
/// volume element of one sign, so the surfaces are nested and do not
/// self-intersect. A model file is read with the structural checks only, as
/// it was checked when built.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ShapeData"))]
pub struct StellaratorShape {
    num_field_periods: u32,
    r_modes: Vec<[i32; 3]>,
    r_lmn: Vec<f64>,
    z_modes: Vec<[i32; 3]>,
    z_lmn: Vec<f64>,
    /// How far a shape fitted by [`StellaratorShape::from_vmec`] is from the
    /// surfaces it was fitted to (cm).
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    fit_error: Option<f64>,
    /// Largest |n|, kept so evaluation does not rescan the modes.
    #[cfg_attr(feature = "serde", serde(skip))]
    n_max: usize,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct ShapeData {
    num_field_periods: u32,
    r_modes: Vec<[i32; 3]>,
    r_lmn: Vec<f64>,
    z_modes: Vec<[i32; 3]>,
    z_lmn: Vec<f64>,
    #[serde(default)]
    fit_error: Option<f64>,
}

#[cfg(feature = "serde")]
impl TryFrom<ShapeData> for StellaratorShape {
    type Error = Error;

    fn try_from(d: ShapeData) -> Result<Self, Error> {
        let mut shape = Self::structural(d.num_field_periods, d.r_modes, d.r_lmn, d.z_modes, d.z_lmn)?;
        if let Some(error) = d.fit_error {
            check_finite("fit_error", error)?;
            if error < 0.0 {
                return Err(Error::new(format!("fit_error must not be negative (got {error})")));
            }
        }
        shape.fit_error = d.fit_error;
        Ok(shape)
    }
}

/// Position and poloidal-plane derivatives at one `(rho, theta, zeta)`.
#[derive(Debug, Clone, Copy)]
pub struct ShapePoint {
    pub r: f64,
    pub z: f64,
    pub r_rho: f64,
    pub z_rho: f64,
    pub r_theta: f64,
    pub z_theta: f64,
}

impl ShapePoint {
    /// `R * tau`, the volume element per `drho dtheta dzeta`, signed by the
    /// orientation of the coordinates.
    pub fn jacobian(&self) -> f64 {
        self.r * (self.r_rho * self.z_theta - self.r_theta * self.z_rho)
    }
}

impl StellaratorShape {
    /// Build and check a shape. `r_modes` / `z_modes` are `(l, m, n)` triples
    /// paired with the coefficients `r_lmn` / `z_lmn` (cm).
    pub fn new(
        num_field_periods: u32,
        r_modes: Vec<[i32; 3]>,
        r_lmn: Vec<f64>,
        z_modes: Vec<[i32; 3]>,
        z_lmn: Vec<f64>,
    ) -> Result<Self, Error> {
        let shape = Self::structural(num_field_periods, r_modes, r_lmn, z_modes, z_lmn)?;
        shape.check_geometry()?;
        Ok(shape)
    }

    fn structural(
        num_field_periods: u32,
        r_modes: Vec<[i32; 3]>,
        r_lmn: Vec<f64>,
        z_modes: Vec<[i32; 3]>,
        z_lmn: Vec<f64>,
    ) -> Result<Self, Error> {
        if num_field_periods == 0 {
            return Err(Error::new("num_field_periods must be at least 1"));
        }
        for (name, modes, coefficients) in [("r", &r_modes, &r_lmn), ("z", &z_modes, &z_lmn)] {
            if modes.is_empty() || modes.len() != coefficients.len() {
                return Err(Error::new(format!(
                    "{name}_modes and {name}_lmn must be non-empty and the same length (got {} \
                     and {})",
                    modes.len(),
                    coefficients.len()
                )));
            }
            for &[l, m, n] in modes.iter() {
                if l < m.abs() || (l - m.abs()) % 2 != 0 {
                    return Err(Error::new(format!(
                        "{name}_modes has (l, m, n) = ({l}, {m}, {n}): a Zernike mode needs \
                         l >= |m| and l - |m| even"
                    )));
                }
                if n.unsigned_abs() as usize > MAX_N {
                    return Err(Error::new(format!(
                        "{name}_modes has toroidal mode n = {n}; |n| up to {MAX_N} is supported"
                    )));
                }
            }
            let mut sorted = modes.clone();
            sorted.sort_unstable();
            if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
                return Err(Error::new(format!("{name}_modes lists ({:?}) more than once", w[0])));
            }
            for value in coefficients.iter() {
                check_finite(&format!("{name}_lmn"), *value)?;
            }
        }
        // Sorted by (|m|, l) so evaluation advances one Jacobi recurrence per
        // |m| instead of restarting it for every mode.
        let sort = |modes: Vec<[i32; 3]>, lmn: Vec<f64>| {
            let mut pairs: Vec<_> = modes.into_iter().zip(lmn).collect();
            pairs.sort_by_key(|([l, m, n], _)| (m.abs(), *l, *m, *n));
            pairs.into_iter().unzip()
        };
        let (r_modes, r_lmn) = sort(r_modes, r_lmn);
        let (z_modes, z_lmn) = sort(z_modes, z_lmn);
        let mut shape = Self { num_field_periods, r_modes, r_lmn, z_modes, z_lmn, fit_error: None, n_max: 0 };
        shape.n_max = shape.resolution().2;
        Ok(shape)
    }

    pub fn num_field_periods(&self) -> u32 {
        self.num_field_periods
    }

    pub fn r_modes(&self) -> &[[i32; 3]] {
        &self.r_modes
    }

    pub fn r_lmn(&self) -> &[f64] {
        &self.r_lmn
    }

    pub fn z_modes(&self) -> &[[i32; 3]] {
        &self.z_modes
    }

    pub fn z_lmn(&self) -> &[f64] {
        &self.z_lmn
    }

    /// For a shape fitted by [`StellaratorShape::from_vmec`], the largest
    /// distance (cm) between it and the VMEC surfaces, over every surface
    /// and an angular grid.
    pub fn fit_error(&self) -> Option<f64> {
        self.fit_error
    }

    /// Largest `l`, `|m|` and `|n|` over both series.
    fn resolution(&self) -> (usize, usize, usize) {
        self.r_modes.iter().chain(&self.z_modes).fold((0, 0, 0), |(l, m, n), mode| {
            (l.max(mode[0] as usize), m.max(mode[1].unsigned_abs() as usize), n.max(mode[2].unsigned_abs() as usize))
        })
    }

    /// Evaluate the shape and its `rho` / `theta` derivatives.
    pub fn point(&self, rho: f64, theta: f64, zeta: f64) -> ShapePoint {
        // F_n(zeta) for n = -n_max..=n_max by angle addition, n = 0 in the middle.
        let mut toroidal = [0.0; 2 * MAX_N + 1];
        let (s1, c1) = (self.num_field_periods as f64 * zeta).sin_cos();
        let (mut cos, mut sin) = (1.0, 0.0);
        toroidal[MAX_N] = 1.0;
        for k in 1..=self.n_max {
            (cos, sin) = (cos * c1 - sin * s1, sin * c1 + cos * s1);
            toroidal[MAX_N + k] = cos;
            toroidal[MAX_N - k] = sin;
        }
        let sin_cos = theta.sin_cos();
        let (r, r_rho, r_theta) = series(&self.r_modes, &self.r_lmn, rho, sin_cos, &toroidal);
        let (z, z_rho, z_theta) = series(&self.z_modes, &self.z_lmn, rho, sin_cos, &toroidal);
        ShapePoint { r, z, r_rho, z_rho, r_theta, z_theta }
    }

    /// The flux surface `rho` as a double Fourier series in `(theta, zeta)`:
    /// `(m, n)` modes and coefficients (cm) for `R` and for `Z`, in the same
    /// convention as the shape (`m < 0` selects `sin(|m| theta)`, `n < 0`
    /// selects `sin(|n| N zeta)`). Each coefficient is the shape's
    /// `sum_l R_lmn R_l^|m|(rho)`, so the series is exactly the surface.
    #[allow(clippy::type_complexity)]
    pub fn surface_modes(&self, rho: f64) -> (Vec<[i32; 2]>, Vec<f64>, Vec<[i32; 2]>, Vec<f64>) {
        let collapse = |modes: &[[i32; 3]], lmn: &[f64]| {
            let mut groups = std::collections::BTreeMap::<(i32, i32), Vec<(i32, f64)>>::new();
            for (&[l, m, n], &c) in modes.iter().zip(lmn) {
                groups.entry((m, n)).or_default().push((l, c));
            }
            groups
                .into_iter()
                .map(|((m, n), mut terms)| {
                    terms.sort_by_key(|&(l, _)| l);
                    ([m, n], radial_sum(m.abs(), &terms, rho).0)
                })
                .unzip::<_, _, Vec<_>, Vec<_>>()
        };
        let (r_modes, r_mn) = collapse(&self.r_modes, &self.r_lmn);
        let (z_modes, z_mn) = collapse(&self.z_modes, &self.z_lmn);
        (r_modes, r_mn, z_modes, z_mn)
    }

    /// Plasma volume (cm^3).
    pub fn volume(&self) -> f64 {
        let grid = AngularGrid::new(self, [0.0, TAU]);
        let mut surface = Surface::default();
        let mut volume = 0.0;
        for shell in 0..SHELLS {
            let (lo, hi) = shell_bounds(shell, SHELLS);
            for (x, w) in GAUSS {
                let rho = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x;
                volume += 0.5 * (hi - lo) * w * grid.stats(rho, &mut surface).0;
            }
        }
        volume
    }

    /// Refuse `R <= 0` and a volume element changing sign, which means the
    /// surfaces self-intersect or are not nested.
    fn check_geometry(&self) -> Result<(), Error> {
        let (l_max, _, _) = self.resolution();
        let n_rho = (2 * l_max + 8).max(16);
        let grid = AngularGrid::new(self, [0.0, TAU]);
        let mut surface = Surface::default();
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 1..=n_rho {
            let rho = i as f64 / n_rho as f64;
            grid.surface(rho, &mut surface);
            for p in 0..grid.points {
                let r = surface.r[p];
                if r <= 0.0 {
                    return Err(Error::new(format!(
                        "the plasma reaches R = {r} cm <= 0 at rho = {rho}; check the \
                         coefficients (they should be in cm)"
                    )));
                }
                // Normalised by rho, as the volume element vanishes on the
                // axis.
                let f = surface.jacobian(p) / rho;
                low = low.min(f);
                high = high.max(f);
            }
        }
        if low < 0.0 && high > 0.0 && (-low).min(high) > 1.0e-6 * (-low).max(high) {
            return Err(Error::new(
                "the volume element changes sign inside the plasma: the surfaces \
                 self-intersect or are not nested",
            ));
        }
        if low.abs().max(high.abs()) == 0.0 {
            return Err(Error::new("the shape has zero volume"));
        }
        Ok(())
    }
}

/// A Fourier-Zernike series tabulated on the angular grid: its modes grouped
/// by `(m, n)`, each group's angular factor and theta derivative stored at
/// every grid point, so a surface costs one radial sum per group plus one
/// multiply-add per group and point.
struct TabulatedSeries {
    /// Per `(m, n)` group: `|m|` and the `(l, coefficient)` terms, by `l`.
    columns: Vec<(i32, Vec<(i32, f64)>)>,
    /// `angle[c * points + p]`: the angular factor of group `c` at point `p`.
    angle: Vec<f64>,
    angle_theta: Vec<f64>,
}

impl TabulatedSeries {
    fn new(modes: &[[i32; 3]], lmn: &[f64], nfp: u32, thetas: &[f64], zetas: &[f64]) -> Self {
        let mut groups = std::collections::BTreeMap::<(i32, i32), Vec<(i32, f64)>>::new();
        for (&[l, m, n], &c) in modes.iter().zip(lmn) {
            groups.entry((m, n)).or_default().push((l, c));
        }
        let points = thetas.len() * zetas.len();
        let mut angle = Vec::with_capacity(groups.len() * points);
        let mut angle_theta = Vec::with_capacity(groups.len() * points);
        let mut columns = Vec::with_capacity(groups.len());
        for ((m, n), mut terms) in groups {
            terms.sort_by_key(|t| t.0);
            let a = m.abs() as f64;
            for &theta in thetas {
                let (s, c) = (a * theta).sin_cos();
                let (value, derivative) = if m >= 0 { (c, -a * s) } else { (s, a * c) };
                for &zeta in zetas {
                    let (sz, cz) = (n.unsigned_abs() as f64 * nfp as f64 * zeta).sin_cos();
                    let toroidal = if n >= 0 { cz } else { sz };
                    angle.push(value * toroidal);
                    angle_theta.push(derivative * toroidal);
                }
            }
            columns.push((m.abs(), terms));
        }
        Self { columns, angle, angle_theta }
    }

    /// Accumulate the series and its `rho` / `theta` derivatives at every
    /// grid point of surface `rho`.
    fn surface(&self, rho: f64, value: &mut [f64], d_rho: &mut [f64], d_theta: &mut [f64]) {
        let points = value.len();
        value.fill(0.0);
        d_rho.fill(0.0);
        d_theta.fill(0.0);
        for (c, (alpha, terms)) in self.columns.iter().enumerate() {
            let (a, da) = radial_sum(*alpha, terms, rho);
            let angle = &self.angle[c * points..(c + 1) * points];
            let angle_theta = &self.angle_theta[c * points..(c + 1) * points];
            for p in 0..points {
                value[p] += a * angle[p];
                d_rho[p] += da * angle[p];
                d_theta[p] += a * angle_theta[p];
            }
        }
    }
}

/// `sum c R_l^alpha(rho)` over `terms` (sorted by `l`) and its `rho`
/// derivative, advancing one Jacobi recurrence.
fn radial_sum(alpha: i32, terms: &[(i32, f64)], rho: f64) -> (f64, f64) {
    let x = 1.0 - 2.0 * rho * rho;
    let rho_m = rho.powi(alpha);
    let d_rho_m = if alpha == 0 { 0.0 } else { alpha as f64 * rho.powi(alpha - 1) };
    let (mut k, mut p, mut p_prev, mut dp, mut dp_prev) = (0, 1.0, 0.0, 0.0, 0.0);
    let (mut sum, mut d_sum) = (0.0, 0.0);
    for &(l, c) in terms {
        while k < (l - alpha) / 2 {
            (p_prev, p, dp_prev, dp) = jacobi_step(k + 1, alpha as f64, x, p, p_prev, dp, dp_prev);
            k += 1;
        }
        let sign = if k % 2 == 0 { c } else { -c };
        sum += sign * rho_m * p;
        d_sum += sign * (d_rho_m * p - 4.0 * rho * rho_m * dp);
    }
    (sum, d_sum)
}

/// A shape tabulated on the angular grid over one field period. `R * tau` is
/// a trigonometric polynomial of degree at most `3 |m|max` in theta and
/// `3 |n|max` in `N zeta`: the theta points integrate it exactly, and the
/// zeta points, more than twice its degree, give its exact harmonics in zeta,
/// which integrate exactly over any toroidal sector.
pub(crate) struct AngularGrid {
    n_theta: usize,
    n_zeta: usize,
    nfp: f64,
    /// Toroidal sector `[low, high]` (radians) the volume is taken over.
    sector: [f64; 2],
    points: usize,
    r: TabulatedSeries,
    z: TabulatedSeries,
}

/// One surface evaluated on the angular grid.
#[derive(Default)]
pub(crate) struct Surface {
    r: Vec<f64>,
    r_rho: Vec<f64>,
    r_theta: Vec<f64>,
    z: Vec<f64>,
    z_rho: Vec<f64>,
    z_theta: Vec<f64>,
}

impl Surface {
    fn jacobian(&self, p: usize) -> f64 {
        self.r[p] * (self.r_rho[p] * self.z_theta[p] - self.r_theta[p] * self.z_rho[p])
    }
}

impl AngularGrid {
    pub(crate) fn new(shape: &StellaratorShape, sector: [f64; 2]) -> Self {
        let (_, m_max, n_max) = shape.resolution();
        let (n_theta, n_zeta) = ((4 * m_max + 8).max(32), (6 * n_max + 8).max(16));
        let period = TAU / shape.num_field_periods as f64;
        let thetas: Vec<f64> = (0..n_theta).map(|i| TAU * i as f64 / n_theta as f64).collect();
        let zetas: Vec<f64> = (0..n_zeta).map(|j| period * j as f64 / n_zeta as f64).collect();
        let nfp = shape.num_field_periods;
        Self {
            n_theta,
            n_zeta,
            nfp: nfp as f64,
            sector,
            points: n_theta * n_zeta,
            r: TabulatedSeries::new(&shape.r_modes, &shape.r_lmn, nfp, &thetas, &zetas),
            z: TabulatedSeries::new(&shape.z_modes, &shape.z_lmn, nfp, &thetas, &zetas),
        }
    }

    fn surface(&self, rho: f64, s: &mut Surface) {
        for v in [&mut s.r, &mut s.r_rho, &mut s.r_theta, &mut s.z, &mut s.z_rho, &mut s.z_theta] {
            v.resize(self.points, 0.0);
        }
        self.r.surface(rho, &mut s.r, &mut s.r_rho, &mut s.r_theta);
        self.z.surface(rho, &mut s.z, &mut s.z_rho, &mut s.z_theta);
    }

    /// At `rho`: the volume derivative `dV/drho` over the sector (unsigned)
    /// and the largest `|R * tau| / rho` over the grid.
    pub(crate) fn stats(&self, rho: f64, s: &mut Surface) -> (f64, f64) {
        self.surface(rho, s);
        let n = self.n_zeta;
        // Theta integral at each zeta point (points run zeta fastest).
        let mut g = vec![0.0; n];
        let mut peak = 0.0_f64;
        for p in 0..self.points {
            let f = s.jacobian(p);
            g[p % n] += f * TAU / self.n_theta as f64;
            peak = peak.max(f.abs());
        }
        // Integrate g's harmonics in `N zeta` over the sector.
        let [lo, hi] = self.sector;
        let mut volume = g.iter().sum::<f64>() / n as f64 * (hi - lo);
        for k in 1..n.div_ceil(2) {
            let (mut a, mut b) = (0.0, 0.0);
            for (j, gj) in g.iter().enumerate() {
                let (sj, cj) = (TAU * (k * j) as f64 / n as f64).sin_cos();
                a += gj * cj;
                b += gj * sj;
            }
            let kn = k as f64 * self.nfp;
            volume += 2.0 / n as f64
                * (a * ((kn * hi).sin() - (kn * lo).sin()) - b * ((kn * hi).cos() - (kn * lo).cos()))
                / kn;
        }
        (volume.abs(), peak / rho)
    }
}

/// One Fourier-Zernike series and its `rho` / `theta` derivatives, at the sine
/// and cosine of `theta` and with `toroidal[MAX_N + n]` the `F_n(zeta)`. `modes`
/// must be sorted by `(|m|, l, m, n)`, as [`StellaratorShape`] keeps them.
///
/// The modes of one `(l, m)` are summed over `n` first, which leaves one product
/// for each mode.
fn series(
    modes: &[[i32; 3]],
    lmn: &[f64],
    rho: f64,
    (sin_theta, cos_theta): (f64, f64),
    toroidal: &[f64; 2 * MAX_N + 1],
) -> (f64, f64, f64) {
    let x = 1.0 - 2.0 * rho * rho;
    let (mut value, mut d_rho, mut d_theta) = (0.0, 0.0, 0.0);
    // Jacobi P_k^(alpha, 0)(x) recurrence state for the current alpha = |m|.
    let mut alpha = 0;
    let (mut k, mut p, mut p_prev, mut dp, mut dp_prev) = (0, 1.0, 0.0, 0.0, 0.0);
    let (mut rho_m, mut d_rho_m, mut cos_m, mut sin_m) = (1.0, 0.0, 1.0, 0.0);
    let mut start = 0;
    while let Some(&[l, m, _]) = modes.get(start) {
        let same = modes[start..].iter().take_while(|mode| mode[0] == l && mode[1] == m).count();
        let row = start..start + same;
        start = row.end;
        let a = m.abs();
        if a != alpha {
            (k, p, p_prev, dp, dp_prev) = (0, 1.0, 0.0, 0.0, 0.0);
            // cos / sin(|m| theta) by angle addition
            for _ in alpha..a {
                (cos_m, sin_m) = (cos_m * cos_theta - sin_m * sin_theta, sin_m * cos_theta + cos_m * sin_theta);
            }
            alpha = a;
            d_rho_m = a as f64 * rho.powi(a - 1);
            rho_m = rho.powi(a);
        }
        let target = (l - a) / 2;
        while k < target {
            (p_prev, p, dp_prev, dp) = jacobi_step(k + 1, a as f64, x, p, p_prev, dp, dp_prev);
            k += 1;
        }
        // R_l^|m| = (-1)^k rho^|m| P_k(1 - 2 rho^2).
        let c = toroidal_sum(&modes[row.clone()], &lmn[row], toroidal);
        let c = if k % 2 == 0 { c } else { -c };
        let radial = c * rho_m * p;
        let radial_d = c * (d_rho_m * p - 4.0 * rho * rho_m * dp);
        let (angle, angle_d) = if m >= 0 { (cos_m, -(a as f64) * sin_m) } else { (sin_m, a as f64 * cos_m) };
        value += radial * angle;
        d_rho += radial_d * angle;
        d_theta += radial * angle_d;
    }
    (value, d_rho, d_theta)
}

/// `sum c F_n(zeta)` over modes of one `(l, m)`, sorted by `n`.
#[inline]
fn toroidal_sum(modes: &[[i32; 3]], lmn: &[f64], toroidal: &[f64; 2 * MAX_N + 1]) -> f64 {
    let index = |mode: &[i32; 3]| (mode[2] + MAX_N as i32) as usize;
    let (first, last) = (index(&modes[0]), index(&modes[modes.len() - 1]));
    if last - first + 1 != modes.len() {
        // Some n are missing
        return modes.iter().zip(lmn).map(|(mode, c)| c * toroidal[index(mode)]).sum();
    }
    let toroidal = &toroidal[first..=last];
    // Four sums at a time, which the processor can add together
    let mut sums = [0.0; 4];
    let (coefficients, factors) = (lmn.chunks_exact(4), toroidal.chunks_exact(4));
    let rest: f64 = coefficients.remainder().iter().zip(factors.remainder()).map(|(c, f)| c * f).sum();
    for (c, f) in coefficients.zip(factors) {
        for i in 0..4 {
            sums[i] += c[i] * f[i];
        }
    }
    rest + sums.iter().sum::<f64>()
}

/// Advance the Jacobi `P^(alpha, 0)` recurrence to degree `k` from degrees
/// `k - 1` (`p`) and `k - 2` (`p_prev`), carrying the derivatives in `x`.
/// Returns `(P_{k-1}, P_k, P'_{k-1}, P'_k)`.
fn jacobi_step(k: i32, alpha: f64, x: f64, p: f64, p_prev: f64, dp: f64, dp_prev: f64) -> (f64, f64, f64, f64) {
    if k == 1 {
        let next = (alpha + 1.0) + 0.5 * (alpha + 2.0) * (x - 1.0);
        return (p, next, dp, 0.5 * (alpha + 2.0));
    }
    let n = k as f64;
    let s = 2.0 * n + alpha;
    let a = 2.0 * n * (n + alpha) * (s - 2.0);
    let b = (s - 1.0) * (s * (s - 2.0) * x + alpha * alpha);
    let c = 2.0 * (n + alpha - 1.0) * (n - 1.0) * s;
    let over_a = 1.0 / a;
    let next = (b * p - c * p_prev) * over_a;
    let d_next = (b * dp + (s - 1.0) * s * (s - 2.0) * p - c * dp_prev) * over_a;
    (p, next, dp, d_next)
}
