use std::f64::consts::TAU;
use std::sync::Arc;

use crate::{check_finite, Error, StellaratorShape, TokamakShape};

/// Gauss-Legendre points per shell for its volume and emission, and their weights.
pub(crate) const GAUSS: [(f64, f64); 4] = [
    (-0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
    (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
    (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
    (0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
];

/// `rho` bounds of shell `index` of `shells`.
pub(crate) fn shell_bounds(index: usize, shells: usize) -> (f64, f64) {
    (index as f64 / shells as f64, (index + 1) as f64 / shells as f64)
}

/// The shape of a plasma made of nested flux surfaces.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PlasmaShape {
    Tokamak(TokamakShape),
    Stellarator(Arc<StellaratorShape>),
}

impl From<TokamakShape> for PlasmaShape {
    fn from(shape: TokamakShape) -> Self {
        Self::Tokamak(shape)
    }
}

impl From<StellaratorShape> for PlasmaShape {
    fn from(shape: StellaratorShape) -> Self {
        Self::Stellarator(Arc::new(shape))
    }
}

impl PlasmaShape {
    /// `R` and `Z` (cm) at `(rho, theta, phi)`, and the volume element there
    /// per `drho dtheta dphi` (cm^3). `rho` is 0 on the magnetic axis and 1 on
    /// the boundary, `theta` the shape's poloidal angle and `phi` the toroidal
    /// angle.
    #[inline]
    pub fn point(&self, rho: f64, theta: f64, phi: f64) -> (f64, f64, f64) {
        match self {
            Self::Tokamak(shape) => shape.point_and_volume(rho, theta),
            Self::Stellarator(shape) => {
                let period = TAU / shape.num_field_periods() as f64;
                let p = shape.point(rho, theta, phi.rem_euclid(period));
                (p.r, p.z, p.jacobian().abs())
            }
        }
    }

    /// Plasma volume (cm^3).
    pub fn volume(&self) -> f64 {
        match self {
            Self::Tokamak(shape) => shape.volume(),
            Self::Stellarator(shape) => shape.volume(),
        }
    }
}

/// The part of a plasma between two flux surfaces, sampled with the density
/// `S(rho)` times the volume element, `S` interpolated linearly between the
/// surfaces.
///
/// The volume element is the shape's own, not one interpolated or tabulated, so
/// positions have no error but that of `S` across the shell.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "FluxShellData"))]
pub struct FluxShell {
    shape: PlasmaShape,
    rho: [f64; 2],
    emission: [f64; 2],
    majorant: f64,
    sector: [f64; 2],
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct FluxShellData {
    shape: PlasmaShape,
    rho: [f64; 2],
    emission: [f64; 2],
    majorant: f64,
    sector: [f64; 2],
}

#[cfg(feature = "serde")]
impl TryFrom<FluxShellData> for FluxShell {
    type Error = Error;

    fn try_from(d: FluxShellData) -> Result<Self, Error> {
        Self::new(d.shape, d.rho, d.emission, d.majorant, d.sector)
    }
}

impl FluxShell {
    /// `majorant` must be an upper bound over the shell of `S(rho)` times the
    /// volume element over `rho`.
    pub(crate) fn new(
        shape: PlasmaShape,
        rho: [f64; 2],
        emission: [f64; 2],
        majorant: f64,
        sector: [f64; 2],
    ) -> Result<Self, Error> {
        let [lo, hi] = rho;
        if !(0.0 <= lo && lo < hi && hi <= 1.0) {
            return Err(Error::new(format!("FluxShell rho must satisfy 0 <= inner < outer <= 1 (got {lo}, {hi})")));
        }
        for value in emission {
            check_finite("FluxShell emission", value)?;
            if value < 0.0 {
                return Err(Error::new(format!("FluxShell emission must not be negative (got {value})")));
            }
        }
        check_finite("FluxShell majorant", majorant)?;
        if majorant <= 0.0 {
            return Err(Error::new(format!("FluxShell majorant must be positive (got {majorant})")));
        }
        let [low, high] = sector;
        toroidal_sector(low, high - low)?;
        Ok(Self { shape, rho, emission, majorant, sector })
    }

    /// The shape of the plasma that the shell is part of.
    pub fn shape(&self) -> &PlasmaShape {
        &self.shape
    }

    /// Inner and outer `rho`.
    pub fn rho(&self) -> [f64; 2] {
        self.rho
    }

    /// Emission density at the inner and outer surface, on a scale that differs
    /// between reactions.
    pub fn emission(&self) -> [f64; 2] {
        self.emission
    }

    /// Lowest and highest toroidal angle (radians).
    pub fn sector(&self) -> [f64; 2] {
        self.sector
    }

    /// Sample a position `[x, y, z]` (cm), with `uniform` giving independent
    /// random numbers that are uniform in [0, 1).
    ///
    /// `rho` is proposed with density `~ rho` (the volume element vanishes
    /// linearly on the axis), and the poloidal and toroidal angles uniformly,
    /// and accepted against an upper bound of the density in the shell.
    #[inline]
    pub fn sample(&self, mut uniform: impl FnMut() -> f64) -> [f64; 3] {
        let [phi_lo, phi_hi] = self.sector;
        let [lo, hi] = self.rho;
        let (lo2, hi2) = (lo * lo, hi * hi);
        loop {
            let rho = (lo2 + uniform() * (hi2 - lo2)).sqrt();
            let theta = TAU * uniform();
            let phi = phi_lo + (phi_hi - phi_lo) * uniform();
            let (r, z, volume) = self.shape.point(rho, theta, phi);
            let t = (rho - lo) / (hi - lo);
            let emission = self.emission[0] + t * (self.emission[1] - self.emission[0]);
            // NaN when rho is exactly 0, which both comparisons are false for
            let density = emission * volume / rho;
            debug_assert!(density.is_nan() || density <= self.majorant, "{density} is over the bound of {self:?}");
            if uniform() * self.majorant < density {
                let (s, c) = phi.sin_cos();
                return [r * c, r * s, z];
            }
        }
    }
}

/// The toroidal sector from `start` through `rotation` as `[low, high]`.
pub(crate) fn toroidal_sector(start: f64, rotation: f64) -> Result<[f64; 2], Error> {
    check_finite("start_angle", start)?;
    check_finite("rotation_angle", rotation)?;
    if rotation == 0.0 || rotation.abs() > TAU * (1.0 + 1e-12) {
        return Err(Error::new(format!(
            "rotation_angle must be non-zero and no more than a full turn either way (got {rotation})"
        )));
    }
    Ok([start.min(start + rotation), start.max(start + rotation)])
}
