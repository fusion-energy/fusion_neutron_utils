//! Neutron energies, spectra, reactivities and emission rates for D+T, D+D and
//! T+T fusion.
//!
//! Ion temperatures and energies are in eV, and reactivities in m^3/s.
//!
//! ```
//! use fusion_neutron_utils::{neutron_energy_mean_and_std_dev, reactivity, Reaction};
//!
//! let sigma_v = reactivity(20e3, Reaction::DT, None)?;
//! assert!((sigma_v / 4.330e-22 - 1.0).abs() < 1e-3);
//!
//! let (mean, std_dev) = neutron_energy_mean_and_std_dev(20e3, Reaction::DT)?;
//! assert!((mean / 14.08e6 - 1.0).abs() < 1e-3);
//! # Ok::<(), fusion_neutron_utils::Error>(())
//! ```

#[cfg(feature = "equilibrium-files")]
mod equilibrium_file;
mod flux_shell;
mod peak;
mod plasma_source;
mod profile;
mod rates;
mod reactivity;
mod spectrum;
mod stellarator;
mod tokamak;
mod tt_data;
mod tt_spectrum;

use std::fmt;

#[cfg(feature = "equilibrium-files")]
pub use equilibrium_file::FileError;
pub use flux_shell::{FluxShell, PlasmaShape};
pub use peak::{neutron_energy_mean_and_std_dev, NeutronPeak};
pub use plasma_source::{NeutronEnergy, PlasmaSource, ShellSource, TabulatedEnergy};
pub use profile::Profile;
pub use rates::{
    mean_neutron_energy, neutron_emission_density, neutron_rate_from_fusion_power, reaction_rate_density,
    relative_neutron_rates, relative_reaction_rates,
};
pub use reactivity::reactivity;
pub use spectrum::{neutron_energy_grid, neutron_energy_spectrum};
pub use stellarator::{ShapePoint, StellaratorShape};
pub use tokamak::TokamakShape;

/// A fusion reaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reaction {
    /// D+T=n+a
    DT,
    /// D+D=n+He3
    DDn,
    /// D+D=p+T
    DDp,
    /// T+T=2n+a
    TT,
}

impl Reaction {
    /// Every reaction, in the order that the rates are returned in.
    pub const ALL: [Self; 4] = [Self::DT, Self::DDn, Self::DDp, Self::TT];

    /// Energy released per reaction (the Q-value) in eV, from the AME2020 atomic
    /// mass excesses, M. Wang et al 2021 Chinese Phys. C 45 030003.
    pub fn energy_released(self) -> f64 {
        match self {
            Self::DT => 17_589_299.865,
            Self::DDn => 3_268_908.85,
            Self::DDp => 4_032_663.826,
            Self::TT => 11_332_069.81,
        }
    }

    /// Number of neutrons emitted per reaction.
    pub fn neutrons(self) -> u32 {
        match self {
            Self::DT | Self::DDn => 1,
            Self::DDp => 0,
            Self::TT => 2,
        }
    }
}

/// A source of reactivities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Equation {
    /// For D+T and both D+D reactions, H.-S. Bosch and G. M. Hale, Nucl. Fusion 32, 611 (1992).
    BoschHale,
    /// For D+T.
    SadlerVanBelle,
    /// For T+T, the table by Hale that NeSST uses.
    Hale,
}

/// An argument that a function has no answer for. Its `Display` says why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

fn check_finite(name: &str, value: f64) -> Result<(), Error> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(Error::new(format!("{name} must be a finite number (got {value})")))
    }
}

/// Checks an ion temperature in eV and returns it in keV.
fn ion_temperature_in_kev(ion_temperature: f64) -> Result<f64, Error> {
    if ion_temperature > 0.0 && ion_temperature.is_finite() {
        Ok(ion_temperature * 1e-3)
    } else {
        Err(Error::new("Ion temperature must be positive, non-zero and finite"))
    }
}
