use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::Arc;

use crate::flux_shell::{shell_bounds, toroidal_sector, GAUSS};
use crate::rates::ELEMENTARY_CHARGE;
use crate::stellarator::{AngularGrid, Surface, MAJORANT_MARGIN};
use crate::tokamak::PEAK_MARGIN;
use crate::{
    neutron_energy_mean_and_std_dev, reaction_rate_density, tt_neutron_energy_grid, tt_neutron_energy_spectrum, Error,
    FluxShell, PlasmaShape, Reaction,
};

/// The neutrons from one reaction in one radial shell of a plasma.
#[derive(Debug, Clone, PartialEq)]
pub struct ShellSource {
    pub reaction: Reaction,
    /// Where the neutrons are born.
    pub shell: FluxShell,
    /// Mean ion temperature (eV) of the shell, weighted by the neutrons emitted.
    pub ion_temperature: f64,
    /// Energy spectrum of the neutrons at that temperature.
    pub energy: NeutronEnergy,
    /// Neutrons per second.
    pub neutron_rate: f64,
}

/// The neutrons from a tokamak or stellarator plasma.
///
/// ```
/// use fusion_neutron_utils::{PlasmaSource, Profile, TokamakShape};
///
/// let shape = TokamakShape::new(620.0, 200.0, 1.7, 0.33, 10.0, 0.0)?;
/// let density = Profile::pedestal(1.1e20, 1.0, 2.0, 0.9, 1.0e20, 3.0e19)?;
/// let temperature = Profile::pedestal(25.0e3, 1.5, 2.0, 0.9, 4.0e3, 100.0)?;
/// let full_torus = [0.0, std::f64::consts::TAU];
/// let source = PlasmaSource::new(
///     &shape.into(),
///     |rho| density.at(rho).unwrap(),
///     |rho| temperature.at(rho).unwrap(),
///     0.5,
///     0.5,
///     full_torus,
///     200,
/// )?;
/// // Any generator of random numbers that are uniform in [0, 1) will do
/// let mut random = [0.3, 0.1, 0.7, 0.2].into_iter().cycle();
/// let (position, energy) = source.sample(|| random.next().unwrap());
/// assert!(position[2].abs() < 1.7 * 200.0 && energy > 0.0);
/// # Ok::<(), fusion_neutron_utils::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PlasmaSource {
    shells: Vec<ShellSource>,
    /// Neutrons per second up to and including each of `shells`.
    cumulative: Vec<f64>,
    fusion_power: f64,
}

impl PlasmaSource {
    /// Splits the plasma into `shells` equal steps in `rho`, which is 0 on the
    /// magnetic axis and 1 on the plasma boundary.
    ///
    /// `ion_density` (m^-3) and `ion_temperature` (eV) are functions of `rho`, such
    /// as a [`Profile`](crate::Profile) or a table from an equilibrium or transport
    /// code. `sector` is the toroidal angle at which the plasma starts and the angle
    /// it goes on for (radians, negative for the other way).
    ///
    /// The more shells, the closer the emission and the temperature between two
    /// surfaces are to those of the profiles. With 200, about 0.002% of the neutrons
    /// of a power plant plasma are on the wrong surface.
    pub fn new(
        shape: &PlasmaShape,
        ion_density: impl Fn(f64) -> f64,
        ion_temperature: impl Fn(f64) -> f64,
        deuterium_fraction: f64,
        tritium_fraction: f64,
        sector: [f64; 2],
        shells: usize,
    ) -> Result<Self, Error> {
        if shells == 0 {
            return Err(Error::new("shells must be at least 1"));
        }
        let sector = toroidal_sector(sector[0], sector[1])?;
        // Reactions per m^3 per second
        let reactions = |rho: f64| {
            reaction_rate_density(ion_density(rho), ion_temperature(rho), deuterium_fraction, tritium_fraction, None)
        };
        let mut surfaces = Surfaces::new(shape, sector);

        let mut sources = [const { Vec::new() }; Reaction::ALL.len()];
        let mut fusion_power = 0.0;
        let mut inner = (reactions(0.0)?, surfaces.volume_derivative_and_bound(1.0e-6).1);
        for index in 0..shells {
            let (lo, hi) = shell_bounds(index, shells);
            let outer = (reactions(hi)?, surfaces.volume_derivative_and_bound(hi).1);
            let mut bound = surfaces.volume_derivative_and_bound(0.5 * (lo + hi)).1.max(inner.1).max(outer.1);
            // Reactions per second, and that times the temperature
            let mut totals = [(0.0, 0.0); Reaction::ALL.len()];
            for (x, weight) in GAUSS {
                let rho = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x;
                let (volume_derivative, here) = surfaces.volume_derivative_and_bound(rho);
                bound = bound.max(here);
                // The volume is in cm^3 and the rates per m^3
                let volume = 0.5 * (hi - lo) * weight * volume_derivative * 1.0e-6;
                for ((rate, weighted), density) in totals.iter_mut().zip(reactions(rho)?) {
                    *rate += density * volume;
                    *weighted += density * volume * ion_temperature(rho);
                }
            }
            for (i, (reaction, (rate, weighted))) in Reaction::ALL.into_iter().zip(totals).enumerate() {
                fusion_power += rate * reaction.energy_released() * ELEMENTARY_CHARGE;
                let neutron_rate = rate * f64::from(reaction.neutrons());
                let ends = [inner.0[i], outer.0[i]];
                let majorant = ends[0].max(ends[1]) * bound;
                if neutron_rate > 0.0 && majorant > 0.0 {
                    let shell = FluxShell::new(shape.clone(), [lo, hi], ends, majorant, sector)?;
                    sources[i].push((shell, weighted / rate, neutron_rate));
                }
            }
            inner = outer;
        }

        let mut spectra = Spectra::default();
        let mut shells = Vec::with_capacity(sources.iter().map(Vec::len).sum());
        for (reaction, sources) in Reaction::ALL.into_iter().zip(sources) {
            for (shell, ion_temperature, neutron_rate) in sources {
                let energy = spectra.at(ion_temperature, reaction)?;
                shells.push(ShellSource { reaction, shell, ion_temperature, energy, neutron_rate });
            }
        }
        if shells.is_empty() {
            return Err(Error::new(
                "the plasma emits no neutrons: the ion temperature or density is too low for fusion reactions",
            ));
        }
        let cumulative = shells
            .iter()
            .scan(0.0, |sum, shell| {
                *sum += shell.neutron_rate;
                Some(*sum)
            })
            .collect();
        Ok(Self { shells, cumulative, fusion_power })
    }

    /// The sources that make up the plasma, for each reaction from the magnetic axis out.
    pub fn shells(&self) -> &[ShellSource] {
        &self.shells
    }

    /// Neutrons per second from all reactions.
    pub fn neutron_rate(&self) -> f64 {
        self.cumulative[self.cumulative.len() - 1]
    }

    /// Fusion power (W) of all reactions, including D+D=p+T.
    pub fn fusion_power(&self) -> f64 {
        self.fusion_power
    }

    /// Sample the position `[x, y, z]` (cm) and the energy (eV) of a neutron, with
    /// `uniform` giving independent random numbers that are uniform in [0, 1).
    ///
    /// The energy is from the spectrum at the ion temperature where the neutron is
    /// born. The direction is isotropic, and not sampled here.
    pub fn sample(&self, mut uniform: impl FnMut() -> f64) -> ([f64; 3], f64) {
        let target = uniform() * self.neutron_rate();
        let index = self.cumulative.partition_point(|&sum| sum <= target).min(self.shells.len() - 1);
        let source = &self.shells[index];
        (source.shell.sample(&mut uniform), source.energy.sample(uniform))
    }
}

/// Evaluates whole flux surfaces of a shape.
enum Surfaces<'a> {
    Tokamak { shape: &'a crate::TokamakShape, angle: f64 },
    Stellarator { grid: Box<AngularGrid>, surface: Surface },
}

impl<'a> Surfaces<'a> {
    fn new(shape: &'a PlasmaShape, sector: [f64; 2]) -> Self {
        match shape {
            PlasmaShape::Tokamak(shape) => Self::Tokamak { shape, angle: sector[1] - sector[0] },
            PlasmaShape::Stellarator(shape) => {
                Self::Stellarator { grid: Box::new(AngularGrid::new(shape, sector)), surface: Surface::default() }
            }
        }
    }

    /// `dV/drho` (cm^3) of the sector at `rho`, and an upper bound of the volume
    /// element over `rho` there and up to the next surface asked for in a shell.
    fn volume_derivative_and_bound(&mut self, rho: f64) -> (f64, f64) {
        let (volume, peak, margin) = match self {
            Self::Tokamak { shape, angle } => {
                let (volume, peak) = shape.surface_volume_and_peak(rho, *angle);
                (volume, peak, PEAK_MARGIN)
            }
            Self::Stellarator { grid, surface } => {
                let (volume, peak) = grid.stats(rho, surface);
                (volume, peak, MAJORANT_MARGIN)
            }
        };
        (volume, margin * peak)
    }
}

/// The energy spectrum (eV) of the neutrons from one reaction at one ion temperature.
#[derive(Debug, Clone, PartialEq)]
pub enum NeutronEnergy {
    /// The peak of D+T=n+a or D+D=n+He3.
    Normal { mean: f64, std_dev: f64 },
    /// The continuum of T+T=2n+a.
    Tabulated(Arc<TabulatedEnergy>),
}

impl NeutronEnergy {
    /// The spectrum of `reaction` at an ion temperature in eV.
    pub fn new(ion_temperature: f64, reaction: Reaction) -> Result<Self, Error> {
        if reaction == Reaction::TT {
            let energies = tt_neutron_energy_grid(ion_temperature, TabulatedEnergy::POINTS)?;
            return Ok(Self::Tabulated(Arc::new(TabulatedEnergy::tt(energies, ion_temperature)?)));
        }
        let (mean, std_dev) = neutron_energy_mean_and_std_dev(ion_temperature, reaction)?;
        Ok(Self::Normal { mean, std_dev })
    }

    /// Sample an energy (eV), with `uniform` giving independent random numbers
    /// that are uniform in [0, 1).
    pub fn sample(&self, mut uniform: impl FnMut() -> f64) -> f64 {
        match self {
            Self::Normal { mean, std_dev } => {
                // Box-Muller
                let radius = (-2.0 * (1.0 - uniform()).ln()).sqrt();
                mean + std_dev * radius * (TAU * uniform()).cos()
            }
            Self::Tabulated(table) => table.sample(uniform),
        }
    }
}

/// A probability density tabulated against energy (eV), linear between the points.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "TabulatedEnergyData"))]
pub struct TabulatedEnergy {
    energies: Vec<f64>,
    density: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip_serializing))]
    cumulative: Vec<f64>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct TabulatedEnergyData {
    energies: Vec<f64>,
    density: Vec<f64>,
}

#[cfg(feature = "serde")]
impl TryFrom<TabulatedEnergyData> for TabulatedEnergy {
    type Error = Error;

    fn try_from(d: TabulatedEnergyData) -> Result<Self, Error> {
        Self::new(d.energies, d.density)
    }
}

impl TabulatedEnergy {
    /// Enough points to be within 1% of the peak of the spectrum everywhere.
    const POINTS: usize = 100;

    fn tt(energies: Vec<f64>, ion_temperature: f64) -> Result<Self, Error> {
        let density = tt_neutron_energy_spectrum(&energies, ion_temperature)?;
        Self::new(energies, density)
    }

    /// `density` need not be normalised.
    pub fn new(energies: Vec<f64>, mut density: Vec<f64>) -> Result<Self, Error> {
        if energies.len() != density.len() || energies.len() < 2 {
            return Err(Error::new(format!(
                "a tabulated energy needs at least 2 energies and a density for each (got {} and {})",
                energies.len(),
                density.len()
            )));
        }
        if !energies.iter().all(|energy| energy.is_finite() && *energy >= 0.0)
            || energies.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return Err(Error::new("tabulated energies must be finite, not negative and increasing"));
        }
        if !density.iter().all(|value| value.is_finite() && *value >= 0.0) {
            return Err(Error::new("the density of a tabulated energy must be finite and not negative"));
        }
        let mut cumulative = vec![0.0; energies.len()];
        for i in 1..energies.len() {
            cumulative[i] = cumulative[i - 1] + 0.5 * (density[i - 1] + density[i]) * (energies[i] - energies[i - 1]);
        }
        let total = cumulative[energies.len() - 1];
        if !(total > 0.0 && total.is_finite()) {
            return Err(Error::new("the density of a tabulated energy must be above zero somewhere"));
        }
        density.iter_mut().chain(&mut cumulative).for_each(|value| *value /= total);
        Ok(Self { energies, density, cumulative })
    }

    /// Neutron energies (eV), increasing.
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Probability density (1/eV) at each energy. It integrates to 1.
    pub fn density(&self) -> &[f64] {
        &self.density
    }

    /// Sample an energy (eV), with `uniform` giving a random number that is uniform
    /// in [0, 1).
    pub fn sample(&self, mut uniform: impl FnMut() -> f64) -> f64 {
        let u = uniform();
        let i = self.cumulative.partition_point(|&c| c <= u).clamp(1, self.energies.len() - 1);
        let (below, width) = (self.energies[i - 1], self.energies[i] - self.energies[i - 1]);
        let (start, slope) = (self.density[i - 1], (self.density[i] - self.density[i - 1]) / width);
        // Solves start x + slope x^2 / 2 = area for x, in the form that does not cancel
        let area = u - self.cumulative[i - 1];
        let root = (start * start + 2.0 * slope * area).max(0.0).sqrt();
        if start + root > 0.0 {
            below + (2.0 * area / (start + root)).min(width)
        } else {
            below
        }
    }
}

/// Spectra of the shells. The T+T ones change so little with temperature that
/// shells within 5% of each other share one, and those within 25% the energies
/// that it is tabulated at, which take longer to find than the spectrum.
#[derive(Default)]
struct Spectra {
    tt: HashMap<i32, NeutronEnergy>,
    tt_energies: HashMap<i32, Vec<f64>>,
}

impl Spectra {
    fn at(&mut self, ion_temperature: f64, reaction: Reaction) -> Result<NeutronEnergy, Error> {
        if reaction != Reaction::TT {
            return NeutronEnergy::new(ion_temperature, reaction);
        }
        const BANDS_PER_GRID: i32 = 5;
        let step = 1.05_f64.ln();
        let band = (ion_temperature.ln() / step).round() as i32;
        if let Some(energy) = self.tt.get(&band) {
            return Ok(energy.clone());
        }
        let temperature = |band: i32| (f64::from(band) * step).exp();
        // The energies of the hottest of its bands, as the spectrum is widest there
        let hottest = band.div_euclid(BANDS_PER_GRID) * BANDS_PER_GRID + BANDS_PER_GRID - 1;
        let energies = match self.tt_energies.entry(hottest) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                entry.insert(tt_neutron_energy_grid(temperature(hottest), TabulatedEnergy::POINTS)?)
            }
        };
        let table = TabulatedEnergy::tt(energies.clone(), temperature(band))?;
        let energy = NeutronEnergy::Tabulated(Arc::new(table));
        self.tt.insert(band, energy.clone());
        Ok(energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabulated_energies_are_sampled_from_their_density() {
        // Up, flat and down, so the cumulative probability is known at every point
        let table = TabulatedEnergy::new(vec![1.0, 3.0, 4.0, 8.0], vec![0.0, 2.0, 2.0, 0.0]).unwrap();
        assert_eq!(table.density(), [0.0, 0.25, 0.25, 0.0]);
        for (u, energy) in [(0.0, 1.0), (0.0625, 2.0), (0.25, 3.0), (0.375, 3.5), (0.5, 4.0), (0.875, 6.0)] {
            assert!((table.sample(|| u) - energy).abs() < 1e-12, "{u}: {} not {energy}", table.sample(|| u));
        }
        assert!(table.sample(|| 1.0 - f64::EPSILON / 2.0) <= 8.0);
    }

    #[test]
    fn bad_tables_are_refused() {
        for (energies, density, message) in [
            (vec![1.0], vec![1.0], "at least 2 energies"),
            (vec![1.0, 2.0], vec![1.0], "a density for each (got 2 and 1)"),
            (vec![2.0, 1.0], vec![1.0, 1.0], "increasing"),
            (vec![-1.0, 1.0], vec![1.0, 1.0], "not negative"),
            (vec![1.0, f64::NAN], vec![1.0, 1.0], "finite"),
            (vec![1.0, 2.0], vec![1.0, -1.0], "not negative"),
            (vec![1.0, 2.0], vec![0.0, 0.0], "above zero somewhere"),
        ] {
            let error = TabulatedEnergy::new(energies, density).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn a_table_round_trips_through_serde() {
        let table = TabulatedEnergy::new(vec![1.0, 3.0, 4.0], vec![0.0, 0.5, 0.5]).unwrap();
        let json = serde_json::to_string(&table).unwrap();
        assert!(!json.contains("cumulative"));
        let read: TabulatedEnergy = serde_json::from_str(&json).unwrap();
        for u in [0.1, 0.6, 0.9] {
            assert!((read.sample(|| u) - table.sample(|| u)).abs() < 1e-12);
        }
        assert!(serde_json::from_str::<TabulatedEnergy>(&json.replace("4.0", "2.0")).is_err());
    }

    #[test]
    fn tabulated_tt_spectra_are_close_to_the_spectrum() {
        let mut spectra = Spectra::default();
        for ion_temperature in [150.0, 1.0e3, 3.1e3, 8.0e3, 20.0e3, 47.0e3, 99.0e3] {
            let NeutronEnergy::Tabulated(table) = spectra.at(ion_temperature, Reaction::TT).unwrap() else {
                panic!("not tabulated")
            };
            let energies: Vec<f64> = (1..1200).map(|i| f64::from(i) * 1e4).collect();
            let exact = tt_neutron_energy_spectrum(&energies, ion_temperature).unwrap();
            let peak = exact.iter().copied().fold(0.0, f64::max);
            for (energy, exact) in energies.into_iter().zip(exact) {
                let i = table.energies.partition_point(|&e| e <= energy);
                let value = if i < table.energies.len() {
                    let t = (energy - table.energies[i - 1]) / (table.energies[i] - table.energies[i - 1]);
                    table.density[i - 1] + t * (table.density[i] - table.density[i - 1])
                } else {
                    0.0
                };
                assert!(
                    (value - exact).abs() < 0.01 * peak,
                    "{ion_temperature} eV, neutron energy {energy} eV: {value} not {exact}, peak {peak}"
                );
            }
        }
    }
}
