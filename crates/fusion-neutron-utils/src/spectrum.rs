use crate::tt_spectrum::{tt_fine_energies, tt_spectrum_per_ev};
use crate::{ion_temperature_in_kev, Error, NeutronPeak, Reaction};

/// Neutron spectrum dN/dE in 1/eV at neutron energies in eV, normalised to integrate
/// to 1, at an ion temperature in eV.
///
/// [`Reaction::DT`] and [`Reaction::DDn`] have a [`NeutronPeak`]. [`Reaction::TT`] has
/// three bodies in the final state, so its spectrum is a continuum. The centre of
/// mass spectrum (Brune fit, from NeSST) is broadened for the ion temperature
/// following Appelbe et al., High Energy Density Physics 2016, as done in NeSST's
/// dNdE_TT. [`Reaction::DDp`] makes no neutron and is an error.
pub fn neutron_energy_spectrum(energies: &[f64], ion_temperature: f64, reaction: Reaction) -> Result<Vec<f64>, Error> {
    let spectrum = spectrum(ion_temperature, reaction)?;
    if energies.iter().any(|&energy| !(energy >= 0.0)) {
        return Err(Error::new("Neutron energies must be non-negative"));
    }
    Ok(spectrum(energies))
}

/// The spectrum of a reaction as a function of the neutron energies.
fn spectrum(ion_temperature: f64, reaction: Reaction) -> Result<Box<dyn Fn(&[f64]) -> Vec<f64>>, Error> {
    ion_temperature_in_kev(ion_temperature)?;
    if reaction == Reaction::DDp {
        return Err(Error::new("D+D=p+T makes no neutron"));
    }
    if reaction == Reaction::TT {
        return Ok(Box::new(move |energies| tt_spectrum_per_ev(energies, ion_temperature)));
    }
    let peak = NeutronPeak::new(ion_temperature, reaction)?;
    Ok(Box::new(move |energies| energies.iter().map(|&energy| peak.density(energy)).collect()))
}

/// Neutron energies in eV at which to tabulate [`neutron_energy_spectrum`] for linear
/// interpolation, at an ion temperature in eV.
///
/// There are `num_points` increasing energies, at least 2. They go from 1 eV to the end
/// of the spectrum for T+T, and over 6 standard deviations to each side of the mean
/// for D+T and D+D. With 200 the interpolated spectrum is within 0.1% of the peak, for
/// ion temperatures from 0.1 keV to 100 keV.
///
/// The density of points is proportional to the square root of the absolute
/// second derivative of the spectrum, which minimises the interpolation error
/// (de Boor, "Good approximation by splines with variable knots", 1973).
pub fn neutron_energy_grid(ion_temperature: f64, reaction: Reaction, num_points: usize) -> Result<Vec<f64>, Error> {
    let spectrum = spectrum(ion_temperature, reaction)?;
    if num_points < 2 {
        return Err(Error::new("num_points must be at least 2"));
    }

    // Fraction of the mean density added everywhere, so that the straight parts
    // of the spectrum also get points
    const DENSITY_FLOOR: f64 = 0.2;

    // Fine energies to find the curvature on
    let fine = if reaction == Reaction::TT {
        tt_fine_energies(ion_temperature)
    } else {
        const POINTS: usize = 2000;
        const STD_DEVS: f64 = 6.0;
        let peak = NeutronPeak::new(ion_temperature, reaction)?;
        let start = (peak.mean() - STD_DEVS * peak.std_dev()).max(1.0);
        let end = peak.mean() + STD_DEVS * peak.std_dev();
        (0..POINTS).map(|i| start + (end - start) * i as f64 / (POINTS - 1) as f64).collect()
    };
    let end = fine[fine.len() - 1];
    let spectrum = spectrum(&fine);

    let n = fine.len();
    let slope = |i: usize| (spectrum[i + 1] - spectrum[i]) / (fine[i + 1] - fine[i]);
    let mut density = vec![0.0; n];
    for i in 1..n - 1 {
        density[i] = (2.0 * (slope(i) - slope(i - 1)) / (fine[i + 1] - fine[i - 1])).abs().sqrt();
    }
    density[0] = density[1];
    density[n - 1] = density[n - 2];

    // Number of points below each fine energy, before scaling to num_points
    let cumulative = |density: &[f64]| {
        let mut total = 0.0;
        let mut sums = vec![0.0];
        for i in 1..n {
            total += 0.5 * (density[i] + density[i - 1]) * (fine[i] - fine[i - 1]);
            sums.push(total);
        }
        sums
    };
    let floor = DENSITY_FLOOR * cumulative(&density)[n - 1] / (fine[n - 1] - fine[0]);
    density.iter_mut().for_each(|d| *d += floor);
    let below = cumulative(&density);

    let mut grid: Vec<f64> = (0..num_points)
        .map(|point| {
            let target = below[n - 1] * point as f64 / (num_points - 1) as f64;
            let i = below.partition_point(|&b| b <= target).clamp(1, n - 1);
            fine[i - 1] + (fine[i] - fine[i - 1]) * (target - below[i - 1]) / (below[i] - below[i - 1])
        })
        .collect();
    grid[num_points - 1] = end;
    Ok(grid)
}
