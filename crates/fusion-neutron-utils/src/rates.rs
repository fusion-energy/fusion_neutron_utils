use crate::tt_spectrum::tt_mean_energy;
use crate::{ion_temperature_in_kev, neutron_energy_mean_and_std_dev, reactivity, Equation, Error, Reaction};

pub(crate) const ELEMENTARY_CHARGE: f64 = 1.602176634e-19;

/// Reactions per m^3 per second for each of [`Reaction::ALL`], for an ion density
/// in m^-3, an ion temperature in eV and the fractions of the fuel ions that are
/// deuterium and tritium.
///
/// All rates are zero at zero temperature, which is what some [`Profile`](crate::Profile)s
/// have at the plasma edge. `dt_equation` is for the D+T reactivity only.
pub fn reaction_rate_density(
    ion_density: f64,
    ion_temperature: f64,
    deuterium_fraction: f64,
    tritium_fraction: f64,
    dt_equation: Option<Equation>,
) -> Result<[f64; 4], Error> {
    if !(0.0..=1.0).contains(&deuterium_fraction) || !(0.0..=1.0).contains(&tritium_fraction) {
        return Err(Error::new("deuterium_fraction and tritium_fraction must each be between 0 and 1"));
    }
    let total_fraction = deuterium_fraction + tritium_fraction;
    let tol = 0.000001;
    if !(total_fraction > 1. - tol && total_fraction < 1. + tol) {
        return Err(Error::new("The deuterium_fraction + tritium_fraction do not sum to 1.0 and are not within a small tolerance (+/-0.000001)"));
    }
    if !(ion_density >= 0.0 && ion_density.is_finite()) {
        return Err(Error::new("ion_density must be finite and not negative"));
    }

    let mut rates = [0.0; 4];
    if ion_temperature == 0.0 {
        return Ok(rates);
    }
    for (rate, reaction) in rates.iter_mut().zip(Reaction::ALL) {
        let (ion_pairs, equation) = match reaction {
            Reaction::DT => (deuterium_fraction * tritium_fraction, dt_equation),
            Reaction::DDn | Reaction::DDp => (0.5 * deuterium_fraction.powi(2), None),
            Reaction::TT => (0.5 * tritium_fraction.powi(2), None),
        };
        *rate = ion_pairs * ion_density.powi(2) * reactivity(ion_temperature, reaction, equation)?;
    }
    Ok(rates)
}

/// Neutrons per m^3 per second from each of [`Reaction::ALL`], with the arguments
/// of [`reaction_rate_density`].
///
/// D+D=p+T contributes none and each T+T=2n+a reaction contributes two.
pub fn neutron_emission_density(
    ion_density: f64,
    ion_temperature: f64,
    deuterium_fraction: f64,
    tritium_fraction: f64,
    dt_equation: Option<Equation>,
) -> Result<[f64; 4], Error> {
    let mut rates =
        reaction_rate_density(ion_density, ion_temperature, deuterium_fraction, tritium_fraction, dt_equation)?;
    for (rate, reaction) in rates.iter_mut().zip(Reaction::ALL) {
        *rate *= f64::from(reaction.neutrons());
    }
    Ok(rates)
}

/// Fractions of all reactions that are each of [`Reaction::ALL`], for an ion
/// temperature in eV and the fractions of the fuel ions that are deuterium and
/// tritium.
///
/// The reaction rate per unit volume between ion species i and j is
/// n_i * n_j * <sigma v>_ij / (1 + delta_ij), so for fuel ion fractions f_D
/// and f_T the DT rate is proportional to f_D * f_T * <sigma v>_DT, each
/// DD branch to f_D^2 / 2 * <sigma v>_DD and TT to f_T^2 / 2 * <sigma v>_TT.
///
/// `dt_equation` is for the D+T reactivity only.
pub fn relative_reaction_rates(
    ion_temperature: f64,
    deuterium_fraction: f64,
    tritium_fraction: f64,
    dt_equation: Option<Equation>,
) -> Result<[f64; 4], Error> {
    ion_temperature_in_kev(ion_temperature)?;
    // The density cancels out of the fractions
    let rates = reaction_rate_density(1.0, ion_temperature, deuterium_fraction, tritium_fraction, dt_equation)?;
    let total_rate: f64 = rates.iter().sum();
    if total_rate == 0.0 {
        return Err(Error::new("All fusion reaction rates are zero at this ion temperature and fuel composition"));
    }
    Ok(rates.map(|rate| rate / total_rate))
}

/// Fractions of all neutrons that come from each of [`Reaction::ALL`], with the
/// arguments of [`relative_reaction_rates`].
///
/// This counts neutrons, so D+D=p+T contributes none and each T+T=2n+a reaction
/// contributes two.
pub fn relative_neutron_rates(
    ion_temperature: f64,
    deuterium_fraction: f64,
    tritium_fraction: f64,
    dt_equation: Option<Equation>,
) -> Result<[f64; 4], Error> {
    let mut rates = relative_reaction_rates(ion_temperature, deuterium_fraction, tritium_fraction, dt_equation)?;
    for (rate, reaction) in rates.iter_mut().zip(Reaction::ALL) {
        *rate *= f64::from(reaction.neutrons());
    }
    let total: f64 = rates.iter().sum();
    Ok(rates.map(|rate| rate / total))
}

/// Neutrons emitted per second by a plasma with a fusion power in W, with the
/// other arguments of [`relative_reaction_rates`].
///
/// The fusion power is divided by the mean energy released per reaction, for
/// the mix of reactions at this temperature and fuel composition, and
/// multiplied by the mean number of neutrons per reaction.
pub fn neutron_rate_from_fusion_power(
    fusion_power: f64,
    ion_temperature: f64,
    deuterium_fraction: f64,
    tritium_fraction: f64,
    dt_equation: Option<Equation>,
) -> Result<f64, Error> {
    if !(fusion_power >= 0.0) {
        return Err(Error::new("fusion_power must be non-negative"));
    }
    let fractions = relative_reaction_rates(ion_temperature, deuterium_fraction, tritium_fraction, dt_equation)?;
    let mut joules_per_reaction = 0.0;
    let mut neutrons_per_reaction = 0.0;
    for (fraction, reaction) in fractions.iter().zip(Reaction::ALL) {
        joules_per_reaction += fraction * reaction.energy_released() * ELEMENTARY_CHARGE;
        neutrons_per_reaction += fraction * f64::from(reaction.neutrons());
    }
    Ok(fusion_power / joules_per_reaction * neutrons_per_reaction)
}

/// Mean energy in eV of the neutrons from all reactions, with the arguments of
/// [`relative_reaction_rates`].
///
/// The D+T and D+D means are from [`neutron_energy_mean_and_std_dev`] and the
/// T+T mean is that of [`tt_neutron_energy_spectrum`](crate::tt_neutron_energy_spectrum).
pub fn mean_neutron_energy(
    ion_temperature: f64,
    deuterium_fraction: f64,
    tritium_fraction: f64,
    dt_equation: Option<Equation>,
) -> Result<f64, Error> {
    let fractions = relative_neutron_rates(ion_temperature, deuterium_fraction, tritium_fraction, dt_equation)?;
    let mut mean = 0.0;
    for (fraction, reaction) in fractions.into_iter().zip(Reaction::ALL) {
        // Also skips D+D=p+T, which has no neutrons
        if fraction > 0.0 {
            mean += fraction
                * match reaction {
                    Reaction::TT => tt_mean_energy(ion_temperature),
                    _ => neutron_energy_mean_and_std_dev(ion_temperature, reaction)?.0,
                };
        }
    }
    Ok(mean)
}
