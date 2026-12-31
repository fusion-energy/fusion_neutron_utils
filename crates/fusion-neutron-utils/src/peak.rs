use crate::{ion_temperature_in_kev, Error, Reaction};

/// Mean and standard deviation in eV of the neutron energy for
/// [`Reaction::DT`] or [`Reaction::DDn`], at an ion temperature in eV.
///
/// Uses the interpolation formulas of Ballabio et al., Nucl. Fusion 38, 1723
/// (1998): Table III for ion temperatures up to 40 keV and Table IV above, which
/// is fitted up to 100 keV.
pub fn neutron_energy_mean_and_std_dev(ion_temperature: f64, reaction: Reaction) -> Result<(f64, f64), Error> {
    // The energy at zero temperature in keV, which is (M^2 + m_n^2 - m^2) / (2 M) - m_n
    // where M is the mass of both reactants and m that of the other product. The masses
    // are the CODATA 2018 ones of the bare nuclei. Taking only the electron masses off
    // the atomic masses gives 0.04 keV more, as it ignores the electron binding energies.
    // Then the width coefficient in keV^(1/2),
    // Table III a_1 to a_4 for the mean and then for the width, and
    // Table IV a_5 and a_6 for the mean and then for the width
    let (mean_at_zero, w_0, [mean_low, width_low], [mean_high, width_high]) = match reaction {
        Reaction::DDn => (
            2448.6858678216934,
            82.542,
            [[4.69515, -0.040729, 0.47, 0.81844], [1.7013e-3, 0.16888, 0.49, 7.9460e-4]],
            [[18.225, 2.1525], [8.4619e-3, 8.3241e-4]],
        ),
        Reaction::DT => (
            14028.394744466662,
            177.259,
            [[5.30509, 2.4736e-3, 1.84, 1.3818], [5.1068e-4, 7.6223e-3, 1.78, 8.7691e-5]],
            [[37.771, 0.92181], [2.0199e-3, 5.9501e-5]],
        ),
        _ => return Err(Error::new("reaction must be either 'D+D=n+He3' or 'D+T=n+a'")),
    };
    let t = ion_temperature_in_kev(ion_temperature)?;

    let fit = |[a_1, a_2, a_3, a_4]: [f64; 4], [a_5, a_6]: [f64; 2]| {
        if t <= 40.0 {
            a_1 * t.powf(2.0 / 3.0) / (1.0 + a_2 * t.powf(a_3)) + a_4 * t
        } else {
            a_5 + a_6 * t
        }
    };
    let mean = mean_at_zero + fit(mean_low, mean_high);
    let full_width_half_maximum = w_0 * (1.0 + fit(width_low, width_high)) * t.sqrt();

    // 2 sqrt(2 ln(2)), the full width at half maximum of a Gaussian in standard deviations
    const FWHM_PER_STD_DEV: f64 = 2.3548200450309493;
    Ok((mean * 1e3, full_width_half_maximum / FWHM_PER_STD_DEV * 1e3))
}
