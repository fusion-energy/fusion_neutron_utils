use std::f64::consts::TAU;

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

/// The neutron energies of [`Reaction::DT`] or [`Reaction::DDn`] at one ion
/// temperature.
///
/// The speed of these neutrons is a Gaussian, as the speed that the reaction gives
/// them adds to the thermal speed of the two ions along their direction. That makes
/// the peak in energy slightly lopsided, with more neutrons far above the mean than
/// far below it. It has the mean and the standard deviation of
/// [`neutron_energy_mean_and_std_dev`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NeutronPeak {
    // Mean and standard deviation of the square root of the energy, in eV^(1/2)
    root: f64,
    root_std_dev: f64,
}

impl NeutronPeak {
    /// The peak of `reaction` at an ion temperature in eV.
    pub fn new(ion_temperature: f64, reaction: Reaction) -> Result<Self, Error> {
        let (mean, std_dev) = neutron_energy_mean_and_std_dev(ion_temperature, reaction)?;
        Self::from_mean_and_std_dev(mean, std_dev)
    }

    /// The peak with a mean and standard deviation in eV. The standard deviation must
    /// be less than the mean.
    pub fn from_mean_and_std_dev(mean: f64, std_dev: f64) -> Result<Self, Error> {
        if !(std_dev > 0.0 && std_dev < mean && mean.is_finite()) {
            return Err(Error::new("the standard deviation must be above 0 and less than the mean"));
        }
        // The square of a Gaussian (r, s) has the mean r^2 + s^2 and the variance
        // 4 r^2 s^2 + 2 s^4. Solved for r and s, without a difference of near equals
        let half_variance = 0.5 * std_dev * std_dev;
        let root_squared = (mean * mean - half_variance).sqrt();
        Ok(Self {
            root: root_squared.sqrt(),
            root_std_dev: (half_variance / (mean + root_squared)).sqrt(),
        })
    }

    /// Mean energy (eV).
    pub fn mean(&self) -> f64 {
        self.root.powi(2) + self.root_std_dev.powi(2)
    }

    /// Standard deviation of the energy (eV).
    pub fn std_dev(&self) -> f64 {
        self.root_std_dev * (4.0 * self.root.powi(2) + 2.0 * self.root_std_dev.powi(2)).sqrt()
    }

    /// Probability density (1/eV) at an energy in eV. It integrates to 1.
    pub fn density(&self, energy: f64) -> f64 {
        if !(energy > 0.0) {
            return 0.0;
        }
        let root = energy.sqrt();
        let z = (root - self.root) / self.root_std_dev;
        (-0.5 * z * z).exp() / (2.0 * root * self.root_std_dev * TAU.sqrt())
    }

    /// Sample an energy (eV), with `uniform` giving independent random numbers
    /// that are uniform in [0, 1).
    pub fn sample(&self, mut uniform: impl FnMut() -> f64) -> f64 {
        // A standard Gaussian number by the polar method of Marsaglia, which takes a
        // point in the unit circle and has no sine or cosine
        loop {
            let (x, y) = (2.0 * uniform() - 1.0, 2.0 * uniform() - 1.0);
            let square = x * x + y * y;
            if square > 0.0 && square < 1.0 {
                let gaussian = x * (-2.0 * square.ln() / square).sqrt();
                return (self.root + self.root_std_dev * gaussian).powi(2);
            }
        }
    }
}
