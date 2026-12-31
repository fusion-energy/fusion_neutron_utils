use crate::{ion_temperature_in_kev, tt_data, Equation, Error, Reaction};

/// Thermal reactivity <sigma v> in m^3/s at an ion temperature in eV, assuming a
/// Maxwellian ion temperature distribution.
///
/// `None` is the usual equation for the reaction: [`Equation::Hale`] for T+T
/// and [`Equation::BoschHale`] for the others. Bosch-Hale is valid for 0.2 keV
/// to 100 keV. The T+T table covers 0.1 keV to 1000 keV and is interpolated
/// log-log. Below it the reactivity is extrapolated with the Gamow form, above
/// it is an error.
pub fn reactivity(ion_temperature: f64, reaction: Reaction, equation: Option<Equation>) -> Result<f64, Error> {
    let ion_temperature_kev = ion_temperature_in_kev(ion_temperature)?;
    let cm3_per_s = match (reaction, equation) {
        (Reaction::TT, None | Some(Equation::Hale)) => hale(ion_temperature_kev)?,
        (Reaction::TT, _) => {
            return Err(Error::new("Only the 'Hale' equation is supported for the 'T+T=2n+a' reaction"))
        }
        (_, None | Some(Equation::BoschHale)) => bosch_hale(ion_temperature_kev, reaction)?,
        (Reaction::DT, Some(Equation::SadlerVanBelle)) => sadler_van_belle(ion_temperature_kev),
        (_, Some(Equation::SadlerVanBelle)) => {
            return Err(Error::new("Only 'D+T=n+a' reaction is supported for 'Sadler-Van Belle' equation"))
        }
        (_, Some(Equation::Hale)) => {
            return Err(Error::new("Only 'Bosch-Hale' and 'Sadler-Van Belle' equations are supported"))
        }
    };
    Ok(cm3_per_s * 1e-6)
}

/// D+T or D+D reactivity in cm^3/s. Sec. 5.2, Eqn. (12) - (14) and Table VII in
/// H.-S. Bosch and G. M. Hale, "Improved Formulas for Fusion Cross-Sections and
/// Thermal Reactivities", Nucl. Fusion 32, 611 (1992).
fn bosch_hale(t: f64, reaction: Reaction) -> Result<f64, Error> {
    let ([c1, c2, c3, c4, c5, c6, c7], gamov, mrc2): (_, f64, f64) = match reaction {
        Reaction::DT => (
            [1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35000e-2, -1.06750e-4, 1.36600e-5],
            34.3827,
            1_124_656.0,
        ),
        Reaction::DDp => ([5.65718e-12, 3.41267e-3, 1.99167e-3, 0.0, 1.05060e-5, 0.0, 0.0], 31.3970, 937_814.0),
        Reaction::DDn => ([5.43360e-12, 5.85778e-3, 7.68222e-3, 0.0, -2.96400e-6, 0.0, 0.0], 31.3970, 937_814.0),
        Reaction::TT => unreachable!("T+T uses the Hale table"),
    };

    // Equation 13
    let denominator = 1.0 + t * (c3 + t * (c5 + t * c7));
    let theta = t * (1.0 - (t * (c2 + t * (c4 + t * c6))) / denominator).powi(-1);

    // Both are positive for a physical result. For D+D=n+He3 theta has a pole at about
    // 965 keV, above which the fit gives NaN or a meaningless value
    if !(denominator > 0.0 && theta > 0.0) {
        return Err(Error::new(format!(
            "The Bosch-Hale fit for this reaction breaks down at {t} keV, it is fitted for 0.2 keV to 100 keV"
        )));
    }

    // Equation 14
    let xi = (gamov.powi(2) / (4.0 * theta)).powf(1.0 / 3.0);

    // Equation 12
    Ok(c1 * theta * (xi / (mrc2 * t.powi(3))).sqrt() * (-3.0 * xi).exp())
}

/// D+T reactivity in cm^3/s.
fn sadler_van_belle(t: f64) -> f64 {
    let c = [
        2.5663271e-18,
        19.983026,
        2.5077133e-2,
        2.5773408e-3,
        6.1880463e-5,
        6.6024089e-2,
        8.1215505e-3,
    ];
    let u: f64 = 1.0 - t * (c[2] + t * (c[3] - c[4] * t)) / (1.0 + t * (c[5] + c[6] * t));
    let m3_per_s = c[0] * ((-c[1] * (u / t).powf(1.0 / 3.0)).exp()) / (u.powf(5.0 / 6.0) * t.powf(2.0 / 3.0));
    m3_per_s * 1.0e6
}

// Exponent of the T+T Gamow form in keV^(1/3), 3 * (B_G^2 / 4)^(1/3) with
// B_G = pi * alpha * sqrt(2 * mu * c^2) = 38.4224 keV^(1/2), where mu is the
// reduced mass (half the triton mass)
const TT_GAMOW_EXPONENT: f64 = 21.519123;

/// T+T reactivity in cm^3/s, log-log interpolation of the Hale table.
/// Below the table it is the Gamow form T^(-2/3) * exp(-TT_GAMOW_EXPONENT / T^(1/3)),
/// scaled to match the first table point.
fn hale(t: f64) -> Result<f64, Error> {
    let temperatures = &tt_data::TT_REACTIVITY_TEMPERATURE_KEV;
    let values = &tt_data::TT_REACTIVITY_CM3_PER_S;
    let (t_min, t_max) = (temperatures[0], temperatures[temperatures.len() - 1]);
    // The value is tiny here, but the D+T and D+D reactivities are too, so returning
    // zero would give the wrong reaction fractions for tritium rich fuel
    if t < t_min {
        let exponent = TT_GAMOW_EXPONENT * (1.0 / t_min.cbrt() - 1.0 / t.cbrt());
        return Ok(values[0] * (t / t_min).powf(-2.0 / 3.0) * exponent.exp());
    }
    if t > t_max {
        return Err(Error::new(format!(
            "The T+T reactivity is tabulated from {t_min} keV to {t_max} keV, not {t} keV"
        )));
    }
    let i = temperatures.partition_point(|&tabulated| tabulated <= t).clamp(1, temperatures.len() - 1);
    let (t0, t1) = (temperatures[i - 1], temperatures[i]);
    let (v0, v1) = (values[i - 1], values[i]);
    let fraction = (t / t0).ln() / (t1 / t0).ln();
    Ok(v0 * (v1 / v0).powf(fraction))
}
