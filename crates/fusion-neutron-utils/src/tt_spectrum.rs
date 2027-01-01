use crate::tt_data;

// Triton to neutron mass ratio, CODATA 2018 mass energy equivalents
const TRITON_NEUTRON_MASS_RATIO: f64 = 2808.92113668 / 939.56542194;

/// Energies (eV) from 1 eV to the end of the T+T spectrum, close enough together to
/// find its curvature on: logarithmic where it rises steeply from zero and linear
/// above.
pub(crate) fn tt_fine_energies(ion_temperature: f64) -> Vec<f64> {
    const LOG_POINTS: usize = 300;
    const LINEAR_POINTS: usize = 2000;
    let (start, middle) = (1.0_f64, 1e5_f64);

    // The spectrum is zero above this energy, see window in tt_spectrum_per_ev
    let com_energies = &tt_data::TT_COM_SPECTRUM_ENERGY_MEV;
    let com_end = com_energies[com_energies.len() - 1] * 1e6;
    let end = (com_end.sqrt() + KERNEL_CUTOFF / (2.0 * kernel_exponent(ion_temperature)).sqrt()).powi(2);

    (0..LOG_POINTS)
        .map(|i| start * (middle / start).powf(i as f64 / LOG_POINTS as f64))
        .chain((0..LINEAR_POINTS).map(|i| middle + (end - middle) * i as f64 / (LINEAR_POINTS - 1) as f64))
        .collect()
}

// The number of standard deviations over which the TT broadening kernel is summed
const KERNEL_CUTOFF: f64 = 6.0;

/// The factor a in 1/eV of the TT broadening kernel exp(-a (sqrt(E) - sqrt(E'))^2).
fn kernel_exponent(ion_temperature: f64) -> f64 {
    2.0 * TRITON_NEUTRON_MASS_RATIO / ion_temperature
}

/// T+T neutron spectrum dN/dE in 1/eV at neutron energies in eV, normalised to
/// integrate to 1, at an ion temperature in eV.
pub(crate) fn tt_spectrum_per_ev(energies: &[f64], ion_temperature: f64) -> Vec<f64> {
    // Appelbe et al. HEDP 2016, as implemented in NeSST TT_spectrum_model.spec.
    // The kernel exp(-a (sqrt(E) - sqrt(E'))^2) is a Gaussian in sqrt(E) with
    // standard deviation 1 / sqrt(2 a).
    let a = kernel_exponent(ion_temperature);

    // Grid points per kernel width, and the minimum and maximum refinement of the
    // data grid. With KERNEL_CUTOFF these are chosen so the spectrum is within 6e-5 of
    // the peak of a fully converged calculation from 0.1 keV to 300 keV.
    const REFINE_PER_KERNEL_WIDTH: f64 = 4.0;
    const MIN_REFINE: usize = 8;
    const MAX_REFINE: usize = 64;

    // The tabulated centre of mass spectrum is linearly interpolated onto a
    // finer grid. The kernel width in energy at 1 MeV, 2 sqrt(1 MeV) / sqrt(2 a),
    // sets the refinement, which is highest at low ion temperatures where the
    // kernel is narrow compared with the 37 keV data spacing. A minimum
    // refinement resolves the 1 / sqrt(E') factor at low E' when the kernel
    // is wide.
    let data_spacing = (tt_data::TT_COM_SPECTRUM_ENERGY_MEV[1] - tt_data::TT_COM_SPECTRUM_ENERGY_MEV[0]) * 1e6;
    let kernel_width_at_1_mev = 2.0 * 1e3 / (2.0 * a).sqrt();
    let refine = ((REFINE_PER_KERNEL_WIDTH * data_spacing / kernel_width_at_1_mev).ceil() as usize).clamp(MIN_REFINE, MAX_REFINE);

    // Integrals use the trapezium rule. The E = 0 point is skipped as the
    // kernel has a 1 / sqrt(E) factor and the spectrum is zero there.
    let com_data = &tt_data::TT_COM_SPECTRUM;
    let d_energy = data_spacing / refine as f64;
    let n_fine = (com_data.len() - 1) * refine + 1;
    let mut com_sqrt_energies = Vec::with_capacity(n_fine - 1);
    let mut com_weights = Vec::with_capacity(n_fine - 1);
    for k in 1..n_fine {
        let (i, step) = (k / refine, (k % refine) as f64 / refine as f64);
        let value = if step == 0.0 { com_data[i] } else { com_data[i] + step * (com_data[i + 1] - com_data[i]) };
        let trapezium = if k == n_fine - 1 { 0.5 } else { 1.0 };
        com_sqrt_energies.push((k as f64 * d_energy).sqrt());
        com_weights.push(value * trapezium * d_energy / (k as f64 * d_energy).sqrt());
    }
    let integral: f64 = com_weights.iter().zip(com_sqrt_energies.iter()).map(|(w, s)| w * s).sum();
    let norm = 0.5 * (a / std::f64::consts::PI).sqrt() / integral;

    // Only centre of mass energies within KERNEL_CUTOFF standard deviations
    // contribute, the kernel is below exp(-KERNEL_CUTOFF^2 / 2) beyond that.
    let window = KERNEL_CUTOFF / (2.0 * a).sqrt();

    energies
        .iter()
        .map(|&e| {
            let sqrt_e = e.sqrt();
            let lo = com_sqrt_energies.partition_point(|&s| s < sqrt_e - window);
            let hi = com_sqrt_energies.partition_point(|&s| s <= sqrt_e + window);
            let per_ev: f64 = com_sqrt_energies[lo..hi]
                .iter()
                .zip(com_weights[lo..hi].iter())
                .map(|(&sqrt_e_com, &w)| (-a * (sqrt_e - sqrt_e_com).powi(2)).exp() * w)
                .sum();
            norm * per_ev
        })
        .collect()
}

/// Mean energy in eV of the TT neutron spectrum, by the trapezium rule on a
/// 10 keV grid up to 12 MeV (the centre of mass spectrum ends at 9.4 MeV).
pub(crate) fn tt_mean_energy(ion_temperature: f64) -> f64 {
    let energies: Vec<f64> = (0..=1200).map(|i| i as f64 * 1e4).collect();
    let spectrum = tt_spectrum_per_ev(&energies, ion_temperature);
    let (mut first_moment, mut zeroth_moment) = (0.0, 0.0);
    for i in 0..energies.len() - 1 {
        let width = energies[i + 1] - energies[i];
        first_moment += 0.5 * (energies[i] * spectrum[i] + energies[i + 1] * spectrum[i + 1]) * width;
        zeroth_moment += 0.5 * (spectrum[i] + spectrum[i + 1]) * width;
    }
    first_moment / zeroth_moment
}
