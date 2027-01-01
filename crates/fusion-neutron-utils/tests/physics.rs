use fusion_neutron_utils::{
    mean_neutron_energy, neutron_emission_density, neutron_energy_grid, neutron_energy_mean_and_std_dev,
    neutron_energy_spectrum, neutron_rate_from_fusion_power, reaction_rate_density, reactivity, relative_neutron_rates,
    relative_reaction_rates, Equation, NeutronPeak, Profile, Reaction,
};

fn assert_close(value: f64, expected: f64, relative: f64) {
    assert!((value / expected - 1.0).abs() < relative, "{value} is not {expected}");
}

/// Table VIII of Bosch and Hale 1992, which is in cm^3/s.
#[test]
fn reactivities_match_the_bosch_hale_table() {
    for (ion_temperature, reaction, expected) in [
        (1e3, Reaction::DT, 6.857e-27),
        (10e3, Reaction::DT, 1.136e-22),
        (20e3, Reaction::DT, 4.330e-22),
        (10e3, Reaction::DDn, 6.023e-25),
        (10e3, Reaction::DDp, 5.781e-25),
    ] {
        assert_close(reactivity(ion_temperature, reaction, None).unwrap(), expected, 1e-3);
    }
}

#[test]
fn each_reaction_accepts_its_own_equations() {
    use Equation::{BoschHale, Hale, SadlerVanBelle};
    for (reaction, accepted) in [
        (Reaction::DT, vec![BoschHale, SadlerVanBelle]),
        (Reaction::DDn, vec![BoschHale]),
        (Reaction::DDp, vec![BoschHale]),
        (Reaction::TT, vec![Hale]),
    ] {
        for equation in [BoschHale, SadlerVanBelle, Hale] {
            let result = reactivity(10e3, reaction, Some(equation));
            assert_eq!(result.is_ok(), accepted.contains(&equation), "{reaction:?} {equation:?}");
        }
        assert_eq!(reactivity(10e3, reaction, None), reactivity(10e3, reaction, Some(accepted[0])));
    }
}

#[test]
fn ion_temperatures_without_an_answer_are_refused() {
    for ion_temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(reactivity(ion_temperature, Reaction::DT, None).is_err());
        assert!(neutron_energy_mean_and_std_dev(ion_temperature, Reaction::DT).is_err());
        assert!(neutron_energy_spectrum(&[1e6], ion_temperature, Reaction::TT).is_err());
        assert!(neutron_energy_grid(ion_temperature, Reaction::TT, 200).is_err());
    }
    let above_the_table = reactivity(1.1e6, Reaction::TT, None).unwrap_err();
    assert!(above_the_table.to_string().contains("tabulated from 0.1 keV to 1000 keV"));
}

#[test]
fn only_dt_and_ddn_have_a_peak() {
    let (mean, std_dev) = neutron_energy_mean_and_std_dev(10e3, Reaction::DDn).unwrap();
    assert_close(mean, 2.4816e6, 1e-4);
    assert_close(std_dev, 112.30e3, 1e-4);
    assert!(neutron_energy_mean_and_std_dev(10e3, Reaction::DDp).is_err());
    assert!(neutron_energy_mean_and_std_dev(10e3, Reaction::TT).is_err());
}

#[test]
fn spectra_integrate_to_one_on_their_grids() {
    for reaction in [Reaction::DT, Reaction::DDn, Reaction::TT] {
        let energies = neutron_energy_grid(10e3, reaction, 200).unwrap();
        assert!(energies.windows(2).all(|pair| pair[0] < pair[1]));
        let spectrum = neutron_energy_spectrum(&energies, 10e3, reaction).unwrap();
        let integral: f64 = (1..energies.len())
            .map(|i| 0.5 * (spectrum[i] + spectrum[i - 1]) * (energies[i] - energies[i - 1]))
            .sum();
        assert_close(integral, 1.0, 1e-3);
        assert!(neutron_energy_spectrum(&[-1.0], 10e3, reaction).is_err());
        assert!(neutron_energy_grid(10e3, reaction, 1).is_err());
    }
    assert!(neutron_energy_spectrum(&[1e6], 10e3, Reaction::DDp).is_err());
    assert!(neutron_energy_grid(10e3, Reaction::DDp, 200).is_err());
}

#[test]
fn impossible_peaks_are_refused() {
    for (mean, std_dev) in [(1e6, 0.0), (1e6, -1.0), (1e6, 1e6), (f64::NAN, 1e5), (1e6, f64::NAN), (f64::INFINITY, 1e5)] {
        assert!(NeutronPeak::from_mean_and_std_dev(mean, std_dev).is_err());
    }
}

#[test]
fn sampled_peak_has_the_moments_of_its_density() {
    for (ion_temperature, reaction) in [(20e3, Reaction::DT), (80e3, Reaction::DT), (20e3, Reaction::DDn)] {
        let (mean, std_dev) = neutron_energy_mean_and_std_dev(ion_temperature, reaction).unwrap();
        let peak = NeutronPeak::new(ion_temperature, reaction).unwrap();
        assert_close(peak.mean(), mean, 1e-14);
        assert_close(peak.std_dev(), std_dev, 1e-12);
        assert_eq!(NeutronPeak::from_mean_and_std_dev(mean, std_dev).unwrap(), peak);
        #[cfg(feature = "serde")]
        assert_eq!(serde_json::from_str::<NeutronPeak>(&serde_json::to_string(&peak).unwrap()).unwrap(), peak);

        // Mean, variance and skewness of the density, by the midpoint rule
        let moments = |values: &mut dyn Iterator<Item = (f64, f64)>| {
            values.fold([0.0; 4], |[a, b, c, d], (z, w)| [a + w, b + w * z, c + w * z * z, d + w * z * z * z])
        };
        let step = 1e-3;
        let exact = moments(&mut (-8000..8000).map(|i| {
            let z = (i as f64 + 0.5) * step;
            (z, peak.density(mean + z * std_dev) * std_dev * step)
        }));
        assert_close(exact[0], 1.0, 1e-9);
        assert!(exact[1].abs() < 1e-9 && (exact[2] - 1.0).abs() < 1e-9);
        // A Gaussian in speed has a skewness of 1.5 standard deviations over the mean
        assert_close(exact[3], 1.5 * std_dev / mean, 5e-3);

        const SAMPLES: usize = 4_000_000;
        let mut state = 7_u64;
        let mut uniform = || {
            // SplitMix64
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
        };
        let weight = 1.0 / SAMPLES as f64;
        let sampled = moments(&mut (0..SAMPLES).map(|_| ((peak.sample(&mut uniform) - mean) / std_dev, weight)));
        for (power, (sampled, exact)) in sampled.iter().zip(exact).enumerate() {
            // The variance of z^3 is 15, the largest of these
            let allowed = 5.0 * [0.0, 1.0, 2.0, 15.0_f64][power].sqrt() / (SAMPLES as f64).sqrt() + 1e-9;
            assert!((sampled - exact).abs() < allowed, "{reaction:?} moment {power}: {sampled} {exact}");
        }
    }
}

#[test]
fn rates_are_in_the_order_of_the_reactions() {
    let reactions = relative_reaction_rates(10e3, 1.0, 0.0, None).unwrap();
    assert_eq!((reactions[0], reactions[3]), (0.0, 0.0));
    assert_close(reactions[1] / reactions[2], 6.023 / 5.781, 1e-3);
    // Only one of the two D+D reactions emits a neutron, and T+T emits two
    assert_eq!(relative_neutron_rates(10e3, 1.0, 0.0, None).unwrap(), [0.0, 1.0, 0.0, 0.0]);
    assert_eq!(relative_neutron_rates(10e3, 0.0, 1.0, None).unwrap(), [0.0, 0.0, 0.0, 1.0]);
    assert!(relative_reaction_rates(10e3, 0.7, 0.7, None).is_err());
}

#[test]
fn neutrons_from_a_megawatt_of_tritium() {
    let joules_per_reaction = Reaction::TT.energy_released() * 1.602176634e-19;
    let rate = neutron_rate_from_fusion_power(1e6, 10e3, 0.0, 1.0, None).unwrap();
    assert_close(rate, 2.0 * 1e6 / joules_per_reaction, 1e-12);
    let mean = mean_neutron_energy(10e3, 1.0, 0.0, None).unwrap();
    assert_close(mean, neutron_energy_mean_and_std_dev(10e3, Reaction::DDn).unwrap().0, 1e-12);
}

/// Two body kinematics with the CODATA 2018 masses of the bare nuclei in u.
#[test]
fn cold_plasma_energies_follow_from_the_masses() {
    let ev_per_u = 931_494_102.42;
    let [neutron, deuteron, triton, helion, alpha] =
        [1.00866491595, 2.013553212745, 3.01550071621, 3.014932247175, 4.001506179127];
    for (reaction, reactants, product) in
        [(Reaction::DT, deuteron + triton, alpha), (Reaction::DDn, 2.0 * deuteron, helion)]
    {
        let released = reactants - neutron - product;
        let expected = released * (released + 2.0 * product) / (2.0 * reactants) * ev_per_u;
        // The fit's shift is below 0.01 eV at this temperature
        let (mean, _) = neutron_energy_mean_and_std_dev(1e-5, reaction).unwrap();
        assert!((mean - expected).abs() < 0.1, "{reaction:?}: {mean} eV is not {expected} eV");
    }
}

#[test]
fn profiles_have_their_named_values() {
    let parabola = Profile::parabolic(8.0, 1.0).unwrap();
    assert_eq!([0.0, 0.5, 1.0].map(|r| parabola.at(r).unwrap()), [8.0, 6.0, 0.0]);

    let temperature = Profile::pedestal(45.9e3, 8.06, 6.0, 0.8, 6.09e3, 100.0).unwrap();
    assert_close(temperature.at(0.0).unwrap(), 45.9e3, 1e-12);
    assert_close(temperature.at(0.8).unwrap(), 6.09e3, 1e-12);
    assert_close(temperature.at(0.9).unwrap(), 0.5 * (6.09e3 + 100.0), 1e-12);
    assert_close(temperature.at(1.0).unwrap(), 100.0, 1e-12);
    let half_way = 6.09e3 + (45.9e3 - 6.09e3) * (1.0 - 0.5f64.powi(6)).powf(8.06);
    assert_close(temperature.at(0.4).unwrap(), half_way, 1e-12);

    // The two parts meet
    assert_close(temperature.at(0.8 - 1e-9).unwrap(), 6.09e3, 1e-6);
}

#[test]
fn profiles_without_an_answer_are_refused() {
    let profile = Profile::parabolic(1.0, 1.0).unwrap();
    for radius in [-0.1, 1.1, f64::NAN] {
        assert!(profile.at(radius).is_err());
    }
    assert!(Profile::parabolic(-1.0, 1.0).is_err());
    assert!(Profile::parabolic(1.0, f64::NAN).is_err());
    for (beta, pedestal_radius) in [(0.0, 0.8), (2.0, 0.0), (2.0, 1.0), (2.0, 200.0)] {
        assert!(Profile::pedestal(2.0, 1.0, beta, pedestal_radius, 1.0, 0.1).is_err());
    }
}

#[test]
fn rate_densities_count_pairs_of_ions() {
    let (density, temperature) = (1e20, 15e3);
    let sigma_v = Reaction::ALL.map(|reaction| reactivity(temperature, reaction, None).unwrap());
    let rates = reaction_rate_density(density, temperature, 0.6, 0.4, None).unwrap();
    for (rate, pairs) in rates.iter().zip([0.6 * 0.4 * sigma_v[0], 0.18 * sigma_v[1], 0.18 * sigma_v[2], 0.08 * sigma_v[3]]) {
        assert_close(*rate, pairs * density * density, 1e-12);
    }
    let neutrons = neutron_emission_density(density, temperature, 0.6, 0.4, None).unwrap();
    assert_eq!(neutrons, [rates[0], rates[1], 0.0, 2.0 * rates[3]]);

    // The shares of each reaction are those of the density free functions
    let total: f64 = neutrons.iter().sum();
    let shares = relative_neutron_rates(temperature, 0.6, 0.4, None).unwrap();
    for (rate, share) in neutrons.iter().zip(shares).filter(|(_, share)| *share > 0.0) {
        assert_close(rate / total, share, 1e-12);
    }

    // The edge of a parabolic profile is cold and empty
    assert_eq!(neutron_emission_density(0.0, 0.0, 0.5, 0.5, None).unwrap(), [0.0; 4]);
    assert!(neutron_emission_density(-1.0, temperature, 0.5, 0.5, None).is_err());
    assert!(neutron_emission_density(density, -1.0, 0.5, 0.5, None).is_err());
    assert!(neutron_emission_density(density, temperature, 0.5, 0.6, None).is_err());
}
