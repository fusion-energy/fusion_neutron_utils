use fusion_neutron_utils::{
    mean_neutron_energy, neutron_energy_mean_and_std_dev, neutron_rate_from_fusion_power, reactivity,
    relative_neutron_rates, relative_reaction_rates, tt_neutron_energy_grid, tt_neutron_energy_spectrum, Equation,
    Reaction,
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
        assert!(tt_neutron_energy_spectrum(&[1e6], ion_temperature).is_err());
        assert!(tt_neutron_energy_grid(ion_temperature, 200).is_err());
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
fn tt_spectrum_integrates_to_one_on_its_grid() {
    let energies = tt_neutron_energy_grid(10e3, 200).unwrap();
    assert!(energies.windows(2).all(|pair| pair[0] < pair[1]));
    let spectrum = tt_neutron_energy_spectrum(&energies, 10e3).unwrap();
    let integral: f64 = (1..energies.len())
        .map(|i| 0.5 * (spectrum[i] + spectrum[i - 1]) * (energies[i] - energies[i - 1]))
        .sum();
    assert_close(integral, 1.0, 1e-3);
    assert!(tt_neutron_energy_spectrum(&[-1.0], 10e3).is_err());
    assert!(tt_neutron_energy_grid(10e3, 1).is_err());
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
