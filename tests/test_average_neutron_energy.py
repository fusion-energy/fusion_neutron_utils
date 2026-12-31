from pytest import approx, mark

from fusion_neutron_utils import neutron_energy_mean_and_std_dev

#
# import NeSST as nst
# ion_temperature = 19e3
# nesst_dt_mean, nesst_dt_std_dev, nest_dt_var = nst.DTprimspecmoments(ion_temperature)
# nesst_dd_mean, nesst_dd_std_dev, nest_dd_var = nst.DDprimspecmoments(ion_temperature)
# print('nesst_dt_mean',nesst_dt_mean)
# print('nesst_dd_mean',nesst_dd_mean)
# print('nesst_dt_std_dev',nesst_dt_std_dev)
# print('nesst_dd_std_dev',nesst_dd_std_dev)
nesst_dt_mean=14078902.211125117
nesst_dd_mean=2504155.2217132743
nesst_dt_std_dev=329151.6960472965
nesst_dd_std_dev=156175.79383984138

def test_mean_energy_with_nesst():

    ion_temperature = 19e3

    fnu_dd_mean, fnu_dd_std_dev = neutron_energy_mean_and_std_dev(
        reaction='D+D=n+He3',
        ion_temperature=ion_temperature,
        temperature_units='eV',
        neutron_energy_units='eV'
    )

    fnu_dt_mean, fnu_dt_std_dev = neutron_energy_mean_and_std_dev(
        reaction='D+T=n+a',
        ion_temperature=ion_temperature,
        temperature_units='eV',
        neutron_energy_units='eV'
    )
    assert nesst_dt_mean == approx(fnu_dt_mean, rel=1e-6)
    assert nesst_dd_mean == approx(fnu_dd_mean, rel=1e-6)
    assert nesst_dt_std_dev == approx(fnu_dt_std_dev, rel=1e-6)
    assert nesst_dd_std_dev == approx(fnu_dd_std_dev, rel=1e-6)

def test_mean_energy():
    mean, _ = neutron_energy_mean_and_std_dev(
        reaction='D+D=n+He3',
        ion_temperature=20e3,
        temperature_units='eV',
        neutron_energy_units='eV'
    )
    assert mean == approx(2.5e6, abs = 0.2e6)

    mean, _ = neutron_energy_mean_and_std_dev(
        reaction='D+D=n+He3',
        ion_temperature=20,
        temperature_units='keV',
        neutron_energy_units='MeV'
    )
    assert mean == approx(2.5, abs = 0.2)

    mean, _ = neutron_energy_mean_and_std_dev(
        reaction='D+T=n+a',
        ion_temperature=20e3,
        temperature_units='eV',
    )
    assert mean == approx(14.06e6, abs = 0.04e6)

def test_mean_energy_increases_with_ion_temperature():
    mean_cold, _ = neutron_energy_mean_and_std_dev(
        reaction='D+D=n+He3',
        ion_temperature=20e3,
        temperature_units='eV',
    )

    mean_hot, _ = neutron_energy_mean_and_std_dev(
        reaction='D+D=n+He3',
        ion_temperature=40e3,
        temperature_units='eV',
    )
    assert mean_cold < mean_hot

def test_mean_energy_units():
    mean_kev, _ = neutron_energy_mean_and_std_dev(
        reaction='D+T=n+a',
        ion_temperature=30,
        temperature_units='keV',
        neutron_energy_units='keV'
    )

    mean_ev, _ = neutron_energy_mean_and_std_dev(
        reaction='D+T=n+a',
        ion_temperature=30e3,
        temperature_units='eV',
        neutron_energy_units='eV'
    )
    assert mean_kev == mean_ev/1e3

# def test_

def test_default_reaction_is_dt():
    assert neutron_energy_mean_and_std_dev(20e3) == neutron_energy_mean_and_std_dev(
        20e3, reaction='D+T=n+a'
    )


def test_non_positive_temperature_raises():
    import pytest
    for ion_temperature in (0.0, -10e3):
        with pytest.raises(ValueError, match="positive"):
            neutron_energy_mean_and_std_dev(ion_temperature, reaction='D+T=n+a')


@mark.parametrize(
    "reaction, ion_temperature_kev, mean_shift_kev, std_dev_kev",
    [
        # a_5 + a_6 T and w_0 (1 + b_5 + b_6 T) sqrt(T) / 2.35482 with the coefficients
        # of Table IV in Ballabio et al. 1998
        ("D+T=n+a", 50, 83.8615, 534.9331),
        ("D+T=n+a", 100, 129.952, 758.7491),
        ("D+D=n+He3", 50, 125.850, 260.2709),
        ("D+D=n+He3", 100, 233.475, 382.6676),
    ],
)
def test_fit_above_40_kev(reaction, ion_temperature_kev, mean_shift_kev, std_dev_kev):
    mean_at_zero = {"D+T=n+a": 14028.3947, "D+D=n+He3": 2448.6859}[reaction]
    mean, std_dev = neutron_energy_mean_and_std_dev(ion_temperature_kev, "keV", "keV", reaction)
    assert mean - mean_at_zero == approx(mean_shift_kev, abs=1e-3)
    assert std_dev == approx(std_dev_kev, abs=1e-3)


@mark.parametrize("reaction", ["D+T=n+a", "D+D=n+He3"])
def test_fits_meet_at_40_kev(reaction):
    below = neutron_energy_mean_and_std_dev(40, "keV", "keV", reaction)
    above = neutron_energy_mean_and_std_dev(40.0001, "keV", "keV", reaction)
    assert above[0] == approx(below[0], abs=0.3)
    assert above[1] == approx(below[1], rel=5e-4)
