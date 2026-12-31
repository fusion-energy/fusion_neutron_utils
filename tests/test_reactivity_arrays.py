import numpy as np
from pytest import mark, raises

from fusion_neutron_utils import reactivity

reactions = ["D+T=n+a", "D+D=n+He3", "D+D=p+T", "T+T=2n+a"]


@mark.parametrize("reaction", reactions)
def test_array_matches_single_temperatures(reaction):
    temperatures = np.geomspace(0.05, 100, 50)
    result = reactivity(temperatures, "keV", "cm^3/s", reaction)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    assert result.tolist() == [reactivity(t, "keV", "cm^3/s", reaction) for t in temperatures.tolist()]


def test_array_with_sadler_van_belle():
    result = reactivity(np.array([5.0, 10.0]), "keV", "m^3/s", "D+T=n+a", "Sadler-Van Belle")
    assert result.tolist() == [reactivity(t, "keV", "m^3/s", "D+T=n+a", "Sadler-Van Belle") for t in (5.0, 10.0)]


def test_shape_and_order_are_kept():
    temperatures = np.array([[1e3, 2e3, 3e3], [4e3, 5e3, 6e3]])
    expected = [[reactivity(t) for t in row] for row in temperatures.tolist()]
    assert reactivity(temperatures).tolist() == expected
    # neither of these is stored in row order
    assert reactivity(np.asfortranarray(temperatures)).tolist() == expected
    assert reactivity(temperatures[:, ::-1]).tolist() == [row[::-1] for row in expected]


def test_lists_and_integer_arrays():
    expected = reactivity(np.array([1e3, 2e3]))
    assert reactivity([1e3, 2e3]).tolist() == expected.tolist()
    assert reactivity(np.array([1000, 2000])).tolist() == expected.tolist()


def test_array_of_one_and_empty_array():
    assert reactivity(np.array([1e4])).shape == (1,)
    assert reactivity(np.array([])).shape == (0,)


@mark.parametrize("temperature", [10000, 1e4, np.float64(1e4), np.float32(1e4), np.int64(10000), np.array(1e4)])
def test_single_temperature_gives_a_float(temperature):
    result = reactivity(temperature)
    assert type(result) is float
    assert result == reactivity(1e4)


@mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_one_invalid_temperature_in_an_array_raises(bad):
    with raises(ValueError, match="positive"):
        reactivity(np.array([1e4, bad]))


@mark.parametrize("not_a_number", ["10", None])
def test_something_that_is_not_a_number_raises(not_a_number):
    with raises(TypeError):
        reactivity(not_a_number)


def test_temperature_outside_the_table_in_an_array_raises():
    with raises(ValueError, match="tabulated"):
        reactivity(np.array([10.0, 2000.0]), "keV", reaction="T+T=2n+a")


def test_input_is_not_changed():
    temperatures = np.array([1e3, 2e3])
    temperatures.flags.writeable = False
    reactivity(temperatures)
    assert temperatures.tolist() == [1e3, 2e3]
