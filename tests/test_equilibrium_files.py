"""Shapes read from files that h5py and netCDF4 write, as DESC, VMEC and VMEC++ do"""

import numpy as np
import pytest

from fusion_neutron_utils import StellaratorShape

# A plasma without stellarator symmetry, in m
R_MODES = np.array([[0, 0, 0], [1, 1, 0], [1, 1, 1], [1, -1, -1], [1, -1, 0]])
R_LMN = np.array([6.0, 1.5, 0.5, 0.5, 0.05])
Z_MODES = np.array([[1, -1, 0], [1, -1, 1], [1, 1, -1], [1, 1, 0]])
Z_LMN = np.array([1.5, -0.5, 0.5, 0.1])

EQUILIBRIUM = "desc.equilibrium.equilibrium.Equilibrium"


def assert_same(shape, expected):
    assert shape.num_field_periods == expected.num_field_periods
    assert shape.fit_error == expected.fit_error
    for name in ("r_modes", "r_lmn", "z_modes", "z_lmn"):
        np.testing.assert_array_equal(getattr(shape, name), getattr(expected, name))


# DESC


def desc_shape(scale=100.0):
    return StellaratorShape(5, R_MODES, scale * R_LMN, Z_MODES, scale * Z_LMN)


def write_equilibrium(group, scale=1.0, periods=5, options=None, lengths=float, modes=int):
    options = {"compression": "gzip"} if options is None else options
    group["__class__"] = EQUILIBRIUM
    group["__version__"] = "0.17.1"
    group["_NFP"] = periods
    group["_sym"] = False
    group["_current"] = "None"
    for name, basis, lmn in (("R", R_MODES, R_LMN), ("Z", Z_MODES, Z_LMN)):
        group.create_dataset(f"_{name}_lmn", data=(scale * lmn).astype(lengths), **options)
        group.create_dataset(f"_{name}_basis/_modes", data=basis.astype(modes), **options)


@pytest.fixture
def h5py():
    return pytest.importorskip("h5py")


@pytest.mark.parametrize("libver", ["earliest", "v108", "v110", "v114"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"compression": "gzip"},
        {"compression": "gzip", "compression_opts": 9, "shuffle": True},
        {"compression": "gzip", "fletcher32": True},
        {"chunks": True},
        {"maxshape": None, "chunks": True},
    ],
    ids=str,
)
def test_desc_storage(h5py, tmp_path, libver, options):
    with h5py.File(tmp_path / "eq.h5", "w", libver=libver) as file:
        write_equilibrium(file, options=options)
    assert_same(StellaratorShape.from_desc_file(tmp_path / "eq.h5"), desc_shape())


@pytest.mark.parametrize("lengths", ["<f8", ">f8"])
@pytest.mark.parametrize("modes", ["<i8", ">i8", "<i4", "<i2", "i1", "<f8"])
@pytest.mark.parametrize("periods", [5, 5.0, np.int32(5), np.array([5])], ids=repr)
def test_desc_number_types(h5py, tmp_path, lengths, modes, periods):
    with h5py.File(tmp_path / "eq.h5", "w") as file:
        write_equilibrium(file, lengths=lengths, modes=modes, periods=periods)
    assert_same(StellaratorShape.from_desc_file(tmp_path / "eq.h5"), desc_shape())


@pytest.mark.parametrize("track_order", [False, True])
@pytest.mark.parametrize("members", [1, 3, 12])
def test_desc_family(h5py, tmp_path, members, track_order):
    """The last equilibrium is used, and 10 and 11 come after 9"""
    with h5py.File(tmp_path / "family.h5", "w", track_order=track_order) as file:
        file["__class__"] = "desc.equilibrium.equilibrium.EquilibriaFamily"
        family = file.create_group("_equilibria", track_order=track_order)
        family["__class__"] = "list"
        for member in reversed(range(members)):
            write_equilibrium(family.create_group(str(member)), scale=1.0 if member == members - 1 else 0.5)
    assert_same(StellaratorShape.from_desc_file(tmp_path / "family.h5"), desc_shape())


def test_path_types(h5py, tmp_path):
    path = tmp_path / "équilibre 1.h5"
    with h5py.File(path, "w") as file:
        write_equilibrium(file)
    assert_same(StellaratorShape.from_desc_file(path), desc_shape())
    assert_same(StellaratorShape.from_desc_file(str(path)), desc_shape())


def change(name, value):
    def edit(file):
        del file[name]
        if value is not None:
            file[name] = value

    return edit


@pytest.mark.parametrize(
    "edit, message",
    [
        (change("__class__", "desc.geometry.surface.FourierRZToroidalSurface"), "holds a desc.geometry.surface"),
        (change("_Z_lmn", None), "it has no _Z_lmn"),
        (change("_R_basis", None), "it has no _R_basis/_modes"),
        (change("_NFP", None), "it has no _NFP"),
        (change("_NFP", 2.5), "_NFP must be a whole number"),
        (change("_NFP", 0), "_NFP must be at least 1"),
        (change("_NFP", "five"), "_NFP cannot be read"),
        (change("_R_lmn", R_LMN[:3]), "same length"),
        (change("_R_lmn", R_LMN * np.nan), "finite"),
        (change("_R_basis/_modes", R_MODES + 0.5), "whole number"),
        (change("_R_basis/_modes", R_MODES[:, :2]), "l, m and n"),
        (change("_R_basis/_modes", R_MODES.ravel()), "must be a table"),
    ],
)
def test_desc_errors(h5py, tmp_path, edit, message):
    path = tmp_path / "wrong.h5"
    with h5py.File(path, "w") as file:
        write_equilibrium(file)
        edit(file)
    with pytest.raises(ValueError, match=message) as error:
        StellaratorShape.from_desc_file(path)
    assert "wrong.h5" in str(error.value)


# VMEC and VMEC++

SURFACES = 12
XM = np.array([0.0, 1.0, 1.0])
XN = np.array([0.0, 0.0, 5.0])
RHO = np.sqrt(np.linspace(0, 1, SURFACES))[:, np.newaxis]
TABLES = {
    "rmnc": [6.0, 0, 0] + RHO * [0, 1.5, 0.5],
    "zmns": RHO * [0, 1.5, -0.5],
    "rmns": RHO * [0, 0.05, 0],
    "zmnc": [0.2, 0, 0] + RHO * [0, 0.1, 0],
}


def vmec_shape(asymmetric=True):
    names = TABLES if asymmetric else ("rmnc", "zmns")
    return StellaratorShape.from_vmec(5, XM, XN, **{name: 100 * TABLES[name] for name in names})


def write_wout(path, file_format, unlimited=None, kind="f8", **options):
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "w", format=file_format) as file:
        for name, size in (("radius", SURFACES), ("mn_mode", 3), ("dim_00100", 100), ("time", 2)):
            file.createDimension(name, None if name == unlimited else size)
        file.title = "a wout file"
        # Other variables, one with a size that has to be padded, and one that changes with time
        file.createVariable("input_extension", "S1", ("dim_00100",))[:] = list("w7x".ljust(100))
        file.createVariable("iteration", "i2", ("time",))[:] = [1, 2]
        for name, value in (("nfp", 5), ("lasym__logical__", 1)):
            file.createVariable(name, "i4", ())[...] = value
        for name, value in (("xm", XM), ("xn", XN)):
            file.createVariable(name, "f8", ("mn_mode",))[:] = value
        for name, table in TABLES.items():
            variable = file.createVariable(name, kind, ("radius", "mn_mode"), **options)
            variable.units = "m"
            variable[:] = table


CLASSIC = ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"]
HDF5 = ["NETCDF4", "NETCDF4_CLASSIC"]


@pytest.mark.parametrize("unlimited", [None, "radius", "time"])
@pytest.mark.parametrize("file_format", CLASSIC + HDF5)
def test_vmec_formats(tmp_path, file_format, unlimited):
    write_wout(tmp_path / "wout.nc", file_format, unlimited)
    assert_same(StellaratorShape.from_vmec_file(tmp_path / "wout.nc"), vmec_shape())


@pytest.mark.parametrize("options", [{"zlib": True}, {"zlib": True, "shuffle": False}, {"fletcher32": True}], ids=str)
def test_vmec_compressed(tmp_path, options):
    write_wout(tmp_path / "wout.nc", "NETCDF4", **options)
    assert_same(StellaratorShape.from_vmec_file(str(tmp_path / "wout.nc")), vmec_shape())


@pytest.mark.parametrize("file_format", ["NETCDF3_CLASSIC", "NETCDF4"])
def test_vmec_single_precision(tmp_path, file_format):
    write_wout(tmp_path / "wout.nc", file_format, kind="f4")
    shape = StellaratorShape.from_vmec_file(tmp_path / "wout.nc")
    assert shape.volume == pytest.approx(vmec_shape().volume, rel=1e-6)


@pytest.mark.parametrize("file_format", ["NETCDF3_CLASSIC", "NETCDF4"])
def test_vmec_symmetric(tmp_path, file_format):
    """The flag of the file decides if the terms without symmetry are used"""
    path = tmp_path / "wout.nc"
    write_wout(path, file_format)
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "a") as file:
        file["lasym__logical__"][...] = 0
    assert_same(StellaratorShape.from_vmec_file(path), vmec_shape(asymmetric=False))


@pytest.mark.parametrize("file_format", ["NETCDF3_CLASSIC", "NETCDF4"])
def test_vmec_missing_variable(tmp_path, file_format):
    path = tmp_path / "wout.nc"
    write_wout(path, file_format)
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path, "a") as file:
        file.renameVariable("zmns", "other")
    with pytest.raises(ValueError, match="wout.nc: not a wout file of VMEC, it has no zmns"):
        StellaratorShape.from_vmec_file(path)


# Both


@pytest.mark.parametrize("read", [StellaratorShape.from_desc_file, StellaratorShape.from_vmec_file])
def test_not_an_equilibrium_file(tmp_path, read):
    with pytest.raises(FileNotFoundError, match="missing"):
        read(tmp_path / "missing")
    with pytest.raises(OSError):
        read(tmp_path)
    for contents in (b"", b"VMEC VERSION = 9.0", b"\x89HDF\r\n\x1a\n", b"\x89HDF\r\n\x1a\n" + bytes(500), b"CDF\x01"):
        (tmp_path / "other").write_bytes(contents)
        with pytest.raises(ValueError, match="other: "):
            read(tmp_path / "other")
    with pytest.raises(TypeError):
        read(5)
