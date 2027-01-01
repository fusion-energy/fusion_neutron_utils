//! Reading the shape of a stellarator plasma from the output files of the DESC,
//! VMEC and VMEC++ equilibrium codes, none of which is needed.

mod netcdf;
#[cfg(test)]
mod tests;

use std::fmt;
use std::io;
use std::path::Path;

use hdf5_pure::{File, Group};

use crate::{Error, StellaratorShape};

/// The files have lengths in m, and a shape has them in cm.
const M_TO_CM: f64 = 100.0;
/// How an HDF5 file starts.
const HDF5_SIGNATURE: &[u8] = b"\x89HDF\r\n\x1a\n";

/// Why a shape could not be read from a file. Its `Display` names the file.
#[derive(Debug)]
pub enum FileError {
    /// The file could not be read.
    Io(io::Error),
    /// The file does not hold a shape that can be used.
    Contents(Error),
}

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(f),
            Self::Contents(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for FileError {}

impl StellaratorShape {
    /// The shape in an output file of DESC (HDF5), which already is a
    /// Fourier-Zernike series. The file has one equilibrium, or the family that
    /// DESC solved on the way to the last one, which is used.
    pub fn from_desc_file(path: impl AsRef<Path>) -> Result<Self, FileError> {
        from_file(path.as_ref(), desc_shape)
    }

    /// The shape in a `wout` file of VMEC or VMEC++, in any NetCDF format, fitted
    /// by [`StellaratorShape::from_vmec`] to its flux surfaces.
    pub fn from_vmec_file(path: impl AsRef<Path>) -> Result<Self, FileError> {
        from_file(path.as_ref(), vmec_shape)
    }
}

fn from_file(
    path: &Path,
    shape: impl Fn(Vec<u8>) -> Result<StellaratorShape, Error>,
) -> Result<StellaratorShape, FileError> {
    let bytes = std::fs::read(path)
        .map_err(|error| FileError::Io(io::Error::new(error.kind(), format!("{}: {error}", path.display()))))?;
    shape(bytes).map_err(|error| FileError::Contents(Error::new(format!("{}: {error}", path.display()))))
}

/// The numbers of a variable in row-major order, and its dimensions.
struct Array {
    dimensions: Vec<usize>,
    values: Vec<f64>,
}

impl Array {
    fn scalar(&self, name: &str) -> Result<f64, Error> {
        match self.values[..] {
            [value] => Ok(value),
            _ => Err(Error::new(format!("{name} must be one number (it has {})", self.values.len()))),
        }
    }

    fn rows(&self, name: &str, unit: f64) -> Result<Vec<Vec<f64>>, Error> {
        match self.dimensions[..] {
            [_, columns] if columns > 0 => {
                Ok(self.values.chunks(columns).map(|row| row.iter().map(|value| value * unit).collect()).collect())
            }
            _ => Err(Error::new(format!("{name} must be a table (its dimensions are {:?})", self.dimensions))),
        }
    }
}

/// A count that a file may hold as a floating-point number.
fn whole_number(name: &str, value: f64) -> Result<i32, Error> {
    if value.fract() == 0.0 && value.abs() <= f64::from(i32::MAX) {
        Ok(value as i32)
    } else {
        Err(Error::new(format!("{name} must be a whole number (got {value})")))
    }
}

fn field_periods(name: &str, value: f64) -> Result<u32, Error> {
    match u32::try_from(whole_number(name, value)?) {
        Ok(periods) if periods > 0 => Ok(periods),
        _ => Err(Error::new(format!("{name} must be at least 1 (got {value})"))),
    }
}

fn open_hdf5(bytes: Vec<u8>) -> Result<File, Error> {
    File::from_bytes(bytes).map_err(|error| Error::new(format!("the HDF5 file cannot be read: {error}")))
}

/// A dataset of numbers, or `None` if the group has no dataset of that name.
fn hdf5_array(group: &Group, name: &str) -> Result<Option<Array>, Error> {
    let unreadable = |error: hdf5_pure::Error| Error::new(format!("{name} cannot be read: {error}"));
    if !group.datasets().map_err(unreadable)?.iter().any(|dataset| dataset == name) {
        return Ok(None);
    }
    let dataset = group.dataset(name).map_err(unreadable)?;
    let dimensions = dataset.shape().map_err(unreadable)?.into_iter().map(|length| length as usize).collect();
    Ok(Some(Array { dimensions, values: dataset.read::<f64>().map_err(unreadable)? }))
}

fn desc_shape(bytes: Vec<u8>) -> Result<StellaratorShape, Error> {
    if !bytes.starts_with(HDF5_SIGNATURE) {
        return Err(Error::new("not an output file of DESC, which is an HDF5 file"));
    }
    let file = open_hdf5(bytes)?;
    let unreadable = |error: hdf5_pure::Error| Error::new(format!("the HDF5 file cannot be read: {error}"));
    let root = file.root();
    let equilibrium = if root.groups().map_err(unreadable)?.iter().any(|group| group == "_equilibria") {
        let family = root.group("_equilibria").map_err(unreadable)?;
        // Named by their place in the family, so 10 comes after 9.
        let last = family.groups().map_err(unreadable)?.iter().filter_map(|name| name.parse::<u32>().ok()).max();
        let last = last.ok_or(Error::new("the family of equilibria is empty"))?;
        family.group(&last.to_string()).map_err(unreadable)?
    } else {
        root
    };
    // Surfaces have R_lmn too, and coils and others do not.
    if let Some(class) = desc_class(&equilibrium) {
        if !class.rsplit('.').next().is_some_and(|name| name.contains("Equilibrium")) {
            return Err(Error::new(format!("it holds a {class}, and only an equilibrium of DESC has a plasma shape")));
        }
    }
    let member = |name: &str| {
        let (group, dataset) = match name.split_once('/') {
            Some((group, dataset)) => (equilibrium.group(group).ok(), dataset),
            None => (Some(equilibrium.clone()), name),
        };
        let array = group.map(|group| hdf5_array(&group, dataset)).transpose()?.flatten();
        array.ok_or_else(|| Error::new(format!("not an output file of DESC, it has no {name}")))
    };
    let series = |basis: &str, coefficients: &str| -> Result<(Vec<[i32; 3]>, Vec<f64>), Error> {
        let modes = member(basis)?
            .rows(basis, 1.0)?
            .into_iter()
            .map(|row| match row[..] {
                [l, m, n] => Ok([whole_number(basis, l)?, whole_number(basis, m)?, whole_number(basis, n)?]),
                _ => Err(Error::new(format!("{basis} must have l, m and n in each row (it has {})", row.len()))),
            })
            .collect::<Result<_, _>>()?;
        Ok((modes, member(coefficients)?.values.iter().map(|value| value * M_TO_CM).collect()))
    };
    let periods = field_periods("_NFP", member("_NFP")?.scalar("_NFP")?)?;
    let (r_modes, r_lmn) = series("_R_basis/_modes", "_R_lmn")?;
    let (z_modes, z_lmn) = series("_Z_basis/_modes", "_Z_lmn")?;
    StellaratorShape::new(periods, r_modes, r_lmn, z_modes, z_lmn)
}

/// The Python class that DESC saved a group from.
fn desc_class(group: &Group) -> Option<String> {
    group.dataset("__class__").ok()?.read_string().ok()?.into_iter().next()
}

fn vmec_shape(bytes: Vec<u8>) -> Result<StellaratorShape, Error> {
    // NetCDF 4 is HDF5, and the formats before it are not.
    if bytes.starts_with(HDF5_SIGNATURE) {
        let root = open_hdf5(bytes)?.root();
        vmec_shape_from(|name| hdf5_array(&root, name))
    } else if bytes.starts_with(netcdf::SIGNATURE) {
        let file = netcdf::Classic::new(&bytes)?;
        vmec_shape_from(|name| file.array(name))
    } else {
        Err(Error::new("not a wout file of VMEC in a NetCDF format"))
    }
}

fn vmec_shape_from(array: impl Fn(&str) -> Result<Option<Array>, Error>) -> Result<StellaratorShape, Error> {
    let required = |name: &str| {
        array(name)?.ok_or_else(|| Error::new(format!("not a wout file of VMEC, it has no {name}")))
    };
    let periods = field_periods("nfp", required("nfp")?.scalar("nfp")?)?;
    let (xm, xn) = (required("xm")?.values, required("xn")?.values);
    let rmnc = required("rmnc")?.rows("rmnc", M_TO_CM)?;
    let zmns = required("zmns")?.rows("zmns", M_TO_CM)?;
    // The other terms are only for an equilibrium without stellarator symmetry.
    let asymmetric = match array("lasym__logical__")? {
        Some(flag) => flag.scalar("lasym__logical__")? != 0.0,
        None => array("rmns")?.is_some() && array("zmnc")?.is_some(),
    };
    let (rmns, zmnc) = if asymmetric {
        (Some(required("rmns")?.rows("rmns", M_TO_CM)?), Some(required("zmnc")?.rows("zmnc", M_TO_CM)?))
    } else {
        (None, None)
    };
    StellaratorShape::from_vmec(periods, &xm, &xn, &rmnc, &zmns, rmns.as_deref(), zmnc.as_deref())
}
