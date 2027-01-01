use std::panic::{catch_unwind, AssertUnwindSafe};

use hdf5_pure::{DeflateLevel, FileBuilder};

use super::*;

/// A plasma without stellarator symmetry, in m: the modes and coefficients of R and of Z.
const R_MODES: [[i32; 3]; 5] = [[0, 0, 0], [1, 1, 0], [1, 1, 1], [1, -1, -1], [1, -1, 0]];
const R_LMN: [f64; 5] = [6.0, 1.5, 0.5, 0.5, 0.05];
const Z_MODES: [[i32; 3]; 4] = [[1, -1, 0], [1, -1, 1], [1, 1, -1], [1, 1, 0]];
const Z_LMN: [f64; 4] = [1.5, -0.5, 0.5, 0.1];

fn cm(lengths: &[f64]) -> Vec<f64> {
    lengths.iter().map(|length| length * 100.0).collect()
}

fn desc_expected() -> StellaratorShape {
    StellaratorShape::new(5, R_MODES.to_vec(), cm(&R_LMN), Z_MODES.to_vec(), cm(&Z_LMN)).unwrap()
}

fn message(result: Result<StellaratorShape, Error>) -> String {
    result.unwrap_err().to_string()
}

const EQUILIBRIUM: &str = "desc.equilibrium.equilibrium.Equilibrium";

/// Adds what DESC writes of an equilibrium, as far as its shape goes, to a file or a group.
macro_rules! add_equilibrium {
    ($to:expr, $class:expr, $periods:expr, $scale:expr) => {{
        $to.create_dataset("__class__").with_vlen_strings(&[$class]);
        $to.create_dataset("_NFP").with_data(&[$periods]).with_shape(&[]);
        for (name, modes, lmn) in [("R", &R_MODES[..], &R_LMN[..]), ("Z", &Z_MODES[..], &Z_LMN[..])] {
            let lmn: Vec<f64> = lmn.iter().map(|length| length * $scale).collect();
            $to.create_dataset(&format!("_{name}_lmn")).with_data(&lmn).with_deflate(DeflateLevel::Six);
            let modes: Vec<i64> = modes.iter().flatten().map(|number| i64::from(*number)).collect();
            let mut basis = $to.create_group(&format!("_{name}_basis"));
            let shape = [modes.len() as u64 / 3, 3];
            basis.create_dataset("_modes").with_data(&modes).with_shape(&shape).with_deflate(DeflateLevel::Six);
            $to.add_group(basis.finish());
        }
    }};
}

fn desc_file(class: &str, periods: f64) -> Vec<u8> {
    let mut file = FileBuilder::new();
    add_equilibrium!(file, class, periods, 1.0);
    file.finish().unwrap()
}

/// A family where only the last member has the shape of `desc_expected`.
fn desc_family(members: usize) -> Vec<u8> {
    let mut file = FileBuilder::new();
    file.create_dataset("__class__").with_vlen_strings(&["desc.equilibrium.equilibrium.EquilibriaFamily"]);
    let mut family = file.create_group("_equilibria");
    family.create_dataset("__class__").with_vlen_strings(&["list"]);
    for member in 0..members {
        let mut group = family.create_group(&member.to_string());
        add_equilibrium!(group, EQUILIBRIUM, 5_i64, if member + 1 == members { 1.0 } else { 0.5 });
        family.add_group(group.finish());
    }
    file.add_group(family.finish());
    file.finish().unwrap()
}

#[test]
fn desc_equilibrium() {
    assert_eq!(desc_shape(desc_file(EQUILIBRIUM, 5.0)).unwrap(), desc_expected());
    // As the class was named before version 0.5
    assert_eq!(desc_shape(desc_file("desc.equilibrium.Equilibrium", 5.0)).unwrap(), desc_expected());
}

#[test]
fn desc_uses_the_last_of_a_family() {
    for members in [1, 2, 12] {
        assert_eq!(desc_shape(desc_family(members)).unwrap(), desc_expected(), "{members} members");
    }
    assert_eq!(message(desc_shape(desc_family(0))), "the family of equilibria is empty");
}

#[test]
fn desc_refuses_what_is_not_an_equilibrium() {
    let surface = message(desc_shape(desc_file("desc.geometry.surface.FourierRZToroidalSurface", 5.0)));
    assert!(surface.contains("it holds a desc.geometry.surface.FourierRZToroidalSurface"), "{surface}");
    let mut other = FileBuilder::new();
    other.create_dataset("temperature").with_data(&[1.0, 2.0]);
    let other = message(desc_shape(other.finish().unwrap()));
    assert!(other.contains("it has no _NFP"), "{other}");
    for bytes in [&b""[..], b"CDF\x01", b"# a text file"] {
        assert!(message(desc_shape(bytes.to_vec())).contains("which is an HDF5 file"));
    }
}

#[test]
fn desc_refuses_wrong_field_periods() {
    for (periods, expected) in [(2.5, "whole number"), (f64::NAN, "whole number"), (-1.0, "at least 1"), (0.0, "at least 1")] {
        let error = message(desc_shape(desc_file(EQUILIBRIUM, periods)));
        assert!(error.contains(expected), "{periods}: {error}");
    }
}

/// The type of a variable of a NetCDF file, and its values.
#[derive(Clone)]
enum Values {
    Byte(Vec<i8>),
    Char(&'static str),
    Short(Vec<i16>),
    Int(Vec<i32>),
    Float(Vec<f32>),
    Double(Vec<f64>),
    Int64(Vec<i64>),
}

impl Values {
    fn kind(&self) -> u32 {
        match self {
            Self::Byte(_) => 1,
            Self::Char(_) => 2,
            Self::Short(_) => 3,
            Self::Int(_) => 4,
            Self::Float(_) => 5,
            Self::Double(_) => 6,
            Self::Int64(_) => 10,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Self::Byte(values) => values.iter().flat_map(|value| value.to_be_bytes()).collect(),
            Self::Char(text) => text.as_bytes().to_vec(),
            Self::Short(values) => values.iter().flat_map(|value| value.to_be_bytes()).collect(),
            Self::Int(values) => values.iter().flat_map(|value| value.to_be_bytes()).collect(),
            Self::Float(values) => values.iter().flat_map(|value| value.to_be_bytes()).collect(),
            Self::Double(values) => values.iter().flat_map(|value| value.to_be_bytes()).collect(),
            Self::Int64(values) => values.iter().flat_map(|value| value.to_be_bytes()).collect(),
        }
    }
}

/// A variable by name, the names of its dimensions and its values.
type Variable = (&'static str, Vec<&'static str>, Values);

/// A NetCDF file in format 1, 2 or 5. `unlimited` is the name of the unlimited dimension.
fn netcdf_file(version: u8, sizes: &[(&str, usize)], unlimited: &str, variables: &[Variable]) -> Vec<u8> {
    let count = |number: usize| {
        if version == 5 { (number as u64).to_be_bytes().to_vec() } else { (number as u32).to_be_bytes().to_vec() }
    };
    let offset = |number: usize| {
        if version == 1 { (number as u32).to_be_bytes().to_vec() } else { (number as u64).to_be_bytes().to_vec() }
    };
    let pad = |mut bytes: Vec<u8>| {
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        bytes
    };
    let name = |name: &str| [count(name.len()), pad(name.as_bytes().to_vec())].concat();
    let attributes = [vec![0, 0, 0, 12], count(1), name("units"), vec![0, 0, 0, 2], count(5), pad(b"metre".to_vec())].concat();
    let records = sizes.iter().find(|(size, _)| *size == unlimited).map_or(0, |(_, length)| *length);
    let is_record = |variable: &Variable| variable.1.first() == Some(&unlimited);
    let one_record = variables.iter().filter(|variable| is_record(variable)).count() == 1;
    let header = |begins: &[usize]| {
        let mut bytes = [b"CDF".to_vec(), vec![version], count(records), vec![0, 0, 0, 10], count(sizes.len())].concat();
        for (size, length) in sizes {
            bytes.extend([name(size), count(if *size == unlimited { 0 } else { *length })].concat());
        }
        bytes.extend([attributes.clone(), vec![0, 0, 0, 11], count(variables.len())].concat());
        for (variable, begin) in variables.iter().zip(begins) {
            bytes.extend([name(variable.0), count(variable.1.len())].concat());
            for dimension in &variable.1 {
                bytes.extend(count(sizes.iter().position(|(size, _)| size == dimension).unwrap()));
            }
            let size = variable.2.bytes().len() / if is_record(variable) { records.max(1) } else { 1 };
            bytes.extend([attributes.clone(), variable.2.kind().to_be_bytes().to_vec()].concat());
            bytes.extend([count(size.next_multiple_of(4)), offset(*begin)].concat());
        }
        bytes
    };
    let start = header(&vec![0; variables.len()]).len();
    let (mut begins, mut data) = (vec![0; variables.len()], Vec::new());
    for (index, variable) in variables.iter().enumerate().filter(|(_, variable)| !is_record(variable)) {
        begins[index] = start + data.len();
        data.extend(pad(variable.2.bytes()));
    }
    for record in 0..records {
        for (index, variable) in variables.iter().enumerate().filter(|(_, variable)| is_record(variable)) {
            if record == 0 {
                begins[index] = start + data.len();
            }
            let bytes = variable.2.bytes();
            let part = bytes.chunks(bytes.len() / records).nth(record).unwrap().to_vec();
            data.extend(if one_record { part } else { pad(part) });
        }
    }
    [header(&begins), data].concat()
}

const SURFACES: usize = 6;
const XM: [f64; 3] = [0.0, 1.0, 1.0];
const XN: [f64; 3] = [0.0, 0.0, 5.0];

/// The coefficient of each mode on each surface of a rotating ellipse, in m, in row-major order.
fn table(axis: f64, edge: [f64; 2]) -> Vec<f64> {
    let rho = |surface: usize| (surface as f64 / (SURFACES - 1) as f64).sqrt();
    (0..SURFACES).flat_map(|surface| [axis, edge[0] * rho(surface), edge[1] * rho(surface)]).collect()
}

fn wout() -> Vec<Variable> {
    let table_dimensions = || vec!["radius", "mn_mode"];
    vec![
        ("version_", vec![], Values::Double(vec![9.0])),
        ("input_extension", vec!["text"], Values::Char("abc")),
        ("nfp", vec![], Values::Int(vec![5])),
        ("lasym__logical__", vec![], Values::Int(vec![1])),
        ("xm", vec!["mn_mode"], Values::Double(XM.to_vec())),
        ("xn", vec!["mn_mode"], Values::Double(XN.to_vec())),
        ("rmnc", table_dimensions(), Values::Double(table(6.0, [1.5, 0.5]))),
        ("zmns", table_dimensions(), Values::Double(table(0.0, [1.5, -0.5]))),
        ("rmns", table_dimensions(), Values::Double(table(0.0, [0.05, 0.0]))),
        ("zmnc", table_dimensions(), Values::Double(table(0.2, [0.1, 0.0]))),
    ]
}

const SIZES: [(&str, usize); 3] = [("radius", SURFACES), ("mn_mode", 3), ("text", 3)];

fn replaced(name: &'static str, dimensions: Vec<&'static str>, values: Values) -> Vec<Variable> {
    let new = (name, dimensions, values);
    wout().into_iter().map(|old| if old.0 == name { new.clone() } else { old }).collect()
}

fn without(name: &str) -> Vec<Variable> {
    wout().into_iter().filter(|variable| variable.0 != name).collect()
}

fn read_wout(variables: &[Variable]) -> Result<StellaratorShape, Error> {
    vmec_shape(netcdf_file(2, &SIZES, "", variables))
}

fn vmec_expected(asymmetric: bool) -> StellaratorShape {
    let rows = |values: Vec<f64>| values.chunks(3).map(cm).collect::<Vec<_>>();
    let (rmns, zmnc) = (rows(table(0.0, [0.05, 0.0])), rows(table(0.2, [0.1, 0.0])));
    StellaratorShape::from_vmec(
        5,
        &XM,
        &XN,
        &rows(table(6.0, [1.5, 0.5])),
        &rows(table(0.0, [1.5, -0.5])),
        asymmetric.then_some(&rmns[..]),
        asymmetric.then_some(&zmnc[..]),
    )
    .unwrap()
}

#[test]
fn vmec_classic_formats() {
    for version in [1, 2, 5] {
        for unlimited in ["", "radius", "text"] {
            let bytes = netcdf_file(version, &SIZES, unlimited, &wout());
            assert_eq!(vmec_shape(bytes).unwrap(), vmec_expected(true), "format {version}, unlimited {unlimited:?}");
        }
    }
    let error = message(vmec_shape(b"CDF\x03\0\0\0\0".to_vec()));
    assert!(error.contains("NetCDF format 3 is not supported"), "{error}");
}

#[test]
fn records_are_padded_unless_there_is_only_one_variable() {
    let sizes = [("time", 3), ("odd", 3)];
    let bytes: Variable = ("bytes", vec!["time", "odd"], Values::Byte(vec![1, -2, 3, 4, 5, 6, 7, 8, 9]));
    let shorts: Variable = ("shorts", vec!["time"], Values::Short(vec![10, -20, 30]));
    for version in [1, 2, 5] {
        for variables in [vec![bytes.clone()], vec![shorts.clone()], vec![bytes.clone(), shorts.clone()]] {
            let file = netcdf_file(version, &sizes, "time", &variables);
            let classic = netcdf::Classic::new(&file).unwrap();
            for (name, dimensions, values) in &variables {
                let array = classic.array(name).unwrap().unwrap();
                let expected: Vec<f64> = match values {
                    Values::Byte(values) => values.iter().map(|value| f64::from(*value)).collect(),
                    Values::Short(values) => values.iter().map(|value| f64::from(*value)).collect(),
                    _ => unreachable!(),
                };
                assert_eq!(array.values, expected, "format {version}, {name}");
                assert_eq!(array.dimensions, vec![3; dimensions.len()]);
            }
            assert!(classic.array("other").unwrap().is_none());
        }
    }
}

#[test]
fn records_are_counted_if_the_file_was_still_open() {
    let mut bytes = netcdf_file(1, &SIZES, "radius", &wout());
    bytes[4..8].fill(0xFF);
    assert_eq!(vmec_shape(bytes).unwrap(), vmec_expected(true));
}

#[test]
fn vmec_number_types() {
    let mut variables = replaced("nfp", vec![], Values::Double(vec![5.0]));
    variables[4].2 = Values::Int(vec![0, 1, 1]);
    variables[5].2 = Values::Float(vec![0.0, 0.0, 5.0]);
    variables[3].2 = Values::Byte(vec![1]);
    assert_eq!(read_wout(&variables).unwrap(), vmec_expected(true));
    variables[2].2 = Values::Int64(vec![5]);
    assert_eq!(vmec_shape(netcdf_file(5, &SIZES, "", &variables)).unwrap(), vmec_expected(true));
}

#[test]
fn vmec_stellarator_symmetry() {
    // The terms of an asymmetric equilibrium are not used if the file says that it is symmetric
    let mut symmetric = replaced("lasym__logical__", vec![], Values::Int(vec![0]));
    assert_eq!(read_wout(&symmetric).unwrap(), vmec_expected(false));
    symmetric.retain(|variable| variable.0 != "rmns" && variable.0 != "zmnc");
    assert_eq!(read_wout(&symmetric).unwrap(), vmec_expected(false));
    // Without the flag, they are used if they are there
    assert_eq!(read_wout(&without("lasym__logical__")).unwrap(), vmec_expected(true));
    for name in ["rmns", "zmnc"] {
        assert!(message(read_wout(&without(name))).contains(&format!("it has no {name}")));
    }
}

#[test]
fn vmec_refuses_what_it_cannot_use() {
    for name in ["nfp", "xm", "xn", "rmnc", "zmns"] {
        let error = message(read_wout(&without(name)));
        assert_eq!(error, format!("not a wout file of VMEC, it has no {name}"));
    }
    for (variables, expected) in [
        (replaced("nfp", vec![], Values::Double(vec![4.5])), "nfp must be a whole number"),
        (replaced("nfp", vec![], Values::Int(vec![0])), "nfp must be at least 1"),
        (replaced("nfp", vec!["text"], Values::Int(vec![5, 5, 5])), "nfp must be one number"),
        (replaced("rmnc", vec!["mn_mode"], Values::Double(XM.to_vec())), "rmnc must be a table"),
        (replaced("rmnc", vec!["mn_mode", "radius"], Values::Double(table(6.0, [1.5, 0.5]))), "coefficients"),
        (replaced("zmns", vec!["radius", "mn_mode"], Values::Double(table(f64::NAN, [1.5, 0.5]))), "finite"),
    ] {
        let error = message(read_wout(&variables));
        assert!(error.contains(expected), "{error}");
    }
    for bytes in [&b""[..], b"VMEC VERSION = 8.0", b"CD"] {
        assert!(message(vmec_shape(bytes.to_vec())).contains("not a wout file of VMEC"));
    }
}

/// A damaged file gives an error, or a shape if what is damaged is not needed or is a number.
/// It never panics.
#[test]
fn damaged_files_do_not_panic() {
    let check = |bytes: Vec<u8>, what: String| {
        let is_desc = bytes.starts_with(HDF5_SIGNATURE);
        let read = || if is_desc { desc_shape(bytes) } else { vmec_shape(bytes) };
        assert!(catch_unwind(AssertUnwindSafe(read)).is_ok(), "{what}");
    };
    let files = [
        ("family", desc_family(2)),
        ("format 1", netcdf_file(1, &SIZES, "radius", &wout())),
        ("format 2", netcdf_file(2, &SIZES, "", &wout())),
        ("format 5", netcdf_file(5, &SIZES, "radius", &wout())),
    ];
    let check = &check;
    std::thread::scope(|scope| {
        for (name, file) in &files {
            scope.spawn(move || {
                // About this many of each kind of damage, spread over the file
                let step = file.len() / 400 + 1;
                for length in (0..file.len()).step_by(step) {
                    check(file[..length].to_vec(), format!("{name} cut to {length} bytes"));
                }
                for (count, position) in (0..file.len() - 8).step_by(step).enumerate() {
                    for (width, value) in [(1, [0x00, 0x01, 0x7F, 0xFF][count % 4]), (8, 0xFF)] {
                        let mut bytes = file.clone();
                        bytes[position..position + width].fill(value);
                        check(bytes, format!("{name} with {width} bytes from {position} set to {value}"));
                    }
                }
            });
        }
    });
}

#[test]
fn a_cut_wout_file_is_refused() {
    let file = netcdf_file(2, &SIZES, "", &wout());
    for length in 4..file.len() {
        assert_eq!(message(vmec_shape(file[..length].to_vec())), "the NetCDF file is damaged or not complete");
    }
}

#[test]
fn errors_name_the_file() {
    let missing = StellaratorShape::from_desc_file("no/such/file.h5").unwrap_err();
    assert!(matches!(&missing, FileError::Io(error) if error.kind() == io::ErrorKind::NotFound));
    assert!(missing.to_string().starts_with("no/such/file.h5: "), "{missing}");
    // A file that is there, and is neither
    for shape in [StellaratorShape::from_desc_file("Cargo.toml"), StellaratorShape::from_vmec_file("Cargo.toml")] {
        let error = shape.unwrap_err();
        assert!(matches!(error, FileError::Contents(_)));
        assert!(error.to_string().starts_with("Cargo.toml: not a"), "{error}");
    }
}
