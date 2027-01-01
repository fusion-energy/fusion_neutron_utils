//! Reading the variables of a NetCDF file in one of the classic formats: CDF-1,
//! CDF-2 (64-bit offsets) and CDF-5 (64-bit sizes). The format is described in
//! the NetCDF User's Guide, "File Format Specifications".

use super::Array;
use crate::Error;

/// How a classic file starts, before the number of its format.
pub(super) const SIGNATURE: &[u8] = b"CDF";

/// A classic file with its header read.
pub(super) struct Classic<'a> {
    bytes: &'a [u8],
    variables: Vec<Variable>,
    records: usize,
    /// From one record to the next, in bytes.
    record_size: usize,
}

struct Variable {
    name: String,
    /// For a record variable, without the unlimited dimension.
    dimensions: Vec<usize>,
    is_record: bool,
    kind: Kind,
    begin: usize,
}

#[derive(Clone, Copy)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl Kind {
    fn new(number: u64) -> Result<Self, Error> {
        Ok(match number {
            1 => Self::I8,
            // Characters
            2 | 7 => Self::U8,
            3 => Self::I16,
            4 => Self::I32,
            5 => Self::F32,
            6 => Self::F64,
            8 => Self::U16,
            9 => Self::U32,
            10 => Self::I64,
            11 => Self::U64,
            _ => return Err(damaged()),
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    /// The values are big-endian.
    fn value(self, bytes: &[u8]) -> f64 {
        let bits = bytes.iter().fold(0, |bits: u64, byte| bits << 8 | u64::from(*byte));
        match self {
            Self::I8 => f64::from(bits as i8),
            Self::I16 => f64::from(bits as i16),
            Self::I32 => f64::from(bits as i32),
            Self::I64 => bits as i64 as f64,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 => bits as f64,
            Self::F32 => f64::from(f32::from_bits(bits as u32)),
            Self::F64 => f64::from_bits(bits),
        }
    }
}

fn damaged() -> Error {
    Error::new("the NetCDF file is damaged or not complete")
}

fn product(factors: &[usize]) -> Result<usize, Error> {
    factors.iter().try_fold(1_usize, |product, factor| product.checked_mul(*factor)).ok_or_else(damaged)
}

/// Names and values are padded to a multiple of four bytes.
fn padded(length: usize) -> Result<usize, Error> {
    length.checked_next_multiple_of(4).ok_or_else(damaged)
}

struct Header<'a> {
    bytes: &'a [u8],
    position: usize,
    /// Bytes of a count and of an offset.
    count_size: usize,
    offset_size: usize,
}

impl<'a> Header<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], Error> {
        let end = self.position.checked_add(length).ok_or_else(damaged)?;
        let taken = self.bytes.get(self.position..end).ok_or_else(damaged)?;
        self.position = end;
        Ok(taken)
    }

    fn number(&mut self, size: usize) -> Result<u64, Error> {
        Ok(self.take(size)?.iter().fold(0, |number, byte| number << 8 | u64::from(*byte)))
    }

    fn count(&mut self) -> Result<usize, Error> {
        usize::try_from(self.number(self.count_size)?).map_err(|_| damaged())
    }

    fn name(&mut self) -> Result<String, Error> {
        let length = self.count()?;
        let name = self.take(padded(length)?)?;
        Ok(String::from_utf8_lossy(&name[..length]).into_owned())
    }

    /// Reads a list of dimensions, attributes or variables. Its tag is zero if it is empty.
    fn list<T>(&mut self, tag: u64, item: impl Fn(&mut Self) -> Result<T, Error>) -> Result<Vec<T>, Error> {
        let found = self.number(4)?;
        let count = self.count()?;
        if found != tag && (found, count) != (0, 0) {
            return Err(damaged());
        }
        // Not allocated from the count, which may be wrong
        let mut items = Vec::new();
        for _ in 0..count {
            items.push(item(self)?);
        }
        Ok(items)
    }

    fn skip_attributes(&mut self) -> Result<(), Error> {
        self.list(12, |header| {
            header.name()?;
            let kind = Kind::new(header.number(4)?)?;
            let length = product(&[header.count()?, kind.size()])?;
            header.take(padded(length)?).map(|_| ())
        })
        .map(|_| ())
    }
}

impl<'a> Classic<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Result<Self, Error> {
        let (count_size, offset_size) = match bytes.get(SIGNATURE.len()) {
            Some(1) => (4, 4),
            Some(2) => (4, 8),
            Some(5) => (8, 8),
            Some(version) => return Err(Error::new(format!("NetCDF format {version} is not supported"))),
            None => return Err(damaged()),
        };
        let mut header = Header { bytes, position: SIGNATURE.len() + 1, count_size, offset_size };
        let records = header.number(count_size)?;
        let dimensions = header.list(10, |header| {
            header.name()?;
            header.count()
        })?;
        header.skip_attributes()?;
        let variables = header.list(11, |header| {
            let name = header.name()?;
            let mut lengths = Vec::new();
            for _ in 0..header.count()? {
                lengths.push(*dimensions.get(header.count()?).ok_or_else(damaged)?);
            }
            header.skip_attributes()?;
            let kind = Kind::new(header.number(4)?)?;
            // The size in the file is redundant, and too small to hold that of a large variable
            header.count()?;
            let begin = usize::try_from(header.number(header.offset_size)?).map_err(|_| damaged())?;
            // The unlimited dimension has length 0, and is always the first
            let is_record = lengths.first() == Some(&0);
            if is_record {
                lengths.remove(0);
            }
            Ok(Variable { name, dimensions: lengths, is_record, kind, begin })
        })?;
        let mut sizes = Vec::new();
        for variable in variables.iter().filter(|variable| variable.is_record) {
            sizes.push(variable.size()?);
        }
        let record_size = match sizes[..] {
            // The only one is not padded
            [size] => size,
            _ => sizes.iter().try_fold(0_usize, |sum, size| sum.checked_add(padded(*size).ok()?)).ok_or_else(damaged)?,
        };
        let unknown = if count_size == 4 { u64::from(u32::MAX) } else { u64::MAX };
        let records = if records == unknown {
            // The file was still open when it was copied, so as many as there are
            let begin = variables.iter().filter(|variable| variable.is_record).map(|variable| variable.begin).min();
            bytes.len().saturating_sub(begin.unwrap_or(bytes.len())).checked_div(record_size).unwrap_or(0)
        } else {
            usize::try_from(records).map_err(|_| damaged())?
        };
        Ok(Self { bytes, variables, records, record_size })
    }

    /// The numbers of a variable, or `None` if there is no variable of that name.
    pub(super) fn array(&self, name: &str) -> Result<Option<Array>, Error> {
        let Some(variable) = self.variables.iter().find(|variable| variable.name == name) else { return Ok(None) };
        let size = variable.size()?;
        let values = |begin: usize| {
            let bytes = begin.checked_add(size).and_then(|end| self.bytes.get(begin..end)).ok_or_else(damaged)?;
            Ok(bytes.chunks_exact(variable.kind.size()).map(|bytes| variable.kind.value(bytes)))
        };
        let mut dimensions = variable.dimensions.clone();
        if !variable.is_record {
            return Ok(Some(Array { dimensions, values: values(variable.begin)?.collect() }));
        }
        let mut all = Vec::new();
        // An empty record takes no bytes, so their number could not be checked
        for record in 0..if size == 0 { 0 } else { self.records } {
            let offset = record.checked_mul(self.record_size).and_then(|offset| offset.checked_add(variable.begin));
            all.extend(values(offset.ok_or_else(damaged)?)?);
        }
        dimensions.insert(0, self.records);
        Ok(Some(Array { dimensions, values: all }))
    }
}

impl Variable {
    /// Bytes of the variable, or of one record of it, without the padding.
    fn size(&self) -> Result<usize, Error> {
        product(&[product(&self.dimensions)?, self.kind.size()])
    }
}
