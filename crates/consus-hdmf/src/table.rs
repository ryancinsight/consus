//! DynamicTable domain model — columns, data variants, table struct.
//!
//! ## Format invariants
//!
//! - All columns in a `DynamicTable` have equal length equal to `id.len()`.
//! - Column names in `colnames` map 1-to-1 to `columns` in order.
//! - A ragged column carries a non-`None` `index` field; its cumulative
//!   index length equals the number of rows.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};

#[cfg(feature = "alloc")]
use aequitas::systems::si::{
    quantities::{ElectricPotential, ElectricalImpedance, Frequency, Length, Time},
    units::{Hertz, Meter, Ohm, Second, Volt},
};
#[cfg(feature = "alloc")]
use core::ops::Deref;

/// Typed payload of a single DynamicTable column.
///
/// Each variant maps to the corresponding HDMF `VectorData` dtype:
///
/// | Variant | HDF5 dtype     |
/// |---------|----------------|
/// | `F64`   | float64        |
/// | `I64`   | int64 (signed) |
/// | `U64`   | uint64         |
/// | `Bool`  | uint8 (0/1)    |
/// | `Str`   | fixed-string   |
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnData {
    /// 64-bit IEEE 754 floating-point values.
    F64(Vec<f64>),
    /// Signed 64-bit integer values.
    I64(Vec<i64>),
    /// Unsigned 64-bit integer values.
    U64(Vec<u64>),
    /// Boolean values stored as 1-byte unsigned integers.
    Bool(Vec<bool>),
    /// Variable-length string values.
    Str(Vec<String>),
}

#[cfg(feature = "alloc")]
impl ColumnData {
    /// Number of elements in this column.
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Str(v) => v.len(),
        }
    }

    /// Returns `true` when this column contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Column name. Not interchangeable with [`ColumnDescription`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnName(String);

#[cfg(feature = "alloc")]
impl ColumnName {
    /// A column name.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Borrow the name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[cfg(feature = "alloc")]
impl PartialEq<&str> for ColumnName {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

#[cfg(feature = "alloc")]
impl AsRef<str> for ColumnName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Human-readable column description. Not interchangeable with [`ColumnName`].
///
/// ```compile_fail
/// use consus_hdmf::{ColumnDescription, ColumnName};
/// let _name: ColumnName = ColumnDescription::new("trial onset (s)");
/// ```
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnDescription(String);

#[cfg(feature = "alloc")]
impl ColumnDescription {
    /// A column description.
    #[must_use]
    pub fn new(description: impl Into<String>) -> Self {
        Self(description.into())
    }

    /// Borrow the description.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[cfg(feature = "alloc")]
impl PartialEq<&str> for ColumnDescription {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

/// Cumulative `VectorIndex` end offsets. Not a column of data `u64`s.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorIndex(Vec<u64>);

#[cfg(feature = "alloc")]
impl VectorIndex {
    /// Cumulative end offsets, one per row.
    #[must_use]
    pub fn new(offsets: impl Into<Vec<u64>>) -> Self {
        Self(offsets.into())
    }

    /// Borrow the offsets.
    #[must_use]
    pub fn as_slice(&self) -> &[u64] {
        &self.0
    }
}

#[cfg(feature = "alloc")]
impl Deref for VectorIndex {
    type Target = [u64];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(feature = "alloc")]
impl From<Vec<u64>> for VectorIndex {
    fn from(offsets: Vec<u64>) -> Self {
        Self(offsets)
    }
}

/// One DynamicTable row identifier. Not a data value.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowId(i64);

#[cfg(feature = "alloc")]
impl RowId {
    /// A row id.
    #[must_use]
    pub const fn new(id: i64) -> Self {
        Self(id)
    }

    /// The identifier.
    #[must_use]
    pub const fn get(self) -> i64 {
        self.0
    }
}

/// Physical unit of a column, mapped onto an aequitas quantity.
///
/// Electrode coordinates in micrometres are still a length.
/// TODO(aequitas#212): affine position versus displacement is not distinct yet.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnUnit {
    /// Seconds.
    Time,
    /// Hertz.
    Frequency,
    /// Metres.
    Length,
    /// Micrometres, stored as an aequitas length.
    Micrometre,
    /// Ohms (`ElectricalImpedance`).
    ElectricalImpedance,
    /// Volts.
    ElectricPotential,
}

#[cfg(feature = "alloc")]
impl ColumnUnit {
    /// Parse an NWB/HDMF unit token or a trailing `(unit)` description.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let token = text.trim();
        let token = token
            .strip_prefix('(')
            .and_then(|rest| rest.strip_suffix(')'))
            .unwrap_or(token)
            .trim();
        match token {
            "s" | "sec" | "second" | "seconds" => Some(Self::Time),
            "Hz" | "hz" | "hertz" => Some(Self::Frequency),
            "m" | "meter" | "metre" | "meters" | "metres" => Some(Self::Length),
            "um" | "µm" | "micrometer" | "micrometre" => Some(Self::Micrometre),
            "ohm" | "ohms" | "Ω" => Some(Self::ElectricalImpedance),
            "V" | "volt" | "volts" => Some(Self::ElectricPotential),
            _ => None,
        }
    }

    /// Unit attribute text PyNWB reads.
    #[must_use]
    pub const fn attribute(self) -> &'static str {
        match self {
            Self::Time => "s",
            Self::Frequency => "Hz",
            Self::Length => "m",
            Self::Micrometre => "um",
            Self::ElectricalImpedance => "ohm",
            Self::ElectricPotential => "V",
        }
    }

    /// Unit named by a trailing `(...)` in a description, if it parses.
    #[must_use]
    pub fn from_description(description: &str) -> Option<Self> {
        let start = description.rfind('(')?;
        let end = description.rfind(')')?;
        (end > start).then(|| Self::parse(&description[start..=end]))?
    }
}

/// A single named column of a [`DynamicTable`].
///
/// Corresponds to an HDMF `VectorData` dataset.  When the column is ragged
/// (variable-length rows), `index` carries the cumulative end indices of each
/// row (a `VectorIndex` in HDMF terms).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct Column {
    /// Column name, matching the dataset name in the HDF5 file.
    pub name: ColumnName,
    /// Human-readable description of the column contents.
    pub description: ColumnDescription,
    /// Column payload.
    pub data: ColumnData,
    /// Cumulative row-end indices for ragged columns (`VectorIndex`).
    ///
    /// `None` for dense (uniform-length) columns.
    pub index: Option<VectorIndex>,
    /// Physical unit, from a `unit` attribute or a trailing `(unit)` description.
    pub unit: Option<ColumnUnit>,
}

#[cfg(feature = "alloc")]
impl Column {
    /// Seconds, when this column's unit is [`ColumnUnit::Time`] and the data are `f64`.
    ///
    /// Each value is `Time::from_unit::<Second>`, so the number in seconds
    /// equals the stored `f64`. NWB `start_time` and `stop_time` are offsets
    /// from the session start, not absolute instants.
    ///
    /// TODO(aequitas#248): those offsets are time points and must become
    /// `horae::time::Instant` once an epoch exists.
    #[must_use]
    pub fn times(&self) -> Option<Vec<Time<f64>>> {
        self.f64_values()
            .filter(|_| self.unit == Some(ColumnUnit::Time))
            .map(|values| {
                values
                    .iter()
                    .copied()
                    .map(Time::from_unit::<Second>)
                    .collect()
            })
    }

    /// Hertz, when this column's unit is [`ColumnUnit::Frequency`].
    #[must_use]
    pub fn frequencies(&self) -> Option<Vec<Frequency<f64>>> {
        self.f64_values()
            .filter(|_| self.unit == Some(ColumnUnit::Frequency))
            .map(|values| {
                values
                    .iter()
                    .copied()
                    .map(Frequency::from_unit::<Hertz>)
                    .collect()
            })
    }

    /// Metres. A micrometre column is converted with the aequitas micrometre scale.
    ///
    /// TODO(aequitas#212): electrode `x`/`y`/`z` are positions, not displacements.
    #[must_use]
    pub fn lengths(&self) -> Option<Vec<Length<f64>>> {
        let values = self.f64_values()?;
        match self.unit {
            Some(ColumnUnit::Length) => Some(
                values
                    .iter()
                    .copied()
                    .map(Length::from_unit::<Meter>)
                    .collect(),
            ),
            Some(ColumnUnit::Micrometre) => Some(
                values
                    .iter()
                    .copied()
                    .map(|value| {
                        Length::from_unit::<
                            aequitas::unit::Prefixed<aequitas::unit::prefixes::Micro, Meter>,
                        >(value)
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Ohms, when this column's unit is electrical impedance.
    #[must_use]
    pub fn impedances(&self) -> Option<Vec<ElectricalImpedance<f64>>> {
        self.f64_values()
            .filter(|_| self.unit == Some(ColumnUnit::ElectricalImpedance))
            .map(|values| {
                values
                    .iter()
                    .copied()
                    .map(ElectricalImpedance::from_unit::<Ohm>)
                    .collect()
            })
    }

    /// Volts, when this column's unit is electric potential.
    #[must_use]
    pub fn potentials(&self) -> Option<Vec<ElectricPotential<f64>>> {
        self.f64_values()
            .filter(|_| self.unit == Some(ColumnUnit::ElectricPotential))
            .map(|values| {
                values
                    .iter()
                    .copied()
                    .map(ElectricPotential::from_unit::<Volt>)
                    .collect()
            })
    }

    fn f64_values(&self) -> Option<&[f64]> {
        match &self.data {
            ColumnData::F64(values) => Some(values.as_slice()),
            _ => None,
        }
    }
}

/// An HDMF DynamicTable read from or ready to be written to an HDF5 file.
///
/// ## Invariants
///
/// - `id.len()` equals the number of rows.
/// - `colnames.len()` equals `columns.len()`.
/// - Each `colnames[i]` equals `columns[i].name`.
/// - Each column's `ColumnData::len()` equals `id.len()`.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct DynamicTable {
    /// Table name (HDF5 group name or, for root tables, a logical name).
    pub name: String,
    /// Human-readable description of the table.
    pub description: String,
    /// Ordered list of column names.  Maps 1-to-1 to `columns`.
    pub colnames: Vec<String>,
    /// Row identifiers (`ElementIdentifiers` in HDMF terms).
    pub id: Vec<RowId>,
    /// Column objects in the same order as `colnames`.
    pub columns: Vec<Column>,
}
