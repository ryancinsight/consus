use alloc::{borrow::Cow, format, string::String, vec, vec::Vec};

use consus_core::{Datatype, NumericElement, Result, Shape, encode_elements};
use consus_hdf5::file::writer::{ArraySpec, AttributeSpec, Hdf5FileBuilder, encode_fixed_strings};
use consus_hdf5::property_list::{DatasetCreationProps, FileCreationProps};

use super::{
    HDMF_COMMON_NS, TYPE_DYNAMIC_TABLE, TYPE_ELEMENT_IDENTIFIERS, TYPE_VECTOR_DATA,
    TYPE_VECTOR_INDEX,
};
use crate::table::{ColumnData, ColumnDescription, ColumnName, ColumnUnit, VectorIndex};

// ---------------------------------------------------------------------------
// UUID generation (deterministic, no external deps)
// ---------------------------------------------------------------------------

/// Generate a UUID-format string deterministic on `counter`.
///
/// Format: `{counter:08x}-0000-4000-8000-{counter:012x}`
fn make_object_id(counter: u32) -> String {
    format!("{:08x}-0000-4000-8000-{:012x}", counter, counter)
}

/// The attributes that identify an HDMF object, in the order of the file.
///
/// `counter` makes the object identifier.
fn object_attributes(
    data_type: &str,
    description: Option<&str>,
    counter: u32,
) -> Result<Vec<AttributeSpec<'static>>> {
    let mut attributes = vec![
        AttributeSpec::text("data_type", data_type)?,
        AttributeSpec::text("namespace", HDMF_COMMON_NS)?,
    ];
    if let Some(description) = description {
        attributes.push(AttributeSpec::text("description", description)?);
    }
    attributes.push(AttributeSpec::text("object_id", &make_object_id(counter))?);
    Ok(attributes)
}

/// Builder for an HDF5 file containing a single HDMF DynamicTable at root.
///
/// Columns are accumulated with [`add_column`][Self::add_column] and
/// [`add_ragged_column`][Self::add_ragged_column].  The table is serialised
/// by calling [`finish`][Self::finish].
///
/// ## Example
///
/// ```no_run
/// use consus_hdmf::{ColumnData, ColumnDescription, ColumnName, ColumnUnit, HdmfFileBuilder};
///
/// let bytes = HdmfFileBuilder::new("trials", "trial metadata")
///     .add_column(
///         ColumnName::new("start_time"),
///         ColumnDescription::new("trial onset (s)"),
///         ColumnData::F64(vec![0.0, 1.0]),
///     )
///     .unit(ColumnUnit::Time)
///     .expect("start_time was just added")
///     .add_column(
///         ColumnName::new("correct"),
///         ColumnDescription::new("whether trial was correct"),
///         ColumnData::Bool(vec![true, false]),
///     )
///     .finish()
///     .unwrap();
/// ```
#[cfg(feature = "alloc")]
pub struct HdmfFileBuilder {
    name: String,
    description: String,
    columns: Vec<PendingColumn>,
}

#[cfg(feature = "alloc")]
struct PendingColumn {
    name: ColumnName,
    description: ColumnDescription,
    data: ColumnData,
    index: Option<VectorIndex>,
    unit: Option<ColumnUnit>,
}

#[cfg(feature = "alloc")]
impl core::fmt::Debug for HdmfFileBuilder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HdmfFileBuilder")
            .field("name", &self.name)
            .field("description", &self.description)
            .field("columns", &self.columns.len())
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl HdmfFileBuilder {
    /// Create a new builder for a DynamicTable with the given `name` and `description`.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            columns: Vec::new(),
        }
    }

    /// Add a dense column.
    ///
    /// Consumes and returns `self` to allow method chaining.
    pub fn add_column(
        mut self,
        name: ColumnName,
        description: ColumnDescription,
        data: ColumnData,
    ) -> Self {
        self.columns.push(PendingColumn {
            name,
            description,
            data,
            index: None,
            unit: None,
        });
        self
    }

    /// Set the unit of the column most recently added.
    ///
    /// The unit is written as an HDF5 `unit` attribute.
    ///
    /// # Errors
    ///
    /// Returns [`consus_core::Error::InvalidFormat`] when no column has been
    /// added yet. The unit is not stored for a later column.
    pub fn unit(mut self, unit: ColumnUnit) -> Result<Self> {
        let Some(column) = self.columns.last_mut() else {
            return Err(consus_core::Error::InvalidFormat {
                message: String::from(
                    "HdmfFileBuilder::unit requires a column; add one before setting its unit",
                ),
            });
        };
        column.unit = Some(unit);
        Ok(self)
    }

    /// Add a ragged (variable-length) column with a cumulative `VectorIndex`.
    ///
    /// `index` must have length equal to the number of rows; each element is
    /// the exclusive end position in `data` for that row.
    pub fn add_ragged_column(
        mut self,
        name: ColumnName,
        description: ColumnDescription,
        data: ColumnData,
        index: VectorIndex,
    ) -> Self {
        self.columns.push(PendingColumn {
            name,
            description,
            data,
            index: Some(index),
            unit: None,
        });
        self
    }

    /// Serialise the DynamicTable into a complete HDF5 byte image.
    ///
    /// ## Errors
    ///
    /// Returns an error if any column data cannot be encoded or if the HDF5
    /// writer encounters a structural error.
    pub fn finish(self) -> Result<Vec<u8>> {
        let mut hdf5 = Hdf5FileBuilder::new(FileCreationProps::default());
        let dcpl = DatasetCreationProps::default();

        // --- id dataset (ElementIdentifiers) ---
        let n_rows = self.columns.first().map_or(0, |column| column.data.len());
        let ids: Vec<i64> = (0..n_rows as i64).collect();
        hdf5.add_array(&ArraySpec {
            attributes: &object_attributes(TYPE_ELEMENT_IDENTIFIERS, None, 0)?,
            ..ArraySpec::new("id", &[n_rows], &ids)
        })?;

        // --- column datasets ---
        let mut col_counter: u32 = 1;
        for column in &self.columns {
            let name = column.name.as_str();
            let description = column.description.as_str();
            let mut attributes =
                object_attributes(TYPE_VECTOR_DATA, Some(description), col_counter)?;
            col_counter += 1;
            if let Some(unit) = &column.unit {
                attributes.push(AttributeSpec::text("unit", unit.attribute())?);
            }
            let attributes: Vec<_> = attributes.iter().map(AttributeSpec::parts).collect();
            let (dtype, raw_bytes, shape) = encode_column_data(&column.data)?;
            hdf5.add_dataset_with_attributes(name, &dtype, &shape, &raw_bytes, &dcpl, &attributes)?;

            // --- VectorIndex (ragged column) ---
            if let Some(index) = &column.index {
                let description = format!("Index for VectorData '{name}'");
                hdf5.add_array(&ArraySpec {
                    attributes: &object_attributes(
                        TYPE_VECTOR_INDEX,
                        Some(&description),
                        col_counter,
                    )?,
                    ..ArraySpec::new(&format!("{name}_index"), &[index.len()], index.as_slice())
                })?;
                col_counter += 1;
            }
        }

        // --- root group attributes ---
        hdf5.add_root_attributes(&object_attributes(
            TYPE_DYNAMIC_TABLE,
            Some(&self.description),
            col_counter,
        )?)?;
        let colnames: Vec<&str> = self
            .columns
            .iter()
            .map(|column| column.name.as_str())
            .collect();
        hdf5.add_root_attributes(&[AttributeSpec::texts("colnames", &colnames)?])?;

        hdf5.finish()
    }
}

// ---------------------------------------------------------------------------
// Column encoding
// ---------------------------------------------------------------------------

/// Encode column data into (Datatype, raw_bytes, Shape).
#[cfg(feature = "alloc")]
fn encode_column_data(data: &ColumnData) -> Result<(Datatype, Cow<'_, [u8]>, Shape)> {
    let shape = Shape::fixed(&[data.len()]);
    let (dtype, raw) = match data {
        ColumnData::F64(v) => (f64::DATATYPE, encode_elements(v)),
        ColumnData::I64(v) => (i64::DATATYPE, encode_elements(v)),
        ColumnData::U64(v) => (u64::DATATYPE, encode_elements(v)),
        ColumnData::Bool(v) => (Datatype::Boolean, v.iter().map(|&b| u8::from(b)).collect()),
        ColumnData::Str(v) => {
            let (dtype, raw) = encode_fixed_strings(v)?;
            (dtype, raw.into())
        }
    };
    Ok((dtype, raw, shape))
}
