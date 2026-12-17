use alloc::{format, string::String, vec, vec::Vec};

use core::num::NonZeroUsize;

use consus_core::{ByteOrder, Datatype, Result, Shape, StringEncoding};
use consus_hdf5::file::writer::Hdf5FileBuilder;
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

// ---------------------------------------------------------------------------
// Encoding helpers
// ---------------------------------------------------------------------------

/// Encode a fixed-length ASCII string attribute value.
fn fixed_string_bytes(value: &str) -> (Datatype, Vec<u8>) {
    let len = value.len().max(1);
    let dt = Datatype::FixedString {
        length: len,
        encoding: StringEncoding::Ascii,
    };
    let mut raw = value.as_bytes().to_vec();
    raw.resize(len, 0u8);
    (dt, raw)
}

/// Encode a 1-D fixed-string attribute for the `colnames` array.
///
/// Each entry is padded to the maximum column-name length so all elements
/// share a uniform stride.
fn colnames_attr_bytes(colnames: &[String]) -> (Datatype, Shape, Vec<u8>) {
    let max_len = colnames.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
    let dt = Datatype::FixedString {
        length: max_len,
        encoding: StringEncoding::Ascii,
    };
    let shape = Shape::fixed(&[colnames.len()]);
    let mut raw = vec![0u8; colnames.len() * max_len];
    for (i, name) in colnames.iter().enumerate() {
        let src = name.as_bytes();
        let start = i * max_len;
        raw[start..start + src.len().min(max_len)].copy_from_slice(&src[..src.len().min(max_len)]);
    }
    (dt, shape, raw)
}

/// Integer datatype helper (little-endian, signed).
fn int64_le() -> Datatype {
    Datatype::Integer {
        bits: NonZeroUsize::new(64).expect("64 is a non-zero bit width"),
        signed: true,
        byte_order: ByteOrder::LittleEndian,
    }
}

/// Unsigned 64-bit integer datatype helper (little-endian).
fn uint64_le() -> Datatype {
    Datatype::Integer {
        bits: NonZeroUsize::new(64).expect("64 is a non-zero bit width"),
        signed: false,
        byte_order: ByteOrder::LittleEndian,
    }
}

/// Float 64-bit datatype helper (little-endian).
fn float64_le() -> Datatype {
    Datatype::Float {
        bits: NonZeroUsize::new(64).expect("64 is a non-zero bit width"),
        byte_order: ByteOrder::LittleEndian,
    }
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
        let scalar = Shape::scalar();
        let dcpl = DatasetCreationProps::default();

        let n_rows: usize = self
            .columns
            .first()
            .map(|column| column.data.len())
            .unwrap_or(0);

        // --- id dataset (ElementIdentifiers) ---
        let id_dt = int64_le();
        let id_raw: Vec<u8> = (0i64..n_rows as i64)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let id_shape = Shape::fixed(&[n_rows]);
        let id_uuid = make_object_id(0);
        let (id_dt_attr, id_dt_raw) = fixed_string_bytes(TYPE_ELEMENT_IDENTIFIERS);
        let (id_ns_dt, id_ns_raw) = fixed_string_bytes(HDMF_COMMON_NS);
        let (id_oid_dt, id_oid_raw) = fixed_string_bytes(&id_uuid);
        hdf5.add_dataset_with_attributes(
            "id",
            &id_dt,
            &id_shape,
            &id_raw,
            &dcpl,
            &[
                ("data_type", &id_dt_attr, &scalar, &id_dt_raw),
                ("namespace", &id_ns_dt, &scalar, &id_ns_raw),
                ("object_id", &id_oid_dt, &scalar, &id_oid_raw),
            ],
        )?;

        // --- column datasets ---
        let mut col_counter: u32 = 1;
        for column in &self.columns {
            let col_name = &column.name;
            let col_desc = &column.description;
            let col_data = &column.data;
            let col_index = &column.index;
            let col_unit = &column.unit;
            let (dtype, raw_bytes, shape) = encode_column_data(col_data)?;
            let col_uuid = make_object_id(col_counter);
            col_counter += 1;

            let (vd_dt, vd_raw) = fixed_string_bytes(TYPE_VECTOR_DATA);
            let (ns_dt, ns_raw) = fixed_string_bytes(HDMF_COMMON_NS);
            let (desc_dt, desc_raw) = fixed_string_bytes(col_desc.as_str());
            let (unit_dt, unit_raw) = col_unit
                .map(|unit| fixed_string_bytes(unit.attribute()))
                .unzip();
            let (oid_dt, oid_raw) = fixed_string_bytes(&col_uuid);

            let mut attributes = vec![
                ("data_type", &vd_dt, &scalar, vd_raw.as_slice()),
                ("namespace", &ns_dt, &scalar, ns_raw.as_slice()),
                ("description", &desc_dt, &scalar, desc_raw.as_slice()),
                ("object_id", &oid_dt, &scalar, oid_raw.as_slice()),
            ];
            if let (Some(unit_dt), Some(unit_raw)) = (&unit_dt, &unit_raw) {
                attributes.push(("unit", unit_dt, &scalar, unit_raw.as_slice()));
            }
            hdf5.add_dataset_with_attributes(
                col_name.as_str(),
                &dtype,
                &shape,
                &raw_bytes,
                &dcpl,
                &attributes,
            )?;

            // --- VectorIndex (ragged column) ---
            if let Some(index) = col_index {
                let idx_name = format!("{}_index", col_name.as_str());
                let idx_uuid = make_object_id(col_counter);
                col_counter += 1;

                let idx_dt = uint64_le();
                let idx_raw: Vec<u8> = index.iter().flat_map(|v| v.to_le_bytes()).collect();
                let idx_shape = Shape::fixed(&[index.len()]);

                let idx_desc_str = format!("Index for VectorData '{}'", col_name.as_str());
                let (vi_dt, vi_raw) = fixed_string_bytes(TYPE_VECTOR_INDEX);
                let (vi_ns_dt, vi_ns_raw) = fixed_string_bytes(HDMF_COMMON_NS);
                let (vi_desc_dt, vi_desc_raw) = fixed_string_bytes(&idx_desc_str);
                let (vi_oid_dt, vi_oid_raw) = fixed_string_bytes(&idx_uuid);

                hdf5.add_dataset_with_attributes(
                    &idx_name,
                    &idx_dt,
                    &idx_shape,
                    &idx_raw,
                    &dcpl,
                    &[
                        ("data_type", &vi_dt, &scalar, &vi_raw),
                        ("namespace", &vi_ns_dt, &scalar, &vi_ns_raw),
                        ("description", &vi_desc_dt, &scalar, &vi_desc_raw),
                        ("object_id", &vi_oid_dt, &scalar, &vi_oid_raw),
                    ],
                )?;
            }
        }

        // --- root group attributes ---
        let colnames: Vec<String> = self
            .columns
            .iter()
            .map(|column| column.name.as_str().to_owned())
            .collect();
        let table_uuid = make_object_id(col_counter);

        let (dt_dt, dt_raw) = fixed_string_bytes(TYPE_DYNAMIC_TABLE);
        hdf5.add_root_attribute("data_type", &dt_dt, &scalar, &dt_raw)?;

        let (ns_dt, ns_raw) = fixed_string_bytes(HDMF_COMMON_NS);
        hdf5.add_root_attribute("namespace", &ns_dt, &scalar, &ns_raw)?;

        let (desc_dt, desc_raw) = fixed_string_bytes(&self.description);
        hdf5.add_root_attribute("description", &desc_dt, &scalar, &desc_raw)?;

        let (oid_dt, oid_raw) = fixed_string_bytes(&table_uuid);
        hdf5.add_root_attribute("object_id", &oid_dt, &scalar, &oid_raw)?;

        // colnames as 1-D fixed-string array
        if !colnames.is_empty() {
            let (cn_dt, cn_shape, cn_raw) = colnames_attr_bytes(&colnames);
            hdf5.add_root_attribute("colnames", &cn_dt, &cn_shape, &cn_raw)?;
        } else {
            // Empty colnames: write a zero-element FixedString(1) array
            let empty_dt = Datatype::FixedString {
                length: 1,
                encoding: StringEncoding::Ascii,
            };
            let empty_shape = Shape::fixed(&[0]);
            hdf5.add_root_attribute("colnames", &empty_dt, &empty_shape, &[])?;
        }

        hdf5.finish()
    }
}

// ---------------------------------------------------------------------------
// Column encoding
// ---------------------------------------------------------------------------

/// Encode column data into (Datatype, raw_bytes, Shape).
#[cfg(feature = "alloc")]
fn encode_column_data(data: &ColumnData) -> Result<(Datatype, Vec<u8>, Shape)> {
    match data {
        ColumnData::F64(v) => {
            let dtype = float64_le();
            let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            let shape = Shape::fixed(&[v.len()]);
            Ok((dtype, raw, shape))
        }
        ColumnData::I64(v) => {
            let dtype = int64_le();
            let raw: Vec<u8> = v.iter().flat_map(|i| i.to_le_bytes()).collect();
            let shape = Shape::fixed(&[v.len()]);
            Ok((dtype, raw, shape))
        }
        ColumnData::U64(v) => {
            let dtype = uint64_le();
            let raw: Vec<u8> = v.iter().flat_map(|u| u.to_le_bytes()).collect();
            let shape = Shape::fixed(&[v.len()]);
            Ok((dtype, raw, shape))
        }
        ColumnData::Bool(v) => {
            let dtype = Datatype::Boolean;
            let raw: Vec<u8> = v.iter().map(|&b| if b { 1u8 } else { 0u8 }).collect();
            let shape = Shape::fixed(&[v.len()]);
            Ok((dtype, raw, shape))
        }
        ColumnData::Str(v) => {
            let max_len = v.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
            let dtype = Datatype::FixedString {
                length: max_len,
                encoding: StringEncoding::Ascii,
            };
            let mut raw = vec![0u8; v.len() * max_len];
            for (i, s) in v.iter().enumerate() {
                let src = s.as_bytes();
                let n = src.len().min(max_len);
                raw[i * max_len..i * max_len + n].copy_from_slice(&src[..n]);
            }
            let shape = Shape::fixed(&[v.len()]);
            Ok((dtype, raw, shape))
        }
    }
}
