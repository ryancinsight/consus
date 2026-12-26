//! Private write-path helpers for the netCDF-4 HDF5 write path.
//!
//! Defines [`DatasetTarget`], [`encode_cf_attrs`], [`write_dimension_scale`],
//! [`write_variable`], and [`write_child_group_content`].

use alloc::{collections::BTreeMap, string::String, vec, vec::Vec};

use consus_core::{
    AttributeValue, Datatype, NumericElement, ReferenceType, Result, Shape, encode_elements,
};
use consus_hdf5::file::writer::{
    AttributeSpec, DatasetCreationProps, Hdf5FileBuilder, SubGroupBuilder,
};

use crate::conventions::{DIMENSION_SCALE_CLASS, DIMENSION_SCALE_VALUE};
use crate::dimension::NetcdfDimension;
use crate::model::NetcdfGroup;
use crate::variable::NetcdfVariable;

// ---------------------------------------------------------------------------
// DatasetTarget trait
// ---------------------------------------------------------------------------

/// Abstraction over any write target that accepts datasets with attributes.
///
/// Implemented for [`Hdf5FileBuilder`] (root-level) and [`SubGroupBuilder`]
/// (nested-group).  Allows `write_dimension_scale` and `write_variable` to
/// remain generic so one implementation serves every group depth.
///
/// Both impls delegate to the corresponding inherent method; method resolution
/// in Rust prefers inherent over trait methods, so neither impl recurses.
pub(super) trait DatasetTarget {
    fn add_dataset_with_attributes(
        &mut self,
        name: &str,
        dt: &Datatype,
        shape: &Shape,
        raw_data: &[u8],
        dcpl: &DatasetCreationProps,
        attributes: &[(&str, &Datatype, &Shape, &[u8])],
    ) -> Result<u64>;
}

impl DatasetTarget for Hdf5FileBuilder {
    fn add_dataset_with_attributes(
        &mut self,
        name: &str,
        dt: &Datatype,
        shape: &Shape,
        raw_data: &[u8],
        dcpl: &DatasetCreationProps,
        attributes: &[(&str, &Datatype, &Shape, &[u8])],
    ) -> Result<u64> {
        Hdf5FileBuilder::add_dataset_with_attributes(
            self, name, dt, shape, raw_data, dcpl, attributes,
        )
    }
}

impl DatasetTarget for SubGroupBuilder<'_> {
    fn add_dataset_with_attributes(
        &mut self,
        name: &str,
        dt: &Datatype,
        shape: &Shape,
        raw_data: &[u8],
        dcpl: &DatasetCreationProps,
        attributes: &[(&str, &Datatype, &Shape, &[u8])],
    ) -> Result<u64> {
        SubGroupBuilder::add_dataset_with_attributes(
            self, name, dt, shape, raw_data, dcpl, attributes,
        )
    }
}

// ---------------------------------------------------------------------------
// encode_cf_attrs
// ---------------------------------------------------------------------------

/// Encode all supported [`AttributeValue`] variants.
///
/// Supported: `Int`, `Uint`, `Float`, `String`, `IntArray`, `UintArray`,
/// `FloatArray`, `StringArray` (non-empty).  `Bytes` and empty arrays are
/// silently skipped.  System keys `"DIMENSION_LIST"`, `"CLASS"`, `"NAME"`,
/// and `"_Netcdf4Dimid"` are always excluded.
///
/// ## Errors
///
/// `Error::InvalidFormat` for text with a null character.
pub(super) fn encode_cf_attrs(
    attrs: &[(String, AttributeValue)],
) -> Result<Vec<AttributeSpec<'_>>> {
    const SKIP: &[&str] = &["DIMENSION_LIST", "CLASS", "NAME", "_Netcdf4Dimid"];
    let mut result = Vec::new();
    for (name, value) in attrs {
        let name = name.as_str();
        if SKIP.contains(&name) {
            continue;
        }
        result.push(match value {
            AttributeValue::Int(v) => AttributeSpec::number(name, *v),
            AttributeValue::Uint(v) => AttributeSpec::number(name, *v),
            AttributeValue::Float(v) => AttributeSpec::number(name, *v),
            AttributeValue::String(s) => AttributeSpec::text(name, s)?,
            AttributeValue::IntArray(v) if !v.is_empty() => AttributeSpec::numbers(name, v),
            AttributeValue::UintArray(v) if !v.is_empty() => AttributeSpec::numbers(name, v),
            AttributeValue::FloatArray(v) if !v.is_empty() => AttributeSpec::numbers(name, v),
            AttributeValue::StringArray(v) if !v.is_empty() => AttributeSpec::texts(name, v)?,
            // Empty arrays and Bytes: no HDF5 encoding; skip.
            _ => continue,
        });
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// write_dimension_scale
// ---------------------------------------------------------------------------

/// Write one netCDF-4 dimension scale dataset into `writer`.
///
/// Emits attributes `CLASS="DIMENSION_SCALE"`, `NAME={dim.name}`, and
/// `_Netcdf4Dimid={dim_id}`.  Data payload is `[0u32, 1, …, size-1]` LE.
pub(super) fn write_dimension_scale<W: DatasetTarget>(
    writer: &mut W,
    dim: &NetcdfDimension,
    dim_id: u32,
) -> Result<u64> {
    let data_shape = if dim.size > 0 {
        Shape::fixed(&[dim.size])
    } else {
        Shape::scalar()
    };
    let indices: Vec<u32> = (0..dim.size as u32).collect();
    let attributes = [
        AttributeSpec::text(DIMENSION_SCALE_CLASS, DIMENSION_SCALE_VALUE)?,
        AttributeSpec::text("NAME", &dim.name)?,
        AttributeSpec::number("_Netcdf4Dimid", dim_id),
    ];
    writer.add_dataset_with_attributes(
        &dim.name,
        &u32::DATATYPE,
        &data_shape,
        &encode_elements(&indices),
        &DatasetCreationProps::default(),
        &attributes.each_ref().map(AttributeSpec::parts),
    )
}

// ---------------------------------------------------------------------------
// write_variable
// ---------------------------------------------------------------------------

/// Write one netCDF-4 variable dataset into `writer`.
///
/// Writes a zero-filled contiguous dataset with a `DIMENSION_LIST` attribute
/// (one 8-byte LE object reference per axis) and all CF attributes from
/// `var.attributes` via [`encode_cf_attrs`].  Scalar variables (rank 0) carry
/// no `DIMENSION_LIST`.
pub(super) fn write_variable<W: DatasetTarget>(
    writer: &mut W,
    var: &NetcdfVariable,
    dim_addrs: &BTreeMap<String, u64>,
) -> Result<u64> {
    let shape = var.shape.clone().unwrap_or_else(Shape::scalar);
    let raw_data: Vec<u8> = var
        .data
        .clone()
        .unwrap_or_else(|| match var.datatype.element_size() {
            Some(elem_size) => vec![0u8; elem_size * shape.num_elements()],
            None => Vec::new(),
        });

    let dimension_list: Vec<u8> = var
        .dimensions
        .iter()
        .flat_map(|name| {
            let address = dim_addrs.get(name.as_str()).copied().unwrap_or(0);
            address.to_le_bytes()
        })
        .collect();
    let reference = Datatype::Reference(ReferenceType::Object);
    let list_shape = Shape::fixed(&[var.dimensions.len()]);
    let cf_attrs = encode_cf_attrs(&var.attributes)?;

    let mut attr_refs = Vec::new();
    if !var.dimensions.is_empty() {
        attr_refs.push((
            "DIMENSION_LIST",
            &reference,
            &list_shape,
            dimension_list.as_slice(),
        ));
    }
    attr_refs.extend(cf_attrs.iter().map(AttributeSpec::parts));

    writer.add_dataset_with_attributes(
        &var.name,
        &var.datatype,
        &shape,
        &raw_data,
        &DatasetCreationProps::default(),
        &attr_refs,
    )
}

// ---------------------------------------------------------------------------
// write_child_group_content
// ---------------------------------------------------------------------------

/// Write the contents of `group` into the open `sub` write context.
///
/// ## Write order
///
/// 1. Dimension scales (addresses collected into `dim_addrs`).
/// 2. Variables with `DIMENSION_LIST` derived from `dim_addrs`.
/// 3. Child groups (recursive depth-first via [`SubGroupBuilder::begin_sub_group`]).
///
/// Each nested [`SubGroupBuilder`] is consumed by `finish_with_attributes`
/// before the parent builder is used again.
pub(super) fn write_child_group_content(
    sub: &mut SubGroupBuilder<'_>,
    group: &NetcdfGroup,
) -> Result<()> {
    let mut dim_addrs: BTreeMap<String, u64> = BTreeMap::new();
    for (idx, dim) in group.dimensions.iter().enumerate() {
        let addr = write_dimension_scale(sub, dim, idx as u32)?;
        dim_addrs.insert(dim.name.clone(), addr);
    }

    for var in &group.variables {
        write_variable(sub, var, &dim_addrs)?;
    }

    for child_group in &group.groups {
        let mut child_sub = sub.begin_sub_group(&child_group.name);
        write_child_group_content(&mut child_sub, child_group)?;
        let child_attrs = encode_cf_attrs(&child_group.attributes)?;
        let child_attr_refs: Vec<_> = child_attrs.iter().map(AttributeSpec::parts).collect();
        child_sub.finish_with_attributes(&child_attr_refs)?;
    }

    Ok(())
}
