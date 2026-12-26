#[cfg(feature = "alloc")]
use alloc::string::String;
#[cfg(feature = "alloc")]
use consus_core::{Datatype, Result, Shape, StringEncoding};
use consus_hdf5::file::writer::Hdf5FileBuilder;
#[cfg(feature = "alloc")]
use consus_hdf5::file::writer::{
    encode_fixed_strings, ArraySpec, AttributeSpec, ChildDatasetSpec, ChildGroupSpec,
    DatasetCreationProps, FileCreationProps, SubGroupBuilder,
};

#[cfg(feature = "alloc")]
use crate::metadata::NwbSubjectMetadata;
#[cfg(feature = "alloc")]
use crate::model::TimeSeries;

/// Attribute that names the type of an object.
#[cfg(feature = "alloc")]
const NEURODATA_TYPE_DEF: &str = "neurodata_type_def";

/// The attributes of a column of a table.
#[cfg(feature = "alloc")]
fn column_attributes(kind: &str, description: &str) -> Result<[AttributeSpec<'static>; 2]> {
    Ok([
        AttributeSpec::text(NEURODATA_TYPE_DEF, kind)?,
        AttributeSpec::text("description", description)?,
    ])
}

/// Finish a group with its type as the only attribute.
#[cfg(feature = "alloc")]
fn finish_typed(group: SubGroupBuilder<'_>, kind: &str) -> Result<()> {
    group.finish_with_attributes(&[AttributeSpec::text(NEURODATA_TYPE_DEF, kind)?.parts()])
}

/// Builder for constructing NWB 2.x files.
pub struct NwbFileBuilder {
    hdf5: Hdf5FileBuilder,
}

impl core::fmt::Debug for NwbFileBuilder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NwbFileBuilder").finish_non_exhaustive()
    }
}

#[cfg(feature = "alloc")]
impl NwbFileBuilder {
    pub fn new(
        nwb_version: &str,
        identifier: impl Into<String>,
        session_description: impl Into<String>,
        session_start_time: impl Into<String>,
    ) -> Result<Self> {
        let identifier = identifier.into();
        let session_description = session_description.into();
        let session_start_time = session_start_time.into();

        if identifier.is_empty() {
            return Err(consus_core::Error::InvalidFormat {
                message: String::from("NWB: identifier must be non-empty"),
            });
        }
        if session_description.is_empty() {
            return Err(consus_core::Error::InvalidFormat {
                message: String::from("NWB: session_description must be non-empty"),
            });
        }

        let mut hdf5 = Hdf5FileBuilder::new(FileCreationProps::default());

        // Scalar fixed-string attributes: identity, version, session metadata,
        // and reference time.  NWB 2.x §4.1 requires timestamps_reference_time;
        // for new files with no explicit reference epoch it defaults to
        // session_start_time per NWB convention.
        //
        // file_create_date: NWB 2.x §4.1 specifies a list of ISO 8601
        // timestamps recording when the file was created or appended to.
        // Encoded as a 1-D FixedString array of length 1 so it decodes as
        // AttributeValue::StringArray — the representation expected by
        // HDMF-compliant readers.
        hdf5.add_root_attributes(&[
            AttributeSpec::text(NEURODATA_TYPE_DEF, "NWBFile")?,
            AttributeSpec::text("nwb_version", nwb_version)?,
            AttributeSpec::text("identifier", &identifier)?,
            AttributeSpec::text("session_description", &session_description)?,
            AttributeSpec::text("session_start_time", &session_start_time)?,
            AttributeSpec::text("timestamps_reference_time", &session_start_time)?,
            AttributeSpec::texts("file_create_date", &[&session_start_time])?,
        ])?;

        Ok(Self { hdf5 })
    }

    pub fn write_time_series(&mut self, ts: &TimeSeries) -> Result<()> {
        ts.validate()?;
        crate::validation::validate_time_series_for_write(ts)?;

        let mut group = self.hdf5.begin_group(ts.name());
        group.add_array(&ArraySpec::new("data", &[ts.len()], ts.data()))?;
        if let Some(timestamps) = ts.timestamps_seconds() {
            group.add_array(&ArraySpec::new(
                "timestamps",
                &[timestamps.len()],
                &timestamps,
            ))?;
        } else {
            let starting_time = ts.starting_time_seconds().unwrap_or(0.0);
            let rate = ts
                .rate_hertz()
                .expect("validate_time_series_for_write guarantees rate is Some");
            group.add_array(&ArraySpec {
                attributes: &[AttributeSpec::number("rate", rate)],
                ..ArraySpec::new("starting_time", &[], &[starting_time])
            })?;
        }
        finish_typed(group, "TimeSeries")
    }

    pub fn write_units(&mut self, spike_times: &[f64]) -> Result<()> {
        let mut group = self.hdf5.begin_group("Units");
        group.add_array(&ArraySpec {
            attributes: &column_attributes("VectorData", "spike times")?,
            ..ArraySpec::new("spike_times", &[spike_times.len()], spike_times)
        })?;
        finish_typed(group, "Units")
    }

    pub fn write_units_table(&mut self, units: &crate::model::units::UnitsTable) -> Result<()> {
        let flat_times = units.flat_spike_times();
        let cumulative_index = units.cumulative_index();

        let mut group = self.hdf5.begin_group("Units");
        group.add_array(&ArraySpec {
            attributes: &column_attributes("VectorData", "spike times")?,
            ..ArraySpec::new("spike_times", &[flat_times.len()], &flat_times)
        })?;
        group.add_array(&ArraySpec {
            attributes: &column_attributes("VectorIndex", "spike times index")?,
            ..ArraySpec::new(
                "spike_times_index",
                &[cumulative_index.len()],
                &cumulative_index,
            )
        })?;
        if let Some(ids) = units.ids() {
            group.add_array(&ArraySpec::new("id", &[ids.len()], ids))?;
        }
        finish_typed(group, "Units")
    }

    pub fn write_electrode_table(
        &mut self,
        table: &crate::model::electrode::ElectrodeTable,
    ) -> Result<()> {
        let ids: alloc::vec::Vec<u64> = table.id_column().collect();
        let locations: alloc::vec::Vec<&str> = table.location_column().collect();
        let group_names: alloc::vec::Vec<&str> = table.group_name_column().collect();

        let mut group = self.hdf5.begin_group("electrodes");
        group.add_array(&ArraySpec::new("id", &[ids.len()], &ids))?;
        for (name, column) in [("location", &locations), ("group_name", &group_names)] {
            let (datatype, raw) = encode_fixed_strings(column)?;
            group.add_dataset_with_attributes(
                name,
                &datatype,
                &Shape::fixed(&[column.len()]),
                &raw,
                &DatasetCreationProps::default(),
                &[],
            )?;
        }
        let attributes = [
            AttributeSpec::text(NEURODATA_TYPE_DEF, "DynamicTable")?,
            AttributeSpec::text("description", "Electrode metadata")?,
            AttributeSpec::text("colnames", "location,group_name")?,
        ];
        group.finish_with_attributes(&attributes.each_ref().map(AttributeSpec::parts))
    }

    /// Write NWB namespace specifications to `/specifications/{ns}/{ver}/namespace`.
    ///
    /// Each [`crate::namespace::NwbNamespaceSpec`] is serialized to the
    /// canonical flat-key YAML format via
    /// [`crate::namespace::format_nwb_spec_yaml`] and stored as a scalar
    /// `FixedString` dataset at the path
    /// `/specifications/{name}/{version}/namespace`.
    ///
    /// All specs are written in a single `/specifications/` group call.
    /// This method must not be called more than once per builder instance.
    ///
    /// ## Errors
    ///
    /// Returns an HDF5 encoding error if any datatype cannot be encoded.
    pub fn write_namespace_specs(
        &mut self,
        specs: &[crate::namespace::NwbNamespaceSpec],
    ) -> Result<()> {
        if specs.is_empty() {
            return Ok(());
        }

        let scalar = Shape::scalar();

        // Step 1: build all YAML texts and their FixedString datatypes (owned).
        let yaml_texts: alloc::vec::Vec<String> = specs
            .iter()
            .map(|s| crate::namespace::format_nwb_spec_yaml(core::slice::from_ref(s)))
            .collect();

        let yaml_dts: alloc::vec::Vec<Datatype> = yaml_texts
            .iter()
            .map(|t| Datatype::FixedString {
                length: t.len().max(1),
                encoding: StringEncoding::Utf8,
            })
            .collect();

        let yaml_raws: alloc::vec::Vec<alloc::vec::Vec<u8>> =
            yaml_texts.iter().map(|t| t.as_bytes().to_vec()).collect();

        // Step 2: build ChildDatasetSpec for each spec's "namespace" dataset.
        let ns_dataset_specs: alloc::vec::Vec<ChildDatasetSpec<'_>> = (0..specs.len())
            .map(|i| ChildDatasetSpec {
                name: "namespace",
                datatype: &yaml_dts[i],
                shape: &scalar,
                raw_data: &yaml_raws[i],
                dcpl: DatasetCreationProps::default(),
                attributes: &[],
            })
            .collect();

        // Step 3: build version-level ChildGroupSpec for each spec.
        let version_group_specs: alloc::vec::Vec<ChildGroupSpec<'_>> = (0..specs.len())
            .map(|i| ChildGroupSpec {
                name: specs[i].version.as_str(),
                attributes: &[],
                datasets: core::slice::from_ref(&ns_dataset_specs[i]),
                sub_groups: &[],
            })
            .collect();

        // Step 4: build namespace-level ChildGroupSpec for each spec.
        let ns_group_specs: alloc::vec::Vec<ChildGroupSpec<'_>> = (0..specs.len())
            .map(|i| ChildGroupSpec {
                name: specs[i].name.as_str(),
                attributes: &[],
                datasets: &[],
                sub_groups: core::slice::from_ref(&version_group_specs[i]),
            })
            .collect();

        // Step 5: write /specifications/ root group containing all namespace groups.
        self.hdf5
            .add_group_with_children("specifications", &[], &[], &ns_group_specs)?;

        Ok(())
    }

    pub fn write_subject(&mut self, subject: &NwbSubjectMetadata) -> Result<()> {
        let mut attributes = alloc::vec![AttributeSpec::text(NEURODATA_TYPE_DEF, "Subject")?];
        for (name, value) in [
            ("subject_id", subject.subject_id()),
            ("species", subject.species()),
            ("sex", subject.sex()),
            ("age", subject.age()),
            ("description", subject.description()),
        ] {
            if let Some(value) = value {
                attributes.push(AttributeSpec::text(name, value)?);
            }
        }
        let attr_refs: alloc::vec::Vec<_> = attributes.iter().map(AttributeSpec::parts).collect();

        let subject_spec = ChildGroupSpec {
            name: "subject",
            attributes: &attr_refs,
            datasets: &[],
            sub_groups: &[],
        };

        self.hdf5
            .add_group_with_children("general", &[], &[], &[subject_spec])?;

        Ok(())
    }

    /// Create an empty HDF5 group at `path` with no attributes or datasets.
    ///
    /// Use this to satisfy NWB 2.x required group structure when no content
    /// is written to a mandatory group (`acquisition`, `analysis`, `processing`,
    /// `stimulus`, `general`).
    ///
    /// ## Errors
    ///
    /// Propagates HDF5 format errors from the underlying group writer.
    pub fn write_empty_group(&mut self, path: &str) -> Result<&mut Self> {
        self.hdf5.add_group_with_attributes(path, &[], &[])?;
        Ok(self)
    }

    pub fn finish(self) -> Result<alloc::vec::Vec<u8>> {
        self.hdf5.finish()
    }
}
