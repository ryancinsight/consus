//! Filter list ordering and the v1 filter-pipeline message encoder.

#[cfg(feature = "alloc")]
use super::DatasetCreationProps;
#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};
#[cfg(feature = "alloc")]
use byteorder::{ByteOrder, LittleEndian};
#[cfg(feature = "alloc")]
use consus_core::{Compression, Error, Result};

#[cfg(feature = "alloc")]
pub(crate) fn dataset_filter_ids(props: &DatasetCreationProps) -> Vec<u16> {
    if props.filters.is_empty() && matches!(props.compression, Compression::None) {
        return Vec::new();
    }
    let mut integrity_filters = Vec::new();
    let mut transform_filters = Vec::new();
    let mut compression_filters = Vec::new();

    match props.compression {
        Compression::None => {}
        Compression::Deflate { .. } => compression_filters.push(1),
        Compression::Zstd { .. } => compression_filters.push(32015),
        Compression::Lz4 => compression_filters.push(32004),
        Compression::Gzip { .. } => compression_filters.push(1),
    }

    for &filter_id in &props.filters {
        if filter_id == 3 {
            if !integrity_filters.contains(&filter_id) {
                integrity_filters.push(filter_id);
            }
        } else if filter_id == 1 || filter_id == 32015 || filter_id == 32004 {
            if !compression_filters.contains(&filter_id) {
                compression_filters.push(filter_id);
            }
        } else if !transform_filters.contains(&filter_id) {
            transform_filters.push(filter_id);
        }
    }

    integrity_filters
        .into_iter()
        .chain(transform_filters)
        .chain(compression_filters)
        .collect()
}

#[cfg(feature = "alloc")]
pub(crate) fn encode_filter_pipeline(
    filter_ids: &[u16],
    compression: &Compression,
    element_size: usize,
) -> Result<Vec<u8>> {
    // Retain version 1 for readers predating the compact v2 pipeline. Version 2
    // has no name length for filter IDs below 256. An encoder that writes one
    // moves every later field, and libhdf5 then finds a wrong number of
    // parameters.
    // Version 1 layout (HDF5 spec §IV.A.2.j):
    //   Header (8 bytes): version(1)=1, nfilters(1)=N, reserved(6)=0
    //   Per-filter entry (each padded to 8-byte boundary):
    //     filter_id (2), name_len (2, includes null), flags (2), nclient (2)
    //     name (padded to 8-byte boundary, null-terminated)
    //     client_data (4 * nclient bytes)
    //     padding to 8-byte boundary

    let mut buf = vec![
        1u8,                    // version = 1
        filter_ids.len() as u8, // nfilters
        0,
        0,
        0,
        0,
        0,
        0, // 6 reserved bytes
    ];

    for &filter_id in filter_ids {
        let (name, client_data_owned, flags): (&[u8], alloc::vec::Vec<u32>, u16) = match filter_id {
            1 => {
                // Deflate filter: name="deflate\0" (8 bytes), flags=H5Z_FLAG_OPTIONAL(1),
                // one client data element = compression level.
                let level = match compression {
                    Compression::Deflate { level } | Compression::Gzip { level } => {
                        if *level > 9 {
                            return Err(Error::InvalidFormat {
                                message: "DEFLATE level must be in 0..=9".into(),
                            });
                        }
                        *level
                    }
                    _ => 6u32,
                };
                (b"deflate\0", alloc::vec![level], 1u16)
            }
            2 => {
                // Shuffle filter: the one parameter is the element width, and
                // libhdf5 rejects a chunk of a pipeline without it.
                let width = u32::try_from(element_size).map_err(|_| Error::Overflow)?;
                (b"shuffle\0", alloc::vec![width], 1u16)
            }
            32015 => {
                // The parameter is the level, which the plugin of the filter takes as
                // a signed number.
                let level = match compression {
                    Compression::Zstd { level } => alloc::vec![level.cast_unsigned()],
                    _ => alloc::vec::Vec::new(),
                };
                (b"", level, 0u16)
            }
            _ => (b"", alloc::vec::Vec::new(), 0u16),
        };

        let name_len = name.len() as u16;
        // Name must be padded up to the next 8-byte boundary.
        let name_padded_len = if name.is_empty() {
            0
        } else {
            name.len().div_ceil(8) * 8
        };
        let nclient = client_data_owned.len() as u16;

        let entry_start = buf.len();

        // Entry header: 8 bytes (filter_id + name_len + flags + nclient)
        let header_start = buf.len();
        buf.resize(header_start + 8, 0);
        LittleEndian::write_u16(&mut buf[header_start..header_start + 2], filter_id);
        LittleEndian::write_u16(&mut buf[header_start + 2..header_start + 4], name_len);
        LittleEndian::write_u16(&mut buf[header_start + 4..header_start + 6], flags);
        LittleEndian::write_u16(&mut buf[header_start + 6..header_start + 8], nclient);

        // Name field (padded to 8-byte boundary).
        if !name.is_empty() {
            buf.extend_from_slice(name);
            buf.resize(entry_start + 8 + name_padded_len, 0);
        }

        // Client data values.
        for &v in &client_data_owned {
            let mut tmp = [0u8; 4];
            LittleEndian::write_u32(&mut tmp, v);
            buf.extend_from_slice(&tmp);
        }

        // Pad entire entry to 8-byte boundary.
        while buf.len() % 8 != 0 {
            buf.push(0);
        }
    }

    Ok(buf)
}
