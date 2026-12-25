//! MAT v5 data element tag parsing and element type codes.
use crate::error::MatError;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

/// MAT v5 element type codes (miXXXX constants).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiType {
    Int8 = 1,
    Uint8 = 2,
    Int16 = 3,
    Uint16 = 4,
    Int32 = 5,
    Uint32 = 6,
    Single = 7,
    Double = 9,
    Int64 = 12,
    Uint64 = 13,
    Matrix = 14,
    Compressed = 15,
    Utf8 = 16,
    Utf16 = 17,
    Utf32 = 18,
}

impl MiType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Int8),
            2 => Some(Self::Uint8),
            3 => Some(Self::Int16),
            4 => Some(Self::Uint16),
            5 => Some(Self::Int32),
            6 => Some(Self::Uint32),
            7 => Some(Self::Single),
            9 => Some(Self::Double),
            12 => Some(Self::Int64),
            13 => Some(Self::Uint64),
            14 => Some(Self::Matrix),
            15 => Some(Self::Compressed),
            16 => Some(Self::Utf8),
            17 => Some(Self::Utf16),
            18 => Some(Self::Utf32),
            _ => None,
        }
    }
    pub const fn element_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Utf8 => 1,
            Self::Int16 | Self::Uint16 | Self::Utf16 => 2,
            Self::Int32 | Self::Uint32 | Self::Single | Self::Utf32 => 4,
            Self::Double | Self::Int64 | Self::Uint64 => 8,
            _ => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DataTag {
    pub mi_type: MiType,
    pub nbytes: usize,
    pub small: bool,
}

pub fn read_tag(data: &[u8], pos: &mut usize, big_endian: bool) -> Result<DataTag, MatError> {
    let tag_end = pos.checked_add(8).ok_or_else(|| {
        MatError::InvalidFormat(alloc::string::String::from(
            "data element tag offset overflow",
        ))
    })?;
    if tag_end > data.len() {
        return Err(MatError::InvalidFormat(alloc::string::String::from(
            "data element tag truncated",
        )));
    }
    let b = &data[*pos..*pos + 4];
    let (small_nbytes, small_type) = if big_endian {
        (
            usize::from(u16::from_be_bytes([b[0], b[1]])),
            u16::from_be_bytes([b[2], b[3]]),
        )
    } else {
        (
            usize::from(u16::from_le_bytes([b[2], b[3]])),
            u16::from_le_bytes([b[0], b[1]]),
        )
    };
    if small_nbytes != 0 {
        if small_nbytes > 4 {
            return Err(MatError::InvalidFormat(alloc::format!(
                "small element payload has {small_nbytes} bytes; inline tags carry at most 4"
            )));
        }
        let mi_type = MiType::from_u32(small_type as u32).ok_or_else(|| {
            MatError::InvalidFormat(alloc::format!("unknown small element type {small_type}"))
        })?;
        *pos += 4;
        return Ok(DataTag {
            mi_type,
            nbytes: small_nbytes,
            small: true,
        });
    }
    let type_code = if big_endian {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    };
    let nb = &data[*pos + 4..*pos + 8];
    let nbytes = if big_endian {
        u32::from_be_bytes([nb[0], nb[1], nb[2], nb[3]]) as usize
    } else {
        u32::from_le_bytes([nb[0], nb[1], nb[2], nb[3]]) as usize
    };
    let mi_type = MiType::from_u32(type_code).ok_or_else(|| {
        MatError::InvalidFormat(alloc::format!("unknown element type {type_code}"))
    })?;
    *pos += 8;
    Ok(DataTag {
        mi_type,
        nbytes,
        small: false,
    })
}

#[cfg(feature = "alloc")]
pub fn read_element_bytes(
    data: &[u8],
    pos: &mut usize,
    tag: &DataTag,
) -> Result<Vec<u8>, MatError> {
    element_slice(data, pos, tag).map(<[u8]>::to_vec)
}

/// Borrow the payload of the element that `tag` describes, and advance `*pos`
/// past it and its padding.
pub(super) fn element_slice<'a>(
    data: &'a [u8],
    pos: &mut usize,
    tag: &DataTag,
) -> Result<&'a [u8], MatError> {
    if tag.small {
        if tag.nbytes > 4 {
            return Err(MatError::InvalidFormat(alloc::format!(
                "small element payload has {} bytes; inline tags carry at most 4",
                tag.nbytes
            )));
        }
        let end = pos.checked_add(4).ok_or_else(|| {
            MatError::InvalidFormat(alloc::string::String::from(
                "small element data offset overflow",
            ))
        })?;
        if end > data.len() {
            return Err(MatError::InvalidFormat(alloc::string::String::from(
                "small element data truncated",
            )));
        }
        let d = &data[*pos..*pos + tag.nbytes];
        *pos = end;
        Ok(d)
    } else {
        let payload_end = pos.checked_add(tag.nbytes).ok_or_else(|| {
            MatError::InvalidFormat(alloc::string::String::from(
                "element payload offset overflow",
            ))
        })?;
        let padded_nbytes = tag.nbytes.checked_add(7).ok_or_else(|| {
            MatError::InvalidFormat(alloc::string::String::from(
                "element payload padding overflow",
            ))
        })? & !7;
        let padded_end = pos.checked_add(padded_nbytes).ok_or_else(|| {
            MatError::InvalidFormat(alloc::string::String::from(
                "element padding offset overflow",
            ))
        })?;
        if payload_end > data.len() || padded_end > data.len() {
            return Err(MatError::InvalidFormat(alloc::format!(
                "element data truncated: need {}, available {}",
                tag.nbytes,
                data.len() - *pos
            )));
        }
        let d = &data[*pos..*pos + tag.nbytes];
        *pos = padded_end;
        Ok(d)
    }
}

#[cfg(feature = "alloc")]
pub fn read_subelement_bytes(
    payload: &[u8],
    local_pos: &mut usize,
    big_endian: bool,
) -> Result<(MiType, Vec<u8>), MatError> {
    let (mi_type, bytes) = subelement_slice(payload, local_pos, big_endian)?;
    Ok((mi_type, bytes.to_vec()))
}

/// Read a tag and borrow the payload of its element.
pub(super) fn subelement_slice<'a>(
    payload: &'a [u8],
    local_pos: &mut usize,
    big_endian: bool,
) -> Result<(MiType, &'a [u8]), MatError> {
    let tag = read_tag(payload, local_pos, big_endian)?;
    let bytes = element_slice(payload, local_pos, &tag)?;
    Ok((tag.mi_type, bytes))
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn rejects_inline_tag_payload_larger_than_four_bytes() {
        let mut pos = 0;
        let data = [1, 0, 5, 0, 0, 0, 0, 0];

        let error = read_tag(&data, &mut pos, false).unwrap_err();

        match error {
            MatError::InvalidFormat(message) => {
                assert_eq!(
                    message,
                    "small element payload has 5 bytes; inline tags carry at most 4"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(pos, 0);
    }

    #[test]
    fn rejects_inline_element_payload_larger_than_four_bytes() {
        let mut pos = 0;
        let tag = DataTag {
            mi_type: MiType::Uint8,
            nbytes: 5,
            small: true,
        };

        let error = read_element_bytes(&[0; 8], &mut pos, &tag).unwrap_err();

        match error {
            MatError::InvalidFormat(message) => {
                assert_eq!(
                    message,
                    "small element payload has 5 bytes; inline tags carry at most 4"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(pos, 0);
    }
}
