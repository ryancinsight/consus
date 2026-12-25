//! Byte-level helpers for MAT v5 numeric sub-element data.
use crate::error::MatError;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::endian::{byte_order, decode_vec, swap_elements};

pub fn read_u32(buf: &[u8], offset: usize, big_endian: bool) -> Result<u32, MatError> {
    let slice = buf.get(offset..).ok_or_else(|| {
        MatError::InvalidFormat(alloc::string::String::from("read_u32: buffer too short"))
    })?;
    consus_core::read_integer::<u32>(slice, byte_order(big_endian)).ok_or_else(|| {
        MatError::InvalidFormat(alloc::string::String::from("read_u32: buffer too short"))
    })
}

pub fn read_i32(buf: &[u8], offset: usize, big_endian: bool) -> Result<i32, MatError> {
    read_u32(buf, offset, big_endian).map(|v| v as i32)
}

#[cfg(feature = "alloc")]
pub fn normalize_endian(mut data: Vec<u8>, elem_size: usize, big_endian: bool) -> Vec<u8> {
    if big_endian {
        swap_elements(&mut data, elem_size);
    }
    data
}

#[cfg(feature = "alloc")]
pub fn decode_i32_vec(buf: &[u8], big_endian: bool) -> Result<Vec<i32>, MatError> {
    decode_vec(buf, byte_order(big_endian), |value: i32| value).ok_or_else(|| {
        MatError::InvalidFormat(alloc::string::String::from(
            "i32 data length not multiple of 4",
        ))
    })
}
