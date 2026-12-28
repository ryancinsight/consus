//! Hard and soft link message encoders for group object headers.

#[cfg(feature = "alloc")]
use super::write_offset;
#[cfg(feature = "alloc")]
use crate::address::ParseContext;
#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::{Error, Result};

// ---------------------------------------------------------------------------
// Link message encoding
// ---------------------------------------------------------------------------

/// Encode a hard link message for v2 groups.
///
/// ## Layout (link message version 1)
///
/// | Offset | Size | Field |
/// |--------|------|-------|
/// | 0 | 1 | Version (1) |
/// | 1 | 1 | Flags |
/// | 2 | 0 or 1 | Character set, 1 for a name that is not ASCII |
/// | var | 1..4 | Link name length |
/// | var | N | Link name |
/// | var | S | Object header address (hard link) |
#[cfg(feature = "alloc")]
pub fn encode_hard_link(name: &str, target_address: u64, ctx: &ParseContext) -> Result<Vec<u8>> {
    let mut message = link_start(None, name)?;
    let value = message.len();
    message.resize(value + ctx.offset_bytes(), 0);
    write_offset(&mut message[value..], ctx.offset_bytes(), target_address);
    Ok(message)
}

/// The part of a link message before its value. `link_type` is that of a link that is
/// not hard.
#[cfg(feature = "alloc")]
fn link_start(link_type: Option<u8>, name: &str) -> Result<Vec<u8>> {
    /// Bits of the flags. The lowest two are the width of the name length.
    const HAS_TYPE: u8 = 1 << 3;
    const HAS_CHARACTER_SET: u8 = 1 << 4;
    const UTF8: u8 = 1;

    let length = u32::try_from(name.len())
        .map_err(|_| Error::Overflow)?
        .to_le_bytes();
    let (width, mut flags) = match name.len() {
        0..=0xFF => (1, 0),
        0x100..=0xFFFF => (2, 1),
        _ => (4, 2),
    };
    let mut fields = Vec::new();
    if let Some(link_type) = link_type {
        flags |= HAS_TYPE;
        fields.push(link_type);
    }
    if !name.is_ascii() {
        flags |= HAS_CHARACTER_SET;
        fields.push(UTF8);
    }
    let mut message = vec![1, flags];
    message.extend(fields);
    message.extend(&length[..width]);
    message.extend(name.as_bytes());
    Ok(message)
}

/// Encode a soft link message.
///
/// Soft link value: 2-byte length + target path string.
#[cfg(feature = "alloc")]
pub fn encode_soft_link(name: &str, target_path: &str, _ctx: &ParseContext) -> Result<Vec<u8>> {
    const SOFT: u8 = 1;

    let length = u16::try_from(target_path.len()).map_err(|_| Error::Overflow)?;
    let mut message = link_start(Some(SOFT), name)?;
    message.extend(length.to_le_bytes());
    message.extend(target_path.as_bytes());
    Ok(message)
}
