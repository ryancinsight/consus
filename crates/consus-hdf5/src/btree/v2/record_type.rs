/// Testing only (type 0).
pub const TESTING: u8 = 0;
/// Huge objects of a fractal heap: address, length, and key.
pub const HUGE_INDIRECT: u8 = 1;
/// Huge objects of a fractal heap with filters, by key.
pub const HUGE_INDIRECT_FILTERED: u8 = 2;
/// Huge objects of a fractal heap whose IDs hold the address and length.
pub const HUGE_DIRECT: u8 = 3;
/// Huge objects of a fractal heap with filters, whose IDs hold the location.
pub const HUGE_DIRECT_FILTERED: u8 = 4;
/// Link name index for dense groups.
pub const LINK_NAME: u8 = 5;
/// Creation order index for dense groups.
pub const LINK_CREATION_ORDER: u8 = 6;
/// Shared object header messages.
pub const SHARED_MSG: u8 = 7;
/// Attribute name index for dense attribute storage.
pub const ATTRIBUTE_NAME: u8 = 8;
/// Attribute creation order index.
pub const ATTRIBUTE_CREATION_ORDER: u8 = 9;
/// Non-filtered chunked data, non-paged (v4 layout).
pub const CHUNK_V4_NON_FILTERED: u8 = 10;
/// Filtered chunked data, non-paged (v4 layout).
pub const CHUNK_V4_FILTERED: u8 = 11;

/// The format has no such type. Type 1 is [`HUGE_INDIRECT`].
#[deprecated(note = "type 1 has huge fractal heap objects: use HUGE_INDIRECT")]
pub const SHARED_MSG_V1: u8 = 1;
/// The format has no such type. Type 2 is [`HUGE_INDIRECT_FILTERED`].
#[deprecated(note = "type 2 has huge fractal heap objects: use HUGE_INDIRECT_FILTERED")]
pub const SHARED_MSG_V2: u8 = 2;
/// The format has no such type. Type 3 is [`HUGE_DIRECT`].
#[deprecated(note = "type 3 has huge fractal heap objects: use HUGE_DIRECT")]
pub const CHUNK_NON_FILTERED: u8 = 3;
/// The format has no such type. Type 4 is [`HUGE_DIRECT_FILTERED`].
#[deprecated(note = "type 4 has huge fractal heap objects: use HUGE_DIRECT_FILTERED")]
pub const CHUNK_FILTERED: u8 = 4;
/// Shared object header messages.
#[deprecated(note = "type 7 has all shared messages: use SHARED_MSG")]
pub const SHARED_MSG_BY_REFCOUNT: u8 = 7;
/// The format has no type 48.
#[deprecated(note = "huge fractal heap objects have types 1 to 4: use HUGE_INDIRECT")]
pub const HUGE_OBJECT: u8 = 48;
