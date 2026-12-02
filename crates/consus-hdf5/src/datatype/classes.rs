//! HDF5 datatype class constants.
//!
//! ### Datatype Classes
//!
//! | Class | Value | Description |
//! |-------|-------|-------------|
//! | Fixed-point | 0 | Integer types |
//! | Floating-point | 1 | IEEE 754 |
//! | Time | 2 | (deprecated) |
//! | String | 3 | Fixed or variable length |
//! | Bitfield | 4 | Bit-packed |
//! | Opaque | 5 | Raw bytes |
//! | Compound | 6 | Struct-like |
//! | Reference | 7 | Object/region reference |
//! | Enum | 8 | Enumerated integers |
//! | Variable-length | 9 | VL sequences/strings |
//! | Array | 10 | Fixed-size arrays |

/// Fixed-point integer datatype class.
pub const FIXED_POINT: u8 = 0;
/// Floating-point datatype class.
pub const FLOATING_POINT: u8 = 1;
/// Time datatype class.
pub const TIME: u8 = 2;
/// String datatype class.
pub const STRING: u8 = 3;
/// Bit-field datatype class.
pub const BITFIELD: u8 = 4;
/// Opaque datatype class.
pub const OPAQUE: u8 = 5;
/// Compound datatype class.
pub const COMPOUND: u8 = 6;
/// Object/region reference datatype class.
pub const REFERENCE: u8 = 7;
/// Enumerated-integer datatype class.
pub const ENUM: u8 = 8;
/// Variable-length sequence/string datatype class.
pub const VARIABLE_LENGTH: u8 = 9;
/// Fixed-size array datatype class.
pub const ARRAY: u8 = 10;
