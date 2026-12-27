use alloc::{borrow::Cow, format, string::String, vec::Vec};

use byteorder::{ByteOrder, LittleEndian};
use consus_core::{AttributeValue, Datatype, Error, Result, Shape};
use consus_io::ReadAt;

use super::decode_attribute_value;
use crate::{
    address::ParseContext,
    dataspace::parse_dataspace,
    datatype::compound::parse_datatype,
    object_header::{message_types, shared::SharedMessages},
};

/// Parsed HDF5 attribute from an attribute header message.
///
/// Contains the attribute name, decoded datatype descriptor, dataspace
/// (shape), and the raw attribute data bytes. The caller is responsible
/// for interpreting `raw_data` according to `datatype` and `shape`.
///
/// Later versions may add fields. [`Hdf5Attribute::new`] builds one without a file.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Hdf5Attribute {
    /// Attribute name.
    pub name: String,
    /// Attribute datatype (canonical representation).
    pub datatype: consus_core::Datatype,
    /// Attribute dataspace (shape).
    pub shape: Shape,
    /// Raw attribute data bytes (uninterpreted): the elements in the file, one
    /// after another, without the padding of the message.
    ///
    /// An element of a variable-length type is a reference to the global heap,
    /// for [`resolve_vl_references`](crate::heap::resolve_vl_references).
    ///
    /// Empty if the data was [omitted](Self::omitted), except for such
    /// references.
    pub raw_data: Vec<u8>,
    /// Set if the value is not here because it is over the byte budget: the data,
    /// or the strings that they refer to.
    pub omitted: Option<OmittedData>,
    /// The values of a variable-length string attribute, up to the first null
    /// byte of each.
    ///
    /// Bytes that are not UTF-8, whatever character set the datatype states, are
    /// replaced by U+FFFD. [`undecoded`](Self::undecoded) has the original ones.
    ///
    /// `None` for every other datatype, for an attribute that was parsed without
    /// the file, if the heap does not have them all, and if they were
    /// [omitted](Self::omitted).
    pub strings: Option<Vec<String>>,
    /// The bytes in the file of each string that is not UTF-8, up to its first
    /// null byte, with its index in `strings`.
    pub undecoded: Vec<(usize, Vec<u8>)>,
    /// Character encoding of the name (0 = ASCII, 1 = UTF-8).
    /// Versions 1 and 2 default to 0 (ASCII).
    pub name_encoding: u8,
    /// Creation order index, if tracked by the containing object header.
    /// Populated by the caller; not present in the attribute message itself.
    pub creation_order: Option<u16>,
}

impl Hdf5Attribute {
    /// An attribute with the given elements, stored as `datatype` says.
    ///
    /// ```
    /// use consus_core::{AttributeValue, NumericElement, Shape};
    /// use consus_hdf5::attribute::Hdf5Attribute;
    ///
    /// let data = 2.5_f64.to_ne_bytes().to_vec();
    /// let attribute = Hdf5Attribute::new("scale", f64::DATATYPE, Shape::scalar(), data);
    /// assert_eq!(attribute.decode_value()?, AttributeValue::Float(2.5));
    /// # Ok::<(), consus_core::Error>(())
    /// ```
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        datatype: consus_core::Datatype,
        shape: Shape,
        raw_data: Vec<u8>,
    ) -> Self {
        let name = name.into();
        Self {
            name_encoding: u8::from(!name.is_ascii()),
            name,
            datatype,
            shape,
            raw_data,
            omitted: None,
            strings: None,
            undecoded: Vec::new(),
            creation_order: None,
        }
    }
}

/// The value of an attribute that is over the byte budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct OmittedData {
    /// Bytes that it needs: the size of the data in the file, or, for
    /// variable-length strings, that of the first part of them that did not fit.
    pub size: u64,
    /// Bytes that the budget had left for it.
    pub limit: u64,
}

impl OmittedData {
    /// The size and limit in an error of the budget.
    pub(crate) const fn of(error: &Error) -> Option<Self> {
        match *error {
            Error::ResourceLimit {
                requested, limit, ..
            } => Some(Self {
                size: requested,
                limit,
            }),
            _ => None,
        }
    }
}

/// The most bytes that an attribute message has before its data: the header, the
/// encoding of the name, and three fields with a size of 2 bytes, each padded.
pub(crate) const MAX_PREFIX: u64 = (MIN_HEADER_SIZE + 1 + 3 * (1 << 16)) as u64;

/// Alignment boundary for version 1 attribute message components.
const V1_ALIGNMENT: usize = 8;

/// Minimum header size shared by all attribute message versions.
/// version(1) + flags/reserved(1) + name_size(2) + dt_size(2) + ds_size(2) = 8.
const MIN_HEADER_SIZE: usize = 8;

/// The datatype or dataspace in an attribute message.
#[derive(Clone, Copy)]
struct Part<'a> {
    /// Header message type.
    kind: u16,
    bytes: &'a [u8],
    /// Whether `bytes` is a reference to a shared message.
    shared: bool,
}

impl<'a> Part<'a> {
    fn content(
        self,
        resolve: &mut impl FnMut(u16, &[u8]) -> Result<Vec<u8>>,
    ) -> Result<Cow<'a, [u8]>> {
        if self.shared {
            resolve(self.kind, self.bytes).map(Cow::Owned)
        } else {
            Ok(Cow::Borrowed(self.bytes))
        }
    }
}

/// An attribute message, split into its fields.
struct Message<'a> {
    name: String,
    name_encoding: u8,
    datatype: Part<'a>,
    dataspace: Part<'a>,
    /// The data, and what pads the message.
    data: &'a [u8],
}

impl<'a> Message<'a> {
    fn split(data: &'a [u8]) -> Result<Self> {
        /// Bits of the flags in versions 2 and 3.
        const SHARED_DATATYPE: u8 = 0x01;
        const SHARED_DATASPACE: u8 = 0x02;

        let Some((header, mut rest)) = data.split_at_checked(MIN_HEADER_SIZE) else {
            return Err(Error::InvalidFormat {
                message: String::from("attribute message too short for header"),
            });
        };
        let version = header[0];
        // Version 1 has a reserved byte in place of the flags, and pads each
        // field. Version 3 adds the encoding of the name.
        let (flags, alignment) = match version {
            1 => (0, V1_ALIGNMENT),
            2 | 3 => (header[1], 1),
            _ => {
                return Err(Error::InvalidFormat {
                    message: format!("unsupported attribute message version: {version}"),
                });
            }
        };
        let mut take = |size: usize, what: &str| -> Result<&'a [u8]> {
            let field = rest.get(..size).ok_or_else(|| Error::InvalidFormat {
                message: format!(
                    "attribute v{version} {what} overflows message: need {size} bytes at offset \
                     {}, have {}",
                    data.len() - rest.len(),
                    data.len()
                ),
            })?;
            // The last field may end the message without its padding.
            rest = rest
                .get(size.next_multiple_of(alignment)..)
                .unwrap_or_default();
            Ok(field)
        };
        let size = |at: usize| usize::from(LittleEndian::read_u16(&header[at..]));
        let name_encoding = if version == 3 {
            // One byte is a multiple of the alignment of version 3.
            take(1, "name encoding")?[0]
        } else {
            0
        };
        let name = take(size(2), "name")?;
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        let name = core::str::from_utf8(&name[..end]).map_err(|_| Error::InvalidFormat {
            message: format!("attribute v{version} name is not valid UTF-8"),
        })?;
        let datatype = take(size(4), "datatype")?;
        let dataspace = take(size(6), "dataspace")?;
        Ok(Self {
            name: String::from(name),
            name_encoding,
            datatype: Part {
                kind: message_types::DATATYPE,
                bytes: datatype,
                shared: flags & SHARED_DATATYPE != 0,
            },
            dataspace: Part {
                kind: message_types::DATASPACE,
                bytes: dataspace,
                shared: flags & SHARED_DATASPACE != 0,
            },
            data: rest,
        })
    }
}

impl Hdf5Attribute {
    /// Parse an attribute from raw header message bytes.
    ///
    /// The message alone does not have the values of variable-length strings, so
    /// [`strings`](Self::strings) is `None`.
    /// [`Hdf5File::attributes_at`](crate::file::Hdf5File::attributes_at) reads
    /// them, and shared messages, from the file.
    ///
    /// ## Arguments
    ///
    /// - `data`: raw bytes of the attribute header message payload.
    /// - `ctx`: parsing context (offset/length sizes from the superblock).
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`] if the version byte is unsupported (not 1, 2, or 3).
    /// - [`Error::InvalidFormat`] if the message is truncated, or shorter than
    ///   the data of its elements.
    /// - [`Error::UnsupportedFeature`] if the datatype or dataspace is a shared
    ///   message, which is elsewhere in the file.
    pub fn parse(data: &[u8], ctx: &ParseContext) -> Result<Self> {
        Self::parse_with(data, None, ctx, |kind, _| {
            Err(Error::UnsupportedFeature {
                feature: format!("attribute with a shared message of type {kind:#06x}"),
            })
        })
    }

    /// Parse an attribute whose datatype and dataspace may be shared messages.
    ///
    /// If `data` is only the start of the message, `cut` has the size of the
    /// whole and the limit that it is over.
    pub(crate) fn parse_shared<R: ReadAt>(
        data: &[u8],
        cut: Option<OmittedData>,
        shared: &mut SharedMessages<'_, R>,
        ctx: &ParseContext,
    ) -> Result<Self> {
        Self::parse_with(data, cut, ctx, |kind, reference| {
            shared.resolve(kind, reference)
        })
    }

    /// `resolve` gives the content of a shared message, from its type and its
    /// reference.
    fn parse_with(
        data: &[u8],
        cut: Option<OmittedData>,
        ctx: &ParseContext,
        mut resolve: impl FnMut(u16, &[u8]) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let message = Message::split(data).map_err(|error| match cut {
            // The limit is so low that not even all fields before the data fit.
            Some(cut) if (data.len() as u64) < MAX_PREFIX => Error::ResourceLimit {
                what: "attribute message",
                requested: cut.size,
                limit: cut.limit,
            },
            _ => error,
        })?;
        let datatype = message.datatype.content(&mut resolve)?;
        let dataspace = message.dataspace.content(&mut resolve)?;

        // The message states the size of an element, which for a variable-length
        // type is that of a heap reference.
        let element_size = datatype
            .get(4..8)
            .map(LittleEndian::read_u32)
            .and_then(|size| usize::try_from(size).ok())
            .ok_or_else(|| Error::InvalidFormat {
                message: String::from("attribute datatype truncated"),
            })?;
        let datatype = parse_datatype(&datatype, &ctx.budget)?;
        let shape = if dataspace.is_empty() {
            Shape::scalar()
        } else {
            parse_dataspace(&dataspace, ctx.length_size)?
        };
        // The number of elements is also what `Shape::num_elements` multiplies.
        let size = if shape.is_null() {
            0
        } else {
            shape
                .extents()
                .iter()
                .try_fold(1usize, |count, extent| {
                    count.checked_mul(extent.current_size())
                })
                .and_then(|count| count.checked_mul(element_size))
                .ok_or(Error::Overflow)?
        };
        // What is in the message, which may be more than what was read of it.
        let available = message.data.len() as u64
            + cut.map_or(0, |cut| cut.size.saturating_sub(data.len() as u64));
        let (raw_data, omitted) = match (message.data.get(..size), cut) {
            (Some(raw_data), _) => (raw_data, None),
            (None, Some(cut)) if size as u64 <= available => (
                &[][..],
                Some(OmittedData {
                    size: size as u64,
                    limit: cut.limit,
                }),
            ),
            _ => {
                return Err(Error::InvalidFormat {
                    message: format!(
                        "attribute data truncated: need {size} bytes, have {available}"
                    ),
                });
            }
        };

        Ok(Self {
            name: message.name,
            datatype,
            shape,
            raw_data: Vec::from(raw_data),
            omitted,
            strings: None,
            undecoded: Vec::new(),
            name_encoding: message.name_encoding,
            creation_order: None,
        })
    }

    /// Decode the raw attribute data bytes into a typed [`AttributeValue`].
    ///
    /// Interprets `raw_data` according to `datatype` and `shape`. A
    /// variable-length string has its value from [`strings`](Self::strings).
    /// Without elements, as with a null dataspace, the value is an empty array.
    ///
    /// Text of either string type ends at its first null byte. It is taken for
    /// UTF-8, whatever character set the datatype states, and each sequence that
    /// is not UTF-8 becomes U+FFFD, without an error. The original bytes are in
    /// `raw_data`, or in [`undecoded`](Self::undecoded) for a variable length.
    ///
    /// ## Errors
    ///
    /// - [`Error::ResourceLimit`] if the value was [omitted](Self::omitted).
    /// - [`Error::UnsupportedFeature`] for variable-length sequences.
    /// - [`Error::InvalidFormat`] for variable-length strings that are not in
    ///   the global heap.
    pub fn decode_value(&self) -> Result<AttributeValue> {
        if let Some(OmittedData { size, limit }) = self.omitted {
            return Err(Error::ResourceLimit {
                what: "attribute data",
                requested: size,
                limit,
            });
        }
        if !matches!(self.datatype, Datatype::VariableString { .. }) {
            return decode_attribute_value(&self.raw_data, &self.datatype, &self.shape);
        }
        match self.strings.as_deref() {
            Some([text]) if self.shape.is_scalar() => Ok(AttributeValue::String(text.clone())),
            Some(texts) => Ok(AttributeValue::StringArray(texts.to_vec())),
            None => Err(Error::InvalidFormat {
                message: format!(
                    "strings of attribute {:?} are not all in the global heap",
                    self.name
                ),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_too_short() {
        let data = [0u8; 4];
        let ctx = crate::address::ParseContext::new(8, 8);
        let err = Hdf5Attribute::parse(&data, &ctx).unwrap_err();
        match err {
            consus_core::Error::InvalidFormat { message } => {
                assert!(message.contains("too short"));
            }
            _ => panic!("expected InvalidFormat, got: {err:?}"),
        }
    }

    #[test]
    fn reject_unsupported_version() {
        let mut data = [0u8; 8];
        data[0] = 4;
        let ctx = crate::address::ParseContext::new(8, 8);
        let err = Hdf5Attribute::parse(&data, &ctx).unwrap_err();
        match err {
            consus_core::Error::InvalidFormat { message } => {
                assert!(message.contains("unsupported"));
            }
            _ => panic!("expected InvalidFormat, got: {err:?}"),
        }
    }
}
