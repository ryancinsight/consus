//! Path navigation and node classification for `Hdf5File`.

use super::{Hdf5File, reader};
#[cfg(feature = "alloc")]
use alloc::string::String;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use consus_core::{Datatype, Error, LinkType, NodeType, Result};
use consus_io::ReadAt;

impl<R: ReadAt + Sync> Hdf5File<R> {
    /// Navigate to an object by slash-separated path, returning its
    /// object header address.
    ///
    /// A leading `/` is accepted and ignored, and so are empty components
    /// (double slashes). [`Self::find_path`] is for an object that may be absent.
    ///
    /// ## Soft Link Resolution
    ///
    /// Soft links (type 1) are resolved recursively up to a depth of 40
    /// hops to break potential cycles. Absolute targets (beginning with `/`) are
    /// resolved from the root group, and relative targets within the current
    /// group.
    ///
    /// ## Errors
    ///
    /// - [`Error::NotFound`] if a path component, or the target of a soft link,
    ///   is missing. It names the component.
    /// - [`Error::InvalidFormat`] if an object header or a group is malformed, or
    ///   if a soft link cycle exceeds the maximum depth of 40.
    /// - [`Error::UnsupportedFeature`] if an external link is traversed.
    #[cfg(feature = "alloc")]
    pub fn open_path(&self, path: &str) -> Result<u64> {
        self.open_path_from(self.superblock.root_group_address, path, 0)
    }

    /// Navigate to an object that may be absent: [`Self::open_path`] with `None`
    /// where that has [`Error::NotFound`].
    ///
    /// A soft link to a missing object has no object, so it is `None` too.
    ///
    /// # Errors
    ///
    /// The other errors of [`Self::open_path`]. A group that cannot be read is an
    /// error, not an absent object.
    #[cfg(feature = "alloc")]
    pub fn find_path(&self, path: &str) -> Result<Option<u64>> {
        match self.open_path(path) {
            Ok(address) => Ok(Some(address)),
            Err(Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Resolve a path from the group at `start`.
    ///
    /// `depth` counts the soft links that led here, so that a cycle ends.
    #[cfg(feature = "alloc")]
    fn open_path_from(&self, start: u64, path: &str, depth: usize) -> Result<u64> {
        const MAX_LINK_DEPTH: usize = 40;
        if depth > MAX_LINK_DEPTH {
            return Err(Error::InvalidFormat {
                message: String::from("soft link cycle detected: maximum link depth exceeded"),
            });
        }

        let mut current = start;
        for component in path.split('/').filter(|s| !s.is_empty()) {
            let header = reader::read_unresolved_header(&self.source, current, &self.ctx)?;
            let link = self
                .group_links(&header)?
                .into_iter()
                .find(|(name, ..)| name == component);
            let found = match link {
                Some((_, address, LinkType::Hard, _)) => Some(address),
                Some((_, _, LinkType::Soft, Some(target))) => {
                    let start = if target.starts_with('/') {
                        self.superblock.root_group_address
                    } else {
                        current
                    };
                    Some(self.open_path_from(start, &target, depth + 1)?)
                }
                Some((_, _, LinkType::External, _)) => {
                    return Err(Error::UnsupportedFeature {
                        feature: String::from("external link resolution"),
                    });
                }
                Some((_, _, LinkType::Soft, None)) | None => None,
            };

            current = found.ok_or_else(|| Error::NotFound {
                path: String::from(component),
            })?;
        }
        Ok(current)
    }
    /// List children of a group at the given object header address.
    ///
    /// Returns `(name, object_header_address, link_type)` triples.
    ///
    /// The address of a soft or external link is undefined, all ones.
    #[cfg(feature = "alloc")]
    pub fn list_group_at(&self, address: u64) -> Result<Vec<(String, u64, LinkType)>> {
        let header = reader::read_unresolved_header(&self.source, address, &self.ctx)?;
        self.group_children(&header)
    }
    /// Classify the object at the given object header address.
    #[cfg(feature = "alloc")]
    pub fn node_type_at(&self, address: u64) -> Result<NodeType> {
        let header = reader::read_unresolved_header(&self.source, address, &self.ctx)?;
        Ok(reader::classify_object(&header))
    }
    /// Read the fill value from the object header at `address`, if present.
    #[cfg(feature = "alloc")]
    pub fn fill_value_at(&self, address: u64) -> Result<Option<Vec<u8>>> {
        let header = self.dataset_header(address)?;
        Ok(reader::read_fill_value(&header))
    }
    /// Read the canonical datatype from a committed (named) datatype object at `address`.
    ///
    /// ## HDF5 specification
    ///
    /// A committed datatype object header (§IV.A.2.3) carries exactly one
    /// Datatype message (0x0003) without Dataspace or Data Layout.
    /// `classify_object` returns `NodeType::NamedDatatype` for such objects.
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`] if the object header is missing a Datatype message
    ///   or the datatype cannot be decoded.
    #[cfg(feature = "alloc")]
    pub fn named_datatype_at(&self, address: u64) -> Result<Datatype> {
        let header = self.dataset_header(address)?;
        let dt_msg = reader::find_message(&header, crate::object_header::message_types::DATATYPE)
            .ok_or_else(|| Error::InvalidFormat {
            message: String::from("committed datatype object header missing datatype message"),
        })?;
        crate::datatype::compound::parse_datatype(dt_msg.body()?, &self.ctx.budget)
    }
}
