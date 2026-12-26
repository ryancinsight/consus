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
    /// (double slashes). A `.` is the group that it is in, as in libhdf5, and `..`
    /// has no meaning. [`Self::find_path`] is for an object that may be absent.
    ///
    /// ## Soft Link Resolution
    ///
    /// Absolute targets (beginning with `/`) are resolved from the root group, and
    /// relative targets within the current group. One lookup follows at most 40
    /// soft links, so that a cycle ends. libhdf5 follows 16 by default.
    ///
    /// ## Errors
    ///
    /// - [`Error::NotFound`] if a path component, or the target of a soft link,
    ///   is missing. It names the component.
    /// - [`Error::InvalidFormat`] if an object header or a group is malformed, or
    ///   if there are more than 40 soft links to follow.
    /// - [`Error::UnsupportedFeature`] if an external link is traversed.
    #[cfg(feature = "alloc")]
    pub fn open_path(&self, path: &str) -> Result<u64> {
        self.open_path_from(self.superblock.root_group_address, path, &mut 0)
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
    /// `followed` counts the soft links of the whole lookup, and not only those
    /// that lead here, since each of a chain may name the next one twice.
    #[cfg(feature = "alloc")]
    fn open_path_from(&self, start: u64, path: &str, followed: &mut usize) -> Result<u64> {
        const MAX_SOFT_LINKS: usize = 40;

        let mut current = start;
        for component in path.split('/').filter(|s| !matches!(*s, "" | ".")) {
            let header = reader::read_unresolved_header(&self.source, current, &self.ctx)?;
            let link = self
                .group_links(&header)?
                .into_iter()
                .find(|(name, ..)| name == component);
            let found = match link {
                Some((_, address, LinkType::Hard, _)) => Some(address),
                Some((_, _, LinkType::Soft, Some(target))) => {
                    *followed += 1;
                    if *followed > MAX_SOFT_LINKS {
                        return Err(Error::InvalidFormat {
                            message: String::from("path with too many soft links, or a cycle"),
                        });
                    }
                    let start = if target.starts_with('/') {
                        self.superblock.root_group_address
                    } else {
                        current
                    };
                    Some(self.open_path_from(start, &target, followed)?)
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
