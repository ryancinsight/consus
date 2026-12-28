//! Object navigation and top-level accessors for `Hdf5File` (open, root group, contexts).

use super::{AddressedSource, Hdf5File, reader};
use crate::address::ParseContext;
use crate::group::Hdf5Group;
use crate::object_header::ObjectHeader;
#[cfg(feature = "alloc")]
use crate::object_header::message_types;
use crate::superblock::Superblock;
#[cfg(feature = "alloc")]
use alloc::string::String;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use consus_core::{NodeType, ParseBudget, Result};
use consus_io::ReadAt;

impl<R: ReadAt + Sync> Hdf5File<R> {
    /// Open an HDF5 file from a positioned I/O source.
    ///
    /// Locates and parses the superblock, after a user block if the file has
    /// one. Returns an error if the source does not contain a valid HDF5 file.
    ///
    /// Every address that the methods of this type take or return is an HDF5
    /// address, which counts from the superblock.
    pub fn open(source: R) -> Result<Self> {
        Self::open_with_budget(source, ParseBudget::DEFAULT)
    }
    /// Open an HDF5 file with other limits on what a size in it may take.
    ///
    /// `max_alloc_bytes` is the most bytes of one buffer whose size the file
    /// states, such as the data of one attribute. A listing of links or
    /// attributes from dense storage may read four times as many. These are 64
    /// and 256 MiB by default. A file that needs more is
    /// [`Error::ResourceLimit`](consus_core::Error::ResourceLimit), or an
    /// attribute [without its data](crate::attribute::Hdf5Attribute::omitted),
    /// until it is opened with a larger budget. Memory use can grow to a few
    /// times the budget, so raise it for files that you trust.
    ///
    /// The data of a chunked dataset is one buffer of `max_alloc_bytes` and
    /// `max_elements`, which is 16 Mi elements by default. The data of a
    /// contiguous dataset may be larger, since the file must have all its bytes.
    ///
    /// The limits on an object header, on the names of a group with a symbol
    /// table, and on one chunk of a dataset do not depend on the budget.
    pub fn open_with_budget(source: R, budget: ParseBudget) -> Result<Self> {
        let superblock = Superblock::read_from(&source)?;
        let ctx = ParseContext::with_budget(superblock.offset_size, superblock.length_size, budget);
        Ok(Self {
            source: AddressedSource::new(source, superblock.offset),
            superblock,
            ctx,
            #[cfg(feature = "std")]
            chunks: std::sync::Mutex::default(),
        })
    }
    /// Access the parsed superblock.
    pub fn superblock(&self) -> &Superblock {
        &self.superblock
    }
    /// Access the underlying I/O source, positioned from its own byte 0.
    ///
    /// Use [`Self::addressed_source`] to read at an address from the file.
    pub fn source(&self) -> &R {
        self.source.get_ref()
    }
    /// Access the I/O source through the addresses that the file stores.
    pub fn addressed_source(&self) -> &AddressedSource<R> {
        &self.source
    }
    /// Access the parsing context derived from the superblock.
    pub fn context(&self) -> &ParseContext {
        &self.ctx
    }
    /// Read and parse the root object header.
    ///
    /// Shared messages are resolved, as in [`reader::read_object_header`].
    #[cfg(feature = "alloc")]
    pub fn root_object_header(&self) -> Result<ObjectHeader> {
        reader::read_object_header(&self.source, self.superblock.root_group_address, &self.ctx)
    }
    /// Classify the root object.
    #[cfg(feature = "alloc")]
    pub fn root_node_type(&self) -> Result<NodeType> {
        self.node_type_at(self.superblock.root_group_address)
    }
    /// Return a handle for the root group.
    #[cfg(feature = "alloc")]
    pub fn root_group(&self) -> Hdf5Group {
        Hdf5Group {
            path: String::from("/"),
            object_header_address: self.superblock.root_group_address,
        }
    }
    /// List direct children of the root group.
    #[cfg(feature = "alloc")]
    pub fn list_root_group(&self) -> Result<Vec<(String, u64, consus_core::LinkType)>> {
        let address = self.superblock.root_group_address;
        let header = reader::read_unresolved_header(&self.source, address, &self.ctx)?;
        self.group_children(&header)
    }

    /// The links of a group in either format: link messages, or a symbol table.
    ///
    /// A version 2 group without children has neither, so its list is empty.
    #[cfg(feature = "alloc")]
    pub(super) fn group_links(&self, header: &ObjectHeader) -> Result<Vec<reader::GroupLink>> {
        let links = reader::list_group_v2(&self.source, header, &self.ctx)?;
        if links.is_empty() && reader::find_message(header, message_types::SYMBOL_TABLE).is_some() {
            return reader::list_symbol_table(&self.source, header, &self.ctx);
        }
        Ok(links)
    }

    /// The links of a group without the targets of its soft links.
    #[cfg(feature = "alloc")]
    pub(super) fn group_children(
        &self,
        header: &ObjectHeader,
    ) -> Result<Vec<(String, u64, consus_core::LinkType)>> {
        Ok(self
            .group_links(header)?
            .into_iter()
            .map(|(name, address, kind, _)| (name, address, kind))
            .collect())
    }
}
