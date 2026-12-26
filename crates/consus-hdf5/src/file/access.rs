//! Object navigation and top-level accessors for `Hdf5File` (open, root group, contexts).

use super::{AddressedSource, Hdf5File, reader};
use crate::address::ParseContext;
use crate::group::Hdf5Group;
use crate::object_header::ObjectHeader;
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
    /// Open an HDF5 file with other limits on what its metadata may take.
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
    /// The limits on an object header, on the names of a group with a symbol
    /// table, and on one chunk of a dataset do not depend on the budget.
    pub fn open_with_budget(source: R, budget: ParseBudget) -> Result<Self> {
        let superblock = Superblock::read_from(&source)?;
        let ctx = ParseContext::with_budget(superblock.offset_size, superblock.length_size, budget);
        Ok(Self {
            source: AddressedSource::new(source, superblock.offset),
            superblock,
            ctx,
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
        self.list_group_children_from_header(&header, true)
    }

    /// Shared v2/v1 group-listing fallback used by both root and by-address
    /// group listing.
    ///
    /// Tries v2 compact/dense link messages first. Falls back to the v1
    /// symbol-table path only when `allow_v1_without_symbol_table` is set or
    /// the object header carries a `SYMBOL_TABLE` message; v2 groups with no
    /// children have no such message and correctly return an empty list
    /// rather than an error.
    #[cfg(feature = "alloc")]
    pub(super) fn list_group_children_from_header(
        &self,
        header: &ObjectHeader,
        allow_v1_without_symbol_table: bool,
    ) -> Result<Vec<(String, u64, consus_core::LinkType)>> {
        let v2 = reader::list_group_v2(&self.source, header, &self.ctx)?;
        if !v2.is_empty() {
            return Ok(v2
                .into_iter()
                .map(|(name, addr, link_type, _)| (name, addr, link_type))
                .collect());
        }

        let has_symbol_table =
            reader::find_message(header, crate::object_header::message_types::SYMBOL_TABLE)
                .is_some();
        if !allow_v1_without_symbol_table && !has_symbol_table {
            return Ok(Vec::new());
        }

        let v1 = reader::list_group_v1(&self.source, header, &self.ctx)?;
        Ok(v1
            .into_iter()
            .map(|(name, addr)| (name, addr, consus_core::LinkType::Hard))
            .collect())
    }
}
