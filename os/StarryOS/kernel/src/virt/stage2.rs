//! Owned control-page allocations and AMD NPT `Stage2Root` adapter for StarryOS.

use alloc::vec::Vec;
use core::{num::NonZeroUsize, ptr::NonNull};

use ax_alloc::{OwnedPages, PageRequest, PageSegment, UsageKind, global_allocator};
use ax_cpu::virtualization::{ControlMemory, StateMemory};
use ax_hal::paging::PagingAllocator;
use ax_memory_addr::{PAGE_SIZE_4K, PhysAddr, VirtAddr};
use ax_memory_set::MappingError;
use axaddrspace::{
    AddrSpace, AddrSpaceResult, LinearMapping, MappingFlags, MappingOwner, NestedPageTableOps,
    NptPageTableMetadata, PageSize, Stage2Root,
};
use axvm_types::GuestPhysAddr;
use page_table_generic::{self as ptg, TableMeta};

use crate::{StarryError, StarryResult};

/// Exclusively owned, zero-initialized, physically contiguous 4 KiB pages in
/// the kernel's permanent direct mapping.
pub struct SvmPages(OwnedPages);

impl SvmPages {
    /// Allocates `page_count` physically contiguous, zero-filled 4 KiB pages.
    pub fn alloc(page_count: usize) -> StarryResult<Self> {
        let count = NonZeroUsize::new(page_count).ok_or(StarryError::InvalidInput)?;
        let mut pages = global_allocator()
            .allocate_pages(PageRequest::contiguous(count, UsageKind::Global))
            .map_err(|_| StarryError::NoMemory)?;
        pages.zero();
        Ok(Self(pages))
    }

    fn segment(&self) -> PageSegment {
        self.0
            .contiguous_segment()
            .expect("contiguous page allocation")
    }
}

// SAFETY: `OwnedPages` guarantees non-empty, 4 KiB-aligned, physically and
// virtually contiguous write-back memory in the permanent linear direct map.
// Exclusive ownership prevents reclamation until `Self` drops, and forgetting
// `Self` on failed hardware retirement retains both physical frames and direct
// mappings as required by `ControlMemory`.
unsafe impl StateMemory for SvmPages {
    fn virtual_address(&self) -> NonNull<u8> {
        NonNull::new(self.segment().virtual_start.as_mut_ptr())
            .expect("allocated direct-map virtual address is non-null")
    }

    fn byte_len(&self) -> usize {
        self.segment().page_count.get() * PAGE_SIZE_4K
    }
}

// SAFETY: `SvmPages` is backed by a single contiguous physical segment whose
// direct-map virtual alias and physical frames remain live for the full
// lifetime of the owner (or permanently if `retain_on_failed_retirement` fires).
unsafe impl ControlMemory for SvmPages {
    fn physical_address(&self) -> PhysAddr {
        self.segment().physical_start
    }
}

/// 4-level AMD Nested Page Table implementing [`NestedPageTableOps`] over
/// [`NptPageTableMetadata`] and a pluggable [`ptg::FrameAllocator`].
pub struct NptPageTable<A: ptg::FrameAllocator = PagingAllocator> {
    allocator: A,
    inner: ptg::PageTable<NptPageTableMetadata, A>,
}

impl NptPageTable<PagingAllocator> {
    /// Allocates an empty 4-level AMD NPT root backed by [`PagingAllocator`].
    pub fn new_kernel() -> StarryResult<Self> {
        Self::with_allocator(PagingAllocator)
    }
}

impl<A: ptg::FrameAllocator + Clone> NptPageTable<A> {
    /// Allocates an empty 4-level AMD NPT root using `allocator`.
    pub fn with_allocator(allocator: A) -> StarryResult<Self> {
        let inner = ptg::PageTable::new(allocator.clone()).map_err(|_| StarryError::NoMemory)?;
        Ok(Self { allocator, inner })
    }
}

impl<A: ptg::FrameAllocator> NestedPageTableOps for NptPageTable<A> {
    fn root_paddr(&self) -> PhysAddr {
        self.inner.root_paddr()
    }

    fn levels(&self) -> usize {
        NptPageTableMetadata::LEVEL_BITS.len()
    }

    fn alloc_frame(&self) -> Option<PhysAddr> {
        self.allocator.alloc_frame()
    }

    fn dealloc_frame(&self, paddr: PhysAddr) {
        self.allocator.dealloc_frame(paddr);
    }

    fn phys_to_virt(&self, paddr: PhysAddr) -> VirtAddr {
        VirtAddr::from_ptr_of(self.allocator.phys_to_virt(paddr))
    }

    fn map(
        &mut self,
        vaddr: GuestPhysAddr,
        paddr: PhysAddr,
        size: PageSize,
        flags: MappingFlags,
    ) -> AddrSpaceResult {
        self.inner
            .map_page(
                ptg::VirtAddr::from_usize(vaddr.as_usize()),
                paddr,
                size.into(),
                flags,
            )
            .map_err(map_paging_error)?;
        Ok(())
    }

    fn unmap(
        &mut self,
        vaddr: GuestPhysAddr,
    ) -> AddrSpaceResult<(PhysAddr, MappingFlags, PageSize)> {
        let (paddr, flags, raw_size) = self
            .inner
            .unmap_page(ptg::VirtAddr::from_usize(vaddr.as_usize()))
            .map_err(map_paging_error)?;
        let size = decode_page_size(raw_size).map_err(map_paging_error)?;
        Ok((paddr, flags, size))
    }

    fn map_linear(
        &mut self,
        vaddr: GuestPhysAddr,
        paddr: PhysAddr,
        size: usize,
        flags: MappingFlags,
        allow_huge: bool,
    ) -> AddrSpaceResult {
        self.inner
            .map_linear_pages(
                ptg::VirtAddr::from_usize(vaddr.as_usize()),
                paddr,
                size,
                flags,
                allow_huge,
            )
            .map_err(map_paging_error)?;
        Ok(())
    }

    fn unmap_region(&mut self, start: GuestPhysAddr, size: usize) -> AddrSpaceResult {
        self.inner
            .unmap(ptg::VirtAddr::from_usize(start.as_usize()), size)
            .map_err(map_paging_error)?;
        Ok(())
    }

    fn remap(&mut self, start: GuestPhysAddr, paddr: PhysAddr, flags: MappingFlags) -> bool {
        let aligned = GuestPhysAddr::from(start.as_usize() & !(PAGE_SIZE_4K - 1));
        let _ = self.unmap(aligned);
        self.map(aligned, paddr, PageSize::Size4K, flags).is_ok()
    }

    fn protect_region(
        &mut self,
        start: GuestPhysAddr,
        size: usize,
        new_flags: MappingFlags,
    ) -> bool {
        let Some(end) = start.as_usize().checked_add(size) else {
            return false;
        };
        let mut cursor = start;
        while cursor.as_usize() < end {
            let Ok(step) = self
                .inner
                .protect_page(ptg::VirtAddr::from_usize(cursor.as_usize()), new_flags)
            else {
                return false;
            };
            cursor += step;
        }
        true
    }

    fn query(&self, vaddr: GuestPhysAddr) -> AddrSpaceResult<(PhysAddr, MappingFlags, PageSize)> {
        let (paddr, flags, raw_size) = self
            .inner
            .query(ptg::VirtAddr::from_usize(vaddr.as_usize()))
            .map_err(map_paging_error)?;
        let size = decode_page_size(raw_size).map_err(map_paging_error)?;
        Ok((paddr, flags, size))
    }
}

/// Authorized guest-physical mapping grant paired with its backing lease `L`.
pub struct AuthorizedExtent<L> {
    mapping: LinearMapping,
    _lease: L,
}

impl<L> AuthorizedExtent<L> {
    /// Creates an authorized page-aligned guest extent whose physical backing is
    /// kept alive by `lease` until the enclosing [`SvmMappingSnapshot`] retires.
    ///
    /// # Safety
    /// The caller (trusted MM or kernel page owner) must guarantee that `host`
    /// points to `size` bytes of valid memory authorized for `flags` and kept
    /// live and unaliased for conflicting host reclamation as long as `lease`
    /// remains alive.
    pub unsafe fn new(
        guest: GuestPhysAddr,
        host: PhysAddr,
        size: usize,
        flags: MappingFlags,
        lease: L,
    ) -> StarryResult<Self> {
        if size == 0
            || !guest.as_usize().is_multiple_of(PAGE_SIZE_4K)
            || !host.as_usize().is_multiple_of(PAGE_SIZE_4K)
            || !size.is_multiple_of(PAGE_SIZE_4K)
            || guest.as_usize().checked_add(size).is_none()
            || host.as_usize().checked_add(size).is_none()
        {
            return Err(StarryError::InvalidInput);
        }
        Ok(Self {
            mapping: LinearMapping {
                guest,
                host,
                size,
                flags,
            },
            _lease: lease,
        })
    }
}

/// Immutable snapshot of authorized guest memory extents retained by [`Stage2Root`].
pub struct SvmMappingSnapshot<L> {
    extents: Vec<AuthorizedExtent<L>>,
}

impl<L> SvmMappingSnapshot<L> {
    /// Packages pre-authorized extents into an immutable [`MappingOwner`] snapshot.
    pub fn new(extents: Vec<AuthorizedExtent<L>>) -> Self {
        Self { extents }
    }

    /// Number of retained backing leases in this snapshot.
    pub fn len(&self) -> usize {
        self.extents.len()
    }

    /// Whether this snapshot holds zero extents.
    pub fn is_empty(&self) -> bool {
        self.extents.is_empty()
    }
}

// SAFETY: Every `AuthorizedExtent` in `self.extents` was constructed via
// `AuthorizedExtent::new`, which verified page alignment and retained `_lease`
// inside `self.extents`. `Stage2Root` drops its page table before dropping
// `SvmMappingSnapshot`, keeping every backing lease alive until hardware
// invalidation completes and the displaced `Stage2Root` is dropped.
unsafe impl<L> MappingOwner for SvmMappingSnapshot<L> {
    fn mappings(&self) -> impl Iterator<Item = LinearMapping> {
        self.extents.iter().map(|extent| extent.mapping)
    }
}

/// Candidate or retired AMD NPT root paired with its [`SvmMappingSnapshot`].
pub type StagedNptRoot<L, A = PagingAllocator> = Stage2Root<NptPageTable<A>, SvmMappingSnapshot<L>>;

/// Live AMD NPT second-stage address space paired with its active
/// [`SvmMappingSnapshot`] backing leases.
///
/// Encapsulating both objects prevents safe callers from running a vCPU against
/// an arbitrary unowned `PhysAddr` or dropping backing page leases while the
/// root remains installed.
pub struct ActiveSvmStage2<L, A: ptg::FrameAllocator = PagingAllocator> {
    space: AddrSpace<NptPageTable<A>>,
    owner: SvmMappingSnapshot<L>,
}

impl<L, A: ptg::FrameAllocator> ActiveSvmStage2<L, A> {
    /// Constructs and populates an initial AMD NPT root from an authorized snapshot.
    pub fn new(
        table: NptPageTable<A>,
        base: GuestPhysAddr,
        size: usize,
        owner: SvmMappingSnapshot<L>,
    ) -> AddrSpaceResult<Self> {
        let mut space = AddrSpace::new_empty(table, base, size)?;
        Stage2Root::populate_inactive(&mut space, &owner)?;
        Ok(Self { space, owner })
    }

    /// Atomically swaps in a prepared [`StagedNptRoot`] and returns the
    /// displaced root so its backing leases stay alive until all enabled CPUs
    /// finish [`axvm_execution::CpuSet::invalidate_all`].
    #[must_use]
    pub fn replace(&mut self, staged: StagedNptRoot<L, A>) -> StagedNptRoot<L, A> {
        staged.replace(&mut self.space, &mut self.owner)
    }

    /// Translates a guest physical address through the active NPT hierarchy.
    pub fn translate(&self, gpa: GuestPhysAddr) -> Option<PhysAddr> {
        self.space.translate(gpa)
    }

    /// Active retained snapshot of backing page leases.
    pub fn owner(&self) -> &SvmMappingSnapshot<L> {
        &self.owner
    }

    pub(crate) fn root_paddr(&self) -> PhysAddr {
        self.space.page_table_root()
    }
}

fn decode_page_size(size: usize) -> ptg::PagingResult<PageSize> {
    match size {
        0x1000 => Ok(PageSize::Size4K),
        0x10_0000 => Ok(PageSize::Size1M),
        0x20_0000 => Ok(PageSize::Size2M),
        0x4000_0000 => Ok(PageSize::Size1G),
        _ => Err(ptg::PagingError::invalid_size(
            "unsupported nested page size",
        )),
    }
}

fn map_paging_error(err: ptg::PagingError) -> MappingError {
    match err {
        ptg::PagingError::MappingConflict { .. } => MappingError::AlreadyExists,
        ptg::PagingError::AlignmentError { .. }
        | ptg::PagingError::AddressOverflow { .. }
        | ptg::PagingError::InvalidSize { .. }
        | ptg::PagingError::InvalidRange { .. } => MappingError::InvalidParam,
        ptg::PagingError::NoMemory
        | ptg::PagingError::HierarchyError { .. }
        | ptg::PagingError::StaleHugeSplit { .. }
        | ptg::PagingError::StaleMapDeposit { .. }
        | ptg::PagingError::BreakBeforeMakeDomainUnavailable
        | ptg::PagingError::BreakBeforeMakeShootdownFailed
        | ptg::PagingError::UnconfirmedHugeSplitRetirement
        | ptg::PagingError::NotMapped => MappingError::BadState,
    }
}
