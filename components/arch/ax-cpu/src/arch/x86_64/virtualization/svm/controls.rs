//! AMD guest/host control pages and interception maps.

use super::{
    super::{Backend, bitmaps, memory::ControlRegion},
    Vmcb, VmcbCleanBits, VmcbImage, VmcbTlbControl,
};
use crate::{
    PhysAddr,
    virtualization::{ControlMemory, VirtualizationError},
};

/// AMD SVM hardware capabilities decoded from `CPUID.8000_000AH`
/// (AMD64 APM Vol. 3 Appendix E.4.9).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SvmFeatures {
    /// Maximum non-zero guest ASID (`EBX - 1` when `EBX >= 2`, else `0`).
    /// ASID `0` is reserved for the host (AMD64 APM Vol. 2 §15.16).
    pub max_guest_asid: u32,
    /// `EDX[0]`: Nested Paging (`NP`).
    pub nested_paging: bool,
    /// `EDX[3]`: Next-RIP Save (`NRIPS`).
    pub nrip_save: bool,
    /// `EDX[5]`: VMCB Clean Bits (`VmcbClean`).
    pub vmcb_clean: bool,
    /// `EDX[6]`: Flush by ASID (`FlushByAsid`).
    pub flush_by_asid: bool,
}

impl SvmFeatures {
    /// Decodes raw `CPUID.8000_000AH` `EBX` (number of ASIDs) and `EDX`
    /// feature flags without executing `CPUID`.
    pub const fn decode(ebx: u32, edx: u32) -> Self {
        Self {
            max_guest_asid: if ebx >= 2 { ebx - 1 } else { 0 },
            nested_paging: edx & (1 << 0) != 0,
            nrip_save: edx & (1 << 3) != 0,
            vmcb_clean: edx & (1 << 5) != 0,
            flush_by_asid: edx & (1 << 6) != 0,
        }
    }

    /// Queries `CPUID.8000_0000H` and `CPUID.8000_000AH` on the current CPU.
    pub fn current() -> Self {
        use core::arch::x86_64::__cpuid;
        if __cpuid(0x8000_0000).eax < 0x8000_000a {
            return Self::default();
        }
        let leaf = __cpuid(0x8000_000a);
        Self::decode(leaf.ebx, leaf.edx)
    }
}

/// Host-provided storage for AMD virtualization controls.
pub struct SvmControlMemory<M: ControlMemory> {
    /// One page for guest control and saved state.
    pub guest: M,
    /// One page for the host VMLOAD/VMSAVE bank.
    pub host: M,
    /// Three physically contiguous pages for I/O permissions.
    pub io_permissions: M,
    /// Two physically contiguous pages for MSR permissions.
    pub msr_permissions: M,
}

/// Retains all memory used by one synchronous AMD guest entry.
pub struct SvmControls<M: ControlMemory> {
    guest: Vmcb<M>,
    host: Vmcb<M>,
    io: ControlRegion<M>,
    msr: ControlRegion<M>,
    next_entry_tlb: Option<(VmcbTlbControl, VmcbCleanBits)>,
}

impl<M: ControlMemory> SvmControls<M> {
    /// Validates and initializes inactive storage, intercepting all ports/MSRs.
    pub fn new(memory: SvmControlMemory<M>) -> Result<Self, VirtualizationError> {
        let guest = Vmcb::new(memory.guest)?;
        let host = Vmcb::new(memory.host)?;
        let mut io = ControlRegion::new(memory.io_permissions, 3 * 4096, 4096)?;
        let mut msr = ControlRegion::new(memory.msr_permissions, 2 * 4096, 4096)?;
        io.fill(0xff);
        msr.fill(0xff);
        Ok(Self {
            guest,
            host,
            io,
            msr,
            next_entry_tlb: None,
        })
    }
    /// Clears a stopped guest image while retaining all control-memory leases.
    /// The caller must configure the image again before entering that guest.
    pub fn reset_guest_image(&mut self) {
        self.next_entry_tlb = None;
        self.guest.reset();
    }

    /// Configures TLB invalidation and VMCB clean-field caching for the next
    /// [`super::super::Vcpu::run`] only. Subsequent entries automatically
    /// revert to [`VmcbTlbControl::FlushAll`] with empty clean bits unless
    /// re-armed, and [`super::super::Vcpu::unbind`] discards any unconsumed
    /// setting.
    ///
    /// When `tlb` requests [`VmcbTlbControl::FlushGuest`] or
    /// [`VmcbTlbControl::FlushGuestNonGlobal`] on a processor without
    /// [`SvmFeatures::flush_by_asid`], [`super::super::Vcpu::run`] upgrades the
    /// flush to [`VmcbTlbControl::FlushAll`]. When `clean` is non-empty on a
    /// processor without [`SvmFeatures::vmcb_clean`],
    /// [`super::super::Vcpu::run`] masks `VMCB.control.clean_bits` to `0`.
    ///
    /// # Safety
    /// - [`VmcbTlbControl::DoNothing`] requires that no stale guest or nested
    ///   page-table translation exists for `VMCB.control.guest_asid` on the
    ///   bound physical CPU since its most recent flush.
    /// - Any bit set in `clean` requires that this exact guest VMCB was the
    ///   most recent VMCB executed via `VMRUN` on the bound physical CPU, and
    ///   that every hardware-cached VMCB field covered by that bit is unchanged
    ///   since that `VMRUN` (AMD64 APM Vol. 2 §15.15.2).
    pub unsafe fn arm_next_entry_tlb(&mut self, tlb: VmcbTlbControl, clean: VmcbCleanBits) {
        self.next_entry_tlb = Some((tlb, clean));
    }

    pub(crate) fn take_next_entry_tlb(&mut self) -> (VmcbTlbControl, VmcbCleanBits) {
        self.next_entry_tlb
            .take()
            .unwrap_or((VmcbTlbControl::FlushAll, VmcbCleanBits::empty()))
    }

    /// Returns the guest VMCB physical address.
    pub fn guest_address(&self) -> PhysAddr {
        self.guest.physical_address()
    }
    /// Returns the retained host VMLOAD/VMSAVE page address.
    pub fn host_address(&self) -> PhysAddr {
        self.host.physical_address()
    }
    /// Borrows the inactive guest VMCB image.
    pub fn image(&self) -> &VmcbImage {
        self.guest.image()
    }
    /// Exclusively borrows the inactive guest VMCB image.
    pub fn image_mut(&mut self) -> &mut VmcbImage {
        self.guest.image_mut()
    }
    /// Returns the IOPM physical address.
    pub fn io_address(&self) -> PhysAddr {
        self.io.physical_address()
    }
    /// Returns the MSRPM physical address.
    pub fn msr_address(&self) -> PhysAddr {
        self.msr.physical_address()
    }
    /// Sets every representable MSR's read/write interception bit.
    pub fn intercept_all_msrs(&mut self, intercept: bool) {
        self.msr.fill(if intercept { 0xff } else { 0 });
    }
    /// Sets one port's interception bit while guest execution is stopped.
    pub fn set_io_intercept(&mut self, port: u16, intercept: bool) {
        self.io.set_bit(usize::from(port), intercept);
    }
    /// Validates and updates a complete port range without partial failure.
    pub fn set_io_range(
        &mut self,
        first: u16,
        count: u32,
        intercept: bool,
    ) -> Result<(), VirtualizationError> {
        for port in bitmaps::port_range(first, count)? {
            self.set_io_intercept(port as u16, intercept);
        }
        Ok(())
    }
    /// Updates a representable MSR read-interception bit.
    pub fn set_msr_read_intercept(
        &mut self,
        msr: u32,
        intercept: bool,
    ) -> Result<(), VirtualizationError> {
        bitmaps::set_msr(&mut self.msr, Backend::Svm, msr, false, intercept)
    }
    /// Updates a representable MSR write-interception bit.
    pub fn set_msr_write_intercept(
        &mut self,
        msr: u32,
        intercept: bool,
    ) -> Result<(), VirtualizationError> {
        bitmaps::set_msr(&mut self.msr, Backend::Svm, msr, true, intercept)
    }
}
