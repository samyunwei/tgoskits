//! Hardware-handle-free per-CPU AMD SVM ASID generation allocator, cross-CPU
//! ASID slot tracker, and VMCB clean-field state machine.

#![forbid(unsafe_code)]

use alloc::boxed::Box;

use ax_cpu::virtualization::{SvmFeatures, VmcbCleanBits, VmcbTlbControl};

use super::nested::NestedRootSnapshot;
use crate::{StarryError, StarryResult};

/// Maximum physical CPU index tracked inline per vCPU, matching
/// `axvm_execution::CpuSet`'s `usize` bitmask capacity.
pub(super) const MAX_TRACKED_CPUS: usize = usize::BITS as usize;

/// VMCB field groups tracked and invalidated explicitly by `svm.rs`
/// (AMD64 APM Vol. 2 §15.15.2 Table 15-4).
pub(super) const VMCB_TRACKED_CLEAN: VmcbCleanBits = VmcbCleanBits::from_bits_truncate(
    VmcbCleanBits::INTERCEPTS.bits()
        | VmcbCleanBits::IOPM.bits()
        | VmcbCleanBits::ASID.bits()
        | VmcbCleanBits::TPR.bits()
        | VmcbCleanBits::NP.bits()
        | VmcbCleanBits::CR_X.bits()
        | VmcbCleanBits::DR_X.bits()
        | VmcbCleanBits::DT.bits()
        | VmcbCleanBits::SEG.bits()
        | VmcbCleanBits::CR2.bits(),
);

/// Per-physical-CPU SVM capability cache, ASID generation allocator, and
/// last-executed VMCB identifier.
///
/// Accessed exclusively on the owning processor while pinned with local IRQs
/// masked inside `HostOps::with_pin` or `PreemptIrqSaveGuard`.
pub(super) struct SvmCpuLocal {
    pub(super) caps: Option<SvmFeatures>,
    asid_generation: u64,
    next_asid: u32,
    last_vmcb_id: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CpuAsidSlot {
    asid: u32,
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PreparedSvmEntry {
    pub(super) cpu_id: usize,
    pub(super) guest_asid: u32,
    pub(super) asid_generation: u64,
    pub(super) snapshot: NestedRootSnapshot,
    pub(super) tlb_control: VmcbTlbControl,
    pub(super) same_vmcb_on_cpu: bool,
    pub(super) vmcb_clean: bool,
}

pub(super) struct SvmTlbState {
    vmcb_id: u64,
    pub(super) guest_asid: u32,
    cpu_slots: Box<[CpuAsidSlot; MAX_TRACKED_CPUS]>,
    last_cpu_id: Option<usize>,
    pub(super) last_npt: Option<NestedRootSnapshot>,
    pub(super) tlb_flush_pending: bool,
    pub(super) clean_bits: VmcbCleanBits,
    #[cfg(all(test, axtest))]
    pub(super) last_tlb_control: VmcbTlbControl,
    #[cfg(all(test, axtest))]
    pub(super) last_clean_bits: VmcbCleanBits,
}

impl SvmTlbState {
    pub(super) fn try_new(vmcb_id: u64) -> StarryResult<Self> {
        let cpu_slots = Box::try_new([CpuAsidSlot::default(); MAX_TRACKED_CPUS])
            .map_err(|_| StarryError::NoMemory)?;
        Ok(Self {
            vmcb_id,
            guest_asid: 1,
            cpu_slots,
            last_cpu_id: None,
            last_npt: None,
            tlb_flush_pending: true,
            clean_bits: VmcbCleanBits::empty(),
            #[cfg(all(test, axtest))]
            last_tlb_control: VmcbTlbControl::FlushAll,
            #[cfg(all(test, axtest))]
            last_clean_bits: VmcbCleanBits::empty(),
        })
    }

    pub(super) const fn effective_clean_bits(&self, prepared: &PreparedSvmEntry) -> VmcbCleanBits {
        if prepared.vmcb_clean && prepared.same_vmcb_on_cpu {
            self.clean_bits
        } else {
            VmcbCleanBits::empty()
        }
    }
}

impl SvmCpuLocal {
    pub(super) const fn new() -> Self {
        Self {
            caps: None,
            asid_generation: 1,
            next_asid: 1,
            last_vmcb_id: 0,
        }
    }

    pub(super) fn prepare_entry(
        &mut self,
        cpu_id: usize,
        caps: SvmFeatures,
        tlb: &mut SvmTlbState,
        snapshot: NestedRootSnapshot,
    ) -> PreparedSvmEntry {
        if cpu_id >= MAX_TRACKED_CPUS {
            if tlb.guest_asid != 1 {
                tlb.guest_asid = 1;
                tlb.clean_bits.remove(VmcbCleanBits::ASID);
            }
            if tlb.last_npt != Some(snapshot) {
                tlb.clean_bits.remove(VmcbCleanBits::NP);
            }
            return PreparedSvmEntry {
                cpu_id,
                guest_asid: 1,
                asid_generation: self.asid_generation,
                snapshot,
                tlb_control: VmcbTlbControl::FlushAll,
                same_vmcb_on_cpu: false,
                vmcb_clean: false,
            };
        }

        let max_asid = caps.max_guest_asid.max(1);
        let flush_op = if caps.flush_by_asid {
            VmcbTlbControl::FlushGuest
        } else {
            VmcbTlbControl::FlushAll
        };
        let same_cpu = tlb.last_cpu_id == Some(cpu_id);
        let existing_slot = Some(tlb.cpu_slots[cpu_id]).filter(|slot| {
            slot.generation == self.asid_generation && (1..=max_asid).contains(&slot.asid)
        });

        let (guest_asid, asid_generation, need_flush) = match existing_slot {
            Some(slot) if same_cpu => {
                let npt_changed = tlb.last_npt != Some(snapshot);
                (
                    slot.asid,
                    self.asid_generation,
                    npt_changed || tlb.tlb_flush_pending,
                )
            }
            Some(slot) => {
                // This vCPU already owns `slot.asid` in `cpu_id`'s current
                // generation, but executed on another CPU in the interim (where
                // local `INVLPG`/`MOV CR3` or NPT updates may have occurred).
                // Reuse `slot.asid` without burning `self.next_asid`, and flush
                // this ASID on `cpu_id` before re-entering.
                (slot.asid, self.asid_generation, true)
            }
            None if self.next_asid == 0 || self.next_asid > max_asid => {
                self.asid_generation = self
                    .asid_generation
                    .checked_add(1)
                    .expect("SVM ASID generation overflow");
                self.next_asid = 2;
                (1, self.asid_generation, true)
            }
            None => {
                let asid = self.next_asid;
                self.next_asid += 1;
                (asid, self.asid_generation, true)
            }
        };

        if tlb.guest_asid != guest_asid {
            tlb.guest_asid = guest_asid;
            tlb.clean_bits.remove(VmcbCleanBits::ASID);
        }
        if tlb.last_npt != Some(snapshot) {
            tlb.clean_bits.remove(VmcbCleanBits::NP);
        }

        PreparedSvmEntry {
            cpu_id,
            guest_asid,
            asid_generation,
            snapshot,
            tlb_control: if need_flush {
                flush_op
            } else {
                VmcbTlbControl::DoNothing
            },
            same_vmcb_on_cpu: same_cpu && self.last_vmcb_id == tlb.vmcb_id,
            vmcb_clean: caps.vmcb_clean,
        }
    }

    pub(super) fn commit_entry(&mut self, tlb: &mut SvmTlbState, prepared: PreparedSvmEntry) {
        let Some(slot) = tlb.cpu_slots.get_mut(prepared.cpu_id) else {
            self.abort_entry(tlb);
            return;
        };
        self.last_vmcb_id = tlb.vmcb_id;
        *slot = CpuAsidSlot {
            asid: prepared.guest_asid,
            generation: prepared.asid_generation,
        };
        tlb.last_cpu_id = Some(prepared.cpu_id);
        tlb.last_npt = Some(prepared.snapshot);
        tlb.tlb_flush_pending = false;
        tlb.clean_bits = if prepared.vmcb_clean {
            VMCB_TRACKED_CLEAN
        } else {
            VmcbCleanBits::empty()
        };
    }

    pub(super) fn abort_entry(&mut self, tlb: &mut SvmTlbState) {
        self.last_vmcb_id = 0;
        tlb.last_cpu_id = None;
        tlb.clean_bits = VmcbCleanBits::empty();
        tlb.tlb_flush_pending = true;
    }
}

#[cfg(all(test, axtest))]
mod tests {
    use ax_memory_addr::PhysAddr;

    use super::*;

    #[axtest::axtest]
    fn svm_tlb_asid_generations_and_clean_bits_contracts() {
        let caps = SvmFeatures {
            max_guest_asid: 2,
            nested_paging: true,
            nrip_save: true,
            vmcb_clean: true,
            flush_by_asid: true,
        };
        let mut cpu0 = SvmCpuLocal::new();
        let mut cpu1 = SvmCpuLocal::new();
        let mut v1 = SvmTlbState::try_new(101).unwrap();
        let mut v2 = SvmTlbState::try_new(102).unwrap();
        let mut v3 = SvmTlbState::try_new(103).unwrap();
        let snap1 = NestedRootSnapshot {
            root: PhysAddr::from_usize(0x10_000),
            retired_epoch: 1,
        };

        // Initial entry allocates ASID 1 with FlushGuest and zero clean bits.
        let p = cpu0.prepare_entry(0, caps, &mut v1, snap1);
        assert_eq!((p.guest_asid, p.asid_generation), (1, 1));
        assert_eq!(p.tlb_control, VmcbTlbControl::FlushGuest);
        assert_eq!(v1.effective_clean_bits(&p), VmcbCleanBits::empty());
        cpu0.commit_entry(&mut v1, p);

        // Consecutive same-CPU, same-snapshot entry uses DoNothing and full clean bits.
        let p = cpu0.prepare_entry(0, caps, &mut v1, snap1);
        assert_eq!((p.guest_asid, p.asid_generation), (1, 1));
        assert_eq!(p.tlb_control, VmcbTlbControl::DoNothing);
        assert_eq!(v1.effective_clean_bits(&p), VMCB_TRACKED_CLEAN);
        cpu0.commit_entry(&mut v1, p);

        // Repeated cross-CPU bounces (`CPU 0 -> CPU 1 -> CPU 0 -> CPU 1`) reuse
        // each CPU's already-owned ASID within generation 1 without burning
        // `next_asid`, while flushing that ASID and clearing `clean_bits` on
        // every cross-CPU arrival (covering local `INVLPG`/`MOV CR3`).
        for _ in 0..3 {
            let p1 = cpu1.prepare_entry(1, caps, &mut v1, snap1);
            assert_eq!((p1.guest_asid, p1.asid_generation), (1, 1));
            assert_eq!(p1.tlb_control, VmcbTlbControl::FlushGuest);
            assert_eq!(v1.effective_clean_bits(&p1), VmcbCleanBits::empty());
            cpu1.commit_entry(&mut v1, p1);

            let p0 = cpu0.prepare_entry(0, caps, &mut v1, snap1);
            assert_eq!((p0.guest_asid, p0.asid_generation), (1, 1));
            assert_eq!(p0.tlb_control, VmcbTlbControl::FlushGuest);
            assert_eq!(v1.effective_clean_bits(&p0), VmcbCleanBits::empty());
            cpu0.commit_entry(&mut v1, p0);
        }
        assert_eq!(cpu0.next_asid, 2);
        assert_eq!(cpu1.next_asid, 2);

        // Interleaving a second VMCB on CPU 0 still finds ASID 2 available in
        // generation 1, drops clean bits for both transitions, and keeps both
        // ASIDs warm (`DoNothing` when v1 resumes on CPU 0).
        let p = cpu0.prepare_entry(0, caps, &mut v2, snap1);
        assert_eq!((p.guest_asid, p.asid_generation), (2, 1));
        assert_eq!(p.tlb_control, VmcbTlbControl::FlushGuest);
        assert_eq!(v2.effective_clean_bits(&p), VmcbCleanBits::empty());
        cpu0.commit_entry(&mut v2, p);

        let p = cpu0.prepare_entry(0, caps, &mut v1, snap1);
        assert_eq!((p.guest_asid, p.asid_generation), (1, 1));
        assert_eq!(p.tlb_control, VmcbTlbControl::DoNothing);
        assert_eq!(v1.effective_clean_bits(&p), VmcbCleanBits::empty());
        cpu0.commit_entry(&mut v1, p);

        // Third distinct vCPU on CPU 0 exhausts `max_guest_asid = 2`:
        // generation rolls over to 2 and flushes reused ASIDs before entry.
        let p = cpu0.prepare_entry(0, caps, &mut v3, snap1);
        assert_eq!((p.guest_asid, p.asid_generation), (1, 2));
        assert_eq!(p.tlb_control, VmcbTlbControl::FlushGuest);
        cpu0.commit_entry(&mut v3, p);

        let p = cpu0.prepare_entry(0, caps, &mut v1, snap1);
        assert_eq!((p.guest_asid, p.asid_generation), (2, 2));
        assert_eq!(p.tlb_control, VmcbTlbControl::FlushGuest);
        assert!(!v1.clean_bits.contains(VmcbCleanBits::ASID));
        cpu0.commit_entry(&mut v1, p);

        // Same `PhysAddr` with a new retirement epoch (frame recycling ABA)
        // must flush and clear `VmcbCleanBits::NP`.
        let snap1_recycled = NestedRootSnapshot {
            root: snap1.root,
            retired_epoch: 2,
        };
        let p = cpu0.prepare_entry(0, caps, &mut v1, snap1_recycled);
        assert_eq!(p.tlb_control, VmcbTlbControl::FlushGuest);
        assert_eq!(
            v1.effective_clean_bits(&p),
            VMCB_TRACKED_CLEAN.difference(VmcbCleanBits::NP)
        );
        cpu0.commit_entry(&mut v1, p);

        // Out-of-range CPU index (`>= MAX_TRACKED_CPUS`) falls back to
        // uncached `FlushAll` + empty `clean_bits` and forces the next
        // in-range entry to flush as well.
        let mut cpu_oob = SvmCpuLocal::new();
        let p = cpu_oob.prepare_entry(MAX_TRACKED_CPUS, caps, &mut v1, snap1_recycled);
        assert_eq!(p.tlb_control, VmcbTlbControl::FlushAll);
        assert_eq!(v1.effective_clean_bits(&p), VmcbCleanBits::empty());
        cpu_oob.commit_entry(&mut v1, p);
        assert!(v1.tlb_flush_pending);
        assert_eq!(v1.last_cpu_id, None);
        assert_eq!(v1.clean_bits, VmcbCleanBits::empty());

        let p = cpu0.prepare_entry(0, caps, &mut v1, snap1_recycled);
        assert_eq!(p.tlb_control, VmcbTlbControl::FlushGuest);
        assert_eq!(v1.effective_clean_bits(&p), VmcbCleanBits::empty());
        cpu0.commit_entry(&mut v1, p);

        // Processors without `VmcbClean` (`EDX[5] == 0`) keep `DoNothing` on
        // steady same-CPU entries while forcing `clean_bits` to remain empty.
        let no_clean_caps = SvmFeatures {
            vmcb_clean: false,
            ..caps
        };
        let p = cpu0.prepare_entry(0, no_clean_caps, &mut v1, snap1_recycled);
        assert_eq!(p.tlb_control, VmcbTlbControl::DoNothing);
        assert_eq!(v1.effective_clean_bits(&p), VmcbCleanBits::empty());
        cpu0.commit_entry(&mut v1, p);
        assert_eq!(v1.clean_bits, VmcbCleanBits::empty());

        // Failed `VMRUN` abort clears `last_vmcb_id`/`last_cpu_id` and forces
        // `FlushAll` when `FlushByAsid` (`EDX[6]`) is absent.
        let p = cpu0.prepare_entry(0, caps, &mut v1, snap1_recycled);
        assert_eq!(p.tlb_control, VmcbTlbControl::DoNothing);
        cpu0.abort_entry(&mut v1);
        let no_asid_flush = SvmFeatures {
            flush_by_asid: false,
            ..caps
        };
        let p = cpu0.prepare_entry(0, no_asid_flush, &mut v1, snap1_recycled);
        assert_eq!(p.tlb_control, VmcbTlbControl::FlushAll);
        assert_eq!(v1.effective_clean_bits(&p), VmcbCleanBits::empty());
    }
}
