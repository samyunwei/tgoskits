//! StarryOS AMD SVM execution call sites adapted to `axvm-execution` (`#3543` Step C).
//!
//! Migrates the three `#3541` responsibilities identified in `#3543` onto the
//! shared backend-neutral interfaces introduced in Step B and Step C:
//! - Per-CPU SVM hardware enablement (`EFER.SVME` + `VM_HSAVE_PA`) via
//!   [`CpuState`] and [`CpuSet`];
//! - Exclusive run sessions, pinned `bind -> run -> unbind`, and single-shot
//!   scalar `IN` completion via [`axvm_execution::Vm`],
//!   [`axvm_execution::Vcpu`], [`RunSession`], [`HostOps`], and
//!   [`axvm_execution::Loaded`];
//! - `SvmExitInfo` translation into [`VmExit`], keeping string/`REP` port I/O
//!   and SVM-only exits in [`VmExit::Arch`] without referencing any Intel types.

use ax_cpu::virtualization::{
    Backend as CpuBackend, ControlMemory, Exit as CpuExit, GuestXstate, PerCpu, Readable,
    RunError as CpuRunError, SvmControlMemory, SvmExitCode, SvmExitInfo, Vcpu as CpuVcpu,
    VcpuControlMemory, VirtualizationError, Writeable, XstateLayout,
};
use ax_memory_addr::{PAGE_SIZE_4K, PhysAddr};
use ax_runtime::{hal::percpu::this_cpu_id, irq::notify_cpu};
use axaddrspace::{MappingFlags, NestedPageTableOps};
use axvm_execution::{
    Backend as ExecutionBackend, CpuSet, CpuState, GuestMode, HostOps, IoReadExit, IoWriteExit,
    NestedPageFaultExit, RetirementFailure, RunError, RunSession, VcpuRunResult, VmExit,
};
use axvm_types::{
    AccessWidth, GuestPhysAddr, Port, VmArchPerCpuOps, VmBackendError, VmBackendResult,
};

use super::stage2::{ActiveSvmStage2, SvmPages};
use crate::{
    StarryError, StarryResult,
    sync::{PreemptIrqSaveGuard, RawSpinLock},
};

const MAX_SVM_HOST_CPUS: usize = usize::BITS as usize;
const DEFAULT_GUEST_ASID: u32 = 1;
const EFER_SVME: u64 = 1 << 12;

/// Per-CPU AMD SVM hardware owner (`EFER.SVME` and `VM_HSAVE_PA`) managed by [`CpuState`].
pub struct StarrySvmPerCpu {
    percpu: PerCpu<SvmPages>,
}

impl VmArchPerCpuOps for StarrySvmPerCpu {
    fn new(_cpu_id: usize) -> VmBackendResult<Self> {
        if CpuBackend::detect() != Some(CpuBackend::Svm) {
            return Err(VmBackendError::Unsupported);
        }
        let hsave = SvmPages::alloc(1).map_err(|_| VmBackendError::OutOfMemory)?;
        let percpu = PerCpu::new(hsave).map_err(|_| VmBackendError::InvalidState)?;
        Ok(Self { percpu })
    }

    fn is_enabled(&self) -> bool {
        self.percpu.is_enabled()
    }

    fn hardware_enable(&mut self) -> VmBackendResult {
        // SAFETY: `ensure_current_cpu_svm_enabled` invokes `CpuState::enable`
        // exclusively while holding the local CPU's `RawSpinLock::lock_irqsave`
        // guard on `this_cpu_id()`, preventing migration and masking local IRQs.
        unsafe { self.percpu.enable() }.map_err(|_| VmBackendError::InvalidState)
    }

    fn hardware_disable(&mut self) -> VmBackendResult {
        // SAFETY: Called only on the owning physical CPU with local IRQs masked
        // after all guest bindings on that CPU have retired.
        unsafe { self.percpu.disable() }.map_err(|_| VmBackendError::InvalidState)
    }
}

struct PerCpuSlot(CpuState<StarrySvmPerCpu>);

// SAFETY: Slot `SVM_PER_CPU[cpu]` is initialized and mutated exclusively on
// physical `cpu` while holding that slot's `lock_irqsave()` spinlock.
unsafe impl Send for PerCpuSlot {}

static SVM_CPU_SET: CpuSet = CpuSet::new();
static SVM_PER_CPU: [RawSpinLock<PerCpuSlot>; MAX_SVM_HOST_CPUS] =
    [const { RawSpinLock::new(PerCpuSlot(CpuState::empty())) }; MAX_SVM_HOST_CPUS];

/// Returns the shared [`CpuSet`] tracking host CPUs with enabled SVM state.
pub fn svm_cpu_set() -> &'static CpuSet {
    &SVM_CPU_SET
}

/// Lazily initializes and enables AMD SVM on the calling physical CPU and
/// publishes it into [`svm_cpu_set`].
pub fn ensure_current_cpu_svm_enabled() -> StarryResult<usize> {
    let _pin = PreemptIrqSaveGuard::new();
    let cpu = this_cpu_id();
    if SVM_CPU_SET.enabled(cpu) {
        return Ok(cpu);
    }
    let slot = SVM_PER_CPU
        .get(cpu)
        .ok_or(StarryError::OperationNotSupported)?;
    let mut guard = slot.lock_irqsave();
    if !SVM_CPU_SET.enabled(cpu) {
        guard
            .0
            .init(cpu)
            .map_err(|_| StarryError::OperationNotSupported)?;
        guard
            .0
            .enable(cpu)
            .map_err(|_| StarryError::OperationNotSupported)?;
        if !SVM_CPU_SET.mark_enabled(cpu) {
            return Err(StarryError::OperationNotSupported);
        }
    }
    Ok(cpu)
}

/// Requests exit of a running guest via [`GuestMode`] and delivers a cross-CPU
/// IPI through Starry's runtime when the first remote kick wins publication.
pub fn kick_svm_vcpu(mode: &GuestMode) {
    let _pin = PreemptIrqSaveGuard::new();
    if let Some(target_cpu) = mode.request_exit(this_cpu_id())
        && let Err(err) = notify_cpu(target_cpu)
    {
        warn!("failed to notify SVM vCPU on CPU {target_cpu}: {err:?}");
    }
}

/// Pending port-I/O completion committed at most once on the next bound entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvmIoCompletion {
    /// Scalar `IN AL/AX/EAX` value to merge into `RAX` before advancing `RIP`.
    ScalarPortRead {
        width: AccessWidth,
        value: u32,
        next_rip: u64,
    },
    /// Completed scalar `OUT` whose `RIP` advances once device service succeeds.
    ScalarPortWrite { next_rip: u64 },
}

/// Decoded string/`REP` `INS`/`OUTS` metadata carried in [`SvmArchExit::PortIoString`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvmStringIoExit {
    pub port: Port,
    pub width: AccessWidth,
    pub is_in: bool,
    pub is_repeat: bool,
    pub address_bytes: u8,
    pub segment: u8,
    pub next_rip: u64,
}

/// SVM-specific exits preserved inside [`VmExit::Arch`] for Step C.
#[derive(Clone, Copy, Debug)]
pub enum SvmArchExit {
    /// `(REP) INS / OUTS` exit awaiting string-I/O memory/device service.
    PortIoString(SvmStringIoExit),
    /// Guest virtual interrupt window opened (`VMEXIT_VINTR`).
    InterruptWindow,
    /// Nested page fault with reserved-bit violation (`EXITINFO1.RSVD`).
    NptMisconfig { addr: GuestPhysAddr, info1: u64 },
    /// Any other architectural SVM exit (`CPUID`, `MSR`, `CR`, unknown code).
    Raw(SvmExitInfo),
}

/// Errors returned by the StarryOS SVM backend adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvmBackendFailure {
    /// CPU backend did not match AMD SVM.
    WrongArchitecture,
    /// `ax_cpu::virtualization::Vcpu::bind` failed before hardware entry.
    Bind(VirtualizationError),
    /// `ax_cpu::virtualization::Vcpu::run` failed before delivering an exit.
    Entry(CpuRunError),
    /// `ax_cpu::virtualization::Vcpu::unbind` failed during retirement.
    Unbind(VirtualizationError),
    /// Hardware returned an invalid `IOIO` operand/address width encoding.
    MalformedIoExit(u64),
}

/// Applies a single-shot scalar port-read completion to `rax` and returns `(new_rax, next_rip)`.
///
/// Follows x86-64 architectural accumulator rules: 8-bit `IN AL` and 16-bit
/// `IN AX` preserve upper `RAX` bits, whereas 32-bit `IN EAX` zero-extends to
/// 64 bits.
pub fn apply_scalar_io_completion(rax: u64, completion: SvmIoCompletion) -> (u64, u64) {
    match completion {
        SvmIoCompletion::ScalarPortRead {
            width,
            value,
            next_rip,
        } => {
            let merged = match width {
                AccessWidth::Byte => (rax & !0xff) | u64::from(value as u8),
                AccessWidth::Word => (rax & !0xffff) | u64::from(value as u16),
                AccessWidth::Dword | AccessWidth::Qword => u64::from(value),
            };
            (merged, next_rip)
        }
        SvmIoCompletion::ScalarPortWrite { next_rip } => (rax, next_rip),
    }
}

/// Translates an `ax-cpu` [`SvmExitInfo`] and stopped guest `rax` into Step C's
/// shared [`VmExit`], returning an optional immediate `RIP` update for exits
/// such as `HLT` that complete prior to returning from the bound scope.
pub fn classify_svm_exit(
    exit: SvmExitInfo,
    rax: u64,
) -> Result<(VmExit<SvmArchExit>, Option<u64>), SvmBackendFailure> {
    let sequential_next_rip = |fallback_len: u64| -> u64 {
        if exit.exit_info_2 != 0 {
            exit.exit_info_2
        } else if exit.guest_next_rip != 0 {
            exit.guest_next_rip
        } else {
            exit.guest_rip.wrapping_add(fallback_len)
        }
    };

    match exit.exit_code {
        Ok(SvmExitCode::Ioio) => {
            let info1 = exit.exit_info_1;
            let is_in = info1 & 1 != 0;
            let is_string = info1 & (1 << 2) != 0;
            let is_repeat = info1 & (1 << 3) != 0;
            let width = match (info1 >> 4) & 0x7 {
                1 => AccessWidth::Byte,
                2 => AccessWidth::Word,
                4 => AccessWidth::Dword,
                _ => return Err(SvmBackendFailure::MalformedIoExit(info1)),
            };
            let port = Port::new(((info1 >> 16) & 0xffff) as u16);
            // AMD APM Vol. 2 §15.10.2 guarantees EXITINFO2 holds the next RIP on IOIO.
            let next_rip = sequential_next_rip(1);

            if is_string {
                let address_bytes = match (info1 >> 7) & 0x7 {
                    1 => 2,
                    2 => 4,
                    4 => 8,
                    _ => return Err(SvmBackendFailure::MalformedIoExit(info1)),
                };
                let segment = ((info1 >> 10) & 0x7) as u8;
                return Ok((
                    VmExit::Arch(SvmArchExit::PortIoString(SvmStringIoExit {
                        port,
                        width,
                        is_in,
                        is_repeat,
                        address_bytes,
                        segment,
                        next_rip,
                    })),
                    None,
                ));
            }

            if is_in {
                Ok((
                    VmExit::PortIoRead {
                        exit: IoReadExit { port, width },
                        next_rip,
                    },
                    None,
                ))
            } else {
                let data = match width {
                    AccessWidth::Byte => rax & 0xff,
                    AccessWidth::Word => rax & 0xffff,
                    AccessWidth::Dword | AccessWidth::Qword => rax & 0xffff_ffff,
                };
                // Per `axvm_execution::VmExit`, I/O continuations advance RIP
                // only after host device service succeeds.
                Ok((
                    VmExit::PortIoWrite {
                        exit: IoWriteExit { port, width, data },
                        next_rip,
                    },
                    None,
                ))
            }
        }
        Ok(SvmExitCode::Npf) => {
            let info1 = exit.exit_info_1;
            let addr = GuestPhysAddr::from_usize(exit.exit_info_2 as usize);
            // Bit 3 (RSVD) reports reserved PTE bits rather than an ordinary fault.
            if info1 & (1 << 3) != 0 {
                return Ok((
                    VmExit::Arch(SvmArchExit::NptMisconfig { addr, info1 }),
                    None,
                ));
            }
            let is_write = info1 & (1 << 1) != 0;
            let is_exec = info1 & (1 << 4) != 0;
            let mut access_flags = MappingFlags::empty();
            if is_write {
                access_flags |= MappingFlags::WRITE;
            }
            if is_exec {
                access_flags |= MappingFlags::EXECUTE;
            }
            if !is_write && !is_exec {
                access_flags |= MappingFlags::READ;
            }
            Ok((
                VmExit::NestedPageFault(NestedPageFaultExit { addr, access_flags }),
                None,
            ))
        }
        Ok(SvmExitCode::Hlt) => {
            let next_rip = if exit.guest_next_rip != 0 {
                exit.guest_next_rip
            } else {
                exit.guest_rip.wrapping_add(1)
            };
            Ok((VmExit::Halt, Some(next_rip)))
        }
        Ok(SvmExitCode::Shutdown) => Ok((VmExit::Shutdown, None)),
        Ok(SvmExitCode::Intr) => Ok((VmExit::Interrupt, None)),
        Ok(SvmExitCode::Vintr) => Ok((VmExit::Arch(SvmArchExit::InterruptWindow), None)),
        Ok(SvmExitCode::Invalid) => Ok((VmExit::FailEntry(usize::MAX), None)),
        _ => Ok((VmExit::Arch(SvmArchExit::Raw(exit)), None)),
    }
}

/// StarryOS SVM hardware vCPU state backed by `ax-cpu` and `SvmPages`.
pub struct StarrySvmHardware {
    cpu: CpuVcpu<SvmPages>,
}

// SAFETY: `StarrySvmHardware` is accessed exclusively through `&mut self` (behind
// a vCPU mutex or exclusive session). Every `bind -> run -> unbind` window runs
// to completion inside `HostOps::with_pin` (`PreemptIrqSaveGuard`) before `&mut`
// can move to another CPU, and `SvmPages` live in the permanent direct mapping.
unsafe impl Send for StarrySvmHardware {}

impl StarrySvmHardware {
    /// Allocates VMCB, HSAVE, IOPM, MSRPM, and XSTATE control pages and builds
    /// an inactive `ax_cpu::virtualization::Vcpu` on an SVM-capable processor.
    pub fn new() -> StarryResult<Self> {
        let _cpu = ensure_current_cpu_svm_enabled()?;
        // SAFETY: Ring-0 execution on an enabled SVM CPU with preemption/IRQs
        // guarded inside `ensure_current_cpu_svm_enabled`.
        let layout = unsafe { XstateLayout::current() };
        let xstate_pages = layout.byte_len().div_ceil(PAGE_SIZE_4K).max(1);
        let xstate = GuestXstate::new(
            layout,
            SvmPages::alloc(xstate_pages)?,
            SvmPages::alloc(xstate_pages)?,
        )
        .map_err(|_| StarryError::InvalidInput)?;
        let controls = SvmControlMemory {
            guest: SvmPages::alloc(1)?,
            host: SvmPages::alloc(1)?,
            io_permissions: SvmPages::alloc(3)?,
            msr_permissions: SvmPages::alloc(2)?,
        };
        // SAFETY: All `SvmPages` leases are freshly zeroed, page-aligned, and
        // exclusively owned on the detected SVM processor.
        let mut cpu = unsafe { CpuVcpu::new(VcpuControlMemory::Svm(controls), xstate) }
            .map_err(|_| StarryError::OperationNotSupported)?;
        if let Some(svm) = cpu.svm_controls_mut() {
            let vmcb = svm.image_mut();
            vmcb.control.guest_asid.set(DEFAULT_GUEST_ASID);
            vmcb.state.efer.set(EFER_SVME);
            vmcb.state.rflags.set(0x2);
        }
        Ok(Self { cpu })
    }

    /// Executes one pinned guest entry using Step C's [`RunSession`] and
    /// [`CpuSet`], installing the authorized `stage2` NPT root, committing any
    /// pending port-I/O completion once after load, and retiring the binding
    /// before returning.
    pub fn step_session<L, A: page_table_generic::FrameAllocator>(
        &mut self,
        session: &mut RunSession<'_, SvmIoCompletion>,
        stage2: &ActiveSvmStage2<L, A>,
        has_pending_signal: impl Fn() -> bool,
    ) -> Result<VcpuRunResult<VmExit<SvmArchExit>>, RunError<SvmBackendFailure>>
    where
        super::stage2::NptPageTable<A>: NestedPageTableOps,
    {
        let mut adapter = PinnedStarrySvm {
            machine: &mut self.cpu,
            npt_root: stage2.root_paddr(),
        };
        session
            .run_once(&SVM_CPU_SET, None, &mut adapter, |host, loaded| {
                if let Some(completion) = loaded.take_completion() {
                    host.commit_completion(completion)?;
                }
                loaded.enter(&has_pending_signal, || false, |_| host.enter_guest_once())
            })?
            .map_err(RunError::Backend)
    }
}

struct PinnedStarrySvm<'a, M: ControlMemory> {
    machine: &'a mut CpuVcpu<M>,
    npt_root: PhysAddr,
}

impl<M: ControlMemory> PinnedStarrySvm<'_, M> {
    fn commit_completion(&mut self, completion: SvmIoCompletion) -> Result<(), SvmBackendFailure> {
        let current_rax = self.machine.registers().rax;
        let (merged_rax, next_rip) = apply_scalar_io_completion(current_rax, completion);
        self.machine.registers_mut().rax = merged_rax;
        let svm = self
            .machine
            .svm_controls_mut()
            .ok_or(SvmBackendFailure::WrongArchitecture)?;
        svm.image_mut().state.rip.set(next_rip);
        Ok(())
    }

    fn enter_guest_once(&mut self) -> Result<VmExit<SvmArchExit>, SvmBackendFailure> {
        {
            let svm = self
                .machine
                .svm_controls_mut()
                .ok_or(SvmBackendFailure::WrongArchitecture)?;
            let vmcb = svm.image_mut();
            vmcb.control.nested_cr3.set(self.npt_root.as_usize() as u64);
            vmcb.control.nested_ctl.set(1);
            if vmcb.control.guest_asid.get() == 0 {
                vmcb.control.guest_asid.set(DEFAULT_GUEST_ASID);
            }
        }
        // SAFETY: `HostOps::with_pin` holds `PreemptIrqSaveGuard` for the whole
        // `run_once` scope (preemption disabled + local IRQs masked on an SVM-
        // enabled CPU in `SVM_CPU_SET`), `Backend::load` bound `self.machine`
        // to this CPU, and `self.npt_root` remains live until `unload()` finishes.
        let raw_exit = unsafe { self.machine.run() }.map_err(SvmBackendFailure::Entry)?;
        let CpuExit::Svm(exit_info) = raw_exit else {
            return Err(SvmBackendFailure::WrongArchitecture);
        };
        let rax = self.machine.registers().rax;
        let (vm_exit, advance_rip) = classify_svm_exit(exit_info, rax)?;
        if let Some(next_rip) = advance_rip {
            let svm = self
                .machine
                .svm_controls_mut()
                .ok_or(SvmBackendFailure::WrongArchitecture)?;
            svm.image_mut().state.rip.set(next_rip);
        }
        Ok(vm_exit)
    }
}

impl<M: ControlMemory> HostOps for PinnedStarrySvm<'_, M> {
    fn with_pin<T>(&mut self, operation: impl FnOnce(&mut Self, usize) -> T) -> T {
        let _guard = PreemptIrqSaveGuard::new();
        operation(self, this_cpu_id())
    }
}

impl<M: ControlMemory> ExecutionBackend for PinnedStarrySvm<'_, M> {
    type Error = SvmBackendFailure;

    fn load(&mut self) -> Result<(), Self::Error> {
        if self.machine.backend() != CpuBackend::Svm {
            return Err(SvmBackendFailure::WrongArchitecture);
        }
        // SAFETY: `HostOps::with_pin` masks local IRQs and pins this thread to
        // `this_cpu_id()`, which `CpuSet::claim` verified is enabled in
        // `SVM_CPU_SET`. The pin stays held until `unload()` completes.
        unsafe { self.machine.bind() }.map_err(SvmBackendFailure::Bind)
    }

    fn unload(&mut self) -> Result<(), Self::Error> {
        // SAFETY: Executed on the original pinned CPU with local IRQs still
        // masked by `HostOps::with_pin` after guest execution has stopped.
        unsafe { self.machine.unbind() }.map_err(SvmBackendFailure::Unbind)
    }

    fn retirement_failed(&mut self, failure: RetirementFailure<Self::Error>) -> ! {
        panic!("unrecoverable StarryOS SVM retirement failure: {failure:?}")
    }
}

#[cfg(test)]
mod tests {
    use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
    use core::sync::atomic::{AtomicUsize, Ordering};

    use axaddrspace::Stage2Root;
    use axvm_execution::{Vcpu as SharedVcpu, Vm as SharedVm};
    use page_table_generic::FrameAllocator;

    use super::*;
    use crate::virt::stage2::{
        ActiveSvmStage2, AuthorizedExtent, NptPageTable, SvmMappingSnapshot,
    };

    struct SimSvmHost {
        cpu: usize,
        loaded: bool,
        fail_unload: bool,
        quarantine_unload: bool,
        rax: u64,
        rip: u64,
        next_exit: Option<SvmExitInfo>,
    }

    impl HostOps for SimSvmHost {
        fn with_pin<T>(&mut self, operation: impl FnOnce(&mut Self, usize) -> T) -> T {
            let _guard = PreemptIrqSaveGuard::new();
            operation(self, self.cpu)
        }
    }

    impl ExecutionBackend for SimSvmHost {
        type Error = SvmBackendFailure;

        fn load(&mut self) -> Result<(), Self::Error> {
            assert!(!self.loaded);
            self.loaded = true;
            Ok(())
        }

        fn unload(&mut self) -> Result<(), Self::Error> {
            assert!(self.loaded);
            if self.fail_unload {
                return Err(SvmBackendFailure::Unbind(
                    VirtualizationError::InstructionFailed,
                ));
            }
            self.loaded = false;
            Ok(())
        }

        fn quarantine(
            &mut self,
            failure: RetirementFailure<Self::Error>,
        ) -> Result<Self::Error, RetirementFailure<Self::Error>> {
            if self.quarantine_unload {
                Ok(failure.first)
            } else {
                Err(failure)
            }
        }

        fn retirement_failed(&mut self, failure: RetirementFailure<Self::Error>) -> ! {
            panic!("unexpected unquarantined failure in test: {failure:?}")
        }
    }

    fn run_simulated_step(
        session: &mut RunSession<'_, SvmIoCompletion>,
        cpus: &CpuSet,
        host: &mut SimSvmHost,
    ) -> Result<VcpuRunResult<VmExit<SvmArchExit>>, RunError<SvmBackendFailure>> {
        session
            .run_once(cpus, Some(host.cpu), host, |h, loaded| {
                if let Some(completion) = loaded.take_completion() {
                    let (rax, next_rip) = apply_scalar_io_completion(h.rax, completion);
                    h.rax = rax;
                    h.rip = next_rip;
                }
                loaded.enter(
                    || false,
                    || false,
                    |_| {
                        let raw = h.next_exit.take().expect("queued SvmExitInfo");
                        let (exit, advance) = classify_svm_exit(raw, h.rax)?;
                        if let Some(next_rip) = advance {
                            h.rip = next_rip;
                        }
                        Ok(exit)
                    },
                )
            })?
            .map_err(RunError::Backend)
    }

    #[test]
    fn scalar_and_string_pio_completion_and_exit_classification_follow_svm_contract() {
        let vm = SharedVm::new();
        let vcpu = SharedVcpu::new();
        let cpus = CpuSet::new();
        assert!(cpus.mark_enabled(0));
        vm.open();

        let mut session = vm.begin_run(&vcpu).expect("claim session");
        let mut host = SimSvmHost {
            cpu: 0,
            loaded: false,
            fail_unload: false,
            quarantine_unload: false,
            rax: 0xdead_beef_cafe_1200,
            rip: 0x1000,
            // IOIO scalar IN AL from port 0x3f8: bit0=1 (IN), bit4=1 (8-bit), port=0x3f8<<16.
            next_exit: Some(SvmExitInfo {
                exit_code: Ok(SvmExitCode::Ioio),
                exit_info_1: (0x03f8 << 16) | (1 << 4) | 1,
                exit_info_2: 0x1002,
                guest_rip: 0x1000,
                guest_next_rip: 0x1002,
            }),
        };

        let first = run_simulated_step(&mut session, &cpus, &mut host).expect("IN exit");
        match first {
            VcpuRunResult::VmExit(VmExit::PortIoRead { exit, next_rip }) => {
                assert_eq!(exit.port.number(), 0x3f8);
                assert_eq!(exit.width, AccessWidth::Byte);
                assert_eq!(next_rip, 0x1002);
                // RIP must stay at the faulting IN until completion commits on next entry.
                assert_eq!(host.rip, 0x1000);
                session
                    .defer(SvmIoCompletion::ScalarPortRead {
                        width: exit.width,
                        value: 0x5a,
                        next_rip,
                    })
                    .expect("queue completion");
                // Second defer while one is pending must be rejected.
                assert!(
                    session
                        .defer(SvmIoCompletion::ScalarPortRead {
                            width: AccessWidth::Byte,
                            value: 0x99,
                            next_rip: 0x1002,
                        })
                        .is_err()
                );
            }
            _ => panic!("expected PortIoRead"),
        }

        // Next run commits 0x5a into AL (preserving upper 56 bits of RAX), advances RIP,
        // and then handles REP OUTSB via VmExit::Arch(SvmArchExit::PortIoString).
        host.next_exit = Some(SvmExitInfo {
            exit_code: Ok(SvmExitCode::Ioio),
            // bit2=1 (STR), bit3=1 (REP), bit4=1 (1B), bit9=1 (64-bit addr), seg=3 (DS), port=0x3f8
            exit_info_1: (0x03f8 << 16) | (3 << 10) | (4 << 7) | (1 << 4) | (1 << 3) | (1 << 2),
            exit_info_2: 0x1004,
            guest_rip: 0x1002,
            guest_next_rip: 0x1004,
        });
        let second = run_simulated_step(&mut session, &cpus, &mut host).expect("REP OUTSB");
        assert_eq!(host.rax, 0xdead_beef_cafe_125a);
        assert_eq!(host.rip, 0x1002);
        match second {
            VcpuRunResult::VmExit(VmExit::Arch(SvmArchExit::PortIoString(str_io))) => {
                assert_eq!(str_io.port.number(), 0x3f8);
                assert!(!str_io.is_in);
                assert!(str_io.is_repeat);
                assert_eq!(str_io.address_bytes, 8);
                assert_eq!(str_io.segment, 3);
                assert_eq!(str_io.next_rip, 0x1004);
            }
            _ => panic!("expected Arch(PortIoString)"),
        }

        // Scalar OUT leaves RIP at 0x1004 until ScalarPortWrite commits on next entry.
        host.rip = 0x1004;
        host.next_exit = Some(SvmExitInfo {
            exit_code: Ok(SvmExitCode::Ioio),
            exit_info_1: (0x03f8 << 16) | (1 << 4),
            exit_info_2: 0x1006,
            guest_rip: 0x1004,
            guest_next_rip: 0x1006,
        });
        match run_simulated_step(&mut session, &cpus, &mut host).expect("OUT exit") {
            VcpuRunResult::VmExit(VmExit::PortIoWrite { exit, next_rip }) => {
                assert_eq!(exit.port.number(), 0x3f8);
                assert_eq!(exit.data, 0x5a);
                assert_eq!(host.rip, 0x1004);
                session
                    .defer(SvmIoCompletion::ScalarPortWrite { next_rip })
                    .expect("queue OUT completion");
            }
            _ => panic!("expected PortIoWrite"),
        }
        host.next_exit = Some(SvmExitInfo {
            exit_code: Ok(SvmExitCode::Hlt),
            exit_info_1: 0,
            exit_info_2: 0,
            guest_rip: 0x1006,
            guest_next_rip: 0x1007,
        });
        assert!(matches!(
            run_simulated_step(&mut session, &cpus, &mut host).expect("HLT after OUT"),
            VcpuRunResult::VmExit(VmExit::Halt)
        ));
        assert_eq!(host.rip, 0x1007);

        // Verify 32-bit IN EAX zero-extends upper 32 bits of RAX, and NPF / VINTR / Invalid decode.
        let (eax_rax, eax_rip) = apply_scalar_io_completion(
            0xffff_ffff_0000_0000,
            SvmIoCompletion::ScalarPortRead {
                width: AccessWidth::Dword,
                value: 0x1234_5678,
                next_rip: 0x1008,
            },
        );
        assert_eq!(eax_rax, 0x0000_0000_1234_5678);
        assert_eq!(eax_rip, 0x1008);

        let (npf, _) = classify_svm_exit(
            SvmExitInfo {
                exit_code: Ok(SvmExitCode::Npf),
                exit_info_1: (1 << 2) | (1 << 1), // user write fault
                exit_info_2: 0x4000,
                guest_rip: 0x2000,
                guest_next_rip: 0,
            },
            0,
        )
        .expect("NPF decode");
        match npf {
            VmExit::NestedPageFault(fault) => {
                assert_eq!(fault.addr, GuestPhysAddr::from_usize(0x4000));
                assert_eq!(fault.access_flags, MappingFlags::WRITE);
            }
            other => panic!("expected NestedPageFault, got {other:?}"),
        }

        let (vintr, _) = classify_svm_exit(
            SvmExitInfo {
                exit_code: Ok(SvmExitCode::Vintr),
                exit_info_1: 0,
                exit_info_2: 0,
                guest_rip: 0x2000,
                guest_next_rip: 0,
            },
            0,
        )
        .expect("VINTR decode");
        assert!(matches!(vintr, VmExit::Arch(SvmArchExit::InterruptWindow)));

        let (invalid, _) = classify_svm_exit(
            SvmExitInfo {
                exit_code: Ok(SvmExitCode::Invalid),
                exit_info_1: 0,
                exit_info_2: 0,
                guest_rip: 0x2000,
                guest_next_rip: 0,
            },
            0,
        )
        .expect("INVALID decode");
        assert!(matches!(invalid, VmExit::FailEntry(usize::MAX)));
    }

    #[test]
    fn failed_unload_permanently_fences_vcpu_and_physical_cpu() {
        let vm = SharedVm::new();
        let vcpu = SharedVcpu::new();
        let sibling = SharedVcpu::new();
        let cpus = CpuSet::new();
        assert!(cpus.mark_enabled(0));
        assert!(cpus.mark_enabled(1));
        vm.open();

        let mut session = vm.begin_run(&vcpu).expect("claim session");
        let mut host = SimSvmHost {
            cpu: 0,
            loaded: false,
            fail_unload: true,
            quarantine_unload: true,
            rax: 0,
            rip: 0x1000,
            next_exit: Some(SvmExitInfo {
                exit_code: Ok(SvmExitCode::Hlt),
                exit_info_1: 0,
                exit_info_2: 0,
                guest_rip: 0x1000,
                guest_next_rip: 0x1001,
            }),
        };

        let Err(err) = run_simulated_step(&mut session, &cpus, &mut host) else {
            panic!("expected failed unload error");
        };
        assert_eq!(
            err,
            RunError::Backend(SvmBackendFailure::Unbind(
                VirtualizationError::InstructionFailed
            ))
        );
        // Binding stays permanently active: neither the same vCPU on CPU 1 nor a
        // sibling vCPU on fenced CPU 0 may enter hardware.
        assert!(vcpu.bound());
        host.cpu = 1;
        host.loaded = false;
        host.fail_unload = false;
        assert!(matches!(
            run_simulated_step(&mut session, &cpus, &mut host),
            Err(RunError::BindingUnavailable)
        ));

        let mut sibling_session = vm.begin_run(&sibling).expect("claim sibling");
        let mut sibling_host = SimSvmHost {
            cpu: 0,
            loaded: false,
            fail_unload: false,
            quarantine_unload: false,
            rax: 0,
            rip: 0,
            next_exit: None,
        };
        assert!(matches!(
            run_simulated_step(&mut sibling_session, &cpus, &mut sibling_host),
            Err(RunError::CpuUnavailable(0))
        ));
    }

    #[repr(C, align(4096))]
    struct AlignedPage([u8; PAGE_SIZE_4K]);

    #[derive(Clone)]
    struct TestArenaAllocator {
        frames: Arc<RawSpinLock<Vec<Box<AlignedPage>>>>,
    }

    impl TestArenaAllocator {
        fn new() -> Self {
            Self {
                frames: Arc::new(RawSpinLock::new(Vec::new())),
            }
        }
    }

    impl FrameAllocator for TestArenaAllocator {
        fn alloc_frame(&self) -> Option<PhysAddr> {
            let page = Box::new(AlignedPage([0u8; PAGE_SIZE_4K]));
            let addr = (&raw const *page) as usize;
            self.frames.lock().push(page);
            Some(PhysAddr::from_usize(addr))
        }

        fn dealloc_frame(&self, _frame: PhysAddr) {}

        fn phys_to_virt(&self, paddr: PhysAddr) -> *mut u8 {
            paddr.as_usize() as *mut u8
        }
    }

    struct TrackedLease(Arc<AtomicUsize>);

    impl Drop for TrackedLease {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    #[test]
    fn npt_stage2_root_preserves_live_mappings_on_failed_prepare_and_retires_after_invalidation() {
        let arena = TestArenaAllocator::new();
        let base = GuestPhysAddr::from_usize(0);
        let span = 0x10_0000; // 1 MiB window

        let live_leases = Arc::new(AtomicUsize::new(1));
        // SAFETY: Synthetic 4 KiB-aligned host address used solely inside the
        // isolated `TestArenaAllocator` NPT walk without hardware execution.
        let initial_extent = unsafe {
            AuthorizedExtent::new(
                GuestPhysAddr::from_usize(0x1000),
                PhysAddr::from_usize(0x2000_1000),
                PAGE_SIZE_4K,
                MappingFlags::READ | MappingFlags::WRITE | MappingFlags::USER,
                TrackedLease(Arc::clone(&live_leases)),
            )
            .expect("valid initial extent")
        };
        let mut active = ActiveSvmStage2::new(
            NptPageTable::with_allocator(arena.clone()).unwrap(),
            base,
            span,
            SvmMappingSnapshot::new(vec![initial_extent]),
        )
        .expect("populate initial NPT");
        let initial_root = active.root_paddr();
        assert_eq!(
            active
                .translate(GuestPhysAddr::from_usize(0x1000))
                .expect("initial GPA mapped"),
            PhysAddr::from_usize(0x2000_1000)
        );

        // Candidate with second extent out of bounds (`0x20_0000 >= span`) must
        // fail atomically, dropping its candidate lease while leaving initial_root intact.
        let candidate_leases = Arc::new(AtomicUsize::new(2));
        // SAFETY: Test-only page-aligned extents paired with `TrackedLease`.
        let bad_extents = unsafe {
            vec![
                AuthorizedExtent::new(
                    GuestPhysAddr::from_usize(0x2000),
                    PhysAddr::from_usize(0x2000_2000),
                    PAGE_SIZE_4K,
                    MappingFlags::READ | MappingFlags::USER,
                    TrackedLease(Arc::clone(&candidate_leases)),
                )
                .unwrap(),
                AuthorizedExtent::new(
                    GuestPhysAddr::from_usize(0x20_0000),
                    PhysAddr::from_usize(0x2000_3000),
                    PAGE_SIZE_4K,
                    MappingFlags::READ | MappingFlags::USER,
                    TrackedLease(Arc::clone(&candidate_leases)),
                )
                .unwrap(),
            ]
        };
        let failed = Stage2Root::prepare(
            NptPageTable::with_allocator(arena.clone()).unwrap(),
            base,
            span,
            SvmMappingSnapshot::new(bad_extents),
        );
        assert!(failed.is_err());
        assert_eq!(candidate_leases.load(Ordering::Acquire), 0);
        assert_eq!(active.root_paddr(), initial_root);
        assert_eq!(live_leases.load(Ordering::Acquire), 1);

        // Valid replacement: prepare -> close VM -> replace -> CpuSet::invalidate_all -> drop old.
        let next_leases = Arc::new(AtomicUsize::new(1));
        // SAFETY: Test-only page-aligned extent paired with `TrackedLease`.
        let next_extent = unsafe {
            AuthorizedExtent::new(
                GuestPhysAddr::from_usize(0x4000),
                PhysAddr::from_usize(0x3000_4000),
                PAGE_SIZE_4K,
                MappingFlags::READ | MappingFlags::EXECUTE | MappingFlags::USER,
                TrackedLease(Arc::clone(&next_leases)),
            )
            .unwrap()
        };
        let staged = Stage2Root::prepare(
            NptPageTable::with_allocator(arena).unwrap(),
            base,
            span,
            SvmMappingSnapshot::new(vec![next_extent]),
        )
        .expect("prepare replacement NPT");
        assert_ne!(staged.root_paddr(), initial_root);

        let vm = SharedVm::new();
        let cpus = CpuSet::new();
        assert!(cpus.mark_enabled(0));
        assert!(cpus.mark_enabled(2));
        vm.open();

        vm.close();
        let retired = active.replace(staged);
        // Old backing lease must still be alive before invalidation finishes!
        assert_eq!(live_leases.load(Ordering::Acquire), 1);
        let mut invalidated_cpus = Vec::new();
        cpus.invalidate_all(|cpu| {
            invalidated_cpus.push(cpu);
            Ok::<(), ()>(())
        })
        .unwrap();
        assert_eq!(invalidated_cpus, vec![0, 2]);
        drop(retired);
        vm.open();

        assert_eq!(live_leases.load(Ordering::Acquire), 0);
        assert_eq!(next_leases.load(Ordering::Acquire), 1);
        assert_eq!(
            active.translate(GuestPhysAddr::from_usize(0x4000)).unwrap(),
            PhysAddr::from_usize(0x3000_4000)
        );
        assert!(
            active
                .translate(GuestPhysAddr::from_usize(0x1000))
                .is_none()
        );
    }
}
