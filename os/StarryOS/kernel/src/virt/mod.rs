//! Shared-API AMD SVM backend adaptation for StarryOS (`#3543` Step C verification).
//!
//! This module connects StarryOS's kernel page leases, per-CPU enablement, and
//! preemption/IRQ pinning guards to `axvm-execution`, `axaddrspace`, and
//! `ax-cpu` without exposing any Intel VMX types or `/dev/kvm` UAPI wiring.

pub mod stage2;
pub mod svm;
