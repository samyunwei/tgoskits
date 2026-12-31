# Shared VMX/SVM extended-state window. `XSTATE_ENTER` preserves `RDI` (entry
# context) and `RSI` (SVM guest VMCB PA); `XSTATE_EXIT` preserves `RDI` and
# `RSP` across both normal exits and VMX `VMfail` fallthrough, clobbering
# `RAX`, `RBX`, `RCX`, `RDX`, and `R8..R11` before host `POP_GENERAL_REGS`.
# `GuestXstate::prepare_switch` has already recorded `host_xcr0`/`host_xss` and
# ensured `active_xcr0 >= host_xcr0 | guest_xcr0` and `active_xss >= host_xss | guest_xss`.
.macro XS_READ_MSR index, slot
    mov ecx, \index
    rdmsr
    shl rdx, 32
    or rax, rdx
    mov [r8 + \slot], rax
.endm
.macro XS_WRITE_MSR_REG index
    mov ecx, \index
    mov rdx, rax
    shr rdx, 32
    wrmsr
.endm
.macro XS_SET_XCR0_REG
    xor ecx, ecx
    mov rdx, rax
    shr rdx, 32
    xsetbv
.endm
.macro XSTATE_ENTER pointer
    mov r8, [rdi + \pointer]
    cmp qword ptr [r8 + {xs_mode}], 0
    je .Lxs_enter_fx_\@
    mov rax, [r8 + {xs_active_xcr0}]
    cmp rax, [r8 + {xs_host_xcr0}]
    je .Lxs_enter_xcr0_ready_\@
    XS_SET_XCR0_REG
.Lxs_enter_xcr0_ready_\@:
    cmp qword ptr [r8 + {xs_has_xss}], 0
    je .Lxs_enter_xss_ready_\@
    mov rax, [r8 + {xs_active_xss}]
    cmp rax, [r8 + {xs_host_xss}]
    je .Lxs_enter_xss_ready_\@
    XS_WRITE_MSR_REG 0xda0
.Lxs_enter_xss_ready_\@:
    cmp qword ptr [r8 + {xs_has_xfd}], 0
    je .Lxs_enter_xfd_ready_\@
    XS_READ_MSR 0x1c4, {xs_host_xfd}
    test rax, rax
    jz .Lxs_enter_host_xfd_zero_\@
    xor eax, eax
    xor edx, edx
    mov ecx, 0x1c4
    wrmsr
.Lxs_enter_host_xfd_zero_\@:
    XS_READ_MSR 0x1c5, {xs_host_xfd_err}
.Lxs_enter_xfd_ready_\@:
    mov rax, [r8 + {xs_active_xcr0}]
    or rax, [r8 + {xs_active_xss}]
    mov rdx, rax
    shr rdx, 32
    mov r9, [r8 + {xs_host}]
    cmp qword ptr [r8 + {xs_mode}], 2
    je .Lxs_enter_compact_\@
    xsave64 [r9]
    mov r9, [r8 + {xs_guest}]
    xrstor64 [r9]
    jmp .Lxs_enter_image_done_\@
.Lxs_enter_compact_\@:
    xsaves64 [r9]
    mov r9, [r8 + {xs_guest}]
    xrstors64 [r9]
.Lxs_enter_image_done_\@:
    mov rax, [r8 + {xs_guest_xcr0}]
    cmp rax, [r8 + {xs_active_xcr0}]
    je .Lxs_enter_guest_xcr0_done_\@
    XS_SET_XCR0_REG
.Lxs_enter_guest_xcr0_done_\@:
    cmp qword ptr [r8 + {xs_has_xss}], 0
    je .Lxs_enter_guest_xss_done_\@
    mov rax, [r8 + {xs_guest_xss}]
    cmp rax, [r8 + {xs_active_xss}]
    je .Lxs_enter_guest_xss_done_\@
    XS_WRITE_MSR_REG 0xda0
.Lxs_enter_guest_xss_done_\@:
    cmp qword ptr [r8 + {xs_has_xfd}], 0
    je .Lxs_enter_done_\@
    mov rax, [r8 + {xs_guest_xfd}]
    test rax, rax
    jz .Lxs_enter_guest_xfd_zero_\@
    XS_WRITE_MSR_REG 0x1c4
.Lxs_enter_guest_xfd_zero_\@:
    mov rax, [r8 + {xs_guest_xfd_err}]
    cmp rax, [r8 + {xs_host_xfd_err}]
    je .Lxs_enter_done_\@
    XS_WRITE_MSR_REG 0x1c5
    jmp .Lxs_enter_done_\@
.Lxs_enter_fx_\@:
    mov r9, [r8 + {xs_host}]
    fxsave64 [r9]
    mov r9, [r8 + {xs_guest}]
    fxrstor64 [r9]
.Lxs_enter_done_\@:
.endm
.macro XSTATE_EXIT pointer
    mov r8, [rdi + \pointer]
    cmp qword ptr [r8 + {xs_mode}], 0
    je .Lxs_exit_fx_\@
    xor ecx, ecx
    xgetbv
    shl rdx, 32
    or rax, rdx
    mov [r8 + {xs_guest_xcr0}], rax
    mov r10, [r8 + {xs_active_xcr0}]
    mov r11, r10
    or r11, rax
    mov [r8 + {xs_active_xcr0}], r11
    cmp rax, r11
    je .Lxs_exit_xcr0_ready_\@
    mov rax, r11
    XS_SET_XCR0_REG
.Lxs_exit_xcr0_ready_\@:
    xor ebx, ebx
    cmp qword ptr [r8 + {xs_has_xss}], 0
    je .Lxs_exit_xss_ready_\@
    XS_READ_MSR 0xda0, {xs_guest_xss}
    mov rbx, [r8 + {xs_active_xss}]
    mov r9, rbx
    or r9, rax
    mov [r8 + {xs_active_xss}], r9
    cmp rax, r9
    je .Lxs_exit_xss_ready_\@
    mov rax, r9
    XS_WRITE_MSR_REG 0xda0
.Lxs_exit_xss_ready_\@:
    cmp qword ptr [r8 + {xs_has_xfd}], 0
    je .Lxs_exit_xfd_ready_\@
    XS_READ_MSR 0x1c4, {xs_guest_xfd}
    test rax, rax
    jz .Lxs_exit_guest_xfd_zero_\@
    xor eax, eax
    xor edx, edx
    mov ecx, 0x1c4
    wrmsr
.Lxs_exit_guest_xfd_zero_\@:
    XS_READ_MSR 0x1c5, {xs_guest_xfd_err}
.Lxs_exit_xfd_ready_\@:
    mov rax, r11
    or rax, [r8 + {xs_active_xss}]
    mov rdx, rax
    shr rdx, 32
    mov r9, [r8 + {xs_guest}]
    cmp qword ptr [r8 + {xs_mode}], 2
    je .Lxs_exit_compact_\@
    xsave64 [r9]
    mov rax, r10
    mov rdx, rax
    shr rdx, 32
    mov r9, [r8 + {xs_host}]
    xrstor64 [r9]
    jmp .Lxs_exit_image_done_\@
.Lxs_exit_compact_\@:
    xsaves64 [r9]
    mov rax, r10
    or rax, rbx
    mov rdx, rax
    shr rdx, 32
    mov r9, [r8 + {xs_host}]
    xrstors64 [r9]
.Lxs_exit_image_done_\@:
    mov rax, r10
    not rax
    and rax, r11
    mov rdx, rbx
    not rdx
    and rdx, [r8 + {xs_active_xss}]
    or rax, rdx
    jz .Lxs_exit_no_widen_\@
    # An unintercepted guest widened XCR0 or IA32_XSS during execution. Reset
    # those newly touched banks using the already-consumed `_host` buffer.
    # Retain `[r9 + 24]` (`MXCSR` saved on entry) because standard-form
    # `XRSTOR64` reloads `MXCSR` whenever `RFBM[1]` or `RFBM[2]` is set.
    mov r9, [r8 + {xs_host}]
    xor ecx, ecx
    mov [r9 + 512], rcx
    mov [r9 + 520], rcx
    mov [r9 + 528], rcx
    mov [r9 + 536], rcx
    mov [r9 + 544], rcx
    mov [r9 + 552], rcx
    mov [r9 + 560], rcx
    mov [r9 + 568], rcx
    mov rdx, rax
    shr rdx, 32
    cmp qword ptr [r8 + {xs_mode}], 2
    je .Lxs_exit_widen_compact_\@
    xrstor64 [r9]
    jmp .Lxs_exit_no_widen_\@
.Lxs_exit_widen_compact_\@:
    mov rcx, rax
    bts rcx, 63
    mov [r9 + 520], rcx
    xrstors64 [r9]
.Lxs_exit_no_widen_\@:
    mov rax, [r8 + {xs_host_xcr0}]
    cmp rax, r11
    je .Lxs_exit_host_xcr0_done_\@
    XS_SET_XCR0_REG
.Lxs_exit_host_xcr0_done_\@:
    cmp qword ptr [r8 + {xs_has_xss}], 0
    je .Lxs_exit_host_xss_done_\@
    mov rax, [r8 + {xs_host_xss}]
    cmp rax, [r8 + {xs_active_xss}]
    je .Lxs_exit_host_xss_done_\@
    XS_WRITE_MSR_REG 0xda0
.Lxs_exit_host_xss_done_\@:
    cmp qword ptr [r8 + {xs_has_xfd}], 0
    je .Lxs_exit_done_\@
    mov rax, [r8 + {xs_host_xfd}]
    test rax, rax
    jz .Lxs_exit_host_xfd_zero_\@
    XS_WRITE_MSR_REG 0x1c4
.Lxs_exit_host_xfd_zero_\@:
    mov rax, [r8 + {xs_host_xfd_err}]
    cmp rax, [r8 + {xs_guest_xfd_err}]
    je .Lxs_exit_done_\@
    XS_WRITE_MSR_REG 0x1c5
    jmp .Lxs_exit_done_\@
.Lxs_exit_fx_\@:
    mov r9, [r8 + {xs_guest}]
    fxsave64 [r9]
    mov r9, [r8 + {xs_host}]
    fxrstor64 [r9]
.Lxs_exit_done_\@:
.endm
