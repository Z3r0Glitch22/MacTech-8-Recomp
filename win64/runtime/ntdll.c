// ntdll native-API family used by the Steam DRM payload's environment checks, plus two kernel32 companions.
// Answers come from the real host state (P_TRACED), not constants. Partial semantics are noted per function.
#include "rt.h"
#include "handles.h"
#include <sys/sysctl.h>
#include <unistd.h>
#define ST_SUCCESS 0u
#define ST_NOT_IMPLEMENTED 0xC0000002u
#define ST_INVALID_INFO_CLASS 0xC0000003u
#define ST_INFO_LENGTH_MISMATCH 0xC0000004u
#define ST_INVALID_PARAMETER 0xC000000Du
#define ST_PORT_NOT_SET 0xC0000353u
static int host_traced(void) {
    int mib[4] = { CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid() }; struct kinfo_proc kp; size_t n = sizeof kp;
    return sysctl(mib, 4, &kp, &n, NULL, 0) == 0 && (kp.kp_proc.p_flag & P_TRACED);
}
// NtSetInformationThread(thread, class, info, len). ThreadHideFromDebugger (0x11) is accepted but NOT enforced:
// the host process stays attachable so it can be diagnosed (partial semantics).
void I_ntdll_dll_NtSetInformationThread(CPU *c) {
    uint32_t cls = (uint32_t)A1, len = (uint32_t)A3;
    if (cls == 0x11) { RET(len == 0 ? ST_SUCCESS : ST_INFO_LENGTH_MISMATCH); return; }
    RET(ST_NOT_IMPLEMENTED);
}
// NtQueryInformationProcess(process, class, buf, len, *retlen): the debugger-related classes, answered from P_TRACED.
void I_ntdll_dll_NtQueryInformationProcess(CPU *c) {
    uint32_t cls = (uint32_t)A1; uint64_t buf = A2, len = (uint32_t)AN(3), rl = AN(4);
    int tr = host_traced();
    switch (cls) {
    case 7:    // ProcessDebugPort
        if (len < 8) { RET(ST_INFO_LENGTH_MISMATCH); return; }
        wr64(buf, tr ? ~0ull : 0); if (rl) wr32(rl, 8); RET(ST_SUCCESS); return;
    case 0x1E: // ProcessDebugObjectHandle
        if (len < 8) { RET(ST_INFO_LENGTH_MISMATCH); return; }
        wr64(buf, 0); if (rl) wr32(rl, 8); RET(tr ? ST_SUCCESS : ST_PORT_NOT_SET); return;
    case 0x1F: // ProcessDebugFlags (1 = no debugger)
        if (len < 4) { RET(ST_INFO_LENGTH_MISMATCH); return; }
        wr32(buf, tr ? 0 : 1); if (rl) wr32(rl, 4); RET(ST_SUCCESS); return;
    }
    RET(ST_INVALID_INFO_CLASS == 0 ? 0 : ST_NOT_IMPLEMENTED);
}
// NtQuerySystemInformation(class, buf, len, *retlen): SystemKernelDebuggerInformation only.
void I_ntdll_dll_NtQuerySystemInformation(CPU *c) {
    uint32_t cls = (uint32_t)A0; uint64_t buf = A1, len = (uint32_t)A2, rl = A3;
    if (cls == 0x23) {   // KernelDebuggerEnabled, KernelDebuggerNotPresent: a macOS host has no Windows kernel debugger
        if (len < 2) { RET(ST_INFO_LENGTH_MISMATCH); return; }
        wr8(buf, 0); wr8(buf + 1, 1); if (rl) wr32(rl, 2); RET(ST_SUCCESS); return;
    }
    RET(ST_NOT_IMPLEMENTED);
}
void I_kernel32_dll_CloseHandle(CPU *c);
void I_ntdll_dll_NtClose(CPU *c) { I_kernel32_dll_CloseHandle(c); RET(c->rax ? ST_SUCCESS : 0xC0000008u); }   // STATUS_INVALID_HANDLE
