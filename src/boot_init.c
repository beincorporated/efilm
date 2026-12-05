#include "efi.h"

/*
 * Early boot initialization compiled WITHOUT AVX/AVX2 (-mno-avx -mno-avx2)
 * so no VEX-encoded instruction can execute before CR4.OSXSAVE & XCR0 are enabled.
 */

static void early_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    __asm__ volatile ("cpuid"
        : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
        : "a"(leaf), "c"(subleaf));
}

static void EFIAPI init_core_fpu_avx(void *arg) {
    (void)arg;
    /* 1. Enable x87 FPU + SSE (clear CR0.EM, CR0.TS; set CR0.MP; set CR4.OSFXSR, CR4.OSXMMEXCPT) */
    uint64_t cr0, cr4;
    __asm__ volatile ("mov %%cr0, %0" : "=r"(cr0));
    cr0 &= ~((1ULL << 2) | (1ULL << 3)); /* clear EM, TS */
    cr0 |= (1ULL << 1);                  /* set MP */
    __asm__ volatile ("mov %0, %%cr0" :: "r"(cr0));

    __asm__ volatile ("fninit");
    uint32_t mxcsr = 0x1F80;
    __asm__ volatile ("ldmxcsr %0" :: "m"(mxcsr));

    __asm__ volatile ("mov %%cr4, %0" : "=r"(cr4));
    cr4 |= (1ULL << 9) | (1ULL << 10);   /* OSFXSR | OSXMMEXCPT */

    /* 2. Check CPUID for XSAVE + AVX */
    uint32_t eax, ebx, ecx, edx;
    early_cpuid(1, 0, &eax, &ebx, &ecx, &edx);
    int has_xsave = (ecx >> 26) & 1;
    int has_avx   = (ecx >> 28) & 1;
    if (has_xsave && has_avx) {
        cr4 |= (1ULL << 18);             /* OSXSAVE */
        __asm__ volatile ("mov %0, %%cr4" :: "r"(cr4));

        /* Enable x87 (bit 0), SSE (bit 1), AVX (bit 2) in XCR0 */
        uint32_t xlo, xhi;
        __asm__ volatile ("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        xlo |= 0x7u;
        __asm__ volatile ("xsetbv" :: "a"(xlo), "d"(xhi), "c"(0));
    } else {
        __asm__ volatile ("mov %0, %%cr4" :: "r"(cr4));
    }
}

extern EFI_STATUS efilm_run(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable);

EFI_STATUS EFIAPI efi_main(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable) {
    /* Init BSP FPU/SSE/AVX before entering any x86-64-v3 code */
    init_core_fpu_avx(NULL);

    /* Also init all Application Processors (APs) if MP Services is present */
    EFI_GUID mp_guid = EFI_MP_SERVICES_PROTOCOL_GUID;
    EFI_MP_SERVICES_PROTOCOL *mp = NULL;
    if (!EFI_ERROR(SystemTable->BootServices->LocateProtocol(&mp_guid, NULL, (void **)&mp)) && mp) {
        mp->StartupAllAPs(mp, init_core_fpu_avx, 0, NULL, 0, NULL, NULL);
    }

    return efilm_run(ImageHandle, SystemTable);
}
