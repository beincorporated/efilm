# EFILM

[English](README.md) | [Русский](README.ru.md)

**Bare-metal local LLM inference engine running directly inside UEFI firmware — no OS, no libc, no drivers.**

EFILM compiles into a standalone `BOOTX64.EFI` application (~28 KB) that boots straight from a FAT32 USB drive or EFI System Partition, loads a quantized `Q8_0` Llama-architecture model (such as `SmolLM2-135M-Instruct` or `SmolLM2-360M-Instruct`), and gives you an interactive ChatML dialog before any operating system loads.

---

## Features

- **Zero OS / Zero EDK2 Dependencies:** Freestanding C11 compiled directly to PE32+ (`x86_64-unknown-windows` + `lld-link -subsystem:efi_application`).
- **Safe `x86-64-v3` (AVX2 + FMA) Bring-Up:** Two-stage boot initialization (`src/boot_init.c`) enables `CR4.OSFXSR`, `CR4.OSXSAVE`, `XCR0` (`x87+SSE+AVX`), and `MXCSR` on the BSP and all Application Processors before entering AVX2 code.
- **Multi-Core UEFI Execution:** Uses `EFI_MP_SERVICES_PROTOCOL` (`StartupAllAPs`) with dynamic atomic row scheduling to parallelize `Q8_0 × Q8_0` matrix multiplications across all CPU threads.
- **Fast AVX2 + FMA `Q8_0` Kernel:** Hand-written `_mm256_maddubs_epi16` / `_mm256_maddwd_epi16` + FMA dot-product loop.
- **Built-in BPE Tokenizer & ChatML:** Open-addressing merge hash table and byte-level BPE encoder/decoder with `8192`-token context support.
- **Interactive `/settings` Panel:**
  - Adjust **Temperature**, **Repetition Penalty**, and **Top-K** live.
  - **Scan all UEFI FAT32/ESP volumes (`fs0:`, `fs1:`, ...)** for `*.EFIM` models and hot-reload without rebooting.
  - Press `Esc` anytime to stop generation.

---

## Project Structure

```text
efilm/
├── src/
│   ├── boot_init.c    # Pre-AVX FPU/SSE/OSXSAVE/XCR0 init on BSP & APs
│   ├── main.c         # ChatML loop, /settings UI, volume switcher
│   ├── efim_model.h   # EFIM loader, BPE tokenizer, AVX2+MP Q8_0 transformer
│   ├── efi_lib.h      # Freestanding libc/libm, console I/O, multi-FS file reader
│   └── efi.h          # Minimal UEFI 2.x type & protocol definitions
├── tools/
│   └── gguf_to_efim.py # Pure-Python GGUF (Q8_0/F16/F32) -> .EFIM converter
├── Makefile
├── LICENSE
└── README.md
```

---

## Building

**Windows (MSYS2 UCRT64):**

```bash
pacman -S mingw-w64-ucrt-x86_64-clang mingw-w64-ucrt-x86_64-lld make
make
```

**Linux:**

```bash
make CC=clang LD=lld-link
```

This produces `esp/EFI/BOOT/BOOTX64.EFI`.

---

## Converting a Model

Any Llama-architecture GGUF (`SmolLM2-135M-Instruct`, `SmolLM2-360M-Instruct`, etc.) can be converted to `.EFIM` using Python 3 (no PyTorch or NumPy required):

```bash
python tools/gguf_to_efim.py models/SmolLM2-360M-Instruct-Q8_0.gguf esp/MODEL.EFIM
```

---

## Running in QEMU (OVMF)

**Windows (WHPX):**

```bash
/ucrt64/bin/qemu-system-x86_64 -machine q35 -cpu EPYC-v2 -smp 1 -m 2048M \
  -accel whpx,kernel-irqchip=off \
  -drive if=pflash,format=raw,readonly=on,file=C:/msys64/ucrt64/share/qemu/edk2-x86_64-code.fd \
  -drive format=raw,file=fat:rw:esp
```

**Linux (KVM):**

```bash
qemu-system-x86_64 -machine q35 -cpu host -smp 4 -m 2048M \
  -enable-kvm \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE.fd \
  -drive format=raw,file=fat:rw:esp
```

*(Note: QEMU's virtual FAT driver `fat:rw:` has a 516 MB FAT16 limit. On Windows WHPX, `-smp 1` avoids a known QEMU WHPX `xsave state` bug with `StartupAllAPs`; on Linux KVM and real hardware, multi-core `-smp 4+` works natively.)*

---

## Running on Real Hardware

1. Format a USB drive as **FAT32**.
2. Copy `esp/EFI/BOOT/BOOTX64.EFI` to `EFI/BOOT/BOOTX64.EFI` on the USB drive.
3. Copy your converted `MODEL.EFIM` to the root of the USB drive (or any FAT32/ESP partition, then pick it via `/settings` -> `5`).
4. Boot from the USB drive in UEFI mode (with Secure Boot disabled).
