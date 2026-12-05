# EFILM

[English](README.md) | [Русский](README.ru.md)

**Движок локального инференса LLM прямо внутри прошивки UEFI — без ОС, без `libc`, без драйверов.**

EFILM компилируется в автономное приложение `BOOTX64.EFI` (~28 КБ), которое загружается напрямую с FAT32-флешки или EFI System Partition (ESP), подгружает квантованную `Q8_0` модель семейства Llama (например, `SmolLM2-135M-Instruct` или `SmolLM2-360M-Instruct`) и запускает интерактивный ChatML-диалог ещё до загрузки операционной системы.

---

## Возможности

- **Без ОС и без EDK2:** freestanding C11, собирается напрямую в PE32+ (`x86_64-unknown-windows` + `lld-link -subsystem:efi_application`).
- **Безопасный старт `x86-64-v3` (AVX2 + FMA):** двухэтапная инициализация (`src/boot_init.c`) настраивает `CR4.OSFXSR`, `CR4.OSXSAVE`, `XCR0` (`x87+SSE+AVX`) и `MXCSR` на BSP и всех логических ядрах (AP) до выполнения любых AVX2-инструкций.
- **Многопоточность в UEFI:** использует `EFI_MP_SERVICES_PROTOCOL` (`StartupAllAPs`) с динамическим атомарным распределением строк для параллельного умножения матриц `Q8_0 × Q8_0` на всех потоках процессора.
- **Быстрое ядро AVX2 + FMA `Q8_0`:** оптимизированный цикл на `_mm256_maddubs_epi16` / `_mm256_maddwd_epi16` + FMA.
- **Встроенный BPE-токенайзер и ChatML:** хэш-таблица с открытой адресацией и байтовый BPE с поддержкой полного контекста `8192` токенов.
- **Интерактивная панель `/settings`:**
  - Настройка **Temperature**, **Repetition Penalty** и **Top-K** на лету.
  - **Сканирование всех доступных томов UEFI (`fs0:`, `fs1:`, ...)** на наличие `*.EFIM` моделей и горячая перезагрузка без перезапуска ПК.
  - Клавиша `Esc` для прерывания генерации в любой момент.

---

## Структура проекта

```text
efilm/
├── src/
│   ├── boot_init.c    # Инициализация FPU/SSE/OSXSAVE/XCR0 на BSP и AP-ядрах
│   ├── main.c         # Цикл ChatML-диалога, панель /settings, переключение томов
│   ├── efim_model.h   # Загрузчик EFIM, BPE-токенайзер, инференс Q8_0 (AVX2 + MP)
│   ├── efi_lib.h      # Freestanding libc/libm, ввод/вывод, чтение с разных томов
│   └── efi.h          # Минимальные типы и протоколы UEFI 2.x
├── tools/
│   └── gguf_to_efim.py # Конвертер GGUF (Q8_0/F16/F32) -> .EFIM на чистом Python
├── Makefile
├── LICENSE
├── README.md
└── README.ru.md
```

---

## Сборка

**Windows (MSYS2 UCRT64):**

```bash
pacman -S mingw-w64-ucrt-x86_64-clang mingw-w64-ucrt-x86_64-lld make
make
```

**Linux:**

```bash
make CC=clang LD=lld-link
```

На выходе получается файл `esp/EFI/BOOT/BOOTX64.EFI`.

---

## Конвертация модели

Любую GGUF-модель архитектуры Llama (`SmolLM2-135M-Instruct`, `SmolLM2-360M-Instruct` и т.д.) можно перевести в `.EFIM` через Python 3 (без PyTorch и NumPy):

```bash
python tools/gguf_to_efim.py models/SmolLM2-360M-Instruct-Q8_0.gguf esp/MODEL.EFIM
```

---

## Запуск в QEMU (OVMF)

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

*(Примечание: встроенный виртуальный FAT-драйвер QEMU `fat:rw:` ограничен 516 МБ (FAT16). На Windows WHPX параметр `-smp 1` нужен из-за известного бага QEMU WHPX с `xsave state` при вызове `StartupAllAPs`; на Linux KVM и реальном железе многопоточность `-smp 4+` работает нативно.)*

---

## Запуск на реальном железе

1. Отформатируйте флешку в **FAT32**.
2. Скопируйте `esp/EFI/BOOT/BOOTX64.EFI` в `EFI/BOOT/BOOTX64.EFI` на флешке.
3. Скопируйте `MODEL.EFIM` в корень флешки (или на любой другой FAT32/ESP-раздел — затем её можно выбрать через `/settings` → `5`).
4. Загрузитесь с флешки в режиме UEFI (с отключённым Secure Boot).
