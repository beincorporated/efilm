CC = /ucrt64/bin/clang
LD = /ucrt64/bin/lld-link

CFLAGS_BASE = -target x86_64-unknown-windows -ffreestanding -fno-stack-protector \
              -mno-red-zone -mno-stack-arg-probe -fshort-wchar -Wall -Wextra -Isrc

CFLAGS_INIT = $(CFLAGS_BASE) -O2 -mno-avx -mno-avx2 -mno-fma
CFLAGS_V3   = $(CFLAGS_BASE) -O3 -march=x86-64-v3

LDFLAGS = -subsystem:efi_application -entry:efi_main -nodefaultlib

TARGET = esp/EFI/BOOT/BOOTX64.EFI

all: $(TARGET)

$(TARGET): src/boot_init.c src/main.c src/efi.h src/efi_lib.h src/efim_model.h
	mkdir -p esp/EFI/BOOT build
	$(CC) $(CFLAGS_INIT) -c src/boot_init.c -o build/boot_init.o
	$(CC) $(CFLAGS_V3)   -c src/main.c      -o build/main.o
	$(LD) $(LDFLAGS) -out:$(TARGET) build/boot_init.o build/main.o

clean:
	rm -rf build $(TARGET)
