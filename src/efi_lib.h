#ifndef EFILM_EFI_LIB_H
#define EFILM_EFI_LIB_H

#include "efi.h"
#include <stdarg.h>

static EFI_SYSTEM_TABLE *gST = NULL;
static EFI_BOOT_SERVICES *gBS = NULL;
static EFI_HANDLE gImageHandle = NULL;

/* ---- Freestanding memory & string helpers ---- */
static inline void *efim_memset(void *dst, int c, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) d[i] = (uint8_t)c;
    return dst;
}

static inline void *efim_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}

static inline void *efim_memmove(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (d < s) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; i--) d[i - 1] = s[i - 1];
    }
    return dst;
}

static inline int efim_memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    for (size_t i = 0; i < n; i++) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}

static inline size_t efim_strlen(const char *s) {
    size_t len = 0;
    while (s[len]) len++;
    return len;
}

static inline int efim_strcmp(const char *a, const char *b) {
    while (*a && (*a == *b)) { a++; b++; }
    return (unsigned char)*a - (unsigned char)*b;
}

/* ---- Freestanding math (float32) ---- */
static inline float efim_fabsf(float x) {
    union { float f; uint32_t u; } v = { .f = x };
    v.u &= 0x7FFFFFFFu;
    return v.f;
}

static inline float efim_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    float res;
    __asm__ volatile ("sqrtss %1, %0" : "=x"(res) : "x"(x));
    return res;
}

/* Accurate expf(x) via range reduction: exp(x) = 2^k * exp(r), |r| <= ln(2)/2 */
static inline float efim_expf(float x) {
    if (x > 88.37626f) return 3.4028234e38f;
    if (x < -87.33655f) return 0.0f;

    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.428606765330187e-6f;
    const float inv_ln2 = 1.4426950408889634f;

    float kf = x * inv_ln2;
    int k = (int)(kf + (kf >= 0.0f ? 0.5f : -0.5f));
    float r = (x - (float)k * ln2_hi) - (float)k * ln2_lo;

    /* Degree-5 Taylor polynomial for exp(r) on [-0.347, 0.347] */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));

    union { float f; int32_t i; } scale;
    scale.i = (k + 127) << 23;
    return p * scale.f;
}

/* Range-reduced sinf/cosf for RoPE */
static inline void efim_sincosf(float x, float *out_sin, float *out_cos) {
    const float pi = 3.14159265358979323846f;
    const float two_pi = 6.28318530717958647692f;
    const float half_pi = 1.57079632679489661923f;

    /* Reduce to [-pi, pi] using double precision for large RoPE frequencies */
    double xd = (double)x;
    double q = (double)(int64_t)(xd / (double)two_pi);
    xd -= q * (double)two_pi;
    if (xd > (double)pi) xd -= (double)two_pi;
    if (xd < -(double)pi) xd += (double)two_pi;

    float r = (float)xd;
    int sign_cos = 1;
    if (r > half_pi) { r = pi - r; sign_cos = -1; }
    else if (r < -half_pi) { r = -pi - r; sign_cos = -1; }

    float r2 = r * r;
    float s = r * (1.0f - r2 * (0.16666667f - r2 * (0.008333334f - r2 * 0.0001984127f)));
    float c = 1.0f - r2 * (0.5f - r2 * (0.041666668f - r2 * 0.0013888889f));
    *out_sin = s;
    *out_cos = sign_cos * c;
}

/* powf(base, exp) for base > 0: exp(exp * ln(base)) */
static inline float efim_logf(float x) {
    if (x <= 0.0f) return -88.0f;
    union { float f; uint32_t u; } v = { .f = x };
    int e = (int)((v.u >> 23) & 0xFF) - 127;
    v.u = (v.u & 0x007FFFFFu) | (127u << 23);
    float m = v.f; /* in [1, 2) */
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float ln_m = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * (0.14285715f + t2 * 0.11111111f))));
    return ln_m + (float)e * 0.69314718056f;
}

static inline float efim_powf(float base, float exp) {
    if (base <= 0.0f) return 0.0f;
    return efim_expf(exp * efim_logf(base));
}

/* ---- Memory allocation via UEFI Boot Services ---- */
static inline void *efi_alloc(size_t bytes) {
    if (bytes == 0) bytes = 1;
    UINTN pages = (bytes + 4095) / 4096;
    EFI_PHYSICAL_ADDRESS addr = 0;
    EFI_STATUS st = gBS->AllocatePages(AllocateAnyPages, EfiLoaderData, pages, &addr);
    if (EFI_ERROR(st)) return NULL;
    return (void *)(uintptr_t)addr;
}

static inline void efi_free(void *ptr, size_t bytes) {
    if (!ptr) return;
    UINTN pages = (bytes + 4095) / 4096;
    gBS->FreePages((EFI_PHYSICAL_ADDRESS)(uintptr_t)ptr, pages);
}

/* ---- Console Output (UTF-8 -> UTF-16) ---- */
static inline void efi_putc(char c) {
    CHAR16 buf[3];
    if (c == '\n') {
        buf[0] = L'\r'; buf[1] = L'\n'; buf[2] = 0;
    } else {
        buf[0] = (CHAR16)(unsigned char)c; buf[1] = 0;
    }
    gST->ConOut->OutputString(gST->ConOut, buf);
}

static inline void efi_puts(const char *s) {
    CHAR16 buf[128];
    int idx = 0;
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        uint32_t cp = 0;
        if (*p < 0x80) {
            cp = *p++;
        } else if ((*p & 0xE0) == 0xC0 && p[1]) {
            cp = ((p[0] & 0x1F) << 6) | (p[1] & 0x3F);
            p += 2;
        } else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) {
            cp = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
            p += 3;
        } else if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
            /* Astral plane (emojis etc) -> replacement char for UEFI BMP console */
            cp = '?';
            p += 4;
        } else {
            cp = '?';
            p++;
        }
        if (cp == '\n') {
            if (idx >= 125) { buf[idx] = 0; gST->ConOut->OutputString(gST->ConOut, buf); idx = 0; }
            buf[idx++] = L'\r';
            buf[idx++] = L'\n';
        } else {
            if (idx >= 126) { buf[idx] = 0; gST->ConOut->OutputString(gST->ConOut, buf); idx = 0; }
            buf[idx++] = (CHAR16)(cp <= 0xFFFF ? cp : '?');
        }
    }
    if (idx > 0) {
        buf[idx] = 0;
        gST->ConOut->OutputString(gST->ConOut, buf);
    }
}

static inline void efi_put_u64(uint64_t v) {
    char tmp[24];
    int i = 0;
    if (v == 0) { efi_putc('0'); return; }
    while (v > 0) { tmp[i++] = (char)('0' + (v % 10)); v /= 10; }
    while (i > 0) efi_putc(tmp[--i]);
}

static inline void efi_put_i64(int64_t v) {
    if (v < 0) { efi_putc('-'); efi_put_u64((uint64_t)(-v)); }
    else efi_put_u64((uint64_t)v);
}

static inline void efi_put_hex(uint64_t v) {
    const char *hex = "0123456789ABCDEF";
    char tmp[18];
    int i = 0;
    if (v == 0) { efi_puts("0x0"); return; }
    while (v > 0) { tmp[i++] = hex[v & 0xF]; v >>= 4; }
    efi_puts("0x");
    while (i > 0) efi_putc(tmp[--i]);
}

static inline void efi_put_float2(float v) {
    if (v < 0.0f) { efi_putc('-'); v = -v; }
    uint64_t scaled = (uint64_t)(v * 100.0f + 0.5f);
    efi_put_u64(scaled / 100);
    efi_putc('.');
    uint64_t frac = scaled % 100;
    efi_putc((char)('0' + (frac / 10)));
    efi_putc((char)('0' + (frac % 10)));
}

static inline int efi_parse_float(const char *s, float *out) {
    while (*s == ' ') s++;
    if (!*s) return 0;
    float sign = 1.0f;
    if (*s == '-') { sign = -1.0f; s++; }
    float val = 0.0f;
    int digits = 0;
    while (*s >= '0' && *s <= '9') {
        val = val * 10.0f + (float)(*s - '0');
        s++; digits++;
    }
    if (*s == '.' || *s == ',') {
        s++;
        float frac = 0.1f;
        while (*s >= '0' && *s <= '9') {
            val += (float)(*s - '0') * frac;
            frac *= 0.1f;
            s++; digits++;
        }
    }
    if (!digits) return 0;
    *out = sign * val;
    return 1;
}

static inline int efi_parse_u32(const char *s, uint32_t *out) {
    while (*s == ' ') s++;
    if (*s < '0' || *s > '9') return 0;
    uint32_t v = 0;
    while (*s >= '0' && *s <= '9') {
        v = v * 10u + (uint32_t)(*s - '0');
        s++;
    }
    *out = v;
    return 1;
}

static void efi_printf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    while (*fmt) {
        if (*fmt == '%' && fmt[1]) {
            fmt++;
            if (*fmt == 's') {
                const char *s = va_arg(ap, const char *);
                efi_puts(s ? s : "(null)");
            } else if (*fmt == 'd') {
                efi_put_i64((int64_t)va_arg(ap, int));
            } else if (*fmt == 'u') {
                efi_put_u64((uint64_t)va_arg(ap, unsigned int));
            } else if (*fmt == 'l' && fmt[1] == 'u') {
                fmt++;
                efi_put_u64(va_arg(ap, uint64_t));
            } else if (*fmt == 'x') {
                efi_put_hex((uint64_t)va_arg(ap, unsigned int));
            } else if (*fmt == 'p') {
                efi_put_hex((uint64_t)(uintptr_t)va_arg(ap, void *));
            } else if (*fmt == '%') {
                efi_putc('%');
            } else {
                efi_putc('%'); efi_putc(*fmt);
            }
            fmt++;
        } else {
            efi_putc(*fmt++);
        }
    }
    va_end(ap);
}

static inline size_t efi_readline(char *buf, size_t max_len) {
    size_t len = 0;
    for (;;) {
        UINTN idx = 0;
        gBS->WaitForEvent(1, &gST->ConIn->WaitForKey, &idx);
        EFI_INPUT_KEY key;
        if (EFI_ERROR(gST->ConIn->ReadKeyStroke(gST->ConIn, &key))) continue;

        if (key.UnicodeChar == L'\r' || key.UnicodeChar == L'\n') {
            efi_puts("\n");
            buf[len] = 0;
            return len;
        } else if (key.UnicodeChar == L'\b' || key.UnicodeChar == 0x7F) {
            if (len > 0) {
                len--;
                efi_puts("\b \b");
            }
        } else if (key.UnicodeChar >= 0x20 && len + 4 < max_len) {
            uint16_t ch = key.UnicodeChar;
            if (ch < 0x80) {
                buf[len++] = (char)ch;
            } else if (ch < 0x800) {
                buf[len++] = (char)(0xC0 | (ch >> 6));
                buf[len++] = (char)(0x80 | (ch & 0x3F));
            } else {
                buf[len++] = (char)(0xE0 | (ch >> 12));
                buf[len++] = (char)(0x80 | ((ch >> 6) & 0x3F));
                buf[len++] = (char)(0x80 | (ch & 0x3F));
            }
            CHAR16 out[2] = { ch, 0 };
            gST->ConOut->OutputString(gST->ConOut, out);
        }
    }
}

/* ---- Read file from boot volume (-1) or specific fs_index (0..N-1) ---- */
static EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *efi_get_fs(int fs_index) {
    EFI_GUID sfs_guid = EFI_SIMPLE_FILE_SYSTEM_PROTOCOL_GUID;
    if (fs_index < 0) {
        EFI_GUID lip_guid = EFI_LOADED_IMAGE_PROTOCOL_GUID;
        EFI_LOADED_IMAGE_PROTOCOL *lip = NULL;
        if (EFI_ERROR(gBS->HandleProtocol(gImageHandle, &lip_guid, (void **)&lip))) return NULL;
        EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *sfs = NULL;
        if (EFI_ERROR(gBS->HandleProtocol(lip->DeviceHandle, &sfs_guid, (void **)&sfs))) return NULL;
        return sfs;
    }
    UINTN count = 0;
    EFI_HANDLE *handles = NULL;
    if (EFI_ERROR(gBS->LocateHandleBuffer(ByProtocol, &sfs_guid, NULL, &count, &handles))) return NULL;
    EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *sfs = NULL;
    if ((UINTN)fs_index < count) {
        gBS->HandleProtocol(handles[fs_index], &sfs_guid, (void **)&sfs);
    }
    gBS->FreePool(handles);
    return sfs;
}

static void *efi_read_file_fs(int fs_index, const char *utf8_path, size_t *out_size) {
    EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *sfs = efi_get_fs(fs_index);
    if (!sfs) return NULL;

    EFI_FILE_PROTOCOL *root = NULL;
    if (EFI_ERROR(sfs->OpenVolume(sfs, &root))) return NULL;

    CHAR16 wpath[256];
    int wi = 0;
    for (int i = 0; utf8_path[i] && wi < 254; i++) {
        char c = utf8_path[i];
        wpath[wi++] = (c == '/') ? L'\\' : (CHAR16)(unsigned char)c;
    }
    wpath[wi] = 0;

    EFI_FILE_PROTOCOL *file = NULL;
    if (EFI_ERROR(root->Open(root, &file, wpath, EFI_FILE_MODE_READ, 0))) {
        root->Close(root);
        return NULL;
    }

    EFI_GUID fi_guid = EFI_FILE_INFO_ID;
    UINT8 info_buf[512];
    UINTN info_size = sizeof(info_buf);
    if (EFI_ERROR(file->GetInfo(file, &fi_guid, &info_size, info_buf))) {
        file->Close(file);
        root->Close(root);
        return NULL;
    }

    UINT64 fsize = ((EFI_FILE_INFO *)info_buf)->FileSize;
    void *data = efi_alloc((size_t)fsize);
    if (!data) {
        file->Close(file);
        root->Close(root);
        return NULL;
    }

    UINT64 offset = 0;
    while (offset < fsize) {
        UINTN chunk = (UINTN)((fsize - offset) > (1024ULL * 1024ULL) ? (1024ULL * 1024ULL) : (fsize - offset));
        if (EFI_ERROR(file->Read(file, &chunk, (UINT8 *)data + offset))) {
            efi_free(data, (size_t)fsize);
            file->Close(file);
            root->Close(root);
            return NULL;
        }
        if (chunk == 0) break;
        offset += chunk;
    }

    file->Close(file);
    root->Close(root);
    if (offset != fsize) {
        efi_free(data, (size_t)fsize);
        return NULL;
    }
    *out_size = (size_t)offset;
    return data;
}

typedef struct {
    int fs_index;
    char path[128];
    uint64_t size_mb;
} EfimFoundModel;

static int has_efim_ext(const CHAR16 *name) {
    int len = 0;
    while (name[len]) len++;
    if (len < 5) return 0;
    const CHAR16 *ext = name + len - 5;
    return (ext[0] == L'.') &&
           (ext[1] == L'e' || ext[1] == L'E') &&
           (ext[2] == L'f' || ext[2] == L'F') &&
           (ext[3] == L'i' || ext[3] == L'I') &&
           (ext[4] == L'm' || ext[4] == L'M');
}

static void scan_dir_for_efim(EFI_FILE_PROTOCOL *root, int fs_index, const char *dir_prefix, CHAR16 *wdir, EfimFoundModel *out, int *count, int max_out) {
    EFI_FILE_PROTOCOL *dir = NULL;
    if (EFI_ERROR(root->Open(root, &dir, wdir, EFI_FILE_MODE_READ, 0))) return;
    UINT8 buf[512];
    for (;;) {
        UINTN sz = sizeof(buf);
        if (EFI_ERROR(dir->Read(dir, &sz, buf)) || sz == 0) break;
        EFI_FILE_INFO *fi = (EFI_FILE_INFO *)buf;
        if (fi->Attribute & 0x10) continue; /* skip directories */
        if (has_efim_ext(fi->FileName) && *count < max_out) {
            EfimFoundModel *e = &out[*count];
            e->fs_index = fs_index;
            e->size_mb = fi->FileSize / (1024ULL * 1024ULL);
            int p = 0;
            for (int i = 0; dir_prefix[i] && p < 120; i++) e->path[p++] = dir_prefix[i];
            for (int i = 0; fi->FileName[i] && p < 126; i++) {
                e->path[p++] = (char)(fi->FileName[i] < 128 ? fi->FileName[i] : '?');
            }
            e->path[p] = 0;
            (*count)++;
        }
    }
    dir->Close(dir);
}

static int efi_scan_efim_models(EfimFoundModel *out, int max_out, UINTN *out_fs_count) {
    EFI_GUID sfs_guid = EFI_SIMPLE_FILE_SYSTEM_PROTOCOL_GUID;
    UINTN fs_count = 0;
    EFI_HANDLE *handles = NULL;
    int found = 0;
    if (EFI_ERROR(gBS->LocateHandleBuffer(ByProtocol, &sfs_guid, NULL, &fs_count, &handles))) {
        *out_fs_count = 0;
        return 0;
    }
    *out_fs_count = fs_count;
    for (UINTN i = 0; i < fs_count && found < max_out; i++) {
        EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *sfs = NULL;
        if (EFI_ERROR(gBS->HandleProtocol(handles[i], &sfs_guid, (void **)&sfs)) || !sfs) continue;
        EFI_FILE_PROTOCOL *root = NULL;
        if (EFI_ERROR(sfs->OpenVolume(sfs, &root)) || !root) continue;
        scan_dir_for_efim(root, (int)i, "\\", L"\\", out, &found, max_out);
        scan_dir_for_efim(root, (int)i, "\\models\\", L"\\models", out, &found, max_out);
        root->Close(root);
    }
    gBS->FreePool(handles);
    return found;
}

#endif
