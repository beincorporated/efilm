#include "efi.h"
#include "efi_lib.h"
#include "efim_model.h"

int _fltused = 1;

typedef struct {
    float    temperature;
    float    repeat_penalty;
    uint32_t top_k;
    int      fs_index; /* -1 = boot volume, 0..N = fs0..fsN */
    char     model_path[128];
} EfimConfig;

static inline uint64_t read_rdtsc(void) {
    uint32_t lo, hi;
    __asm__ volatile ("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

static void print_token(const EfimModel *m, uint32_t tok) {
    if (tok >= m->hdr.vocab_size) return;
    uint16_t len = m->vocab_len[tok];
    const char *s = m->vocab[tok];
    char buf[256];
    uint16_t n = len < sizeof(buf) - 1 ? len : (uint16_t)(sizeof(buf) - 1);
    efim_memcpy(buf, s, n);
    buf[n] = 0;
    efi_puts(buf);
}

static size_t build_chat_turn(const EfimModel *m, const char *role, const char *text, uint32_t *out, size_t max_out) {
    size_t n = 0;
    if (n < max_out) out[n++] = m->hdr.im_start_id;
    n += efim_encode(m, role, out + n, max_out - n);
    n += efim_encode(m, "\n", out + n, max_out - n);
    if (text && text[0]) {
        n += efim_encode(m, text, out + n, max_out - n);
        if (n < max_out) out[n++] = m->hdr.im_end_id;
        n += efim_encode(m, "\n", out + n, max_out - n);
    }
    return n;
}

static void print_fs_prefix(int fs_index) {
    if (fs_index < 0) efi_puts("boot:");
    else efi_printf("fs%d:", fs_index);
}

static int load_model_with_config(EfimModel *model, const EfimConfig *cfg,
                                  uint32_t *prompt_tokens, size_t *sys_n,
                                  uint32_t *pos, float **logits) {
    efi_puts("Loading ");
    print_fs_prefix(cfg->fs_index);
    efi_printf("%s...\n", cfg->model_path);

    size_t model_size = 0;
    uint8_t *model_data = (uint8_t *)efi_read_file_fs(cfg->fs_index, cfg->model_path, &model_size);
    if (!model_data) {
        gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTRED | (EFI_BLACK << 4));
        efi_puts("ERROR: Failed to read model file!\n");
        gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTGRAY | (EFI_BLACK << 4));
        return -1;
    }

    efi_printf("Read %lu MB. Initializing transformer...\n", (uint64_t)(model_size / (1024 * 1024)));
    int rc = efim_load(model, model_data, model_size);
    if (rc != 0) {
        efi_free(model_data, model_size);
        gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTRED | (EFI_BLACK << 4));
        efi_printf("ERROR: efim_load failed with code %d\n", rc);
        gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTGRAY | (EFI_BLACK << 4));
        return -2;
    }

    efi_printf("Model ready! dim=%u layers=%u heads=%u kv=%u vocab=%u seq=%u\n",
               model->hdr.dim, model->hdr.n_layers, model->hdr.n_heads,
               model->hdr.n_kv_heads, model->hdr.vocab_size, model->hdr.seq_len);

    *pos = 0;
    *sys_n = build_chat_turn(model, "system",
        "You are a helpful AI assistant running bare-metal inside UEFI firmware.",
        prompt_tokens, 2048);
    for (size_t i = 0; i < *sys_n && *pos < model->hdr.seq_len - 1; i++) {
        *logits = efim_forward(model, prompt_tokens[i], (*pos)++);
    }
    return 0;
}

/* Parse "fs1:\path\model.efim" or "boot:\MODEL.EFIM" or "\MODEL.EFIM" */
static void parse_volume_and_path(const char *in, int *fs_idx, char *out_path, size_t max_path) {
    if ((in[0] == 'f' || in[0] == 'F') && (in[1] == 's' || in[1] == 'S')) {
        uint32_t idx = 0;
        const char *p = in + 2;
        if (*p >= '0' && *p <= '9') {
            while (*p >= '0' && *p <= '9') { idx = idx * 10 + (uint32_t)(*p - '0'); p++; }
            if (*p == ':') {
                *fs_idx = (int)idx;
                p++;
                size_t j = 0;
                if (*p != '\\' && *p != '/' && j + 1 < max_path) out_path[j++] = '\\';
                while (*p && j + 1 < max_path) out_path[j++] = *p++;
                out_path[j] = 0;
                return;
            }
        }
    } else if ((in[0] == 'b' || in[0] == 'B') && in[1] == 'o' && in[2] == 'o' && in[3] == 't' && in[4] == ':') {
        *fs_idx = -1;
        const char *p = in + 5;
        size_t j = 0;
        if (*p != '\\' && *p != '/' && j + 1 < max_path) out_path[j++] = '\\';
        while (*p && j + 1 < max_path) out_path[j++] = *p++;
        out_path[j] = 0;
        return;
    }
    /* Keep current fs_idx, update path */
    size_t j = 0;
    if (in[0] != '\\' && in[0] != '/' && j + 1 < max_path) out_path[j++] = '\\';
    for (size_t i = 0; in[i] && j + 1 < max_path; i++) out_path[j++] = in[i];
    out_path[j] = 0;
}

static void open_settings_panel(EfimConfig *cfg, EfimModel *model, int *model_loaded,
                                uint32_t *prompt_tokens, size_t *sys_n,
                                uint32_t *pos, float **logits) {
    char buf[256];
    for (;;) {
        gST->ConOut->SetAttribute(gST->ConOut, EFI_YELLOW | (EFI_BLACK << 4));
        efi_puts("\n================ EFILM SETTINGS ================\n");
        gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTGRAY | (EFI_BLACK << 4));
        efi_puts(" [1] Temperature        : "); efi_put_float2(cfg->temperature); efi_puts("  (0.00 = greedy)\n");
        efi_puts(" [2] Repetition Penalty : "); efi_put_float2(cfg->repeat_penalty); efi_puts("  (1.00 = off)\n");
        efi_printf(" [3] Top-K              : %u\n", cfg->top_k);
        efi_puts(" [4] Model Path         : "); print_fs_prefix(cfg->fs_index); efi_printf("%s\n", cfg->model_path);
        efi_puts(" [5] Scan All Volumes for *.EFIM\n");
        efi_puts(" [6] Reload Current Model\n");
        efi_puts(" [0] Back to Chat\n");
        gST->ConOut->SetAttribute(gST->ConOut, EFI_YELLOW | (EFI_BLACK << 4));
        efi_puts("================================================\n");
        gST->ConOut->SetAttribute(gST->ConOut, EFI_WHITE | (EFI_BLACK << 4));
        efi_puts("Select [0-6]> ");

        size_t n = efi_readline(buf, sizeof(buf));
        if (n == 0) continue;

        if (buf[0] == '0') {
            break;
        } else if (buf[0] == '1') {
            efi_puts("New Temperature (e.g. 0.0, 0.7, 1.0): ");
            efi_readline(buf, sizeof(buf));
            float v;
            if (efi_parse_float(buf, &v) && v >= 0.0f && v <= 5.0f) cfg->temperature = v;
            else efi_puts("Invalid value.\n");
        } else if (buf[0] == '2') {
            efi_puts("New Repetition Penalty (e.g. 1.0, 1.15, 1.3): ");
            efi_readline(buf, sizeof(buf));
            float v;
            if (efi_parse_float(buf, &v) && v >= 1.0f && v <= 3.0f) cfg->repeat_penalty = v;
            else efi_puts("Invalid value.\n");
        } else if (buf[0] == '3') {
            efi_puts("New Top-K (1..128): ");
            efi_readline(buf, sizeof(buf));
            uint32_t k;
            if (efi_parse_u32(buf, &k) && k >= 1 && k <= 128) cfg->top_k = k;
            else efi_puts("Invalid value (must be 1..128).\n");
        } else if (buf[0] == '4') {
            efi_puts("Enter path (e.g. fs1:\\MODEL.EFIM or boot:\\MODEL.EFIM): ");
            if (efi_readline(buf, sizeof(buf)) > 0) {
                parse_volume_and_path(buf, &cfg->fs_index, cfg->model_path, sizeof(cfg->model_path));
                if (*model_loaded) { efim_free_model(model); *model_loaded = 0; }
                if (load_model_with_config(model, cfg, prompt_tokens, sys_n, pos, logits) == 0) {
                    *model_loaded = 1;
                }
            }
        } else if (buf[0] == '5') {
            EfimFoundModel found[16];
            UINTN fs_cnt = 0;
            int cnt = efi_scan_efim_models(found, 16, &fs_cnt);
            efi_printf("Scanned %lu volume(s), found %d model(s):\n", (uint64_t)fs_cnt, cnt);
            for (int i = 0; i < cnt; i++) {
                efi_printf("  [%d] fs%d:%s (%lu MB)\n", i + 1, found[i].fs_index, found[i].path, found[i].size_mb);
            }
            if (cnt > 0) {
                efi_puts("Pick number to load (0 = cancel): ");
                efi_readline(buf, sizeof(buf));
                uint32_t pick = 0;
                if (efi_parse_u32(buf, &pick) && pick >= 1 && pick <= (uint32_t)cnt) {
                    EfimFoundModel *sel = &found[pick - 1];
                    cfg->fs_index = sel->fs_index;
                    efim_memcpy(cfg->model_path, sel->path, sizeof(cfg->model_path));
                    if (*model_loaded) { efim_free_model(model); *model_loaded = 0; }
                    if (load_model_with_config(model, cfg, prompt_tokens, sys_n, pos, logits) == 0) {
                        *model_loaded = 1;
                    }
                }
            }
        } else if (buf[0] == '6') {
            if (*model_loaded) { efim_free_model(model); *model_loaded = 0; }
            if (load_model_with_config(model, cfg, prompt_tokens, sys_n, pos, logits) == 0) {
                *model_loaded = 1;
            }
        }
    }
}

EFI_STATUS efilm_run(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable) {
    gImageHandle = ImageHandle;
    gST = SystemTable;
    gBS = SystemTable->BootServices;

    gBS->SetWatchdogTimer(0, 0, 0, NULL);

    EFI_GUID mp_guid = EFI_MP_SERVICES_PROTOCOL_GUID;
    UINTN mp_total = 1, mp_enabled = 1;
    if (!EFI_ERROR(gBS->LocateProtocol(&mp_guid, NULL, (void **)&g_efim_mp)) && g_efim_mp) {
        if (!EFI_ERROR(g_efim_mp->GetNumberOfProcessors(g_efim_mp, &mp_total, &mp_enabled))) {
            g_efim_enabled_cpus = mp_enabled;
        }
    }

    gST->ConOut->ClearScreen(gST->ConOut);
    gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTCYAN | (EFI_BLACK << 4));
    efi_puts("================================================\n");
    efi_puts("   EFILM v1.0 - Bare-Metal UEFI LLM (x86-64-v3) \n");
    efi_puts("================================================\n\n");
    gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTGRAY | (EFI_BLACK << 4));
    efi_printf("CPU: x86-64-v3 (AVX2+FMA) active | CPUs: %lu/%lu\n",
               (uint64_t)g_efim_enabled_cpus, (uint64_t)mp_total);

    EfimConfig cfg;
    cfg.temperature = 0.70f;
    cfg.repeat_penalty = 1.15f;
    cfg.top_k = 40;
    cfg.fs_index = -1;
    efim_memcpy(cfg.model_path, "\\MODEL.EFIM", 12);

    EfimModel model;
    efim_memset(&model, 0, sizeof(model));
    uint32_t prompt_tokens[2048];
    size_t sys_n = 0;
    uint32_t pos = 0;
    float *logits = NULL;
    int model_loaded = 0;

    if (load_model_with_config(&model, &cfg, prompt_tokens, &sys_n, &pos, &logits) == 0) {
        model_loaded = 1;
    } else {
        efi_puts("Use '/settings' to scan volumes and pick another model.\n");
    }

    efi_puts("Commands: '/settings', 'reset', 'exit' | Press Esc to stop generation.\n");

    uint64_t rng_state = read_rdtsc() ^ 0xCAFEBABEDEADBEEFULL;
    uint32_t recent[64];
    size_t   recent_len = 0;
    size_t   recent_head = 0;

    char line[2048];
    for (;;) {
        gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTGREEN | (EFI_BLACK << 4));
        efi_puts("\nYou> ");
        gST->ConOut->SetAttribute(gST->ConOut, EFI_WHITE | (EFI_BLACK << 4));
        size_t len = efi_readline(line, sizeof(line));
        if (len == 0) continue;

        if (efim_strcmp(line, "exit") == 0) break;
        if (efim_strcmp(line, "/settings") == 0 || efim_strcmp(line, "settings") == 0) {
            open_settings_panel(&cfg, &model, &model_loaded, prompt_tokens, &sys_n, &pos, &logits);
            recent_len = 0; recent_head = 0;
            continue;
        }
        if (!model_loaded) {
            efi_puts("No model loaded! Type '/settings' to select one.\n");
            continue;
        }
        if (efim_strcmp(line, "reset") == 0) {
            pos = 0;
            recent_len = 0; recent_head = 0;
            for (size_t i = 0; i < sys_n && pos < model.hdr.seq_len - 1; i++) {
                logits = efim_forward(&model, prompt_tokens[i], pos++);
            }
            efi_puts("[Context reset]\n");
            continue;
        }

        if (pos + 64 >= model.hdr.seq_len) {
            efi_puts("[Context full, resetting]\n");
            pos = 0;
            recent_len = 0; recent_head = 0;
            for (size_t i = 0; i < sys_n && pos < model.hdr.seq_len - 1; i++) {
                logits = efim_forward(&model, prompt_tokens[i], pos++);
            }
        }

        size_t n_tok = build_chat_turn(&model, "user", line, prompt_tokens, 2048);
        n_tok += build_chat_turn(&model, "assistant", NULL, prompt_tokens + n_tok, 2048 - n_tok);

        for (size_t i = 0; i < n_tok && pos < model.hdr.seq_len - 1; i++) {
            logits = efim_forward(&model, prompt_tokens[i], pos++);
        }

        gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTCYAN | (EFI_BLACK << 4));
        efi_puts("AI> ");
        gST->ConOut->SetAttribute(gST->ConOut, EFI_LIGHTGRAY | (EFI_BLACK << 4));

        if (logits[0] != logits[0]) {
            efi_puts("[ERROR: NaN in logits!]\n");
            continue;
        }

        uint32_t next_tok = sample_token(logits, model.hdr.vocab_size,
                                         cfg.temperature, cfg.repeat_penalty, cfg.top_k,
                                         recent, recent_len, &rng_state);
        for (uint32_t step = 0; step < 2048 && pos < model.hdr.seq_len - 1; step++) {
            if (next_tok == 0 || next_tok == model.hdr.eos_id || next_tok == model.hdr.im_end_id) {
                break;
            }
            print_token(&model, next_tok);

            recent[recent_head] = next_tok;
            recent_head = (recent_head + 1) & 63;
            if (recent_len < 64) recent_len++;

            EFI_INPUT_KEY key;
            if (!EFI_ERROR(gST->ConIn->ReadKeyStroke(gST->ConIn, &key)) && key.ScanCode == 0x17) {
                efi_puts(" [Stopped]");
                break;
            }

            logits = efim_forward(&model, next_tok, pos++);
            if (logits[0] != logits[0]) {
                efi_puts(" [NaN!]");
                break;
            }
            next_tok = sample_token(logits, model.hdr.vocab_size,
                                    cfg.temperature, cfg.repeat_penalty, cfg.top_k,
                                    recent, recent_len, &rng_state);
        }
        if (pos < model.hdr.seq_len - 1) {
            efim_forward(&model, model.hdr.im_end_id, pos++);
            uint32_t nl[4];
            size_t nl_n = efim_encode(&model, "\n", nl, 4);
            for (size_t k = 0; k < nl_n && pos < model.hdr.seq_len - 1; k++) {
                efim_forward(&model, nl[k], pos++);
            }
        }
        efi_puts("\n");
    }

    return EFI_SUCCESS;
}
