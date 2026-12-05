#ifndef EFILM_MODEL_H
#define EFILM_MODEL_H

#include "efi_lib.h"

#define EFIM_MAGIC   0x4D494645u /* "EFIM" */
#define EFIM_VERSION 1u

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    uint32_t seq_len;
    float    rope_theta;
    float    rms_eps;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t im_start_id;
    uint32_t im_end_id;
    uint32_t n_merges;
    uint32_t tied_embeddings;
} EfimHeader;

typedef struct __attribute__((packed)) {
    float  d;
    int8_t qs[32];
} q8_block_t;

typedef struct __attribute__((packed)) {
    uint32_t left_id;
    uint32_t right_id;
    uint32_t merged_id;
} EfimMerge;

typedef struct {
    const float      *attn_norm;
    const q8_block_t *wq;
    const q8_block_t *wk;
    const q8_block_t *wv;
    const q8_block_t *wo;
    const float      *ffn_norm;
    const q8_block_t *w_gate;
    const q8_block_t *w_up;
    const q8_block_t *w_down;
} EfimLayer;

/* Open-addressing hash table for BPE merges: (left_id, right_id) -> (rank, merged_id) */
typedef struct {
    uint64_t key;       /* ((uint64_t)left << 32) | right, 0xFFFFFFFFFFFFFFFF = empty */
    uint32_t rank;
    uint32_t merged_id;
} MergeEntry;

typedef struct {
    EfimHeader hdr;
    const uint8_t *raw_file;
    size_t         raw_size;

    /* Tokenizer */
    const char **vocab;
    uint16_t    *vocab_len;
    int32_t      byte_tokens[256];
    MergeEntry  *merge_ht;
    uint32_t     merge_ht_mask;

    /* Weights */
    const q8_block_t *token_embd;
    EfimLayer        *layers;
    const float      *output_norm;
    const q8_block_t *output_weight;

    /* Runtime activation & KV cache buffers */
    float *x;
    float *xb;
    float *xb2;
    float *hb;
    float *hb2;
    float *q;
    float *k;
    float *v;
    float *att;
    float *logits;
    q8_block_t *xq;
    float *key_cache;
    float *value_cache;
} EfimModel;

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static int efim_load(EfimModel *m, const uint8_t *data, size_t size) {
    if (size < sizeof(EfimHeader)) return -1;
    efim_memcpy(&m->hdr, data, sizeof(EfimHeader));
    if (m->hdr.magic != EFIM_MAGIC || m->hdr.version != EFIM_VERSION) return -2;

    m->raw_file = data;
    m->raw_size = size;

    const uint8_t *p = data + sizeof(EfimHeader);
    uint32_t V = m->hdr.vocab_size;

    m->vocab     = (const char **)efi_alloc(V * sizeof(char *));
    m->vocab_len = (uint16_t *)efi_alloc(V * sizeof(uint16_t));
    if (!m->vocab || !m->vocab_len) return -3;

    for (uint32_t i = 0; i < 256; i++) m->byte_tokens[i] = -1;
    for (uint32_t i = 0; i < V; i++) {
        uint16_t len;
        efim_memcpy(&len, p, 2);
        p += 2;
        m->vocab_len[i] = len;
        m->vocab[i] = (const char *)p;
        if (len == 1 && m->byte_tokens[(uint8_t)p[0]] < 0) {
            m->byte_tokens[(uint8_t)p[0]] = (int32_t)i;
        }
        p += len;
    }

    /* Build BPE merge hash table */
    uint32_t cap = 16;
    while (cap < m->hdr.n_merges * 2) cap <<= 1;
    m->merge_ht_mask = cap - 1;
    m->merge_ht = (MergeEntry *)efi_alloc(cap * sizeof(MergeEntry));
    if (!m->merge_ht) return -4;
    for (uint32_t i = 0; i < cap; i++) m->merge_ht[i].key = 0xFFFFFFFFFFFFFFFFULL;

    const EfimMerge *merges = (const EfimMerge *)p;
    p += (size_t)m->hdr.n_merges * sizeof(EfimMerge);
    for (uint32_t r = 0; r < m->hdr.n_merges; r++) {
        uint64_t key = ((uint64_t)merges[r].left_id << 32) | merges[r].right_id;
        uint32_t idx = (uint32_t)hash_u64(key) & m->merge_ht_mask;
        while (m->merge_ht[idx].key != 0xFFFFFFFFFFFFFFFFULL) {
            idx = (idx + 1) & m->merge_ht_mask;
        }
        m->merge_ht[idx].key = key;
        m->merge_ht[idx].rank = r;
        m->merge_ht[idx].merged_id = merges[r].merged_id;
    }

    /* Align pointer to 4 bytes before weights */
    uintptr_t off = (uintptr_t)(p - data);
    if (off & 3) p += (4 - (off & 3));

    uint32_t D  = m->hdr.dim;
    uint32_t HD = m->hdr.hidden_dim;
    uint32_t L  = m->hdr.n_layers;
    uint32_t head_dim = D / m->hdr.n_heads;
    uint32_t kv_dim   = m->hdr.n_kv_heads * head_dim;

    m->token_embd = (const q8_block_t *)p;
    p += (size_t)V * (D / 32) * sizeof(q8_block_t);

    m->layers = (EfimLayer *)efi_alloc(L * sizeof(EfimLayer));
    if (!m->layers) return -5;

    for (uint32_t l = 0; l < L; l++) {
        EfimLayer *ly = &m->layers[l];
        ly->attn_norm = (const float *)p;      p += (size_t)D * sizeof(float);
        ly->wq        = (const q8_block_t *)p; p += (size_t)D * (D / 32) * sizeof(q8_block_t);
        ly->wk        = (const q8_block_t *)p; p += (size_t)kv_dim * (D / 32) * sizeof(q8_block_t);
        ly->wv        = (const q8_block_t *)p; p += (size_t)kv_dim * (D / 32) * sizeof(q8_block_t);
        ly->wo        = (const q8_block_t *)p; p += (size_t)D * (D / 32) * sizeof(q8_block_t);
        ly->ffn_norm  = (const float *)p;      p += (size_t)D * sizeof(float);
        ly->w_gate    = (const q8_block_t *)p; p += (size_t)HD * (D / 32) * sizeof(q8_block_t);
        ly->w_up      = (const q8_block_t *)p; p += (size_t)HD * (D / 32) * sizeof(q8_block_t);
        ly->w_down    = (const q8_block_t *)p; p += (size_t)D * (HD / 32) * sizeof(q8_block_t);
    }

    m->output_norm = (const float *)p;
    p += (size_t)D * sizeof(float);

    m->output_weight = m->hdr.tied_embeddings ? m->token_embd : (const q8_block_t *)p;

    /* Allocate runtime buffers */
    uint32_t S = m->hdr.seq_len;
    m->x      = (float *)efi_alloc(D * sizeof(float));
    m->xb     = (float *)efi_alloc(D * sizeof(float));
    m->xb2    = (float *)efi_alloc(D * sizeof(float));
    m->hb     = (float *)efi_alloc(HD * sizeof(float));
    m->hb2    = (float *)efi_alloc(HD * sizeof(float));
    m->q      = (float *)efi_alloc(D * sizeof(float));
    m->k      = (float *)efi_alloc(kv_dim * sizeof(float));
    m->v      = (float *)efi_alloc(kv_dim * sizeof(float));
    m->att    = (float *)efi_alloc(m->hdr.n_heads * S * sizeof(float));
    m->logits = (float *)efi_alloc(V * sizeof(float));
    uint32_t max_in = (HD > D ? HD : D);
    m->xq     = (q8_block_t *)efi_alloc((max_in / 32) * sizeof(q8_block_t));

    size_t kv_bytes = (size_t)L * S * kv_dim * sizeof(float);
    m->key_cache   = (float *)efi_alloc(kv_bytes);
    m->value_cache = (float *)efi_alloc(kv_bytes);

    if (!m->x || !m->xb || !m->xb2 || !m->hb || !m->hb2 || !m->q ||
        !m->k || !m->v || !m->att || !m->logits || !m->xq ||
        !m->key_cache || !m->value_cache) {
        return -6;
    }

    efim_memset(m->x, 0, D * sizeof(float));
    efim_memset(m->xb, 0, D * sizeof(float));
    efim_memset(m->xb2, 0, D * sizeof(float));
    efim_memset(m->hb, 0, HD * sizeof(float));
    efim_memset(m->hb2, 0, HD * sizeof(float));
    efim_memset(m->q, 0, D * sizeof(float));
    efim_memset(m->k, 0, kv_dim * sizeof(float));
    efim_memset(m->v, 0, kv_dim * sizeof(float));
    efim_memset(m->att, 0, m->hdr.n_heads * S * sizeof(float));
    efim_memset(m->logits, 0, V * sizeof(float));
    efim_memset(m->xq, 0, (max_in / 32) * sizeof(q8_block_t));
    efim_memset(m->key_cache, 0, kv_bytes);
    efim_memset(m->value_cache, 0, kv_bytes);
    return 0;
}

static void efim_free_model(EfimModel *m) {
    if (!m || !m->raw_file) return;
    uint32_t D  = m->hdr.dim;
    uint32_t HD = m->hdr.hidden_dim;
    uint32_t L  = m->hdr.n_layers;
    uint32_t V  = m->hdr.vocab_size;
    uint32_t S  = m->hdr.seq_len;
    uint32_t head_dim = D / m->hdr.n_heads;
    uint32_t kv_dim   = m->hdr.n_kv_heads * head_dim;
    uint32_t max_in   = (HD > D ? HD : D);

    efi_free((void *)m->vocab, V * sizeof(char *));
    efi_free(m->vocab_len, V * sizeof(uint16_t));
    efi_free(m->merge_ht, (m->merge_ht_mask + 1) * sizeof(MergeEntry));
    efi_free(m->layers, L * sizeof(EfimLayer));
    efi_free(m->x, D * sizeof(float));
    efi_free(m->xb, D * sizeof(float));
    efi_free(m->xb2, D * sizeof(float));
    efi_free(m->hb, HD * sizeof(float));
    efi_free(m->hb2, HD * sizeof(float));
    efi_free(m->q, D * sizeof(float));
    efi_free(m->k, kv_dim * sizeof(float));
    efi_free(m->v, kv_dim * sizeof(float));
    efi_free(m->att, m->hdr.n_heads * S * sizeof(float));
    efi_free(m->logits, V * sizeof(float));
    efi_free(m->xq, (max_in / 32) * sizeof(q8_block_t));
    efi_free(m->key_cache, (size_t)L * S * kv_dim * sizeof(float));
    efi_free(m->value_cache, (size_t)L * S * kv_dim * sizeof(float));
    efi_free((void *)m->raw_file, m->raw_size);
    efim_memset(m, 0, sizeof(*m));
}

/* ---- BPE Tokenizer ---- */
static int lookup_merge(const EfimModel *m, uint32_t left_id, uint32_t right_id, uint32_t *out_rank, uint32_t *out_merged) {
    uint64_t key = ((uint64_t)left_id << 32) | right_id;
    uint32_t idx = (uint32_t)hash_u64(key) & m->merge_ht_mask;
    while (m->merge_ht[idx].key != 0xFFFFFFFFFFFFFFFFULL) {
        if (m->merge_ht[idx].key == key) {
            *out_rank = m->merge_ht[idx].rank;
            *out_merged = m->merge_ht[idx].merged_id;
            return 1;
        }
        idx = (idx + 1) & m->merge_ht_mask;
    }
    return 0;
}

static size_t efim_encode(const EfimModel *m, const char *text, uint32_t *tokens, size_t max_tokens) {
    size_t n = 0;
    size_t len = efim_strlen(text);
    for (size_t i = 0; i < len && n < max_tokens; i++) {
        int32_t id = m->byte_tokens[(uint8_t)text[i]];
        if (id >= 0) tokens[n++] = (uint32_t)id;
    }

    /* Iteratively merge best-ranked adjacent pair */
    for (;;) {
        uint32_t best_rank = 0xFFFFFFFFu;
        uint32_t best_merged = 0;
        size_t best_pos = (size_t)-1;

        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t rank, merged;
            if (lookup_merge(m, tokens[i], tokens[i + 1], &rank, &merged)) {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_merged = merged;
                    best_pos = i;
                }
            }
        }
        if (best_pos == (size_t)-1) break;

        tokens[best_pos] = best_merged;
        for (size_t i = best_pos + 1; i + 1 < n; i++) {
            tokens[i] = tokens[i + 1];
        }
        n--;
    }
    return n;
}

/* ---- Math & Inference Kernels ---- */
static void rmsnorm(float *o, const float *x, const float *w, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / efim_sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) o[i] = w[i] * (ss * x[i]);
}

static void softmax(float *x, uint32_t n) {
    float max_val = x[0];
    for (uint32_t i = 1; i < n; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = efim_expf(x[i] - max_val);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

static void quantize_q8(q8_block_t *dst, const float *src, uint32_t n) {
    uint32_t nb = n / 32;
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float v = efim_fabsf(xb[i]);
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = d > 0.0f ? (127.0f / amax) : 0.0f;
        dst[b].d = d;
        for (int i = 0; i < 32; i++) {
            int q = (int)(xb[i] * id + (xb[i] >= 0.0f ? 0.5f : -0.5f));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[b].qs[i] = (int8_t)q;
        }
    }
}

static void matmul_q8_rows(float *out, const q8_block_t *w, const q8_block_t *x, uint32_t row_start, uint32_t row_end, uint32_t cols) {
    uint32_t nb = cols / 32;
#ifdef __AVX2__
    typedef char      v32qi __attribute__((vector_size(32)));
    typedef short     v16hi __attribute__((vector_size(32)));
    typedef int       v8si  __attribute__((vector_size(32)));
    typedef float     v8sf  __attribute__((vector_size(32)));
    const v16hi ones16 = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};

    for (uint32_t r = row_start; r < row_end; r++) {
        const q8_block_t *wr = w + (size_t)r * nb;
        v8sf acc = {0,0,0,0,0,0,0,0};
        for (uint32_t b = 0; b < nb; b++) {
            v32qi vw, vx;
            efim_memcpy(&vw, wr[b].qs, 32);
            efim_memcpy(&vx, x[b].qs, 32);
            v32qi ax = __builtin_ia32_psignb256(vw, vw);
            v32qi sy = __builtin_ia32_psignb256(vx, vw);
            v16hi p16 = __builtin_ia32_pmaddubsw256(ax, sy);
            v8si  p32 = __builtin_ia32_pmaddwd256(p16, ones16);
            v8sf  pf  = __builtin_convertvector(p32, v8sf);
            float scale = wr[b].d * x[b].d;
            v8sf  vs  = {scale, scale, scale, scale, scale, scale, scale, scale};
            acc += pf * vs;
        }
        float sum = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
        out[r] = sum;
    }
#else
    for (uint32_t r = row_start; r < row_end; r++) {
        const q8_block_t *wr = w + (size_t)r * nb;
        float sum = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            int32_t isum = 0;
            const int8_t *wq = wr[b].qs;
            const int8_t *xq = x[b].qs;
            for (int i = 0; i < 32; i++) {
                isum += (int32_t)wq[i] * (int32_t)xq[i];
            }
            sum += (wr[b].d * x[b].d) * (float)isum;
        }
        out[r] = sum;
    }
#endif
}

#ifndef EFILM_HOST_TEST
static EFI_MP_SERVICES_PROTOCOL *g_efim_mp = NULL;
static UINTN g_efim_enabled_cpus = 1;

typedef struct {
    float *out;
    const q8_block_t *w;
    const q8_block_t *x;
    uint32_t rows;
    uint32_t cols;
    volatile uint32_t next_row;
} EfimMatmulJob;

static void EFIAPI matmul_ap_worker(void *arg) {
    EfimMatmulJob *job = (EfimMatmulJob *)arg;
    for (;;) {
        uint32_t start = __sync_fetch_and_add(&job->next_row, 32);
        if (start >= job->rows) break;
        uint32_t end = start + 32;
        if (end > job->rows) end = job->rows;
        matmul_q8_rows(job->out, job->w, job->x, start, end, job->cols);
    }
}
#endif

static void matmul_q8(float *out, const q8_block_t *w, const q8_block_t *x, uint32_t rows, uint32_t cols) {
#ifndef EFILM_HOST_TEST
    if (g_efim_mp && g_efim_enabled_cpus >= 3 && rows >= 512) {
        EfimMatmulJob job = { out, w, x, rows, cols, 0 };
        if (!EFI_ERROR(g_efim_mp->StartupAllAPs(g_efim_mp, matmul_ap_worker, 0, NULL, 0, &job, NULL))) {
            return;
        }
    }
#endif
    matmul_q8_rows(out, w, x, 0, rows, cols);
}

static void dequant_row(float *out, const q8_block_t *w, uint32_t row, uint32_t cols) {
    uint32_t nb = cols / 32;
    const q8_block_t *wr = w + (size_t)row * nb;
    for (uint32_t b = 0; b < nb; b++) {
        float d = wr[b].d;
        for (int i = 0; i < 32; i++) {
            out[b * 32 + i] = d * (float)wr[b].qs[i];
        }
    }
}

static float *efim_forward(EfimModel *m, uint32_t token, uint32_t pos) {
    uint32_t D        = m->hdr.dim;
    uint32_t HD       = m->hdr.hidden_dim;
    uint32_t L        = m->hdr.n_layers;
    uint32_t n_heads  = m->hdr.n_heads;
    uint32_t n_kv     = m->hdr.n_kv_heads;
    uint32_t head_dim = D / n_heads;
    uint32_t kv_dim   = n_kv * head_dim;
    uint32_t kv_mul   = n_heads / n_kv;
    uint32_t S        = m->hdr.seq_len;

    dequant_row(m->x, m->token_embd, token, D);

    for (uint32_t l = 0; l < L; l++) {
        EfimLayer *ly = &m->layers[l];

        rmsnorm(m->xb, m->x, ly->attn_norm, D, m->hdr.rms_eps);
        quantize_q8(m->xq, m->xb, D);

        matmul_q8(m->q, ly->wq, m->xq, D, D);
        matmul_q8(m->k, ly->wk, m->xq, kv_dim, D);
        matmul_q8(m->v, ly->wv, m->xq, kv_dim, D);

        /* RoPE (interleaved pairs 2*i, 2*i+1 as in GGUF llama arch) */
        for (uint32_t h = 0; h < n_heads; h++) {
            for (uint32_t i = 0; i < head_dim; i += 2) {
                float freq = 1.0f / efim_powf(m->hdr.rope_theta, (float)i / (float)head_dim);
                float val = (float)pos * freq;
                float fsin, fcos;
                efim_sincosf(val, &fsin, &fcos);
                float q0 = m->q[h * head_dim + i];
                float q1 = m->q[h * head_dim + i + 1];
                m->q[h * head_dim + i]     = q0 * fcos - q1 * fsin;
                m->q[h * head_dim + i + 1] = q0 * fsin + q1 * fcos;
                if (h < n_kv) {
                    float k0 = m->k[h * head_dim + i];
                    float k1 = m->k[h * head_dim + i + 1];
                    m->k[h * head_dim + i]     = k0 * fcos - k1 * fsin;
                    m->k[h * head_dim + i + 1] = k0 * fsin + k1 * fcos;
                }
            }
        }

        /* Save K, V to cache */
        size_t loff = (size_t)l * S * kv_dim;
        efim_memcpy(m->key_cache   + loff + (size_t)pos * kv_dim, m->k, kv_dim * sizeof(float));
        efim_memcpy(m->value_cache + loff + (size_t)pos * kv_dim, m->v, kv_dim * sizeof(float));

        /* Multi-head GQA attention */
        float inv_sqrt_hd = 1.0f / efim_sqrtf((float)head_dim);
        for (uint32_t h = 0; h < n_heads; h++) {
            const float *qh = m->q + h * head_dim;
            float *atth = m->att + h * S;
            uint32_t kvh = h / kv_mul;

            for (uint32_t t = 0; t <= pos; t++) {
                const float *kh = m->key_cache + loff + (size_t)t * kv_dim + kvh * head_dim;
                float score = 0.0f;
                for (uint32_t i = 0; i < head_dim; i++) score += qh[i] * kh[i];
                atth[t] = score * inv_sqrt_hd;
            }
            softmax(atth, pos + 1);

            float *xbh = m->xb + h * head_dim;
            for (uint32_t i = 0; i < head_dim; i++) xbh[i] = 0.0f;
            for (uint32_t t = 0; t <= pos; t++) {
                const float *vh = m->value_cache + loff + (size_t)t * kv_dim + kvh * head_dim;
                float a = atth[t];
                for (uint32_t i = 0; i < head_dim; i++) xbh[i] += a * vh[i];
            }
        }

        quantize_q8(m->xq, m->xb, D);
        matmul_q8(m->xb2, ly->wo, m->xq, D, D);
        for (uint32_t i = 0; i < D; i++) m->x[i] += m->xb2[i];

        /* FFN SwiGLU */
        rmsnorm(m->xb, m->x, ly->ffn_norm, D, m->hdr.rms_eps);
        quantize_q8(m->xq, m->xb, D);
        matmul_q8(m->hb,  ly->w_gate, m->xq, HD, D);
        matmul_q8(m->hb2, ly->w_up,   m->xq, HD, D);

        for (uint32_t i = 0; i < HD; i++) {
            float v = m->hb[i];
            float silu = v / (1.0f + efim_expf(-v));
            m->hb[i] = silu * m->hb2[i];
        }

        quantize_q8(m->xq, m->hb, HD);
        matmul_q8(m->xb, ly->w_down, m->xq, D, HD);
        for (uint32_t i = 0; i < D; i++) m->x[i] += m->xb[i];
    }

    rmsnorm(m->x, m->x, m->output_norm, D, m->hdr.rms_eps);
    quantize_q8(m->xq, m->x, D);
    matmul_q8(m->logits, m->output_weight, m->xq, m->hdr.vocab_size, D);

    return m->logits;
}

static uint32_t sample_argmax(const float *logits, uint32_t n) {
    uint32_t best = 0;
    float best_val = logits[0];
    for (uint32_t i = 1; i < n; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best = i;
        }
    }
    return best;
}

static inline uint64_t efim_xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static uint32_t sample_token(float *logits, uint32_t V, float temp, float repeat_penalty,
                             uint32_t top_k, const uint32_t *recent, size_t n_recent,
                             uint64_t *rng_state) {
    /* Apply repetition penalty to recently generated tokens */
    if (repeat_penalty > 1.001f && n_recent > 0) {
        for (size_t i = 0; i < n_recent; i++) {
            uint32_t tok = recent[i];
            if (tok >= V) continue;
            /* Skip if already penalized earlier in recent[] */
            int seen = 0;
            for (size_t j = 0; j < i; j++) {
                if (recent[j] == tok) { seen = 1; break; }
            }
            if (seen) continue;
            if (logits[tok] > 0.0f) logits[tok] /= repeat_penalty;
            else                    logits[tok] *= repeat_penalty;
        }
    }

    if (temp <= 0.01f) {
        return sample_argmax(logits, V);
    }

    uint32_t k = (top_k > 0 && top_k <= 128) ? top_k : 64;
    if (k > V) k = V;

    uint32_t top_ids[128];
    float    top_vals[128];
    uint32_t filled = 0;
    uint32_t min_idx = 0;

    for (uint32_t i = 0; i < V; i++) {
        float val = logits[i];
        if (filled < k) {
            top_ids[filled] = i;
            top_vals[filled] = val;
            if (val < top_vals[min_idx]) min_idx = filled;
            filled++;
        } else if (val > top_vals[min_idx]) {
            top_ids[min_idx] = i;
            top_vals[min_idx] = val;
            min_idx = 0;
            for (uint32_t j = 1; j < k; j++) {
                if (top_vals[j] < top_vals[min_idx]) min_idx = j;
            }
        }
    }

    float max_v = top_vals[0];
    for (uint32_t i = 1; i < k; i++) {
        if (top_vals[i] > max_v) max_v = top_vals[i];
    }

    float sum = 0.0f;
    for (uint32_t i = 0; i < k; i++) {
        top_vals[i] = efim_expf((top_vals[i] - max_v) / temp);
        sum += top_vals[i];
    }

    float r = (float)((efim_xorshift64(rng_state) >> 40) & 0xFFFFFFu) / (float)0x1000000u;
    float cdf = 0.0f;
    float inv_sum = 1.0f / sum;
    for (uint32_t i = 0; i < k; i++) {
        cdf += top_vals[i] * inv_sum;
        if (r <= cdf) return top_ids[i];
    }
    return top_ids[0];
}

#endif
