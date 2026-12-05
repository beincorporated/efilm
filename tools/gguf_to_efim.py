import struct
import sys
import os

# GGUF types
GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor types
GGML_TYPE_F32  = 0
GGML_TYPE_F16  = 1
GGML_TYPE_Q8_0 = 8

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")

def read_val(f, t):
    if t == GGUF_TYPE_UINT8:   return struct.unpack("<B", f.read(1))[0]
    if t == GGUF_TYPE_INT8:    return struct.unpack("<b", f.read(1))[0]
    if t == GGUF_TYPE_UINT16:  return struct.unpack("<H", f.read(2))[0]
    if t == GGUF_TYPE_INT16:   return struct.unpack("<h", f.read(2))[0]
    if t == GGUF_TYPE_UINT32:  return struct.unpack("<I", f.read(4))[0]
    if t == GGUF_TYPE_INT32:   return struct.unpack("<i", f.read(4))[0]
    if t == GGUF_TYPE_FLOAT32: return struct.unpack("<f", f.read(4))[0]
    if t == GGUF_TYPE_BOOL:    return struct.unpack("<?", f.read(1))[0]
    if t == GGUF_TYPE_STRING:  return read_str(f)
    if t == GGUF_TYPE_UINT64:  return struct.unpack("<Q", f.read(8))[0]
    if t == GGUF_TYPE_INT64:   return struct.unpack("<q", f.read(8))[0]
    if t == GGUF_TYPE_FLOAT64: return struct.unpack("<d", f.read(8))[0]
    if t == GGUF_TYPE_ARRAY:
        elem_t, n = struct.unpack("<IQ", f.read(12))
        return [read_val(f, elem_t) for _ in range(n)]
    raise ValueError(f"Unknown GGUF value type: {t}")

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

GPT2_U2B = bytes_to_unicode()

def decode_gpt2_token(s):
    out = bytearray()
    for ch in s:
        if ch in GPT2_U2B:
            out.append(GPT2_U2B[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)

def convert_q8_0_block_stream(raw_bytes):
    # Input: N * (uint16_t fp16 d + 32 int8_t) = N * 34 bytes
    # Output: N * (float32 d + 32 int8_t) = N * 36 bytes
    n_blocks = len(raw_bytes) // 34
    out = bytearray(n_blocks * 36)
    mv_in = memoryview(raw_bytes)
    mv_out = memoryview(out)
    for b in range(n_blocks):
        off_in = b * 34
        off_out = b * 36
        d_f32 = struct.unpack_from("<e", mv_in, off_in)[0]
        struct.pack_into("<f", mv_out, off_out, d_f32)
        mv_out[off_out + 4 : off_out + 36] = mv_in[off_in + 2 : off_in + 34]
    return out

def f16_to_f32_bytes(raw_bytes):
    n = len(raw_bytes) // 2
    vals = struct.unpack(f"<{n}e", raw_bytes)
    return struct.pack(f"<{n}f", *vals)

def quantize_f32_to_q8(raw_f32, n_elems):
    vals = struct.unpack(f"<{n_elems}f", raw_f32)
    n_blocks = n_elems // 32
    out = bytearray(n_blocks * 36)
    mv_out = memoryview(out)
    for b in range(n_blocks):
        chunk = vals[b * 32 : (b + 1) * 32]
        amax = max(abs(x) for x in chunk)
        d = amax / 127.0
        inv_d = (127.0 / amax) if amax > 0.0 else 0.0
        struct.pack_into("<f", mv_out, b * 36, d)
        qs = [max(-127, min(127, int(round(x * inv_d)))) for x in chunk]
        struct.pack_into("<32b", mv_out, b * 36 + 4, *qs)
    return out

def main():
    if len(sys.argv) < 3:
        print("Usage: gguf_to_efim.py <input.gguf> <output.efim>")
        sys.exit(1)

    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(in_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic: {magic}"
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        print(f"GGUF v{version}: {n_tensors} tensors, {n_kv} metadata keys")

        meta = {}
        for _ in range(n_kv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            v = read_val(f, t)
            meta[k] = v

        tensors = {}
        for _ in range(n_tensors):
            name = read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, offset)

        alignment = meta.get("general.alignment", 32)
        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

        arch = meta.get("general.architecture", "llama")
        dim = meta[f"{arch}.embedding_length"]
        hidden_dim = meta[f"{arch}.feed_forward_length"]
        n_layers = meta[f"{arch}.block_count"]
        n_heads = meta[f"{arch}.attention.head_count"]
        n_kv_heads = meta.get(f"{arch}.attention.head_count_kv", n_heads)
        tokens_list = meta["tokenizer.ggml.tokens"]
        vocab_size = len(tokens_list)
        seq_len = meta.get(f"{arch}.context_length", 2048)
        rope_theta = float(meta.get(f"{arch}.rope.freq_base", 10000.0))
        rms_eps = float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
        bos_id = meta.get("tokenizer.ggml.bos_token_id", 1)
        eos_id = meta.get("tokenizer.ggml.eos_token_id", 2)

        # Find ChatML special tokens
        im_start_id = eos_id
        im_end_id = eos_id
        for idx, tok in enumerate(tokens_list):
            if tok == "<|im_start|>": im_start_id = idx
            elif tok == "<|im_end|>": im_end_id = idx

        merges_raw = meta.get("tokenizer.ggml.merges", [])
        tok_to_id = {tok: i for i, tok in enumerate(tokens_list)}
        merges_ids = []
        for m in merges_raw:
            parts = m.split(" ")
            if len(parts) == 2:
                a, b = parts
                ab = a + b
                if a in tok_to_id and b in tok_to_id and ab in tok_to_id:
                    merges_ids.append((tok_to_id[a], tok_to_id[b], tok_to_id[ab]))

        tied = 0 if "output.weight" in tensors else 1
        print(f"Model: arch={arch} dim={dim} hd={hidden_dim} L={n_layers} H={n_heads} KV={n_kv_heads} V={vocab_size} seq={seq_len}")
        print(f"Tokens: bos={bos_id} eos={eos_id} im_start={im_start_id} im_end={im_end_id} merges={len(merges_ids)} tied={tied}")

        def load_tensor_bytes(name):
            dims, ttype, off = tensors[name]
            n_elems = 1
            for d in dims: n_elems *= d
            f.seek(data_start + off)
            if ttype == GGML_TYPE_F32:
                return ttype, n_elems, f.read(n_elems * 4)
            elif ttype == GGML_TYPE_F16:
                return ttype, n_elems, f.read(n_elems * 2)
            elif ttype == GGML_TYPE_Q8_0:
                return ttype, n_elems, f.read((n_elems // 32) * 34)
            else:
                raise ValueError(f"Unsupported tensor type {ttype} for {name}")

        def get_f32(name):
            ttype, n_elems, raw = load_tensor_bytes(name)
            if ttype == GGML_TYPE_F32: return raw
            if ttype == GGML_TYPE_F16: return f16_to_f32_bytes(raw)
            raise ValueError(f"Expected F32/F16 for {name}, got {ttype}")

        def get_q8(name):
            ttype, n_elems, raw = load_tensor_bytes(name)
            if ttype == GGML_TYPE_Q8_0: return convert_q8_0_block_stream(raw)
            if ttype == GGML_TYPE_F32:  return quantize_f32_to_q8(raw, n_elems)
            if ttype == GGML_TYPE_F16:  return quantize_f32_to_q8(f16_to_f32_bytes(raw), n_elems)
            raise ValueError(f"Unsupported type {ttype} for {name}")

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "wb") as out:
            header = struct.pack(
                "<9I2f6I",
                0x4D494645, 1, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
                vocab_size, seq_len, rope_theta, rms_eps,
                bos_id, eos_id, im_start_id, im_end_id, len(merges_ids), tied
            )
            out.write(header)

            # Write decoded vocab
            for tok in tokens_list:
                b = decode_gpt2_token(tok)
                out.write(struct.pack("<H", len(b)))
                out.write(b)

            # Write merges
            for l_id, r_id, m_id in merges_ids:
                out.write(struct.pack("<3I", l_id, r_id, m_id))

            # Align to 4 bytes
            pad = (4 - (out.tell() & 3)) & 3
            if pad: out.write(b"\x00" * pad)

            print("Converting token_embd...")
            out.write(get_q8("token_embd.weight"))

            for l in range(n_layers):
                print(f"Converting layer {l+1}/{n_layers}...", end="\r")
                out.write(get_f32(f"blk.{l}.attn_norm.weight"))
                out.write(get_q8(f"blk.{l}.attn_q.weight"))
                out.write(get_q8(f"blk.{l}.attn_k.weight"))
                out.write(get_q8(f"blk.{l}.attn_v.weight"))
                out.write(get_q8(f"blk.{l}.attn_output.weight"))
                out.write(get_f32(f"blk.{l}.ffn_norm.weight"))
                out.write(get_q8(f"blk.{l}.ffn_gate.weight"))
                out.write(get_q8(f"blk.{l}.ffn_up.weight"))
                out.write(get_q8(f"blk.{l}.ffn_down.weight"))

            print("\nConverting output_norm...")
            out.write(get_f32("output_norm.weight"))
            if not tied:
                print("Converting output.weight...")
                out.write(get_q8("output.weight"))

        print(f"Done! Wrote {out_path} ({os.path.getsize(out_path) / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()
