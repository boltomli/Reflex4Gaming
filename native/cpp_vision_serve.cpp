// Derived from runtime/cpp_hidden.cpp of APUS-Reflex4 (Apache-2.0). Adds:
//   - "serve" mode: one persistent process; each request starts with
//     [int32 n][int32 op] and is answered with n*2048 float32 final-mixer rows:
//       op 0 full     [slot][save_at] + n ids  clear, prefill, snapshot at save_at
//       op 1 restore  [slot] + n ids           load snapshot, decode n tokens
//       op 2 save     [slot]                   snapshot current state (n = 0)
//       op 3 continue + n ids                  decode n tokens after current state
//       op 4 free     [slot]                   drop a snapshot (n = 0)
//       op 5 vision   frame payload + n ids    image prefill (needs mmproj arg)
//   - APUS_NCTX  context window override (256..65536, default 4096)
//   - APUS_BATCH prefill batch size (default 128)
//   - Windows binary stdio (_setmode O_BINARY)
// Build with scripts/build.ps1 against the pinned llama.cpp source.
#include "llama-model.h"
#ifdef APUS_MTMD
#include "mtmd.h"
#endif
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using json = nlohmann::json;
constexpr int width = 2048;
// Context window. The official runtime caps it at 4096; APUS_NCTX raises it
// (256..65536) for long-game-state prompts served by the persistent server.
const int token_limit = []() {
    const char * e = std::getenv("APUS_NCTX");
    const int v = e ? std::atoi(e) : 4096;
    return v < 256 ? 256 : (v > 65536 ? 65536 : v);
}();
constexpr const char * prefix = "apus_decision.projections.model.language_model.layers.";
static_assert(sizeof(llama_token) == 4 && sizeof(float) == 4);

void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

void check_matrix(const ggml_tensor * t, int rows, int cols) {
    require(t && t->ne[0] == cols && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1
            && ggml_is_contiguous(t), "unexpected GGUF projection shape");
}

// HF value heads are [key_head, value_per_key]. GGUF uses the transposed
// order. Both the V output rows and the downstream input columns must move.
void reorder(uint16_t * data, int rows, int cols, bool v_rows) {
    std::vector<uint16_t> tmp(rows * cols);
    for (int k = 0; k < 16; ++k) {
        for (int v = 0; v < 2; ++v) {
            size_t src = (2*k + v)*128;
            size_t dst = (16*v + k)*128;
            if (v_rows) {
                std::copy_n(data + src*cols, 128*cols, tmp.data() + dst*cols);
            } else {
                for (int r = 0; r < rows; ++r) {
                    std::copy_n(data + r*cols + src, 128, tmp.data() + r*cols + dst);
                }
            }
        }
    }
    std::copy(tmp.begin(), tmp.end(), data);
}

struct Overlay {
    // The model owns the original mapping. Only our buffers receive writes:
    // the 30 decision projections are allocated in one CPU arena and written
    // in place once, before the context exists.
    using Arena = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    Arena arena{ggml_init({48*ggml_tensor_overhead(), nullptr, true}), ggml_free};
    Buffer buffer{nullptr, ggml_backend_buffer_free};
    struct Matrix {ggml_tensor * dest; std::string name;};
    struct Gate {ggml_tensor * dest; ggml_tensor * fused;};
    std::vector<Matrix> weights;
    std::vector<Gate> gates;

    ggml_tensor * make(ggml_type type, int rows, int cols, const std::string & name) {
        auto * t = ggml_new_tensor_2d(arena.get(), type, cols, rows);
        ggml_set_name(t, name.c_str());
        return t;
    }

    // Passing nullptr allows an offline mapping and data validation with no GGUF.
    explicit Overlay(llama_model * model) {
        require(bool(arena), "ggml_init failed");
        if (model) {
            require(model->arch == LLM_ARCH_QWEN4EXP && model->layers.size() >= 40
                    && model->hdmd.weight_blocks.empty() && !model->hdmd.gdn_v_grouped,
                    "expected unrotated Qwen4Exp");
        }
        for (int i = 28; i < 40; ++i) {
            llama_layer scratch{};
            auto & layer = model ? model->layers.at(i) : scratch;
            auto add = [&](ggml_tensor * & slot, const char * path, int rows, int cols, bool split = false) {
                if (model && !split) check_matrix(slot, rows, cols);
                auto name = std::to_string(i) + "." + path + ".weight";
                auto * dest = make(GGML_TYPE_BF16, rows, cols, name);
                weights.push_back({dest, prefix + name});
                slot = dest;
            };
            if ((i+1)%4 == 0) {
                bool split = layer.wqkv != nullptr;
                if (split) {
                    check_matrix(layer.wqkv, 9216, width);
                    layer.wqkv = nullptr;
                }
                add(layer.wq, "self_attn.q_proj", 8192, width, split);
                add(layer.wk, "self_attn.k_proj", 512, width, split);
                add(layer.wv, "self_attn.v_proj", 512, width, split);
                add(layer.wo, "self_attn.o_proj", width, 4096);
            } else {
                auto * merged = layer.wqkv_z;
                if (merged) {
                    check_matrix(merged, 12288, width);
                    // Switch to the upstream two-matmul branch. Keep the last
                    // 4096 Z rows in the original quantization, byte for byte.
                    layer.wqkv_gate = make(merged->type, 4096, width, "apus.z." + std::to_string(i));
                    gates.push_back({layer.wqkv_gate, merged});
                    layer.wqkv_z = nullptr;
                } else if (model) {
                    check_matrix(layer.wqkv_gate, 4096, width);
                }
                add(layer.wqkv, "linear_attn.in_proj_qkv", 8192, width, merged != nullptr);
                add(layer.ssm_out, "linear_attn.out_proj", width, 4096);
            }
        }
        require(weights.size() == 30, "incorrect projection count");
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(arena.get(), ggml_backend_cpu_buffer_type()));
        require(bool(buffer), "cannot allocate decision weights");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto & gate : gates) {
            size_t n = ggml_nbytes(gate.dest);
            require(ggml_nbytes(gate.fused) == 3*n, "invalid packed GDN gate");
            std::vector<uint8_t> z(n);
            ggml_backend_tensor_get(gate.fused, z.data(), 2*n, n);
            ggml_backend_tensor_set(gate.dest, z.data(), 0, n);
        }
    }

    void load(const char * path, bool audit = false) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        const auto size = f.tellg();
        require(size >= 8, "missing or truncated safetensors");
        f.seekg(0);
        uint64_t len = 0;
        f.read(reinterpret_cast<char *>(&len), 8);
        require(len > 0 && len <= 32*1024*1024 && len <= uint64_t(size)-8, "invalid header size");
        std::string raw(len, ' ');
        f.read(raw.data(), len);
        const auto h = json::parse(raw);
        size_t count = 0;
        for (auto it = h.begin(); it != h.end(); ++it) {
            count += it.key().rfind("apus_decision.projections.", 0) == 0;
        }
        require(count == weights.size(), "expected 30 decision projections");
        for (auto & entry : weights) {
            auto * t = entry.dest;
            const auto & meta = h.at(entry.name);
            const auto & off = meta.at("data_offsets");
            require(meta.at("dtype") == "BF16" && meta.at("shape") == json::array({t->ne[1],t->ne[0]})
                    && off.size() == 2 && off.at(0).is_number_unsigned() && off.at(1).is_number_unsigned(),
                    "invalid " + entry.name);
            auto beg = off.at(0).get<uint64_t>(), end = off.at(1).get<uint64_t>();
            require(end >= beg && end-beg == ggml_nbytes(t) && end <= uint64_t(size)-8-len,
                    "invalid projection offsets");
            f.seekg(8+len+beg);
            std::vector<uint8_t> tmp(end-beg);
            f.read(reinterpret_cast<char *>(tmp.data()), end-beg);
            require(bool(f), "short read of " + entry.name);
            auto * data = reinterpret_cast<uint16_t *>(tmp.data());
            if (entry.name.find("linear_attn.in_proj_qkv") != std::string::npos) {
                reorder(data + 4096*width, 4096, width, true);
            } else if (entry.name.find("linear_attn.out_proj") != std::string::npos) {
                reorder(data, width, 4096, false);
            }
            ggml_backend_tensor_set(t, tmp.data(), 0, end-beg);
            if (audit) {
                // A single row or column per tensor for an independent, local
                // bitwise check of the value-head permutation, in binding order.
                if (t->ne[1] == width) {
                    std::cout.write(reinterpret_cast<char *>(data), 2*t->ne[0]);
                } else {
                    for (int r = 0; r < t->ne[1]; ++r)
                        std::cout.write(reinterpret_cast<char *>(data + r*t->ne[0]), 2);
                }
            }
        }
    }
};

#ifdef APUS_MTMD
#include "cpp_vision.hpp"

// Same as decode_visual, but reuses a cached mtmd tower so a persistent
// server does not re-open the projector on every image request.
template<class Text, class Output>
int decode_visual_cached(const std::vector<Frame> & frames, mtmd_context * tower,
                         llama_model * model, llama_context * ctx, llama_batch_ext * batch,
                         const llama_token * tokens, int n, int threads, int chunk_size,
                         bool decision, Text text, Output output) {
    constexpr int pad = 248056;
    require(model->hparams.ple_embd_token == pad && llama_model_n_embd_inp(model) == width,
            "GGUF requires image-token PLE metadata and 2048-wide visual features");
    require(tower && mtmd_decode_use_mrope(tower), "M-RoPE projector unavailable");
    (void)threads;
    const bool vision_timing = std::getenv("APUS_VISION_TIMING") != nullptr;
    double tok_ms = 0, enc_ms = 0, llm_ms = 0;
    auto elapsed_ms = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    int offset = 0, pos = 0;
    auto emit_text = [&](int stop) {
        while (offset < stop) {
            int length = std::min(stop-offset, chunk_size);
            text(tokens+offset, pos, length);
            output(length);
            offset += length;
            pos += length;
        }
    };
    for (const auto & f : frames) {
        int first = std::find(tokens+offset, tokens+n, pad) - tokens;
        int end = first + f.count();
        require(first > offset && end < n && tokens[first-1] == 248053 && tokens[end] == 248054
                && std::count(tokens+first, tokens+end, pad) == f.count(),
                "visual placeholder boundaries do not match frame grid");
        emit_text(first);
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
            mtmd_bitmap_init(f.w, f.h, f.rgb.data()), mtmd_bitmap_free);
        std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
            mtmd_input_chunks_init(), mtmd_input_chunks_free);
        require(bitmap && chunks, "visual input allocation failed");
        mtmd_bitmap_set_mergeable(bitmap.get(), false);
        mtmd_input_part part{nullptr, bitmap.get()};
        const mtmd_input_part * parts[] = {&part};
        const auto t_tok = std::chrono::steady_clock::now();
        require(!mtmd_tokenize_from_parts(tower, chunks.get(), parts, 1, false),
                "frame preprocessing failed");
        tok_ms += elapsed_ms(t_tok);
        const mtmd_input_chunk * image = nullptr;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
            auto * c = mtmd_input_chunks_get(chunks.get(), i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                require(!image, "unexpected split of one frame");
                image = c;
            }
        }
        require(image && mtmd_input_chunk_get_n_tokens(image) == size_t(f.count())
                && !mtmd_decode_use_non_causal(tower, image),
                "projector token count or attention mismatch");
        std::unique_ptr<mtmd_batch, decltype(&mtmd_batch_free)> mm(
            mtmd_batch_init(tower), mtmd_batch_free);
        const auto t_enc = std::chrono::steady_clock::now();
        require(mm && !mtmd_batch_add_chunk(mm.get(), image) && !mtmd_batch_encode(mm.get()),
                "projector inference failed");
        enc_ms += elapsed_ms(t_enc);
        for (int i = 0; i < f.count(); i += chunk_size) {
            int length = std::min(chunk_size, f.count()-i);
            llama_batch_ext_clear(batch);
            require(mtmd_batch_transfer_output(mm.get(), image, batch, 0, pos, i, length) == 0,
                    "image embedding transfer failed");
            for (int j = 0; j < length; ++j) {
                bool ok = decision ? llama_batch_ext_set_output_embd(batch, j, true)
                                   : llama_batch_ext_set_output_logits(batch, j, j+1 == length);
                require(ok, "missing visual output");
            }
            const auto t_llm = std::chrono::steady_clock::now();
            require(!llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch), "visual decoding failed");
            llm_ms += elapsed_ms(t_llm);
            output(length);
        }
        offset = end;
        pos += mtmd_input_chunk_get_n_pos(image);
    }
    require(std::find(tokens+offset, tokens+n, pad) == tokens+n, "unexpected extra image marker");
    emit_text(n);
    if (vision_timing) {
        std::fprintf(stderr, "apus_vision: frames=%zu tokenize=%.0f ms encode=%.0f ms llm=%.0f ms\n",
                     frames.size(), tok_ms, enc_ms, llm_ms);
        std::fflush(stderr);
    }
    return pos;
}
#endif

struct Snapshot {
    std::vector<uint8_t> data;
    int32_t pos = 0;
};

void run(int argc, char ** argv) {
    require(argc >= 3, "expected validate, tokenize, hidden or generate");
    const std::string mode = argv[1];
    if (mode == "validate" && argc == 3) {
        Overlay(nullptr).load(argv[2], true);
        return;
    }
    const bool encode = mode == "tokenize";
#ifdef APUS_MTMD
    const bool visual = mode == "vision" || mode == "vision-generate";
#else
    const bool visual = false;
#endif
    const bool serve = mode == "serve";
    const bool decision = mode == "hidden" || mode == "vision" || serve;
    const bool plain = mode == "hidden" || mode == "generate";
    require((encode && argc == 3) || (visual && argc == 6) || (plain && argc == 5)
            || (serve && (argc == 5 || argc == 6)),
            "invalid command or options");
    const char * serve_mmproj = (serve && argc == 6) ? argv[5] : nullptr;
    auto params = llama_model_default_params();
    params.vocab_only = encode;
    // CPU-only by design: only the experts touched by a prompt are paged in.
    params.n_gpu_layers = 0;
    params.use_extra_bufts = false;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    params.load_mtp = false;
    // The decoder always runs on the CPU; a GPU-enabled build only accelerates the vision tower.
    ggml_backend_dev_t cpu_devices[2] = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr};
    if (cpu_devices[0]) params.devices = cpu_devices;
    const auto t_start = std::chrono::steady_clock::now();
    auto stamp = [&](const char * what) {
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        std::fprintf(stderr, "apus_timing: %-16s %8.0f ms\n", what, ms);
        std::fflush(stderr);
    };
    std::unique_ptr<Overlay> overlay;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[2], params), llama_model_free);
    require(bool(model), "GGUF load failed");
    stamp("model_loaded");
    auto * vocab = llama_model_get_vocab(model.get());
    if (encode) {
        std::string text{std::istreambuf_iterator<char>(std::cin), {}};
        require(text.size() < 1024*1024, "tokenizer audit limit exceeded");
        std::vector<llama_token> buf(text.size()+32);
        int n = llama_tokenize(vocab, text.data(), text.size(), buf.data(), buf.size(), false, true);
        require(n >= 0, "tokenization failed");
        std::cout.write(reinterpret_cast<char *>(buf.data()), n*sizeof(llama_token));
        return;
    }
    const int threads = std::stoi(argv[3]);
    const int budget = decision ? 0 : std::stoi(argv[4]);
    require(threads > 0 && threads <= 64 && budget >= (decision ? 0 : 1) && budget < token_limit,
            "invalid threads or generation limit");
    require(model->arch == LLM_ARCH_QWEN4EXP && llama_model_n_embd_out(model.get()) == width,
            "unexpected GGUF architecture or embedding width");
#ifdef APUS_MTMD
    auto frames = visual ? read_images() : std::vector<Frame>{};
#endif
    std::vector<llama_token> prompt(token_limit+1);
    int n = 0;
    const int vocab_size = llama_vocab_n_tokens(vocab);
    if (!serve) {
        std::cin.read(reinterpret_cast<char *>(prompt.data()), prompt.size()*sizeof(llama_token));
        const auto bytes = std::cin.gcount();
        n = bytes/sizeof(llama_token);
        require(n > 0 && n + budget <= token_limit && bytes % sizeof(llama_token) == 0,
                "invalid token ID stream length");
        for (int i = 0; i < n; ++i) {
            require(prompt[i] >= 0 && prompt[i] < vocab_size, "token ID outside GGUF vocabulary");
        }
    }
    if (decision) {
        overlay = std::make_unique<Overlay>(model.get());
        overlay->load(argv[4]);
        stamp("overlay_loaded");
    }
    auto opts = llama_context_default_params();
    opts.n_ctx = std::max(256, serve ? token_limit : n + budget);
    opts.n_threads = opts.n_threads_batch = threads;
    opts.n_batch = opts.n_ubatch = []() { const char * e = std::getenv("APUS_BATCH"); const int b = e ? std::atoi(e) : 128; return b >= 1 && b <= 4096 ? b : 128; }();
    opts.pooling_type = LLAMA_POOLING_TYPE_NONE;
    opts.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    opts.embeddings = decision;
    // Keep every layer op on the host; a GPU-enabled build only accelerates the vision tower.
    opts.op_offload = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), opts), llama_free);
    auto * ctx = context.get();
    require(ctx, "context init failed");
    stamp("context_ready");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(bool(batch), "batch init failed");
    auto decode = [&](const llama_token * tokens, int start, int count) {
        llama_batch_ext_clear(batch.get());
        for (int j = 0; j < count; ++j) {
            const int i = llama_batch_ext_add_token(batch.get(), 0, tokens[j]);
            llama_pos pos = start+j;
            require(i == j && llama_batch_ext_set_pos(batch.get(), i, &pos), "bad token position");
            bool ok = decision ? llama_batch_ext_set_output_embd(batch.get(), i, true)
                               : llama_batch_ext_set_output_logits(batch.get(), i, j+1 == count);
            require(ok, "cannot request token output");
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
    };
    auto output = [&](int count) {
        if (decision) {
            for (int i = 0; i < count; ++i) {
                // This is graph.t_embd = result_norm, after the HC head.
                const auto * row = llama_get_embeddings_ith(ctx, i);
                require(row, "missing final-mixer row");
                std::cout.write(reinterpret_cast<const char *>(row), width*sizeof(float));
            }
        }
    };
    if (serve) {
        // Persistent decision server. Each request starts with [int32 n][int32 op];
        // decode ops answer with n * 2048 float32 final-mixer rows on stdout.
        stamp("serving");
#ifdef APUS_MTMD
        std::unique_ptr<mtmd_context, decltype(&mtmd_free)> tower{nullptr, mtmd_free};
#endif
        std::map<int32_t, Snapshot> snapshots;
        int32_t cur_pos = 0;
        auto read_exact = [](void * dst, size_t bytes, const char * what) {
            std::cin.read(reinterpret_cast<char *>(dst), (std::streamsize)bytes);
            require(std::cin.gcount() == (std::streamsize)bytes, what);
        };
        auto read_ids = [&](int count) {
            read_exact(prompt.data(), size_t(count)*sizeof(llama_token), "truncated request tokens");
            for (int i = 0; i < count; ++i) {
                require(prompt[i] >= 0 && prompt[i] < vocab_size, "token ID outside GGUF vocabulary");
            }
        };
        // Decode prompt[tok_base..] at positions pos_base.., emitting every row.
        auto emit_range = [&](int tok_base, int pos_base, int count) {
            for (int start = 0; start < count; start += opts.n_batch) {
                const int c = std::min<int>(opts.n_batch, count-start);
                decode(prompt.data() + tok_base + start, pos_base + start, c);
                output(c);
            }
        };
        auto valid_slot = [](int32_t slot) { return slot >= 0 && slot < 64; };
        auto save_snapshot = [&](int32_t slot, int32_t pos) {
            require(valid_slot(slot), "invalid snapshot slot");
            // Snapshots live on batch boundaries so a restored continuation
            // reproduces exactly the batches of a cold full prefill.
            require(pos > 0 && pos % opts.n_batch == 0, "snapshot position must align to batch size");
            const size_t size = llama_state_seq_get_size(ctx, 0);
            require(size > 0, "cannot measure state snapshot");
            Snapshot snap;
            snap.data.resize(size);
            snap.pos = pos;
            const size_t got = llama_state_seq_get_data(ctx, snap.data.data(), size, 0);
            require(got == size && got > 0, "cannot save state snapshot");
            snapshots[slot] = std::move(snap);
            std::fprintf(stderr, "apus_serve: snapshot save slot=%d pos=%d bytes=%zu\n",
                         (int)slot, (int)pos, size);
            std::fflush(stderr);
        };
        auto restore_snapshot = [&](int32_t slot) -> int32_t {
            require(valid_slot(slot), "invalid snapshot slot");
            auto it = snapshots.find(slot);
            require(it != snapshots.end(), "unknown snapshot slot");
            llama_memory_clear(llama_get_memory(ctx), true);
            const size_t got = llama_state_seq_set_data(ctx, it->second.data.data(), it->second.data.size(), 0);
            require(got > 0, "cannot restore state snapshot");
            return it->second.pos;
        };
        for (;;) {
            int32_t hdr[2];
            std::cin.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
            if (std::cin.gcount() == 0) break;
            require(std::cin.gcount() == (std::streamsize)sizeof(hdr), "truncated request header");
            const int count = hdr[0];
            const int op = hdr[1];
            require(count >= 0 && count <= token_limit, "invalid request token count");
            const auto req_start = std::chrono::steady_clock::now();
            int32_t arg[2] = {0, 0};
            int produced = 0;
            switch (op) {
            case 0: { // FULL: [slot][save_at] + count ids
                require(count > 0, "full request needs at least one token");
                read_exact(arg, sizeof(arg), "truncated request arguments");
                const int32_t slot = arg[0], save_at = arg[1];
                require(slot >= -1 && slot < 64, "invalid snapshot slot");
                require(save_at == 0 || (save_at >= 1 && save_at <= count && valid_slot(slot)
                        && save_at % opts.n_batch == 0), "invalid save point");
                read_ids(count);
                llama_memory_clear(llama_get_memory(ctx), true);
                if (save_at > 0 && save_at < count) {
                    emit_range(0, 0, save_at);
                    save_snapshot(slot, save_at);
                    emit_range(save_at, save_at, count - save_at);
                } else {
                    emit_range(0, 0, count);
                    if (save_at == count) save_snapshot(slot, save_at);
                }
                cur_pos = count;
                produced = count;
            } break;
            case 1: { // RESTORE: [slot] + count ids (count is 0 or a batch multiple)
                read_exact(arg, sizeof(int32_t), "truncated request arguments");
                read_ids(count);
                require(count % opts.n_batch == 0, "restore tokens must align to batch size");
                cur_pos = restore_snapshot(arg[0]);
                require(cur_pos % opts.n_batch == 0, "snapshot is not batch aligned");
                require(cur_pos + count <= token_limit, "restored state exceeds context window");
                if (count > 0) emit_range(0, cur_pos, count);
                cur_pos += count;
                produced = count;
            } break;
            case 2: { // SAVE: [slot], count == 0; snapshots the current state
                require(count == 0, "save request takes no tokens");
                read_exact(arg, sizeof(int32_t), "truncated request arguments");
                save_snapshot(arg[0], cur_pos);
            } break;
            case 3: { // CONTINUE: count ids decoded after the current state
                require(count > 0, "continue request needs at least one token");
                require(cur_pos % opts.n_batch == 0, "continue needs a batch-aligned position");
                require(cur_pos + count <= token_limit, "continued state exceeds context window");
                read_ids(count);
                emit_range(0, cur_pos, count);
                cur_pos += count;
                produced = count;
            } break;
            case 4: { // FREE: [slot], count == 0
                require(count == 0, "free request takes no tokens");
                read_exact(arg, sizeof(int32_t), "truncated request arguments");
                snapshots.erase(arg[0]);
                std::fprintf(stderr, "apus_serve: snapshot free slot=%d\n", (int)arg[0]);
                std::fflush(stderr);
            } break;
            case 5: { // VISION: frame payload + count ids, cached projector
#ifdef APUS_MTMD
                require(count > 0, "vision request needs at least one token");
                require(serve_mmproj != nullptr, "vision request needs an mmproj argument");
                auto frames = read_images();
                read_ids(count);
                if (!tower) {
                    const auto t_tower = std::chrono::steady_clock::now();
                    auto params = mtmd_context_params_default();
                    const char * vision_gpu = std::getenv("APUS_VISION_GPU");
                    params.use_gpu = vision_gpu && std::atoi(vision_gpu) != 0;
                    params.warmup = false;
                    params.n_threads = threads;
                    params.image_min_tokens = 1;
                    params.image_max_tokens = token_limit;
                    params.batch_max_tokens = token_limit;
                    tower.reset(mtmd_init_from_file(serve_mmproj, model.get(), params));
                    require(bool(tower) && mtmd_decode_use_mrope(tower.get()), "M-RoPE projector unavailable");
                    if (std::getenv("APUS_VISION_TIMING")) {
                        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tower).count();
                        std::fprintf(stderr, "apus_vision: tower_init=%.0f ms (gpu=%d)\n", ms, int(params.use_gpu));
                        std::fflush(stderr);
                    }
                }
                llama_memory_clear(llama_get_memory(ctx), true);
                auto text_cb = [&](const llama_token * t, int start, int c) { decode(t, start, c); };
                auto output_cb = [&](int c) { output(c); };
                cur_pos = decode_visual_cached(frames, tower.get(), model.get(), ctx, batch.get(),
                                               prompt.data(), count, threads, opts.n_batch,
                                               true, text_cb, output_cb);
                produced = count;
#else
                throw std::runtime_error("vision support not built");
#endif
            } break;
            default:
                throw std::runtime_error("unknown serve operation");
            }
            if (produced > 0) {
                std::cout.flush();
                require(std::cout.good(), "output failed");
            }
            const auto req_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_start).count();
            std::fprintf(stderr, "apus_serve: op=%d tokens=%d out=%d cur_pos=%d ms=%.0f\n",
                         op, count, produced, (int)cur_pos, req_ms);
            std::fflush(stderr);
        }
        stamp("done");
        return;
    }
    int next_position = n;
#ifdef APUS_MTMD
    if (visual) {
        // Generated text follows the final M-RoPE coordinate, not the raw
        // number of image patches in the cache.
        next_position = decode_visual(frames, argv[5], model.get(), ctx, batch.get(),
                                      prompt.data(), n, threads, opts.n_batch, decision, decode, output);
    } else
#endif
    {
        for (int start = 0; start < n; start += opts.n_batch) {
            const int count = std::min<int>(opts.n_batch, n-start);
            decode(prompt.data() + start, start, count);
            output(count);
        }
    }
    stamp("prefill_done");
    for (int step = 0; step < budget; ++step) {
        auto * logits = llama_get_logits_ith(ctx, -1);
        require(logits, "missing logits");
        auto best = std::max_element(logits, logits + vocab_size);
        require(std::isfinite(*best), "invalid next-token score");
        llama_token next = best - logits;
        if (llama_vocab_is_eog(vocab, next)) break;
        std::cout.write(reinterpret_cast<char *>(&next), sizeof(next));
        if (step+1 < budget) {
            decode(&next, next_position+step, 1);
        }
    }
    stamp("done");
}
} // namespace

int main(int argc, char ** argv) {
#ifdef _WIN32
    // Binary token/float streams on stdio; Windows defaults to text mode.
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    llama_backend_init();
    try {
        run(argc, argv);
        std::cout.flush();
        require(std::cout.good(), "output failed");
    } catch (const std::exception & error) {
        std::cerr << "cpp_hidden: " << error.what() << '\n';
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    return 0;
}
