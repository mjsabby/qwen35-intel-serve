// Stable C ABI for the Python serving frontend. Tokenization, templates,
// sampling, HTTP, tool parsing, and grammar policy stay in Python; this layer
// owns model/device lifetime and forwards token ids.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.h"
#include "gpu/backend.h"
#include "gpu/gpu_model.h"
#include "hf_resolver.h"
#include "json.h"
#include "json_grammar.h"
#include "json_schema.h"
#include "safetensors.h"
#include "weights.h"

using namespace oracle;

namespace
{

thread_local std::string last_error;

struct Context
{
    std::unique_ptr<gpu::Backend> backend;
    ResolvedModel resolved;
    Config config;
    std::unique_ptr<Checkpoint> checkpoint;
    std::unique_ptr<Weights> weights;
    std::unique_ptr<gpu::GpuModel> model;
};

constexpr int kSpecMaxDraft = 32;

struct SpecContext
{
    std::unique_ptr<gpu::Backend> backend;
    ResolvedModel resolved;
    Config config;
    std::unique_ptr<Checkpoint> checkpoint;
    std::unique_ptr<Weights> weights;
    std::unique_ptr<gpu::GpuModel> model;

    std::vector<int32_t> history;
    std::vector<int32_t> rebuild;
    std::vector<int32_t> drafts;
    std::vector<int32_t> block;
    std::vector<int32_t> committed;
    std::vector<int32_t> best_rows;
    int32_t pending = -1;
    int verified_k = -1;
    int64_t base_start = -1;
    bool fast_verify = true;
};

// First maximum of a logits row, as a `>` scan finds it, in two passes the
// compiler vectorizes (the max, then its first index): a 248K-entry row in
// 22 us instead of the 620 us of a compare-and-branch loop (measured).
int32_t argmax_row(const float *row, int64_t vocab)
{
    float best = row[0];
#pragma omp simd reduction(max : best)
    for (int64_t i = 1; i < vocab; ++i)
    {
        best = row[i] > best ? row[i] : best;
    }
    for (int64_t i = 0; i < vocab; ++i)
    {
        if (row[i] == best)
        {
            return static_cast<int32_t>(i);
        }
    }
    return 0;
}

template <typename F>
void spec_verify_tier(SpecContext &c, F &&fn)
{
    if (c.fast_verify)
    {
        fn();
        return;
    }
    c.backend->set_flash_prefill(false);
    try
    {
        fn();
    }
    catch (...)
    {
        c.backend->set_flash_prefill(true);
        throw;
    }
    c.backend->set_flash_prefill(true);
}

// Verify the pending lead plus c.drafts as one block. Exactly one of
// target_rows ([k+1,vocab] f32 logits) and best_rows ([k+1] greedy ids) is
// requested.
void spec_verify_current(SpecContext &c, int k, float *target_rows,
                         int32_t *best_rows)
{
    if (c.pending < 0 || k < 1 || k > kSpecMaxDraft ||
        k + 1 > c.model->chunk_size() || !target_rows == !best_rows ||
        static_cast<int>(c.drafts.size()) != k)
    {
        throw std::runtime_error("spec verify: invalid draft block");
    }
    c.base_start = c.model->cache_len();
    if (c.base_start != static_cast<int64_t>(c.history.size()))
    {
        throw std::runtime_error(
            "spec verify: target cache/history are not aligned");
    }
    c.block.resize(static_cast<size_t>(k + 1));
    c.block[0] = c.pending;
    std::copy(c.drafts.begin(), c.drafts.end(), c.block.begin() + 1);
    c.model->snapshot_state();
    spec_verify_tier(c, [&] {
        if (target_rows)
        {
            c.model->forward_verify_f32(c.block, target_rows);
        }
        else
        {
            c.model->forward_verify_argmax(c.block, best_rows);
        }
    });
    c.verified_k = k;
}

void spec_commit_current(SpecContext &c, int accepted,
                         int32_t next_pending)
{
    if (c.verified_k < 1 || accepted < 0 ||
        accepted > c.verified_k || next_pending < 0 ||
        next_pending >= c.config.vocab_size)
    {
        throw std::runtime_error("spec commit: invalid state");
    }
    c.committed.resize(static_cast<size_t>(accepted + 1));
    c.committed[0] = c.pending;
    std::copy_n(c.drafts.begin(), accepted, c.committed.begin() + 1);

    // A rejected verification block has advanced the recurrent DeltaNet
    // state too far. Its committed prefix is final as computed (K/V rows,
    // target hiddens), so only the recurrent state is rewound and replayed
    // over that prefix -- no backbone replay.
    if (accepted != c.verified_k)
    {
        c.model->rollback_verify(accepted + 1);
    }
    c.model->mtp_commit_rows(c.committed, c.base_start);

    c.history.resize(static_cast<size_t>(c.base_start));
    c.history.insert(c.history.end(), c.committed.begin(),
                     c.committed.end());
    c.pending = next_pending;
    c.verified_k = -1;
    c.base_start = -1;
}

template <typename F>
int guarded(F &&fn)
{
    try
    {
        fn();
        return 0;
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return -1;
    }
}

} // namespace

extern "C"
{

const char *oracle_last_error()
{
    return last_error.c_str();
}

// Qwen's visual tower ships inside the checkpoint, so there is no separate
// projector file or placement policy to configure. vision=0 leaves it
// unloaded (text-only serving: ~1.2 GiB more context on device 0).
void *oracle_open(const char *model, int gpus, int64_t max_seq, int64_t chunk,
                  int q8, int flash_prefill, int verbose, int vision)
{
    try
    {
        if (!model || !*model)
        {
            throw std::runtime_error("oracle_open: model is empty");
        }
        auto context = std::make_unique<Context>();
        context->resolved = resolve_model(model);
        context->config = Config::from_config_json(
            Json::parse_file(context->resolved.file("config.json")));
        context->checkpoint =
            std::make_unique<Checkpoint>(context->resolved.snapshot_dir);
        context->weights = std::make_unique<Weights>(
            Weights::bind(*context->checkpoint, context->config));
        context->backend = gpu::Backend::create(gpus, verbose != 0);
        context->backend->set_flash_prefill(flash_prefill != 0);
        context->model = std::make_unique<gpu::GpuModel>(
            context->config, *context->weights, *context->backend, max_seq,
            chunk, q8 != 0, false, vision != 0);
        return context.release();
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return nullptr;
    }
}

void oracle_close(void *handle)
{
    delete static_cast<Context *>(handle);
}

int64_t oracle_vocab(void *handle)
{
    return static_cast<Context *>(handle)->config.vocab_size;
}

int64_t oracle_cache_len(void *handle)
{
    return static_cast<Context *>(handle)->model->cache_len();
}

// Gated DeltaNet state is constant-size and intentionally not retained at
// every historical token. Advertise no arbitrary rollback window: the Python
// prefix cache will reset/re-prefill instead of reading invalid state.
int64_t oracle_sliding_window(void *)
{
    return 0;
}

int oracle_full_cache(void *)
{
    return 0;
}

int64_t oracle_free_mem(void *handle, int dev)
{
    return static_cast<Context *>(handle)->backend->free_mem(dev);
}

int64_t oracle_max_vision_patches(void *handle)
{
    return static_cast<Context *>(handle)->model->max_vision_patches();
}

void oracle_seal_allocs(void *handle, int mode)
{
    static_cast<Context *>(handle)->model->seal_allocations(mode);
}

int oracle_prewarm_scratch(void *handle)
{
    return guarded(
        [&] { static_cast<Context *>(handle)->model->prewarm_scratch(); });
}

int oracle_set_cache_len(void *handle, int64_t length)
{
    return guarded([&] {
        auto *context = static_cast<Context *>(handle);
        if (length < 0 || length > context->model->cache_len())
        {
            throw std::runtime_error("set_cache_len out of range");
        }
        context->model->set_cache_len(length);
    });
}

void oracle_reset(void *handle)
{
    static_cast<Context *>(handle)->model->reset_cache();
}

int oracle_snapshot(void *handle)
{
    return guarded(
        [&] { static_cast<Context *>(handle)->model->snapshot_state(); });
}

int oracle_restore_snapshot(void *handle)
{
    return guarded(
        [&] { static_cast<Context *>(handle)->model->restore_snapshot(); });
}

int64_t oracle_forward(void *handle, const int32_t *ids, int64_t count,
                       float *logits)
{
    auto *context = static_cast<Context *>(handle);
    try
    {
        if (!ids || count < 1 || !logits)
        {
            throw std::runtime_error("oracle_forward: invalid arguments");
        }
        context->model->forward_logits_f32(
            std::vector<int32_t>(ids, ids + count), logits);
        return context->model->cache_len();
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return -1;
    }
}

int64_t oracle_forward_all(void *handle, const int32_t *ids, int64_t count,
                           float *logits)
{
    auto *context = static_cast<Context *>(handle);
    try
    {
        if (!ids || count < 1 || !logits)
        {
            throw std::runtime_error("oracle_forward_all: invalid arguments");
        }
        context->model->forward_all_f32(
            std::vector<int32_t>(ids, ids + count), logits);
        return context->model->cache_len();
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return -1;
    }
}

// Preprocessed Qwen image/video entry point. The Python frontend deliberately
// uses the checkpoint's own Qwen3VLProcessor so resize/normalize/patch
// ordering, timestamp insertion, and placeholder expansion remain compatible
// with transformers.
int64_t oracle_forward_vision(
    void *handle, const int32_t *ids, int64_t count,
    const float *pixel_values, int64_t patches, const int64_t *grid_thw,
    int64_t images, const int32_t *token_types, float *logits)
{
    auto *context = static_cast<Context *>(handle);
    try
    {
        if (!ids || count < 1 || !pixel_values || patches < 1 ||
            !grid_thw || images < 1 || !token_types || !logits)
        {
            throw std::runtime_error(
                "oracle_forward_vision: invalid arguments");
        }
        std::vector<gpu::VisionGrid> grids;
        grids.reserve(static_cast<size_t>(images));
        for (int64_t i = 0; i < images; ++i)
        {
            grids.push_back(gpu::VisionGrid{
                grid_thw[i * 3], grid_thw[i * 3 + 1],
                grid_thw[i * 3 + 2]});
        }
        context->model->forward_vision_f32(
            std::vector<int32_t>(ids, ids + count), pixel_values,
            patches, grids, token_types, logits);
        return context->model->cache_len();
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return -1;
    }
}

// Guided JSON/schema constraints are model-neutral and run on CPU.
void *oracle_pieces_new(const uint8_t *bytes, const int64_t *offsets,
                        const uint8_t *eog, int64_t vocab)
{
    try
    {
        auto pieces = std::make_unique<TokenPieces>();
        pieces->V = vocab;
        pieces->off.assign(offsets, offsets + vocab + 1);
        pieces->bytes.assign(reinterpret_cast<const char *>(bytes),
                             static_cast<size_t>(offsets[vocab]));
        pieces->eog.assign(eog, eog + vocab);
        pieces->build_index();
        return pieces.release();
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return nullptr;
    }
}

void oracle_pieces_free(void *pieces)
{
    delete static_cast<TokenPieces *>(pieces);
}

void *oracle_jsong_new(void *pieces, int object_only)
{
    try
    {
        return new JsonConstraint(*static_cast<TokenPieces *>(pieces),
                                  object_only != 0);
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return nullptr;
    }
}

void oracle_jsong_free(void *grammar)
{
    delete static_cast<JsonConstraint *>(grammar);
}

void oracle_jsong_mask(void *grammar, uint8_t *allowed)
{
    static_cast<JsonConstraint *>(grammar)->mask(allowed);
}

void oracle_jsong_accept(void *grammar, int32_t id)
{
    static_cast<JsonConstraint *>(grammar)->accept(id);
}

int oracle_jsong_complete(void *grammar)
{
    return static_cast<JsonConstraint *>(grammar)->complete() ? 1 : 0;
}

void *oracle_jsonschema_new(void *pieces, const char *schema)
{
    try
    {
        return new SchemaConstraint(*static_cast<TokenPieces *>(pieces),
                                    schema);
    }
    catch (const std::exception &e)
    {
        last_error = std::string("json_schema: ") + e.what();
        return nullptr;
    }
}

void oracle_jsonschema_free(void *grammar)
{
    delete static_cast<SchemaConstraint *>(grammar);
}

void oracle_jsonschema_mask(void *grammar, uint8_t *allowed)
{
    static_cast<SchemaConstraint *>(grammar)->mask(allowed);
}

void oracle_jsonschema_accept(void *grammar, int32_t id)
{
    static_cast<SchemaConstraint *>(grammar)->accept(id);
}

int oracle_jsonschema_complete(void *grammar)
{
    return static_cast<SchemaConstraint *>(grammar)->complete() ? 1 : 0;
}

// In-checkpoint Qwen MTP speculative engine. The second model argument is kept
// only for ABI compatibility with the inherited frontend; Qwen's draft head
// is the mtp.* group in the base checkpoint and shares its embedding/head.
void *oracle_spec_open(const char *model, const char * /*assistant_model*/,
                       int gpus, int64_t max_seq, int64_t chunk, int q8,
                       int fast_verify, int verbose, int vision)
{
    try
    {
        if (!model || !*model)
        {
            throw std::runtime_error("oracle_spec_open: model is empty");
        }
        if (chunk < 2)
        {
            throw std::runtime_error(
                "oracle_spec_open: chunk must be at least 2");
        }
        auto context = std::make_unique<SpecContext>();
        context->resolved = resolve_model(model);
        context->config = Config::from_config_json(
            Json::parse_file(context->resolved.file("config.json")));
        context->checkpoint =
            std::make_unique<Checkpoint>(context->resolved.snapshot_dir);
        context->weights = std::make_unique<Weights>(
            Weights::bind(*context->checkpoint, context->config));
        context->backend = gpu::Backend::create(gpus, verbose != 0);
        context->backend->set_flash_prefill(true);
        context->model = std::make_unique<gpu::GpuModel>(
            context->config, *context->weights, *context->backend, max_seq,
            chunk, q8 != 0, true, vision != 0);
        context->fast_verify = fast_verify != 0;

        context->history.reserve(static_cast<size_t>(max_seq));
        context->rebuild.reserve(static_cast<size_t>(max_seq));
        context->drafts.reserve(kSpecMaxDraft);
        context->block.reserve(kSpecMaxDraft + 1);
        context->committed.reserve(kSpecMaxDraft + 1);
        context->best_rows.resize(kSpecMaxDraft + 1);
        return context.release();
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return nullptr;
    }
}

void oracle_spec_close(void *handle)
{
    delete static_cast<SpecContext *>(handle);
}

int64_t oracle_spec_vocab(void *handle)
{
    return static_cast<SpecContext *>(handle)->config.vocab_size;
}

int64_t oracle_spec_free_mem(void *handle, int dev)
{
    return static_cast<SpecContext *>(handle)->backend->free_mem(dev);
}

int64_t oracle_spec_rollback_limit(void *handle)
{
    return static_cast<SpecContext *>(handle)->model->max_seq();
}

int oracle_spec_prewarm_scratch(void *handle)
{
    return guarded([&] {
        auto &c = *static_cast<SpecContext *>(handle);
        c.model->prewarm_scratch();
        c.history.clear();
        c.pending = -1;
        c.verified_k = -1;
    });
}

void oracle_spec_seal_allocs(void *handle, int mode)
{
    static_cast<SpecContext *>(handle)->model->seal_allocations(mode);
}

int64_t oracle_spec_prefill(void *handle, const int32_t *ids, int64_t count,
                            float *logits)
{
    auto &c = *static_cast<SpecContext *>(handle);
    try
    {
        if (!ids || count < 1 || count > c.model->max_seq() || !logits)
        {
            throw std::runtime_error("spec prefill: invalid arguments");
        }
        c.model->reset_cache();
        c.history.assign(ids, ids + count);
        c.model->forward_logits_f32(c.history, logits);
        c.pending = argmax_row(logits, c.config.vocab_size);
        c.verified_k = -1;
        return c.model->cache_len();
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return -1;
    }
}

int64_t oracle_spec_reprefill(void *handle, int64_t common,
                              const int32_t *ids, int64_t count,
                              float *logits)
{
    auto &c = *static_cast<SpecContext *>(handle);
    try
    {
        if (common < 0 ||
            common > static_cast<int64_t>(c.history.size()) ||
            !ids || count < 1 || common + count > c.model->max_seq() ||
            !logits)
        {
            throw std::runtime_error("spec reprefill: invalid arguments");
        }
        // A round cut off between verify and commit (its client went away
        // mid-stream) still holds its block in the caches: rewind to the
        // committed history before reusing it.
        if (c.verified_k >= 0)
        {
            c.model->restore_snapshot();
            c.verified_k = -1;
        }
        if (common == static_cast<int64_t>(c.history.size()))
        {
            std::vector<int32_t> tail(ids, ids + count);
            c.model->forward_logits_f32(tail, logits);
            c.history.insert(c.history.end(), ids, ids + count);
        }
        else
        {
            // DeltaNet state has no arbitrary-length rewind. Rebuild the
            // requested prefix deterministically; append-only reuse above
            // remains fast for the split-last and active-generation paths.
            c.rebuild.assign(c.history.begin(),
                             c.history.begin() + common);
            c.rebuild.insert(c.rebuild.end(), ids, ids + count);
            c.model->reset_cache();
            c.model->forward_logits_f32(c.rebuild, logits);
            c.history.assign(c.rebuild.begin(), c.rebuild.end());
        }
        c.pending = argmax_row(logits, c.config.vocab_size);
        c.verified_k = -1;
        return c.model->cache_len();
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return -1;
    }
}

void oracle_spec_set_pending(void *handle, int32_t pending)
{
    static_cast<SpecContext *>(handle)->pending = pending;
}

int oracle_spec_has_draft_logits(void *)
{
    return 1;
}

int oracle_spec_draft_step(void *handle, int step, int32_t token,
                           float *draft_logits)
{
    return guarded([&] {
        auto &c = *static_cast<SpecContext *>(handle);
        if (step == 0 && token != c.pending)
        {
            throw std::runtime_error(
                "spec draft step 0 must consume the pending token");
        }
        if (step < 0 || step >= kSpecMaxDraft)
        {
            throw std::runtime_error("spec draft step out of range");
        }
        c.model->mtp_draft_step(step, token, draft_logits);
    });
}

int oracle_spec_verify(void *handle, const int32_t *drafts, int k,
                       float *target_rows)
{
    return guarded([&] {
        auto &c = *static_cast<SpecContext *>(handle);
        if (!drafts || k < 1 || k > kSpecMaxDraft || !target_rows)
        {
            throw std::runtime_error("spec verify: invalid drafts");
        }
        c.drafts.assign(drafts, drafts + k);
        spec_verify_current(c, k, target_rows, nullptr);
    });
}

int oracle_spec_draft(void *handle, int k, int32_t *drafts,
                      float *target_rows)
{
    return guarded([&] {
        auto &c = *static_cast<SpecContext *>(handle);
        if (!drafts || k < 1 || k > kSpecMaxDraft || !target_rows)
        {
            throw std::runtime_error("spec draft: invalid arguments");
        }
        c.drafts.resize(static_cast<size_t>(k));
        c.model->mtp_draft(c.pending, k, c.drafts.data());
        std::memcpy(drafts, c.drafts.data(),
                    static_cast<size_t>(k) * sizeof(int32_t));
        spec_verify_current(c, k, target_rows, nullptr);
    });
}

// oracle_spec_draft for plain greedy decoding: best_rows[j] receives the
// target's greedy token after block[j] (block = pending + drafts), argmax'd
// on the device, so no logits cross PCIe.
int oracle_spec_draft_greedy(void *handle, int k, int32_t *drafts,
                             int32_t *best_rows)
{
    return guarded([&] {
        auto &c = *static_cast<SpecContext *>(handle);
        if (!drafts || !best_rows || k < 1 || k > kSpecMaxDraft)
        {
            throw std::runtime_error("spec draft: invalid arguments");
        }
        c.drafts.resize(static_cast<size_t>(k));
        c.model->mtp_draft(c.pending, k, c.drafts.data());
        std::memcpy(drafts, c.drafts.data(),
                    static_cast<size_t>(k) * sizeof(int32_t));
        spec_verify_current(c, k, nullptr, best_rows);
    });
}

int oracle_spec_commit(void *handle, int accepted, int32_t next_pending)
{
    return guarded([&] {
        spec_commit_current(*static_cast<SpecContext *>(handle), accepted,
                            next_pending);
    });
}

int32_t oracle_spec_pending(void *handle)
{
    return static_cast<SpecContext *>(handle)->pending;
}

// One greedy round: draft, verify, accept the matching prefix, commit.
// next_logits [vocab] (optional) receives the target row that chose the
// next pending token.
int oracle_spec_round(void *handle, int k, int32_t *committed,
                      int *committed_count, float *next_logits)
{
    auto &c = *static_cast<SpecContext *>(handle);
    try
    {
        if (!committed || !committed_count || k < 1 || k > kSpecMaxDraft)
        {
            throw std::runtime_error("spec round: invalid arguments");
        }
        c.drafts.resize(static_cast<size_t>(k));
        c.model->mtp_draft(c.pending, k, c.drafts.data());
        spec_verify_current(c, k, nullptr, c.best_rows.data());

        int accepted = 0;
        while (accepted < k &&
               c.best_rows[static_cast<size_t>(accepted)] ==
                   c.drafts[static_cast<size_t>(accepted)])
        {
            ++accepted;
        }
        if (next_logits)
        {
            c.model->verify_logits_row(accepted, next_logits);
        }
        committed[0] = c.pending;
        std::copy_n(c.drafts.begin(), accepted, committed + 1);
        *committed_count = accepted + 1;
        spec_commit_current(c, accepted,
                            c.best_rows[static_cast<size_t>(accepted)]);
        return accepted;
    }
    catch (const std::exception &e)
    {
        last_error = e.what();
        return -1;
    }
}

} // extern "C"
