// qwen-gpu: direct correctness and throughput runner for the Intel GPU
// runtime. The Python serving layer owns production tokenization/templates;
// this binary deliberately accepts token ids so model-kernel validation has
// no tokenizer dependency.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.h"
#include "gpu/backend.h"
#include "gpu/gpu_model.h"
#include "hf_resolver.h"
#include "json.h"
#include "safetensors.h"
#include "tensor.h"
#include "weights.h"

using namespace oracle;

namespace
{

struct Args
{
    std::string command;
    std::map<std::string, std::string> values;

    bool flag(const std::string &name) const
    {
        return values.count(name) != 0;
    }

    std::string get(const std::string &name,
                    const std::string &fallback = "") const
    {
        const auto it = values.find(name);
        return it == values.end() ? fallback : it->second;
    }
};

Args parse_args(int argc, char **argv)
{
    Args out;
    if (argc > 1)
    {
        out.command = argv[1];
    }
    for (int i = 2; i < argc; ++i)
    {
        std::string key = argv[i];
        if (key == "-n")
        {
            key = "--max-new";
        }
        if (key.rfind("--", 0) != 0)
        {
            throw std::runtime_error("unexpected positional argument: " + key);
        }
        key.erase(0, 2);
        if (i + 1 < argc && argv[i + 1][0] != '-')
        {
            out.values[key] = argv[++i];
        }
        else
        {
            out.values[key] = "1";
        }
    }
    return out;
}

std::vector<int32_t> parse_tokens(const std::string &csv)
{
    std::vector<int32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        if (!item.empty())
        {
            out.push_back(static_cast<int32_t>(std::stol(item)));
        }
    }
    return out;
}

std::vector<int32_t> input_tokens(const Args &args)
{
    std::string text;
    if (args.flag("tokens-file"))
    {
        std::ifstream in(args.get("tokens-file"));
        if (!in)
        {
            throw std::runtime_error("cannot open --tokens-file");
        }
        std::ostringstream contents;
        contents << in.rdbuf();
        text = contents.str();
    }
    else if (args.flag("tokens"))
    {
        text = args.get("tokens");
    }
    else
    {
        throw std::runtime_error("provide --tokens CSV or --tokens-file");
    }
    std::vector<int32_t> ids = parse_tokens(text);
    if (ids.empty())
    {
        throw std::runtime_error("token input is empty");
    }
    return ids;
}

struct Loaded
{
    ResolvedModel model;
    Config config;
    std::unique_ptr<Checkpoint> checkpoint;
    std::unique_ptr<Weights> weights;
};

Loaded load(const std::string &spec)
{
    if (spec.empty())
    {
        throw std::runtime_error("--model is required");
    }
    Loaded out;
    out.model = resolve_model(spec);
    out.config =
        Config::from_config_json(Json::parse_file(out.model.file("config.json")));
    out.checkpoint = std::make_unique<Checkpoint>(out.model.snapshot_dir);
    out.weights =
        std::make_unique<Weights>(Weights::bind(*out.checkpoint, out.config));
    return out;
}

struct Runtime
{
    std::unique_ptr<gpu::Backend> backend;
    std::unique_ptr<gpu::GpuModel> model;
};

Runtime make_runtime(const Args &args, const Loaded &loaded,
                     int64_t input_length)
{
    const int devices = std::stoi(args.get("gpus", "1"));
    const int64_t requested = std::stoll(args.get("max-seq", "4096"));
    const int64_t max_seq = std::max(requested, input_length);
    const int64_t chunk = std::stoll(args.get("chunk", "1024"));
    Runtime out;
    out.backend = gpu::Backend::create(devices, true);
    out.backend->set_flash_prefill(args.flag("flash-prefill"));
    out.model = std::make_unique<gpu::GpuModel>(
        loaded.config, *loaded.weights, *out.backend, max_seq, chunk,
        args.flag("q8"), args.command == "mtp", !args.flag("no-vision"));
    if (args.flag("prewarm"))
    {
        out.model->prewarm_scratch();
    }
    if (args.flag("seal-allocs"))
    {
        out.model->seal_allocations(std::stoi(args.get("seal-allocs")));
    }
    for (int d = 0; d < devices; ++d)
    {
        std::fprintf(stderr, "[qwen-gpu] device %d: %s; free %.2f GiB\n", d,
                     out.backend->device_name(d).c_str(),
                     static_cast<double>(out.backend->free_mem(d)) /
                         (1024.0 * 1024.0 * 1024.0));
    }
    return out;
}

void print_top(const float *logits, int64_t vocab, int count = 5)
{
    std::vector<int32_t> order(static_cast<size_t>(vocab));
    for (int32_t i = 0; i < vocab; ++i)
    {
        order[static_cast<size_t>(i)] = i;
    }
    count = std::min<int64_t>(count, vocab);
    std::partial_sort(
        order.begin(), order.begin() + count, order.end(),
        [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    for (int i = 0; i < count; ++i)
    {
        const int32_t id = order[static_cast<size_t>(i)];
        std::printf("top%d id=%d logit=%.9g\n", i + 1, id, logits[id]);
    }
}

void save_logits(const std::string &path, const float *values, int64_t rows,
                 int64_t vocab)
{
    Tensor out({rows, vocab});
    for (int64_t i = 0; i < rows * vocab; ++i)
    {
        out.data[static_cast<size_t>(i)] = values[i];
    }
    save_npy(path, out);
}

int inspect(const Args &args)
{
    Loaded loaded = load(args.get("model"));
    std::printf("%s", loaded.config.describe().c_str());
    std::printf("snapshot=%s\nweights=%zu\n",
                loaded.model.snapshot_dir.c_str(),
                loaded.checkpoint->names().size());
    return 0;
}

int logits(const Args &args)
{
    Loaded loaded = load(args.get("model"));
    const std::vector<int32_t> ids = input_tokens(args);
    Runtime rt = make_runtime(args, loaded, static_cast<int64_t>(ids.size()));
    const bool all = args.flag("all-positions");
    const int64_t rows = all ? static_cast<int64_t>(ids.size()) : 1;
    std::vector<float> out(
        static_cast<size_t>(rows * loaded.config.vocab_size));
    const auto start = std::chrono::steady_clock::now();
    if (all)
    {
        rt.model->forward_all_f32(ids, out.data());
    }
    else if (args.flag("serving-final-decode") && ids.size() > 1)
    {
        const std::vector<int32_t> body(ids.begin(), ids.end() - 1);
        rt.model->forward_logits_f32(body, out.data());
        rt.model->forward_logits_f32({ids.back()}, out.data());
    }
    else
    {
        rt.model->forward_logits_f32(ids, out.data());
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::fprintf(stderr,
                 "[qwen-gpu] prefill %zu tokens in %.3fs (%.3f tok/s)\n",
                 ids.size(), seconds, static_cast<double>(ids.size()) / seconds);
    print_top(out.data() + (rows - 1) * loaded.config.vocab_size,
              loaded.config.vocab_size);
    if (args.flag("out"))
    {
        save_logits(args.get("out"), out.data(), rows,
                    loaded.config.vocab_size);
    }
    return 0;
}

int generate(const Args &args)
{
    Loaded loaded = load(args.get("model"));
    std::vector<int32_t> pending = input_tokens(args);
    const size_t prompt_tokens = pending.size();
    const int max_new = std::stoi(args.get("max-new", "32"));
    Runtime rt = make_runtime(args, loaded,
                              static_cast<int64_t>(pending.size()) + max_new);
    const auto prefill_start = std::chrono::steady_clock::now();
    // Match Engine.ensure/SpecEngine.prefill: the final prompt position always
    // runs through the canonical T==1 kernel. This makes CLI generation agree
    // with cold/warm serving even when oneDNN/q8 prefill and decode round
    // differently.
    if (pending.size() > 1)
    {
        std::vector<float> scratch(
            static_cast<size_t>(loaded.config.vocab_size));
        const std::vector<int32_t> body(pending.begin(), pending.end() - 1);
        rt.model->forward_logits_f32(body, scratch.data());
        pending.assign(1, pending.back());
    }
    int decoded = 0;
    auto decode_start = prefill_start;
    for (int step = 0; step < max_new; ++step)
    {
        const gpu::GpuModel::Greedy next = rt.model->greedy_step(pending);
        if (step == 0)
        {
            const double seconds = std::chrono::duration<double>(
                                       std::chrono::steady_clock::now() -
                                       prefill_start)
                                       .count();
            std::fprintf(stderr,
                         "[qwen-gpu] prefill %zu tokens in %.3fs "
                         "(%.3f tok/s)\n",
                         prompt_tokens, seconds,
                         static_cast<double>(prompt_tokens) / seconds);
            decode_start = std::chrono::steady_clock::now();
        }
        std::printf("step %d id=%d logit=%.9g margin=%.9g\n", step,
                    next.token, next.value, next.value - next.runner_up);
        std::fflush(stdout);
        ++decoded;
        pending.assign(1, next.token);
        if (!args.flag("ignore-eos") &&
            std::find(loaded.config.eos_tokens.begin(),
                      loaded.config.eos_tokens.end(),
                      next.token) != loaded.config.eos_tokens.end())
        {
            break;
        }
    }
    if (decoded > 1)
    {
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() -
                                   decode_start)
                                   .count();
        std::fprintf(stderr, "[qwen-gpu] decode %.3f tok/s (%d tokens)\n",
                     static_cast<double>(decoded - 1) / seconds, decoded - 1);
    }
    return 0;
}

int mtp(const Args &args)
{
    Loaded loaded = load(args.get("model"));
    const std::vector<int32_t> ids = input_tokens(args);
    const int draft_count = std::stoi(args.get("draft", "6"));
    if (draft_count < 1)
    {
        throw std::runtime_error("--draft must be positive");
    }
    Runtime rt = make_runtime(
        args, loaded,
        static_cast<int64_t>(ids.size()) + draft_count);
    std::vector<float> backbone(
        static_cast<size_t>(loaded.config.vocab_size));
    if (ids.size() > 1)
    {
        const std::vector<int32_t> body(ids.begin(), ids.end() - 1);
        rt.model->forward_logits_f32(body, backbone.data());
        rt.model->forward_logits_f32({ids.back()}, backbone.data());
    }
    else
    {
        rt.model->forward_logits_f32(ids, backbone.data());
    }
    int32_t pending = 0;
    for (int32_t v = 1; v < loaded.config.vocab_size; ++v)
    {
        if (backbone[static_cast<size_t>(v)] >
            backbone[static_cast<size_t>(pending)])
        {
            pending = v;
        }
    }

    std::vector<int32_t> drafts(static_cast<size_t>(draft_count));
    std::vector<float> draft_logits(
        static_cast<size_t>(
            static_cast<int64_t>(draft_count) *
            loaded.config.vocab_size));
    rt.model->mtp_draft(pending, draft_count, drafts.data(),
                        draft_logits.data());
    std::printf("pending id=%d\n", pending);
    for (int i = 0; i < draft_count; ++i)
    {
        std::printf("draft %d id=%d\n", i, drafts[static_cast<size_t>(i)]);
        print_top(
            draft_logits.data() +
                static_cast<int64_t>(i) * loaded.config.vocab_size,
            loaded.config.vocab_size);
    }
    if (args.flag("out"))
    {
        save_logits(args.get("out"), draft_logits.data(), draft_count,
                    loaded.config.vocab_size);
    }
    return 0;
}

void usage()
{
    std::fprintf(
        stderr,
        "usage:\n"
        "  qwen-gpu inspect --model <repo|dir>\n"
        "  qwen-gpu logits --model <repo|dir> --tokens CSV "
        "[--gpus 1|2] [--all-positions|--serving-final-decode] "
        "[--out logits.npy]\n"
        "  qwen-gpu generate --model <repo|dir> --tokens CSV "
        "[--gpus 1|2] [-n N]\n"
        "  qwen-gpu mtp --model <repo|dir> --tokens CSV "
        "[--gpus 1|2] [--draft N] [--out mtp.npy]\n"
        "options: --max-seq N --chunk N --q8 --flash-prefill "
        "--prewarm --seal-allocs 1|2 --no-vision\n");
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const Args args = parse_args(argc, argv);
        if (args.command == "inspect")
        {
            return inspect(args);
        }
        if (args.command == "logits")
        {
            return logits(args);
        }
        if (args.command == "generate")
        {
            return generate(args);
        }
        if (args.command == "mtp")
        {
            return mtp(args);
        }
        usage();
        return 2;
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
