// qwen35-oracle: float64 CPU reference ("oracle") forward for Qwen3.5/Qwen3.6
// text models (model_type qwen3_5 / qwen3_5_moe). Input: token ids. Output:
// logits (f64 [T,V]) + optional per-layer hidden dumps, in the same dump format
// as py/ref_forward.py so py/diff_logits.py can compare.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "qwen35.hpp"
#include "bf16exec.hpp"
#include "hf.hpp"
#include "mtp.hpp"

namespace
{

    std::vector<int64_t> parse_ids(const std::string &spec)
    {
        std::string text = spec;
        if (hf::is_file(spec))
            text = hf::read_file(spec);
        for (auto &ch : text)
            if (ch == ',' || ch == '\n' || ch == '\t' || ch == '\r')
                ch = ' ';
        std::vector<int64_t> ids;
        std::istringstream ss(text);
        int64_t v;
        while (ss >> v)
            ids.push_back(v);
        return ids;
    }

    void write_bin(const std::string &path, const double *data, size_t n)
    {
        std::ofstream f(path, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot write " + path);
        f.write(reinterpret_cast<const char *>(data), std::streamsize(n * 8));
        if (!f)
            throw std::runtime_error("short write to " + path);
    }

    struct DumpHooks final : qwen35::ForwardHooks
    {
        std::string dir;
        int64_t T = 0, count = 0;
        void on_hidden(int64_t index, const double *data, int64_t width) override
        {
            char name[64];
            snprintf(name, sizeof name, "/hidden_%02lld.bin", (long long)index);
            write_bin(dir + name, data, size_t(T * width));
            count = std::max(count, index + 1);
        }
    };

    void usage()
    {
        fprintf(stderr,
                "usage: qwen35-oracle --model <dir|org/repo> --ids <list|file> --out <dir>\n"
                "                     [--revision main] [--dump-hidden] [--threads N] [--top K]\n"
                "                     [--hf-f32-compat]  (replicate stock HF's f32 sites)\n"
                "                     [--dtype f64|bf16|f16]  (storage dtype; default f64)\n"
                "                     [--attn eager|flash]    (dtype!=f64: S/P materialization)\n"
                "                     [--gdn chunked|recurrent] (delta-rule form; default HF's chunked)\n"
                "                     [--kernels auto|scalar] (force the scalar execution of the\n"
                "                                              8-lane fma reduction order; same bits)\n"
                "                     [--mtp] [--draft N]     (in-checkpoint MTP head drafting)\n"
                "  --model     snapshot directory, or repo id resolved via the local HF cache\n"
                "  --ids       comma/space separated token ids, or a file containing them\n"
                "  --out       output dir: logits.bin (f64 [T,V]) + meta.json (+ hidden_XX.bin)\n");
    }

} // namespace

int main(int argc, char **argv)
{
    std::string model, ids_spec, out_dir, revision = "main";
    std::string dtype_s = "f64", attn_s = "eager", gdn_s = "chunked", kernels_s = "auto";
    std::string exec_s = "f64";
    bool dump_hidden = false, hf_f32_compat = false, run_mtp = false;
    int threads = 0, topk = 5;
    int64_t n_draft = 8;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        auto next = [&]() -> std::string
        {
            if (i + 1 >= argc)
            {
                usage();
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--model")
            model = next();
        else if (a == "--ids")
            ids_spec = next();
        else if (a == "--out")
            out_dir = next();
        else if (a == "--revision")
            revision = next();
        else if (a == "--dump-hidden")
            dump_hidden = true;
        else if (a == "--hf-f32-compat")
            hf_f32_compat = true;
        else if (a == "--mtp")
            run_mtp = true;
        else if (a == "--draft")
            n_draft = atoll(next().c_str());
        else if (a == "--threads")
            threads = atoi(next().c_str());
        else if (a == "--top")
            topk = atoi(next().c_str());
        else if (a == "--dtype")
            dtype_s = next();
        else if (a == "--attn")
            attn_s = next();
        else if (a == "--gdn")
            gdn_s = next();
        else if (a == "--kernels")
            kernels_s = next();
        else if (a == "--exec")
            exec_s = next();
        else
        {
            fprintf(stderr, "unknown arg: %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (model.empty() || ids_spec.empty() || out_dir.empty())
    {
        usage();
        return 2;
    }
#ifdef _OPENMP
    if (threads > 0)
        omp_set_num_threads(threads);
#endif
    if (kernels_s == "scalar")
        simd::force_scalar() = true;
    else if (kernels_s != "auto")
    {
        fprintf(stderr, "unknown --kernels: %s (want auto|scalar)\n", kernels_s.c_str());
        return 2;
    }

    try
    {
        auto t0 = std::chrono::steady_clock::now();
        std::string snap = hf::resolve_model(model, revision);
        hf::ModelFiles mf(snap);
        qwen35::Config cfg = qwen35::parse_config(*mf.config);
        qwen35::Weights w = qwen35::bind_weights(mf, cfg);
        auto t1 = std::chrono::steady_clock::now();

        std::vector<int64_t> ids = parse_ids(ids_spec);
        int64_t n_linear = 0;
        for (int64_t i = 0; i < cfg.num_hidden_layers; ++i)
            n_linear += cfg.layer_is_linear(i);
        fprintf(stderr,
                "model: %s\n  prefix '%s', %lld layers (%lld linear + %lld full), hidden %lld, "
                "vocab %lld%s, T=%zu\n",
                snap.c_str(), w.prefix.c_str(), (long long)cfg.num_hidden_layers,
                (long long)n_linear, (long long)(cfg.num_hidden_layers - n_linear),
                (long long)cfg.hidden_size, (long long)cfg.vocab_size,
                cfg.moe() ? " (MoE)" : "", ids.size());

        std::string mk = "mkdir -p '" + out_dir + "'";
        if (system(mk.c_str()) != 0)
            throw std::runtime_error("cannot create " + out_dir);

        DumpHooks hooks;
        hooks.dir = out_dir;
        hooks.T = int64_t(ids.size());
        qwen35::ForwardOptions fopt;
        fopt.hooks = dump_hidden ? &hooks : nullptr;
        fopt.hf_f32_compat = hf_f32_compat;
        fopt.dtype = prec::parse_dtype(dtype_s);
        if (attn_s == "flash")
            fopt.attn_flash = true;
        else if (attn_s != "eager")
            throw std::runtime_error("unknown --attn: " + attn_s + " (want eager|flash)");
        if (gdn_s == "recurrent")
            fopt.gdn_recurrent = true;
        else if (gdn_s != "chunked")
            throw std::runtime_error("unknown --gdn: " + gdn_s + " (want chunked|recurrent)");
        std::vector<double> mtp_hidden;
        if (run_mtp)
            fopt.mtp_hidden_prenorm = &mtp_hidden;

        std::vector<double> logits;
        if (exec_s == "bf16")
        {
            // fast bf16 engine (vdpbf16ps) — a CANDIDATE implementation,
            // refereed against the oracle's --dtype bf16 --attn flash contract
            if (hf_f32_compat || fopt.dtype != prec::Dtype::F64 || run_mtp ||
                fopt.gdn_recurrent)
                throw std::runtime_error(
                    "--exec bf16 is a standalone engine; not combinable with "
                    "--dtype/--hf-f32-compat/--mtp/--gdn recurrent");
            logits = qwen35bf16::forward(cfg, w, ids, dump_hidden ? &hooks : nullptr);
        }
        else if (exec_s == "f64")
        {
            logits = qwen35::forward(cfg, w, ids, fopt);
        }
        else
            throw std::runtime_error("unknown --exec: " + exec_s + " (want f64|bf16)");
        auto t2 = std::chrono::steady_clock::now();

        if (run_mtp)
        {
            qwen35::MtpWeights mw = qwen35::bind_mtp_weights(mf, cfg, w);
            qwen35::MtpResult mtp = qwen35::mtp_draft(
                cfg, w, mw, mtp_hidden, ids, logits, n_draft, hf_f32_compat, fopt.dtype,
                fopt.attn_flash);
            std::string mdir = out_dir + "/mtp";
            if (system(("mkdir -p '" + mdir + "'").c_str()) != 0)
                throw std::runtime_error("cannot create " + mdir);
            write_bin(mdir + "/logits.bin", mtp.logits.data(), mtp.logits.size());
            std::ostringstream mm;
            mm << "{\n \"kind\": \"cpp_oracle_mtp\",\n \"ids\": [";
            for (size_t i = 0; i < ids.size(); ++i)
                mm << (i ? "," : "") << ids[i];
            mm << "],\n \"T\": " << n_draft << ",\n \"V\": " << cfg.vocab_size
               << ",\n \"draft_tokens\": [";
            for (size_t i = 0; i < mtp.tokens.size(); ++i)
                mm << (i ? "," : "") << mtp.tokens[i];
            mm << "],\n \"n_hidden\": 0\n}\n";
            std::ofstream(mdir + "/meta.json") << mm.str();
            printf("mtp drafted tokens:");
            for (int64_t t : mtp.tokens)
                printf(" %lld", (long long)t);
            printf("\n");
        }

        const int64_t T = int64_t(ids.size()), V = cfg.vocab_size;
        write_bin(out_dir + "/logits.bin", logits.data(), size_t(T * V));

        std::ostringstream meta;
        meta << "{\n \"kind\": \"cpp_oracle\",\n \"model\": \"" << snap << "\",\n \"ids\": [";
        for (size_t i = 0; i < ids.size(); ++i)
            meta << (i ? "," : "") << ids[i];
        const char *mode = exec_s == "bf16" ? "exec_bf16"
                           : hf_f32_compat ? "hf_f32_compat"
                           : fopt.dtype != prec::Dtype::F64
                               ? (fopt.attn_flash ? "lp_flash" : "lp_eager")
                               : "pure_f64";
        meta << "],\n \"T\": " << T << ",\n \"V\": " << V << ",\n \"pure\": "
             << (hf_f32_compat ? "false" : "true") << ",\n \"dtype\": \""
             << prec::dtype_name(fopt.dtype) << "\",\n \"mode\": \"" << mode
             << "\",\n \"gdn\": \"" << gdn_s << "\",\n \"n_hidden\": "
             << (dump_hidden ? hooks.count : 0) << "\n}\n";
        std::ofstream(out_dir + "/meta.json") << meta.str();

        // human sanity: top-k of the last position
        const double *last = &logits[size_t((T - 1) * V)];
        std::vector<int64_t> idx(static_cast<size_t>(V));
        for (int64_t i = 0; i < V; ++i)
            idx[size_t(i)] = i;
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](int64_t a, int64_t b)
                          { return last[a] > last[b]; });
        printf("last-position top%d:", topk);
        for (int k = 0; k < topk; ++k)
            printf(" (%lld, %.6f)", (long long)idx[size_t(k)], last[idx[size_t(k)]]);
        printf("\n");

        auto ms = [](auto a, auto b)
        {
            return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
        };
        fprintf(stderr, "timing: load %lld ms, forward %lld ms\n", (long long)ms(t0, t1),
                (long long)ms(t1, t2));
    }
    catch (const std::exception &e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
