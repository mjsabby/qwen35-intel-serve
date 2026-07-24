#include <filesystem>

#include "config.h"
#include "json.h"
#include "safetensors.h"
#include "test_util.h"
#include "weights.h"

using namespace oracle;
namespace fs = std::filesystem;

#ifndef QWEN_SOURCE_DIR
#define QWEN_SOURCE_DIR "."
#endif

void test_qwen_config()
{
    const fs::path root = QWEN_SOURCE_DIR;
    {
        const fs::path dir = root / "tiny_model";
        Config c = Config::from_config_json(Json::parse_file((dir / "config.json").string()));
        CHECK(!c.is_moe);
        CHECK(c.hidden_size == 64);
        CHECK(c.num_layers == 8);
        CHECK(c.gdn_conv_dim() == 64);
        CHECK(c.rotary_dim() == 4);
        CHECK(c.linear_layer(0));
        CHECK(!c.linear_layer(3));
        CHECK(c.vision.present);
        Checkpoint ckpt(dir.string());
        Weights w = Weights::bind(ckpt, c);
        CHECK(w.layers.size() == 8);
        CHECK(w.mtp.present);
        CHECK(w.vision.patch_w != nullptr);
    }
    {
        const fs::path dir = root / "tiny_moe";
        Config c = Config::from_config_json(Json::parse_file((dir / "config.json").string()));
        CHECK(c.is_moe);
        CHECK(c.num_experts == 8);
        CHECK(c.top_k_experts == 2);
        Checkpoint ckpt(dir.string());
        Weights w = Weights::bind(ckpt, c);
        CHECK(w.layers.size() == 8);
        CHECK(w.layers[0].router != nullptr);
        CHECK(w.layers[0].experts_gate_up != nullptr ||
              w.layers[0].expert_gate.size() == 8);
        CHECK(w.mtp.layer.router != nullptr);
    }
}
