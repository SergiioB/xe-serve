// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Manual check of a real NemoChonk EXL3 checkpoint (CPU only): config, names, shapes, schema and expert bitrates; writes
// the first rows of named tensors as BF16 for a comparison with the original weights.
// Usage: check_nemochonk_exl3_weights <model_dir> [out_dir rows name...]   (name = native name, or e:<block>:<expert>:w1|w2)

#include "nemochonk_exl3.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>

using namespace xe2;

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string dir = argv[1];
    const NemoChonkConfig c = NemoChonkConfig::from_dir(dir);
    if (!c.exl3_mul1) throw std::runtime_error("not an EXL3 checkpoint");
    SafetensorsStore st;
    st.open_dir(dir);
    nc_exl3_attach_dense(st, c);
    std::vector<NemoChonkTensorInfo> infos;
    for (const auto& kv : st.tensors()) infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    const NemoChonkSchemaReport rep = nemochonk_validate_schema(c, infos);
    std::vector<std::string> px;
    for (const auto& b : c.blocks) if (b.ffn == NemoChonkFfnKind::ShortcutMoe) px.push_back(nc_exl3_block_prefix(b.block_idx) + "ffn.");
    const size_t text_layers = px.size();
    if (rep.has_mtp) px.push_back("mtp.layers.0.ffn.");
    const NcExl3ExpertLayout y = nc_exl3_expert_layout(st, c, px);
    std::printf("blocks=%d gdp=%d dsa=%d moe=%zu mtp=%d tensors=%zu expert bits=%.1f/%.1f record=%zu B, all experts %.2f GiB\n",
                c.num_blocks(), c.num_gdp_layers, c.num_dsa_layers, text_layers, (int)rep.has_mtp, rep.required_tensors,
                y.bits1 / 2.0, y.bits2 / 2.0, y.total(), (double)y.total() * px.size() * c.num_experts / 1073741824.0);
    const int rows = argc > 3 ? std::atoi(argv[3]) : 0;
    for (int a = 4; a < argc; ++a) {
        const std::string n = argv[a];
        std::vector<uint16_t> v;
        size_t cols = 0, all = 0;
        if (n.rfind("e:", 0) == 0) {
            int b = 0, e = 0, p = 0;
            if (std::sscanf(n.c_str(), "e:%d:%d:w%d", &b, &e, &p) != 3) return 2;
            const int L = c.expert_latent_dim, I = c.expert_hidden_dim, K = p == 1 ? L : I, N = p == 1 ? I : L;
            nc_exl3_add_linear(st, n, nc_exl3_expert_base(nc_exl3_block_prefix(b) + "ffn.", e) + "w" + std::to_string(p), N, K);
        }
        const TensorView tv = st.get(n.rfind("e:", 0) == 0 ? n + ".weight" : n);
        if (tv.dtype != "BF16") throw std::runtime_error(n + " is not BF16");
        all = tv.nbytes / 2;
        cols = all / (size_t)tv.shape[0];
        v.resize(all);
        st.read_tensor(tv, v.data());
        const size_t keep = std::min<size_t>((size_t)rows, (size_t)tv.shape[0]) * cols;
        std::ofstream(std::string(argv[2]) + "/" + n, std::ios::binary).write(reinterpret_cast<const char*>(v.data()), (std::streamsize)keep * 2);
    }
    return 0;
}
