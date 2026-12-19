static bool a2_hex_sha(const std::string &s) {
    return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

static bool a2_supported_byte_order() {
    const uint32_t one = 1;
    return *reinterpret_cast<const uint8_t *>(&one) == 1;
}

static uint32_t a2_bucket_count(const a2_entry_ref &ref) {
    return ref.has_bucket ? ref.gpu_neurons : 0;
}

static bool a2_load_entry_profile(int layers) {
    const char *model = std::getenv("TRUSTINFER_A2_MODEL_SHA256");
    const char *adapter = std::getenv("TRUSTINFER_A2_ADAPTER_SHA256");
    if (!a2_supported_byte_order() || !model || !adapter || !a2_hex_sha(model) ||
        !a2_hex_sha(adapter)) {
        return false;
    }
    std::ifstream input(trustinfer_a2_baseline_path(), std::ios::binary);
    const std::string header[] = {"TRUSTINFER_A2_ENTRIES_V5", std::string("model_sha256 ") + model,
                                  std::string("adapter_sha256 ") + adapter,
                                  "layers " + std::to_string(layers)};
    std::string line;
    for (const auto &field : header) {
        if (!std::getline(input, line) || line != field) {
            return false;
        }
    }
    for (int layer = 0; layer < layers; ++layer) {
        uint32_t geometry[3] = {};
        if (!input.read(reinterpret_cast<char *>(geometry), sizeof(geometry)) || geometry[0] == 0 ||
            geometry[0] > a2_max_width || geometry[1] > geometry[0] || geometry[2] > 1 ||
            (!geometry[2] && geometry[1] != 0 && geometry[1] != geometry[0])) {
            return false;
        }
        a2_entry_ref row{};
        row.neurons = geometry[0];
        row.gpu_neurons = geometry[1];
        row.has_bucket = geometry[2] == 1;
        row.idx_bits.resize((row.neurons + 7u) / 8u);
        row.bucket.resize(a2_bucket_count(row));
        if (!input.read(reinterpret_cast<char *>(row.idx_bits.data()), row.idx_bits.size()) ||
            (!row.bucket.empty() && !input.read(reinterpret_cast<char *>(row.bucket.data()),
                                                row.bucket.size() * sizeof(int32_t)))) {
            return false;
        }
        const uint32_t nidx = row.neurons;
        const uint32_t nbucket = a2_bucket_count(row);
        const uint32_t kidx = a2_sample_count(nidx, a2_verify_bp);
        const uint32_t kbucket = a2_sample_count(nbucket, a2_verify_bp);
        a2_eligible_entries += nidx + nbucket;
        a2_planned_entries += kidx + kbucket;
        if (layer != 0) {
            a2_plan_counts += ',';
        }
        a2_plan_counts += std::to_string(nidx) + ':' + std::to_string(nbucket) + ':' +
                          std::to_string(kidx) + ':' + std::to_string(kbucket);
        a2_refs.push_back(std::move(row));
    }
    return input.peek() == std::char_traits<char>::eof() && input.eof() && !input.bad();
}

static bool a2_write_entry_baseline(int layer, int layers, const int32_t *flags,
                                    const int32_t *ids, int64_t neurons, int64_t gpu) {
    const char *model = std::getenv("TRUSTINFER_A2_MODEL_SHA256");
    const char *adapter = std::getenv("TRUSTINFER_A2_ADAPTER_SHA256");
    if (!a2_supported_byte_order() || !model || !adapter || !a2_hex_sha(model) ||
        !a2_hex_sha(adapter) || neurons <= 0 || neurons > a2_max_width) {
        return false;
    }
    std::ofstream out(trustinfer_a2_baseline_path(),
                      std::ios::binary | (layer == 0 ? std::ios::trunc : std::ios::app));
    if (!out) {
        return false;
    }
    if (layer == 0) {
        out << "TRUSTINFER_A2_ENTRIES_V5\nmodel_sha256 " << model << "\nadapter_sha256 " << adapter
            << "\nlayers " << layers << '\n';
    }
    const uint32_t geometry[] = {static_cast<uint32_t>(neurons), static_cast<uint32_t>(gpu),
                                 ids != nullptr ? 1u : 0u};
    out.write(reinterpret_cast<const char *>(geometry), sizeof(geometry));
    std::vector<uint8_t> bits((static_cast<uint32_t>(neurons) + 7u) / 8u, 0);
    for (int64_t i = 0; i < neurons; ++i) {
        bits[i / 8] |= static_cast<uint8_t>(flags[i] << (i % 8));
    }
    out.write(reinterpret_cast<const char *>(bits.data()), bits.size());
    if (ids != nullptr && gpu != 0) {
        out.write(reinterpret_cast<const char *>(ids), gpu * sizeof(int32_t));
    }
    out.close();
    if (!out) {
        return false;
    }
    std::fprintf(stderr, "[TrustInfer][A2-entry-enroll] layer=%d/%d\n", layer + 1, layers);
    return true;
}

static bool a2_input_guard(const int32_t *flags, size_t flag_count, const int32_t *ids,
                           size_t id_count, int64_t width, int64_t &gpu,
                           bool calibrating) {
    const auto start = std::chrono::steady_clock::now();
    const bool valid = trustinfer_a2_validate_gpu_split(flags, flag_count, ids, id_count, width,
                                                        &gpu, calibrating);
    a2_structure_ns += a2_ns(start);
    ++a2_structure_layers;
    return valid;
}

static int a2_guard_only(int layer, const int32_t *flags, size_t flag_count, const int32_t *ids,
                         size_t id_count, int64_t width, int layers) {
    if (layer == 0) {
        a2_structure_ns = 0;
        a2_structure_layers = 0;
        a2_checked_count = a2_detected_count = a2_timed_count = 0;
        a2_verify_total_us = 0;
        a2_compare_ns = 0;
    }
    int64_t gpu = 0;
    const bool valid = a2_input_guard(flags, flag_count, ids, id_count, width, gpu, false);
    if (!valid || layer + 1 == layers) {
        joint_a2_guard_ok = valid;
    }
    if (!valid) {
        trustinfer::reject_load("A2", "Invalid neuron mapping", "layer=%d", layer);
    }
    return 0;
}

template <typename Predicate>
static bool a2_compare_sample(uint32_t count, uint32_t sampled, uint32_t seed, Predicate matches) {
    if (sampled == 0) {
        return true;
    }
    if (sampled == count) {
        for (uint32_t i = 0; i < count; ++i) {
            ++a2_checked_entries;
            if (!matches(i)) {
                return false;
            }
        }
        return true;
    }
    a2_entry_rng rng(seed);
    a2_entry_sample.reset(count);
    for (uint32_t i = 0; i < sampled; ++i) {
        ++a2_checked_entries;
        if (!matches(a2_entry_sample.draw(i, count, rng))) {
            return false;
        }
    }
    return true;
}

static int a2_verify_entries(int layer, const int32_t *flags, size_t flag_count,
                             const int32_t *ids, size_t id_count, int64_t expected_neurons,
                             int layers, bool calibrating) {
    const auto start = std::chrono::steady_clock::now();
    const auto finish = [&](const char *status, bool detection) {
        if (!calibrating) {
            ++a2_checked_count;
            ++a2_timed_count;
            a2_detected_count += detection;
            a2_verify_ns += a2_ns(start);
            a2_verify_total_us = a2_verify_ns / 1000;
        }
        if (status || (!calibrating && layer + 1 == layers)) {
            a2_entry_log(status ? status : "no_hit", layers, layer);
        }
    };
    const auto reject = [&](const char *status, const char *reason) -> int {
        finish(status, false);
        if (calibrating) {
            return 1;
        }
        trustinfer::reject_load("A2", reason, "layer=%d", layer);
    };
    if (layer < 0 || layer >= layers || (layer == 0 && !a2_begin(layers, calibrating))) {
        return reject("config", "Invalid mapping configuration");
    }
    if (!calibrating && ((layer == 0 && !a2_load_entry_profile(layers)) ||
                         a2_refs.size() != static_cast<size_t>(layers))) {
        return reject("profile", "Invalid mapping reference");
    }
    int64_t gpu = 0;
    if (!a2_input_guard(flags, flag_count, ids, id_count, expected_neurons, gpu, calibrating)) {
        return reject("input_guard", "Invalid neuron mapping");
    }
    if (calibrating) {
        return a2_write_entry_baseline(layer, layers, flags, ids, expected_neurons, gpu)
                   ? 0
                   : reject("profile", "Mapping enrollment failed");
    }
    const auto &ref = a2_refs[layer];
    if (ref.neurons != expected_neurons || ref.gpu_neurons != gpu ||
        ref.has_bucket != (ids != nullptr)) {
        return reject("reference_shape", "Neuron mapping shape mismatch");
    }
    const uint32_t nidx = ref.neurons;
    const uint32_t nbucket = a2_bucket_count(ref);
    const uint32_t kidx = a2_sample_count(nidx, a2_verify_bp);
    const uint32_t kbucket = a2_sample_count(nbucket, a2_verify_bp);
    if (kidx != 0 || kbucket != 0) {
        ++a2_sampled_layers;
        const uint32_t rnd = a2_verify_seed ^ (0x9e3779b9u * static_cast<uint32_t>(1 + layer));
        uint32_t index = 0;
        const auto compare_start = std::chrono::steady_clock::now();
        const bool idx_ok = a2_compare_sample(nidx, kidx, rnd ^ 0x25d3c1e9u, [&](uint32_t i) {
            index = i;
            return flags[i] == ((ref.idx_bits[i / 8] >> (i % 8)) & 1);
        });
        const bool bucket_ok =
            idx_ok && a2_compare_sample(nbucket, kbucket, rnd ^ 0xd3a2646cu, [&](uint32_t i) {
                index = i;
                return ids[i] == ref.bucket[i];
            });
        a2_compare_ns += a2_ns(compare_start);
        if (!idx_ok || !bucket_ok) {
            finish("entry", true);
            trustinfer::reject_load("A2", "Neuron mapping mismatch", "layer=%d table=%s index=%u",
                                    layer, idx_ok ? "gpu_ids" : "ownership", index);
        }
    }
    finish(nullptr, false);
    return 0;
}
