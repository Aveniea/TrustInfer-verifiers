static constexpr uint32_t a2_bp_max = 10000;
static constexpr uint32_t a2_max_width = 1u << 22;

struct a2_entry_ref {
    uint32_t neurons;
    uint32_t gpu_neurons;
    bool has_bucket;
    std::vector<uint8_t> idx_bits;
    std::vector<int32_t> bucket;
};

// Generate reproducible index draws with a noncryptographic generator.
struct a2_entry_rng {
    uint64_t state;

    explicit a2_entry_rng(uint64_t seed) : state(seed) {}

    uint32_t next() {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    }
};

// Draw distinct indices by shuffling only the requested prefix.
// Epoch stamps let consecutive tables reuse the same storage.
struct a2_index_sample {
    std::vector<uint32_t> cells, stamps;
    uint32_t epoch = 0;

    void reset(uint32_t size) {
        if (cells.size() < size) {
            cells.resize(size);
            stamps.resize(size);
        }
        if (++epoch == 0) {
            std::fill(stamps.begin(), stamps.end(), 0);
            epoch = 1;
        }
    }

    uint32_t value(uint32_t i) const {
        return stamps[i] == epoch ? cells[i] : i;
    }

    uint32_t draw(uint32_t i, uint32_t size, a2_entry_rng &rng) {
        const uint32_t range = size - i;
        const uint32_t threshold = (uint32_t(0) - range) % range;
        uint32_t r;
        do {
            r = rng.next();
        } while (r < threshold);
        const uint32_t j = i + r % range;
        const uint32_t picked = value(j);
        cells[j] = value(i);
        stamps[j] = epoch;
        return picked;
    }
};

static std::vector<a2_entry_ref> a2_refs;
static a2_index_sample a2_entry_sample;
static int a2_checked_count = 0;
static int a2_detected_count = 0;
static int a2_timed_count = 0;
static long long a2_verify_total_us = 0;
static long long a2_structure_ns = 0;
static long long a2_compare_ns = 0;
static long long a2_verify_ns = 0;
static long long a2_eligible_entries = 0;
static long long a2_planned_entries = 0;
static long long a2_checked_entries = 0;
static int a2_structure_layers = 0;
static int a2_sampled_layers = 0;
static uint32_t a2_verify_seed = 0;
static uint32_t a2_verify_bp = a2_bp_max;
static std::string a2_plan_counts;

static const char *trustinfer_a2_baseline_path() {
    const char *value = std::getenv("TRUSTINFER_A2_BASELINE");
    return value != nullptr && value[0] ? value : "";
}

static long long a2_ns(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                start)
        .count();
}

static uint32_t a2_sample_count(uint32_t entries, uint32_t bp) {
    return static_cast<uint32_t>((static_cast<uint64_t>(entries) * bp + a2_bp_max - 1) / a2_bp_max);
}

static bool a2_begin(int layers, bool calibrating) {
    a2_refs.clear();
    a2_eligible_entries = a2_planned_entries = a2_checked_entries = 0;
    a2_structure_layers = a2_sampled_layers = 0;
    a2_checked_count = a2_detected_count = a2_timed_count = 0;
    a2_verify_total_us = 0;
    a2_structure_ns = a2_compare_ns = a2_verify_ns = 0;
    a2_verify_seed = 0;
    a2_verify_bp = a2_bp_max;
    a2_plan_counts.clear();
    const char *bp = std::getenv("TRUSTINFER_A2_VERIFY_BP");
    const char *seed = std::getenv("TRUSTINFER_A2_VERIFY_SEED");
    return layers > 0 &&
           (calibrating || ((bp == nullptr || a2_sampling::parse_u32(bp, a2_verify_bp)) &&
                            a2_verify_bp <= a2_bp_max &&
                            (seed == nullptr || a2_sampling::parse_u32(seed, a2_verify_seed))));
}

static const char *joint_a2_status = nullptr;
static int joint_a2_layers = 0, joint_a2_layer = 0;
static bool joint_a2_guard_ok = false;

static void a2_entry_log(const char *status, int layers, int layer) {
    joint_a2_status = status;
    joint_a2_layers = layers;
    joint_a2_layer = layer;
}

static void a2_entry_log_now(const char *status, int layers, int layer) {
    std::fprintf(
        stderr,
        "[TrustInfer][A2-entry-load] status=%s layers=%d last_layer=%d structure_checked=%d "
        "sampled_layers=%d eligible_entries=%lld planned_entries=%lld checked_entries=%lld "
        "verify_bp=%u seed=%u structure_ns=%lld compare_ns=%lld verify_ns=%lld plan=%s\n",
        status, layers, layer, a2_structure_layers, a2_sampled_layers, a2_eligible_entries,
        a2_planned_entries, a2_checked_entries, static_cast<unsigned>(a2_verify_bp),
        static_cast<unsigned>(a2_verify_seed), a2_structure_ns, a2_compare_ns, a2_verify_ns,
        a2_plan_counts.empty() ? "-" : a2_plan_counts.c_str());
}
