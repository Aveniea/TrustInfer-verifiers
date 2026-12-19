// Check FFN weights in the loader before splitting them across devices.
#include "a1_sample.h"
#include "../../common/alert.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>

namespace a1_entry {
typedef std::chrono::steady_clock clock;

static long long ns(clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t).count();
}

struct record {
    std::string name;
    uint64_t columns, rows, offset, bytes;
};

// Each reference label occupies a single field in the index.
static bool valid_label(const std::string &name) {
    return !name.empty() && std::none_of(name.begin(), name.end(), [](unsigned char c) {
               return std::isspace(c) || std::iscntrl(c);
           });
}

struct state {
    bool begun = false, calibrate = false, enabled = false, full = false;
    uint32_t layers = 0, k = 0, seed = 0, called = 0;
    uint64_t eligible = 0, planned = 0, checked = 0, next_offset = 0;
    long long compare_ns = 0, verify_ns = 0, reference_ns = 0;
    std::string dir, model_id;
    std::vector<record> records;
    void *mapping = MAP_FAILED;
    size_t mapped_bytes = 0;
    FILE *output = nullptr;
    FILE *index = nullptr;

    ~state() {
        if (mapping != MAP_FAILED)
            munmap(mapping, mapped_bytes);
        if (output)
            std::fclose(output);
        if (index)
            std::fclose(index);
    }
};

static state st;

static bool on(const char *name) {
    const char *p = std::getenv(name);
    return p && std::strcmp(p, "1") == 0;
}

static std::string required(const char *name) {
    const char *p = std::getenv(name);
    if (!p || !*p)
        throw std::runtime_error(std::string("missing ") + name);
    return p;
}

static uint32_t count(uint64_t n) {
    return st.full ? static_cast<uint32_t>(n) : std::min<uint64_t>(st.k, n);
}

static const char *joint_status = nullptr;
static uint32_t joint_layer = 0;

static void emit(const char *status, uint32_t layer) {
    joint_status = status;
    joint_layer = layer;
}

static void emit_now(const char *status, uint32_t layer) {
    std::fprintf(
        stderr,
        "[A1-entry-load] status=%s layers=%u last_layer=%u layers_checked=%u "
        "sample_k=%u full=%u seed=%u eligible_entries=%llu planned_entries=%llu "
        "checked_entries=%llu "
        "compare_ns=%lld reference_ns=%lld verify_ns=%lld\n",
        status, st.layers, layer, st.called, st.k, unsigned(st.full), st.seed,
        (unsigned long long)st.eligible, (unsigned long long)st.planned,
        (unsigned long long)st.checked, st.compare_ns, st.reference_ns, st.verify_ns);
}

static void begin() {
    st.begun = true;
    st.layers = number(std::getenv("TRUSTINFER_A1_LAYERS"));
    st.k = number(std::getenv("TRUSTINFER_A1_SAMPLE_K"));
    st.seed = number(std::getenv("TRUSTINFER_A1_VERIFY_SEED"));
    st.full = on("TRUSTINFER_A1_FULL");
    st.calibrate = on("TRUSTINFER_A1_CALIBRATE");
    st.enabled = on("TRUSTINFER_A1_DETECT");
    if (!st.layers || st.layers > 1024 || (st.full && st.k))
        throw std::runtime_error("invalid A1 configuration");
    if (st.calibrate && st.enabled)
        throw std::runtime_error("A1 enrollment and verification are mutually exclusive");
    if (!st.enabled && !st.calibrate)
        return;
    st.dir = required("TRUSTINFER_A1_PROFILE_DIR");
    st.model_id = required("TRUSTINFER_A1_MODEL_SHA256");
    if (st.model_id.size() != 64 ||
        st.model_id.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid A1 model identity");
    if (st.calibrate) {
        const int data_fd =
            open((st.dir + "/weights.bin").c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (data_fd < 0)
            throw std::runtime_error("cannot create A1 reference weights");
        st.output = fdopen(data_fd, "wb");
        if (!st.output) {
            close(data_fd);
            throw std::runtime_error("cannot stream A1 reference weights");
        }
        const int index_fd =
            open((st.dir + "/index.txt").c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (index_fd < 0)
            throw std::runtime_error("cannot create A1 reference index");
        st.index = fdopen(index_fd, "w");
        if (!st.index) {
            close(index_fd);
            throw std::runtime_error("cannot stream A1 reference index");
        }
        if (std::fprintf(st.index, "A1_ENTRIES_F16_V1 %s %u\n", st.model_id.c_str(), st.layers) < 0)
            throw std::runtime_error("A1 index write failed");
        return;
    }
    const auto start = clock::now();
    std::ifstream idx(st.dir + "/index.txt");
    std::string magic, id, extra;
    uint32_t layers = 0;
    if (!(idx >> magic >> id >> layers) || magic != "A1_ENTRIES_F16_V1" || id != st.model_id ||
        layers != st.layers)
        throw std::runtime_error("A1 reference identity/header mismatch");
    uint64_t offset = 0;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        record r;
        if (!(idx >> r.name >> r.columns >> r.rows >> r.offset >> r.bytes) ||
            !valid_label(r.name) || !r.columns || r.columns > UINT32_MAX ||
            !r.rows || r.rows > UINT32_MAX || r.columns * r.rows > UINT32_MAX ||
            r.bytes != r.columns * r.rows * sizeof(uint16_t) || r.offset != offset)
            throw std::runtime_error("invalid A1 reference tensor record");
        offset += r.bytes;
        st.eligible += r.bytes / sizeof(uint16_t);
        st.planned += count(r.bytes / sizeof(uint16_t));
        st.records.push_back(r);
    }
    if (idx >> extra || idx.bad() || !offset || offset > SIZE_MAX)
        throw std::runtime_error("invalid A1 reference length");
    const int fd = open((st.dir + "/weights.bin").c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0)
        throw std::runtime_error("cannot open A1 reference weights");
    struct stat info;
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || (info.st_mode & 0222) ||
        uint64_t(info.st_size) != offset) {
        close(fd);
        throw std::runtime_error("A1 reference must be read-only and have its enrolled size");
    }
    st.mapped_bytes = static_cast<size_t>(offset);
    st.mapping = mmap(nullptr, st.mapped_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (st.mapping == MAP_FAILED)
        throw std::runtime_error("A1 reference mapping failed");
    st.reference_ns += ns(start);
}
}

// Pass contiguous FP16 bit patterns in the same order used for enrollment.
void trustinfer_a1_check_weight(uint32_t layer, const uint16_t *bits, size_t elements,
                                uint32_t columns, uint32_t rows, const char *label = nullptr) {
    using namespace a1_entry;
    const auto started = a1_entry::clock::now();
    try {
        if (!st.begun)
            begin();
        if (layer >= st.layers || layer != st.called)
            throw std::runtime_error("Unexpected A1 layer index");
        if (!bits || !columns || !rows || elements > UINT32_MAX ||
            elements > SIZE_MAX / sizeof(uint16_t) || elements != uint64_t(columns) * rows)
            throw std::runtime_error("Invalid A1 FP16 matrix dimensions or element count");
        const std::string name = label ? label : "layer-" + std::to_string(layer);
        if (!valid_label(name))
            throw std::runtime_error("Invalid A1 matrix label");
        const size_t bytes = elements * sizeof(uint16_t);
        ++st.called;
        if (st.calibrate) {
            if (std::fwrite(bits, 1, bytes, st.output) != bytes ||
                std::fprintf(st.index, "%s %u %u %llu %llu\n", name.c_str(), columns, rows,
                             (unsigned long long)st.next_offset, (unsigned long long)bytes) < 0)
                throw std::runtime_error("A1 reference write failed");
            st.next_offset += bytes;
            std::fprintf(stderr, "[A1-enroll] layer=%u/%u name=%s elements=%llu bytes_saved=%llu\n",
                         layer + 1, st.layers, name.c_str(), (unsigned long long)elements,
                         (unsigned long long)st.next_offset);
            if (st.called == st.layers) {
                const int data_status = std::fclose(st.output);
                st.output = nullptr;
                const int index_status = std::fclose(st.index);
                st.index = nullptr;
                if (data_status || index_status)
                    throw std::runtime_error("A1 reference close failed");
            }
            return;
        }
        if (!st.enabled) {
            st.eligible += elements;
            if (st.called == st.layers)
                emit("off", layer);
            return;
        }
        const auto &r = st.records.at(layer);
        if (name != r.name)
            throw std::runtime_error("A1 matrix label differs from enrolled reference");
        if (bytes != r.bytes || columns != r.columns || rows != r.rows)
            throw std::runtime_error("A1 tensor shape differs from enrolled reference");
        const uint16_t *reference =
            reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(st.mapping) + r.offset);
        const uint32_t k = count(elements);
        uint32_t index = 0;
        const auto comparison = a1_entry::clock::now();
        const bool matched = compare(
            static_cast<uint32_t>(elements), k, st.seed ^ (0x9e3779b9u * (layer + 1)) ^ 0xA137E901u,
            st.checked, [&](uint32_t at) {
                index = at;
                return bits[at] == reference[at];
            });
        st.compare_ns += ns(comparison);
        st.verify_ns += ns(started);
        if (!matched) {
            emit("entry", layer);
            char display_name[128];
            const char *field = trustinfer_label(name.c_str(), display_name, sizeof(display_name));
            trustinfer::reject_load("A1", "Model weight mismatch", "layer=%u tensor=%s index=%u",
                                    layer, field, index);
        }
        if (st.called == st.layers)
            emit("no_hit", layer);
    } catch (const trustinfer::load_rejected &) {
        throw;
    } catch (const std::exception &e) {
        trustinfer::reject_load("A1", "Weight verification failed", "layer=%u reason=%s", layer,
                                e.what());
    }
}
