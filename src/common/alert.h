#pragma once

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

// Use the same warning format on the host and device.
#define TRUSTINFER_WARNING(checker, reason) \
    "[TrustInfer][WARN][" checker "] CONTINUE_INFERENCE | " reason " | "

// Replace unsafe characters so the tensor name fits in a single log field.
static inline const char *trustinfer_label(const char *name, char *out, size_t capacity) {
    if (!name || !*name || capacity < 2)
        return "unknown";

    size_t i = 0;
    for (; i < capacity - 1 && name[i]; ++i) {
        const char c = name[i];
        const int allowed = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        out[i] = allowed ? c : '_';
    }
    out[i] = '\0';
    return out;
}

static inline void trustinfer_warn(const char *checker, const char *reason, const char *format, ...) {
    char details[512] = {0};
    va_list args;
    va_start(args, format);
    vsnprintf(details, sizeof(details), format, args);
    va_end(args);
    fprintf(stderr, TRUSTINFER_WARNING("%s", "%s") "%s\n", checker, reason, details);
}

#ifdef __cplusplus
#include <stdexcept>

namespace trustinfer {

// Catch at the loader boundary and discard the partially loaded model.
class load_rejected : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

[[noreturn]] inline void reject_load(const char *checker, const char *reason, const char *format,
                                     ...) {
    char details[512] = {};
    va_list args;
    va_start(args, format);
    vsnprintf(details, sizeof(details), format, args);
    va_end(args);

    char message[768];
    snprintf(message, sizeof(message), "[TrustInfer][ERROR][%s] STOP_LOAD | %s | %s", checker,
             reason, details);
    fprintf(stderr, "%s\n", message);
    throw load_rejected(message);
}

} // namespace trustinfer
#endif
