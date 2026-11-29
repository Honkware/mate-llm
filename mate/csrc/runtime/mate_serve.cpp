#include "scheduler.hpp"

// Scope http_server.hpp's internal JSON helpers separately from the shared
// mate::runtime::json namespace used by safetensors_mmap.hpp and tokenizer.hpp.
#define json http_json
#include "http_server.hpp"
#undef json

#include "arena.hpp"
#include "jinja.hpp"
#include "safetensors_mmap.hpp"
#include "tokenizer.hpp"
#include "wave1_runners.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace mate::runtime {

struct RuntimeHandle {
    std::string host = "127.0.0.1";
    uint16_t port = 8000;
    std::unique_ptr<StepBackend> backend;
    std::unique_ptr<BatchScheduler> scheduler;
    std::unique_ptr<EpollHttpServer> server;
};

}  // namespace mate::runtime

extern "C" {

struct MateRuntimeConfig {
    const char* model;
    const char* host;
    uint16_t port;
    int32_t max_batch;
    int32_t max_kv_pages;
    float batch_spec_threshold;
    int32_t batch_spec_min;
    int32_t use_mock_backend;
};

void* mate_runtime_create(const MateRuntimeConfig* cfg) {
    if (!cfg) {
        return nullptr;
    }
    auto handle = std::make_unique<mate::runtime::RuntimeHandle>();
    handle->host = (cfg->host && cfg->host[0] != '\0') ? cfg->host : "127.0.0.1";
    handle->port = cfg->port;

    const std::string model_path =
        (cfg->model && cfg->model[0] != '\0') ? cfg->model : "mate-mock";

    mate::runtime::SchedulerConfig scfg;
    scfg.max_batch_size = cfg->max_batch > 0 ? cfg->max_batch : 64;
    scfg.max_kv_pages = cfg->max_kv_pages > 0 ? cfg->max_kv_pages : 1024;
    scfg.batch_spec_threshold = cfg->batch_spec_threshold;
    scfg.batch_spec_min = cfg->batch_spec_min > 0 ? cfg->batch_spec_min : 1;

    if (cfg->use_mock_backend) {
        handle->backend = std::make_unique<mate::runtime::DeterministicMockBackend>(model_path);
    } else {
        try {
            mate::runtime::Wave1BackendOptions wopts;
            wopts.model_dir = model_path;
            wopts.max_kv_pages = scfg.max_kv_pages;
            wopts.page_size = scfg.page_size;
            handle->backend = std::make_unique<mate::runtime::Wave1Backend>(wopts);
        } catch (const std::exception& ex) {
            std::cerr << "error: failed to load Wave1 model from '" << model_path
                      << "': " << ex.what() << "\n";
            return nullptr;
        }
    }

    handle->scheduler = std::make_unique<mate::runtime::BatchScheduler>(scfg);
    handle->server = std::make_unique<mate::runtime::EpollHttpServer>(
        *handle->scheduler,
        *handle->backend
    );
    return handle.release();
}

int mate_runtime_start(void* raw_handle) {
    if (!raw_handle) return -1;
    auto* handle = static_cast<mate::runtime::RuntimeHandle*>(raw_handle);
    handle->scheduler->start_worker(*handle->backend);
    if (!handle->server->start(handle->host, handle->port)) {
        handle->scheduler->stop_worker();
        return -1;
    }
    return 0;
}

uint16_t mate_runtime_bound_port(void* raw_handle) {
    if (!raw_handle) return 0;
    auto* handle = static_cast<mate::runtime::RuntimeHandle*>(raw_handle);
    return handle->server->bound_port();
}

void mate_runtime_stop(void* raw_handle) {
    if (!raw_handle) return;
    auto* handle = static_cast<mate::runtime::RuntimeHandle*>(raw_handle);
    if (handle->server) {
        handle->server->stop();
    }
    if (handle->scheduler) {
        handle->scheduler->stop_worker();
    }
}

void mate_runtime_destroy(void* raw_handle) {
    if (!raw_handle) return;
    mate_runtime_stop(raw_handle);
    auto* handle = static_cast<mate::runtime::RuntimeHandle*>(raw_handle);
    delete handle;
}

int32_t mate_runtime_adaptive_draft_len(
    const float* probs,
    int32_t count,
    int32_t max_k,
    float threshold,
    int32_t min_k
) {
    if (!probs || count <= 0) return 0;
    std::vector<float> vec(probs, probs + count);
    return mate::runtime::adaptive_draft_len(vec, max_k, threshold, min_k);
}

}  // extern "C"

#ifndef MATE_RUNTIME_SHARED_LIB

namespace {

std::atomic<bool> g_shutdown_requested{false};

void handle_signal(int /*signum*/) {
    g_shutdown_requested.store(true);
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --model <name_or_path>       Model name or checkpoint directory\n"
        << "  --host <addr>                Bind address (default: 127.0.0.1)\n"
        << "  --port <port>                Bind port, 0 for ephemeral (default: 8000)\n"
        << "  --max-batch <n>              Max concurrent batch size (default: 64)\n"
        << "  --max-kv-pages <n>           Max KV cache pages (default: 1024)\n"
        << "  --batch-spec-threshold <f>   Confidence gate threshold, 0 disables (default: 0.0)\n"
        << "  --batch-spec-min <n>         Minimum drafted tokens before gating (default: 1)\n"
        << "  --mock-backend               Run deterministic mock backend for smoke tests\n"
        << "  -h, --help                   Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model = "mate-mock";
    std::string host = "127.0.0.1";
    uint16_t port = 8000;
    int32_t max_batch = 64;
    int32_t max_kv_pages = 1024;
    float batch_spec_threshold = 0.0f;
    int32_t batch_spec_min = 1;
    bool mock_backend = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "error: missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model") {
            model = need_val("--model");
        } else if (arg == "--host") {
            host = need_val("--host");
        } else if (arg == "--port") {
            port = static_cast<uint16_t>(std::atoi(need_val("--port")));
        } else if (arg == "--max-batch") {
            max_batch = std::atoi(need_val("--max-batch"));
        } else if (arg == "--max-kv-pages") {
            max_kv_pages = std::atoi(need_val("--max-kv-pages"));
        } else if (arg == "--batch-spec-threshold") {
            batch_spec_threshold = std::strtof(need_val("--batch-spec-threshold"), nullptr);
        } else if (arg == "--batch-spec-min") {
            batch_spec_min = std::atoi(need_val("--batch-spec-min"));
        } else if (arg == "--mock-backend") {
            mock_backend = true;
        } else {
            std::cerr << "error: unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    MateRuntimeConfig cfg{};
    cfg.model = model.c_str();
    cfg.host = host.c_str();
    cfg.port = port;
    cfg.max_batch = max_batch;
    cfg.max_kv_pages = max_kv_pages;
    cfg.batch_spec_threshold = batch_spec_threshold;
    cfg.batch_spec_min = batch_spec_min;
    cfg.use_mock_backend = mock_backend ? 1 : 0;

    void* handle = mate_runtime_create(&cfg);
    if (!handle) {
        std::cerr << "error: failed to initialize mate runtime\n";
        return 1;
    }
    if (mate_runtime_start(handle) != 0) {
        std::cerr << "error: failed to bind " << host << ":" << port << "\n";
        mate_runtime_destroy(handle);
        return 1;
    }

    const uint16_t actual_port = mate_runtime_bound_port(handle);
    std::cout << "mate-serve listening on http://" << host << ":" << actual_port
              << " (model=" << model << ")\n"
              << std::flush;

    while (!g_shutdown_requested.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    mate_runtime_destroy(handle);
    return 0;
}

#endif  // MATE_RUNTIME_SHARED_LIB
