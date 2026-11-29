#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mate::runtime {

enum class RequestStatus : uint8_t {
    Queued = 0,
    Prefill = 1,
    Decode = 2,
    Finished = 3,
    Cancelled = 4,
    Failed = 5,
};

struct RequestState {
    uint64_t req_id = 0;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> generated_tokens;
    int32_t max_tokens = 128;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    std::vector<int32_t> kv_pages;
    RequestStatus status = RequestStatus::Queued;
    bool stream = false;
    int64_t created_ms = 0;
    int32_t eos_token_id = 2;
    std::string finish_reason;
    std::function<void(int32_t token_id, bool is_final, const std::string& finish_reason)> on_token;
};

inline int64_t steady_now_ms() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

inline int64_t wall_now_s() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::seconds>(now).count();
}

// Confidence-gated adaptive speculative draft length.
// Stops drafting after the first step at or past batch_spec_min whose top-1
// draft probability falls below batch_spec_threshold. Threshold <= 0 disables gating.
inline int32_t adaptive_draft_len(
    const std::vector<float>& draft_probs,
    int32_t max_k,
    float batch_spec_threshold,
    int32_t batch_spec_min
) {
    if (max_k <= 0 || draft_probs.empty()) {
        return 0;
    }
    const int32_t limit = std::min<int32_t>(max_k, static_cast<int32_t>(draft_probs.size()));
    if (batch_spec_threshold <= 0.0f) {
        return limit;
    }
    const int32_t min_k = std::max<int32_t>(1, std::min<int32_t>(batch_spec_min, limit));
    for (int32_t i = 0; i < limit; ++i) {
        const int32_t drafted = i + 1;
        if (drafted >= min_k && draft_probs[static_cast<size_t>(i)] < batch_spec_threshold) {
            return drafted;
        }
    }
    return limit;
}

struct BatchStep {
    std::vector<uint64_t> prefill_ids;
    std::vector<uint64_t> decode_ids;
    std::vector<std::shared_ptr<RequestState>> prefill_reqs;
    std::vector<std::shared_ptr<RequestState>> decode_reqs;
    int32_t draft_k = 1;

    bool empty() const { return prefill_ids.empty() && decode_ids.empty(); }
    size_t size() const { return prefill_ids.size() + decode_ids.size(); }
};

struct StepTokenResult {
    uint64_t req_id = 0;
    std::vector<int32_t> tokens;
    bool hit_eos = false;
    std::vector<float> draft_probs;
};

class StepBackend {
public:
    virtual ~StepBackend() = default;
    virtual std::string model_name() const = 0;
    virtual int32_t eos_token_id() const { return 2; }
    virtual std::vector<int32_t> tokenize(const std::string& text) const = 0;
    virtual std::string detokenize(int32_t token_id) const = 0;
    virtual std::vector<StepTokenResult> run_step(const BatchStep& step) = 0;
};

// Deterministic zero-dependency mock backend for unit tests and HTTP smoke tests.
class DeterministicMockBackend final : public StepBackend {
public:
    explicit DeterministicMockBackend(std::string model = "mate-mock")
        : model_(std::move(model)) {
        vocab_ = {
            "<pad>",
            "<bos>",
            "<eos>",
            "Hello",
            " from",
            " mate",
            "-serve",
            " C++20",
            " runtime",
            ".",
        };
    }

    std::string model_name() const override { return model_; }
    int32_t eos_token_id() const override { return 2; }

    std::vector<int32_t> tokenize(const std::string& text) const override {
        std::vector<int32_t> ids;
        ids.push_back(1);
        std::istringstream iss(text);
        std::string word;
        while (iss >> word) {
            uint32_t h = 2166136261u;
            for (unsigned char c : word) {
                h ^= static_cast<uint32_t>(c);
                h *= 16777619u;
            }
            ids.push_back(static_cast<int32_t>(100 + (h % 30000u)));
        }
        if (ids.size() == 1) {
            ids.push_back(100);
        }
        return ids;
    }

    std::string detokenize(int32_t token_id) const override {
        if (token_id >= 0 && static_cast<size_t>(token_id) < vocab_.size()) {
            if (token_id <= 2) {
                return "";
            }
            return vocab_[static_cast<size_t>(token_id)];
        }
        return " tok" + std::to_string(token_id);
    }

    std::vector<StepTokenResult> run_step(const BatchStep& step) override {
        std::vector<StepTokenResult> out;
        out.reserve(step.size());

        auto emit_for = [&](const std::shared_ptr<RequestState>& req) {
            StepTokenResult res;
            res.req_id = req->req_id;
            const size_t emitted = req->generated_tokens.size();
            const size_t script_len = vocab_.size() - 3;
            if (emitted < script_len) {
                res.tokens.push_back(static_cast<int32_t>(3 + emitted));
                if (emitted + 1 == script_len) {
                    res.hit_eos = true;
                }
            } else {
                res.tokens.push_back(eos_token_id());
                res.hit_eos = true;
            }
            res.draft_probs = {0.92f, 0.85f, 0.78f, 0.65f, 0.55f};
            out.push_back(std::move(res));
        };

        for (const auto& req : step.prefill_reqs) {
            emit_for(req);
        }
        for (const auto& req : step.decode_reqs) {
            emit_for(req);
        }
        return out;
    }

private:
    std::string model_;
    std::vector<std::string> vocab_;
};

struct SchedulerConfig {
    int32_t max_batch_size = 64;
    int32_t max_kv_pages = 1024;
    int32_t page_size = 32;
    int32_t max_spec_k = 5;
    float batch_spec_threshold = 0.0f;
    int32_t batch_spec_min = 1;
};

class BatchScheduler {
public:
    explicit BatchScheduler(SchedulerConfig cfg = {}) : cfg_(cfg) {
        if (cfg_.max_batch_size < 1) cfg_.max_batch_size = 1;
        if (cfg_.max_kv_pages < 1) cfg_.max_kv_pages = 1;
        if (cfg_.page_size < 1) cfg_.page_size = 32;
        if (cfg_.max_spec_k < 1) cfg_.max_spec_k = 1;
        free_pages_.reserve(static_cast<size_t>(cfg_.max_kv_pages));
        for (int32_t p = cfg_.max_kv_pages - 1; p >= 0; --p) {
            free_pages_.push_back(p);
        }
        last_draft_k_ = cfg_.max_spec_k;
    }

    ~BatchScheduler() { stop_worker(); }

    BatchScheduler(const BatchScheduler&) = delete;
    BatchScheduler& operator=(const BatchScheduler&) = delete;

    const SchedulerConfig& config() const { return cfg_; }

    uint64_t enqueue(RequestState req) {
        std::lock_guard<std::mutex> lock(mu_);
        if (req.req_id == 0) {
            req.req_id = next_req_id_++;
        }
        if (req.created_ms == 0) {
            req.created_ms = steady_now_ms();
        }
        if (req.max_tokens < 1) {
            req.max_tokens = 1;
        }
        req.status = RequestStatus::Queued;
        req.kv_pages.clear();
        auto ptr = std::make_shared<RequestState>(std::move(req));
        const uint64_t id = ptr->req_id;
        requests_[id] = ptr;
        queue_.push_back(id);
        cv_.notify_one();
        return id;
    }

    bool cancel(uint64_t req_id) {
        std::function<void(int32_t, bool, const std::string&)> cb;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = requests_.find(req_id);
            if (it == requests_.end()) {
                return false;
            }
            auto& req = it->second;
            if (req->status == RequestStatus::Finished ||
                req->status == RequestStatus::Cancelled ||
                req->status == RequestStatus::Failed) {
                return false;
            }
            req->status = RequestStatus::Cancelled;
            req->finish_reason = "cancelled";
            release_pages_locked(*req);
            remove_id(queue_, req_id);
            remove_id(active_, req_id);
            cb = req->on_token;
            done_cv_.notify_all();
        }
        if (cb) {
            cb(0, true, "cancelled");
        }
        return true;
    }

    BatchStep build_batch_step() {
        std::lock_guard<std::mutex> lock(mu_);
        return build_batch_step_locked();
    }

    size_t step_once(StepBackend& backend) {
        BatchStep step;
        {
            std::lock_guard<std::mutex> lock(mu_);
            step = build_batch_step_locked();
        }
        if (step.empty()) {
            return 0;
        }

        std::vector<StepTokenResult> results = backend.run_step(step);

        struct PendingCallback {
            std::function<void(int32_t, bool, const std::string&)> fn;
            std::vector<int32_t> tokens;
            bool is_final = false;
            std::string finish_reason;
        };
        std::vector<PendingCallback> callbacks;
        callbacks.reserve(results.size());

        {
            std::lock_guard<std::mutex> lock(mu_);
            for (const auto& res : results) {
                auto it = requests_.find(res.req_id);
                if (it == requests_.end()) {
                    continue;
                }
                auto& req = it->second;
                if (req->status == RequestStatus::Cancelled ||
                    req->status == RequestStatus::Finished ||
                    req->status == RequestStatus::Failed) {
                    continue;
                }

                if (!res.draft_probs.empty()) {
                    last_draft_k_ = std::max<int32_t>(
                        1,
                        adaptive_draft_len(
                            res.draft_probs,
                            cfg_.max_spec_k,
                            cfg_.batch_spec_threshold,
                            cfg_.batch_spec_min
                        )
                    );
                }

                if (req->status == RequestStatus::Prefill) {
                    req->status = RequestStatus::Decode;
                }

                PendingCallback pcb;
                pcb.fn = req->on_token;

                bool finished = false;
                std::string reason;
                for (int32_t tok : res.tokens) {
                    if (tok == req->eos_token_id) {
                        finished = true;
                        reason = "stop";
                        break;
                    }
                    req->generated_tokens.push_back(tok);
                    pcb.tokens.push_back(tok);
                    if (static_cast<int32_t>(req->generated_tokens.size()) >= req->max_tokens) {
                        finished = true;
                        reason = "length";
                        break;
                    }
                }
                if (!finished && res.hit_eos) {
                    finished = true;
                    reason = "stop";
                }

                if (finished) {
                    req->status = RequestStatus::Finished;
                    req->finish_reason = reason;
                    release_pages_locked(*req);
                    remove_id(active_, req->req_id);
                    pcb.is_final = true;
                    pcb.finish_reason = reason;
                    done_cv_.notify_all();
                }

                if (pcb.fn && (!pcb.tokens.empty() || pcb.is_final)) {
                    callbacks.push_back(std::move(pcb));
                }
            }
        }

        // Fire token callbacks outside the scheduler lock to avoid deadlocks
        // if a callback cancels or inspects scheduler state.
        for (const auto& pcb : callbacks) {
            if (pcb.tokens.empty()) {
                pcb.fn(0, pcb.is_final, pcb.finish_reason);
            } else {
                for (size_t i = 0; i < pcb.tokens.size(); ++i) {
                    const bool last = (i + 1 == pcb.tokens.size()) && pcb.is_final;
                    pcb.fn(pcb.tokens[i], last, last ? pcb.finish_reason : "");
                }
            }
        }

        return step.size();
    }

    void start_worker(StepBackend& backend) {
        std::lock_guard<std::mutex> lock(mu_);
        if (worker_running_) {
            return;
        }
        worker_stop_ = false;
        worker_running_ = true;
        worker_thread_ = std::thread([this, &backend]() { worker_loop(backend); });
    }

    void stop_worker() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!worker_running_) {
                return;
            }
            worker_stop_ = true;
            cv_.notify_all();
        }
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
        std::lock_guard<std::mutex> lock(mu_);
        worker_running_ = false;
    }

    bool wait_finished(uint64_t req_id, RequestState& out, int32_t timeout_ms = 30000) {
        std::unique_lock<std::mutex> lock(mu_);
        auto done = [&]() {
            auto it = requests_.find(req_id);
            if (it == requests_.end()) return true;
            const auto st = it->second->status;
            return st == RequestStatus::Finished ||
                   st == RequestStatus::Cancelled ||
                   st == RequestStatus::Failed;
        };
        if (!done_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), done)) {
            return false;
        }
        auto it = requests_.find(req_id);
        if (it == requests_.end()) {
            return false;
        }
        out = *it->second;
        out.on_token = nullptr;
        return true;
    }

    bool get_request(uint64_t req_id, RequestState& out) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = requests_.find(req_id);
        if (it == requests_.end()) {
            return false;
        }
        out = *it->second;
        out.on_token = nullptr;
        return true;
    }

    void forget_request(uint64_t req_id) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = requests_.find(req_id);
        if (it == requests_.end()) {
            return;
        }
        const auto st = it->second->status;
        if (st == RequestStatus::Finished ||
            st == RequestStatus::Cancelled ||
            st == RequestStatus::Failed) {
            requests_.erase(it);
        }
    }

    int32_t free_kv_pages() const {
        std::lock_guard<std::mutex> lock(mu_);
        return static_cast<int32_t>(free_pages_.size());
    }

    int32_t used_kv_pages() const {
        std::lock_guard<std::mutex> lock(mu_);
        return cfg_.max_kv_pages - static_cast<int32_t>(free_pages_.size());
    }

    size_t active_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return active_.size();
    }

    size_t queued_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return queue_.size();
    }

    int32_t current_draft_k() const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_draft_k_;
    }

private:
    int32_t pages_for_tokens(int32_t total_tokens) const {
        if (total_tokens <= 0) return 1;
        return (total_tokens + cfg_.page_size - 1) / cfg_.page_size;
    }

    bool reserve_pages_locked(RequestState& req, int32_t target_tokens) {
        const int32_t needed = pages_for_tokens(target_tokens);
        const int32_t have = static_cast<int32_t>(req.kv_pages.size());
        if (needed <= have) {
            return true;
        }
        const int32_t extra = needed - have;
        if (static_cast<int32_t>(free_pages_.size()) < extra) {
            return false;
        }
        for (int32_t i = 0; i < extra; ++i) {
            req.kv_pages.push_back(free_pages_.back());
            free_pages_.pop_back();
        }
        return true;
    }

    void release_pages_locked(RequestState& req) {
        for (int32_t p : req.kv_pages) {
            free_pages_.push_back(p);
        }
        req.kv_pages.clear();
    }

    static void remove_id(std::vector<uint64_t>& vec, uint64_t id) {
        vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
    }

    BatchStep build_batch_step_locked() {
        BatchStep step;
        step.draft_k = last_draft_k_;

        // Keep active decode requests running first so in-flight generations finish cleanly.
        for (uint64_t id : active_) {
            if (static_cast<int32_t>(step.size()) >= cfg_.max_batch_size) {
                break;
            }
            auto it = requests_.find(id);
            if (it == requests_.end()) continue;
            auto& req = it->second;
            if (req->status != RequestStatus::Decode && req->status != RequestStatus::Prefill) {
                continue;
            }
            const int32_t next_total = static_cast<int32_t>(
                req->prompt_tokens.size() + req->generated_tokens.size() + 1
            );
            if (!reserve_pages_locked(*req, next_total)) {
                continue;
            }
            if (req->status == RequestStatus::Prefill) {
                step.prefill_ids.push_back(id);
                step.prefill_reqs.push_back(req);
            } else {
                step.decode_ids.push_back(id);
                step.decode_reqs.push_back(req);
            }
        }

        // Admit queued requests into prefill while batch slots and KV pages permit.
        size_t q_idx = 0;
        while (q_idx < queue_.size() &&
               static_cast<int32_t>(step.size()) < cfg_.max_batch_size) {
            const uint64_t id = queue_[q_idx];
            auto it = requests_.find(id);
            if (it == requests_.end() || it->second->status != RequestStatus::Queued) {
                queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(q_idx));
                continue;
            }
            auto& req = it->second;
            const int32_t init_tokens = static_cast<int32_t>(req->prompt_tokens.size()) + 1;
            if (!reserve_pages_locked(*req, init_tokens)) {
                // Stop admitting further requests if KV pool cannot fit head-of-line.
                break;
            }
            req->status = RequestStatus::Prefill;
            queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(q_idx));
            active_.push_back(id);
            step.prefill_ids.push_back(id);
            step.prefill_reqs.push_back(req);
        }

        return step;
    }

    void worker_loop(StepBackend& backend) {
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&]() {
                    return worker_stop_ || !queue_.empty() || !active_.empty();
                });
                if (worker_stop_) {
                    break;
                }
            }
            const size_t ran = step_once(backend);
            if (ran == 0) {
                // Avoid spinning if queued requests exceed total KV capacity.
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }

    SchedulerConfig cfg_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    uint64_t next_req_id_ = 1;
    std::unordered_map<uint64_t, std::shared_ptr<RequestState>> requests_;
    std::vector<uint64_t> queue_;
    std::vector<uint64_t> active_;
    std::vector<int32_t> free_pages_;
    int32_t last_draft_k_ = 1;
    bool worker_running_ = false;
    bool worker_stop_ = false;
    std::thread worker_thread_;
};

}  // namespace mate::runtime
