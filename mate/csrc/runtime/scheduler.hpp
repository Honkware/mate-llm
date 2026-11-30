#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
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

enum class EvictionPolicy : uint8_t {
    RrEvict = 0,
    Lru = 1,
};

inline uint64_t fnv1a_provenance_hash(
    std::string_view model_id,
    std::string_view adapter_id = "",
    std::string_view kv_mode = ""
) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto feed = [&](std::string_view sv) noexcept {
        for (unsigned char c : sv) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        h ^= 0xFFULL;
        h *= 1099511628211ULL;
    };
    feed(model_id);
    feed(adapter_id);
    feed(kv_mode);
    return h;
}

struct PrefixMatch {
    int32_t matched_tokens = 0;
    int32_t matched_pages = 0;
    std::vector<int32_t> kv_page_ids;
    uint64_t provenance_hash = 0;
    uint64_t leaf_node_id = 0;
    int32_t frontier_matched_tokens = 0;
    int32_t replay_tokens = 0;
    bool has_ssm_checkpoint = false;
};

struct RadixCacheStats {
    int32_t used_pages = 0;
    int32_t capacity_pages = 0;
    uint64_t lookup_count = 0;
    uint64_t hit_count = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t matched_prompt_tokens = 0;
    uint64_t evicted_pages = 0;
    uint64_t frontier_hits = 0;
    uint64_t frontier_replay_tokens = 0;
};

// Chunked radix prefix cache with 64-bit provenance isolation, RR-Evict / LRU
// tail eviction, reference pinning, and FrontierReplay SSM checkpoint lookup.
class RadixPrefixCache {
public:
    explicit RadixPrefixCache(
        int32_t capacity_pages = 1024,
        int32_t chunk_size = 16,
        EvictionPolicy policy = EvictionPolicy::RrEvict
    )
        : capacity_pages_(std::max<int32_t>(1, capacity_pages)),
          chunk_size_(std::max<int32_t>(1, chunk_size)),
          policy_(policy) {
        stats_.capacity_pages = capacity_pages_;
    }

    int32_t chunk_size() const noexcept { return chunk_size_; }
    int32_t capacity_pages() const noexcept { return capacity_pages_; }
    EvictionPolicy policy() const noexcept { return policy_; }

    RadixCacheStats stats() const {
        RadixCacheStats out = stats_;
        out.used_pages = used_pages_;
        out.capacity_pages = capacity_pages_;
        return out;
    }

    PrefixMatch match_prefix(
        const std::vector<int32_t>& tokens,
        uint64_t provenance_hash,
        bool pin = false
    ) {
        PrefixMatch m;
        m.provenance_hash = provenance_hash;
        stats_.lookup_count += 1;
        stats_.total_prompt_tokens += static_cast<uint64_t>(tokens.size());

        const auto root_it = roots_.find(provenance_hash);
        if (root_it == roots_.end() || tokens.size() < static_cast<size_t>(chunk_size_)) {
            return m;
        }

        uint64_t cur_id = root_it->second;
        const size_t n_chunks = tokens.size() / static_cast<size_t>(chunk_size_);
        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t start = c * static_cast<size_t>(chunk_size_);
            const uint64_t child_id = find_child(cur_id, tokens.data() + start, chunk_size_);
            if (child_id == 0) {
                break;
            }
            Node& child = nodes_.at(child_id);
            child.last_access = ++clock_;
            m.matched_tokens += chunk_size_;
            m.matched_pages += 1;
            m.kv_page_ids.push_back(child.kv_page_id);
            m.leaf_node_id = child_id;
            cur_id = child_id;
        }

        if (m.matched_tokens > 0) {
            stats_.hit_count += 1;
            stats_.matched_prompt_tokens += static_cast<uint64_t>(m.matched_tokens);
            if (pin && m.leaf_node_id != 0) {
                pin_chain(m.leaf_node_id);
            }
        }
        return m;
    }

    PrefixMatch match_prefix_frontier(
        const std::vector<int32_t>& tokens,
        uint64_t provenance_hash,
        bool pin = false
    ) {
        PrefixMatch m;
        m.provenance_hash = provenance_hash;
        stats_.lookup_count += 1;
        stats_.total_prompt_tokens += static_cast<uint64_t>(tokens.size());

        const auto root_it = roots_.find(provenance_hash);
        if (root_it == roots_.end() || tokens.size() < static_cast<size_t>(chunk_size_)) {
            return m;
        }

        uint64_t cur_id = root_it->second;
        const size_t n_chunks = tokens.size() / static_cast<size_t>(chunk_size_);
        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t start = c * static_cast<size_t>(chunk_size_);
            const uint64_t child_id = find_child(cur_id, tokens.data() + start, chunk_size_);
            if (child_id == 0) {
                break;
            }
            Node& child = nodes_.at(child_id);
            child.last_access = ++clock_;
            m.matched_tokens += chunk_size_;
            m.matched_pages += 1;
            m.kv_page_ids.push_back(child.kv_page_id);
            m.leaf_node_id = child_id;
            if (child.has_ssm_checkpoint) {
                m.has_ssm_checkpoint = true;
                m.frontier_matched_tokens = child.depth * chunk_size_;
            }
            cur_id = child_id;
        }

        if (m.matched_tokens > 0) {
            stats_.hit_count += 1;
            stats_.matched_prompt_tokens += static_cast<uint64_t>(m.matched_tokens);
            if (pin && m.leaf_node_id != 0) {
                pin_chain(m.leaf_node_id);
            }
        }
        if (m.has_ssm_checkpoint) {
            m.replay_tokens = m.matched_tokens - m.frontier_matched_tokens;
            stats_.frontier_hits += 1;
            stats_.frontier_replay_tokens += static_cast<uint64_t>(m.replay_tokens);
        } else {
            m.frontier_matched_tokens = 0;
            m.replay_tokens = m.matched_tokens;
        }
        return m;
    }

    uint64_t insert_prefix(
        const std::vector<int32_t>& tokens,
        uint64_t provenance_hash,
        const std::string& session_id = "",
        const std::vector<int32_t>& kv_page_ids = {}
    ) {
        const size_t n_chunks = tokens.size() / static_cast<size_t>(chunk_size_);
        if (n_chunks == 0) {
            return 0;
        }
        if (!session_id.empty()) {
            register_session(session_id);
        }

        uint64_t cur_id = get_or_create_root(provenance_hash);
        uint64_t last_id = 0;
        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t start = c * static_cast<size_t>(chunk_size_);
            const uint64_t existing = find_child(cur_id, tokens.data() + start, chunk_size_);
            if (existing != 0) {
                Node& node = nodes_.at(existing);
                node.last_access = ++clock_;
                if (!session_id.empty()) {
                    node.session_id = session_id;
                }
                cur_id = existing;
                last_id = existing;
                continue;
            }

            if (used_pages_ >= capacity_pages_) {
                if (!evict_one(cur_id)) {
                    break;
                }
            }

            const uint64_t new_id = next_node_id_++;
            Node node;
            node.id = new_id;
            node.parent_id = cur_id;
            node.provenance_hash = provenance_hash;
            node.chunk_tokens.assign(
                tokens.begin() + static_cast<std::ptrdiff_t>(start),
                tokens.begin() + static_cast<std::ptrdiff_t>(start + static_cast<size_t>(chunk_size_))
            );
            node.kv_page_id = (c < kv_page_ids.size()) ? kv_page_ids[c] : next_virtual_page_id_++;
            node.depth = nodes_.at(cur_id).depth + 1;
            node.last_access = ++clock_;
            node.session_id = session_id;

            nodes_.emplace(new_id, std::move(node));
            nodes_.at(cur_id).children.push_back(new_id);
            used_pages_ += 1;
            cur_id = new_id;
            last_id = new_id;
        }
        return last_id;
    }

    bool attach_ssm_checkpoint(uint64_t node_id, uint64_t checkpoint_id) {
        auto it = nodes_.find(node_id);
        if (it == nodes_.end() || it->second.parent_id == 0) {
            return false;
        }
        it->second.has_ssm_checkpoint = true;
        it->second.ssm_checkpoint_id = checkpoint_id;
        return true;
    }

    void pin_chain(uint64_t leaf_node_id) {
        uint64_t cur = leaf_node_id;
        while (cur != 0) {
            auto it = nodes_.find(cur);
            if (it == nodes_.end() || it->second.parent_id == 0) {
                break;
            }
            it->second.pin_count += 1;
            cur = it->second.parent_id;
        }
    }

    void unpin_chain(uint64_t leaf_node_id) {
        uint64_t cur = leaf_node_id;
        while (cur != 0) {
            auto it = nodes_.find(cur);
            if (it == nodes_.end() || it->second.parent_id == 0) {
                break;
            }
            if (it->second.pin_count > 0) {
                it->second.pin_count -= 1;
            }
            cur = it->second.parent_id;
        }
    }

    int32_t evict(int32_t num_pages) {
        int32_t evicted = 0;
        for (int32_t i = 0; i < num_pages; ++i) {
            if (!evict_one()) {
                break;
            }
            evicted += 1;
        }
        return evicted;
    }

private:
    struct Node {
        uint64_t id = 0;
        uint64_t parent_id = 0;
        uint64_t provenance_hash = 0;
        std::vector<int32_t> chunk_tokens;
        int32_t kv_page_id = -1;
        int32_t depth = 0;
        int32_t pin_count = 0;
        uint64_t last_access = 0;
        std::string session_id;
        bool has_ssm_checkpoint = false;
        uint64_t ssm_checkpoint_id = 0;
        std::vector<uint64_t> children;
    };

    uint64_t get_or_create_root(uint64_t provenance_hash) {
        auto it = roots_.find(provenance_hash);
        if (it != roots_.end()) {
            return it->second;
        }
        const uint64_t root_id = next_node_id_++;
        Node root;
        root.id = root_id;
        root.parent_id = 0;
        root.provenance_hash = provenance_hash;
        root.depth = 0;
        nodes_.emplace(root_id, std::move(root));
        roots_[provenance_hash] = root_id;
        return root_id;
    }

    uint64_t find_child(uint64_t parent_id, const int32_t* chunk_ptr, int32_t len) const {
        auto pit = nodes_.find(parent_id);
        if (pit == nodes_.end()) {
            return 0;
        }
        for (uint64_t cid : pit->second.children) {
            auto cit = nodes_.find(cid);
            if (cit == nodes_.end()) {
                continue;
            }
            const auto& ct = cit->second.chunk_tokens;
            if (static_cast<int32_t>(ct.size()) == len &&
                std::equal(ct.begin(), ct.end(), chunk_ptr)) {
                return cid;
            }
        }
        return 0;
    }

    void register_session(const std::string& sid) {
        if (std::find(session_order_.begin(), session_order_.end(), sid) == session_order_.end()) {
            session_order_.push_back(sid);
        }
    }

    bool evict_one(uint64_t protected_id = 0) {
        uint64_t victim_id = 0;

        if (policy_ == EvictionPolicy::Lru) {
            uint64_t best_ts = std::numeric_limits<uint64_t>::max();
            for (const auto& kv : nodes_) {
                const Node& n = kv.second;
                if (n.parent_id == 0 || !n.children.empty() || n.pin_count > 0 || n.id == protected_id) {
                    continue;
                }
                if (n.last_access < best_ts) {
                    best_ts = n.last_access;
                    victim_id = n.id;
                }
            }
        } else {
            // RrEvict: round-robin across sessions, evicting the deepest unpinned
            // tail leaf for the selected session so shared prefixes are preserved.
            if (!session_order_.empty()) {
                const size_t n_sess = session_order_.size();
                for (size_t step = 0; step < n_sess; ++step) {
                    const size_t idx = (rr_cursor_ + step) % n_sess;
                    const std::string& sid = session_order_[idx];
                    int32_t best_depth = -1;
                    uint64_t best_ts = std::numeric_limits<uint64_t>::max();
                    uint64_t cand = 0;
                    for (const auto& kv : nodes_) {
                        const Node& n = kv.second;
                        if (n.parent_id == 0 || !n.children.empty() || n.pin_count > 0 || n.id == protected_id) {
                            continue;
                        }
                        if (n.session_id != sid) {
                            continue;
                        }
                        if (n.depth > best_depth || (n.depth == best_depth && n.last_access < best_ts)) {
                            best_depth = n.depth;
                            best_ts = n.last_access;
                            cand = n.id;
                        }
                    }
                    if (cand != 0) {
                        victim_id = cand;
                        rr_cursor_ = (idx + 1) % n_sess;
                        break;
                    }
                }
            }
            if (victim_id == 0) {
                int32_t best_depth = -1;
                uint64_t best_ts = std::numeric_limits<uint64_t>::max();
                for (const auto& kv : nodes_) {
                    const Node& n = kv.second;
                    if (n.parent_id == 0 || !n.children.empty() || n.pin_count > 0 || n.id == protected_id) {
                        continue;
                    }
                    if (n.depth > best_depth || (n.depth == best_depth && n.last_access < best_ts)) {
                        best_depth = n.depth;
                        best_ts = n.last_access;
                        victim_id = n.id;
                    }
                }
            }
        }

        if (victim_id == 0) {
            return false;
        }
        auto vit = nodes_.find(victim_id);
        if (vit == nodes_.end()) {
            return false;
        }
        const uint64_t parent_id = vit->second.parent_id;
        auto pit = nodes_.find(parent_id);
        if (pit != nodes_.end()) {
            auto& ch = pit->second.children;
            ch.erase(std::remove(ch.begin(), ch.end(), victim_id), ch.end());
        }
        nodes_.erase(vit);
        if (used_pages_ > 0) {
            used_pages_ -= 1;
        }
        stats_.evicted_pages += 1;
        return true;
    }

    int32_t capacity_pages_ = 1024;
    int32_t chunk_size_ = 16;
    EvictionPolicy policy_ = EvictionPolicy::RrEvict;
    int32_t used_pages_ = 0;
    uint64_t next_node_id_ = 1;
    int32_t next_virtual_page_id_ = 0;
    uint64_t clock_ = 0;
    size_t rr_cursor_ = 0;
    std::vector<std::string> session_order_;
    std::unordered_map<uint64_t, uint64_t> roots_;
    std::unordered_map<uint64_t, Node> nodes_;
    RadixCacheStats stats_;
};

struct SpecVerifyResult {
    std::vector<int32_t> accepted_tokens;
    int32_t num_accepted = 0;
    int32_t bonus_or_correction_token = -1;
    bool all_accepted = false;
};

// Exact greedy speculative verification: accepts longest matching prefix of
// draft_ids against target_argmax_ids, then emits either the correction token
// at the first mismatch or the bonus token at target_argmax_ids[k].
inline SpecVerifyResult spec_verify_greedy(
    const std::vector<int32_t>& draft_ids,
    const std::vector<int32_t>& target_argmax_ids
) {
    SpecVerifyResult res;
    const size_t k = draft_ids.size();
    const size_t check_len = std::min(k, target_argmax_ids.size());
    res.accepted_tokens.reserve(check_len);

    for (size_t i = 0; i < check_len; ++i) {
        if (target_argmax_ids[i] == draft_ids[i]) {
            res.accepted_tokens.push_back(draft_ids[i]);
            res.num_accepted += 1;
        } else {
            res.bonus_or_correction_token = target_argmax_ids[i];
            res.all_accepted = false;
            return res;
        }
    }

    res.all_accepted = (static_cast<size_t>(res.num_accepted) == k);
    if (res.all_accepted && target_argmax_ids.size() > k) {
        res.bonus_or_correction_token = target_argmax_ids[k];
    }
    return res;
}

// Lossless Leviathan/Chen stochastic speculative rejection sampling.
// Accepts draft_ids[i] with probability min(1, p_target[i][tok] / p_draft[i][tok]).
// On first rejection, samples a correction token from norm(max(0, p_target - p_draft)).
// If all k tokens are accepted and target_probs.size() > k, samples bonus token from target_probs[k].
inline SpecVerifyResult spec_verify_stochastic(
    const std::vector<int32_t>& draft_ids,
    const std::vector<std::vector<float>>& target_probs,
    const std::vector<std::vector<float>>& draft_probs,
    const std::vector<float>& uniform_r
) {
    auto sample_categorical = [](const std::vector<float>& probs, float u) -> int32_t {
        if (probs.empty()) {
            return -1;
        }
        double total = 0.0;
        for (float p : probs) {
            if (p > 0.0f) {
                total += static_cast<double>(p);
            }
        }
        if (total <= 0.0) {
            return 0;
        }
        const double clamped_u = std::clamp(static_cast<double>(u), 0.0, 0.9999999);
        const double threshold = clamped_u * total;
        double acc = 0.0;
        for (size_t v = 0; v < probs.size(); ++v) {
            if (probs[v] > 0.0f) {
                acc += static_cast<double>(probs[v]);
                if (acc >= threshold) {
                    return static_cast<int32_t>(v);
                }
            }
        }
        return static_cast<int32_t>(probs.size() - 1);
    };

    SpecVerifyResult res;
    const size_t k = draft_ids.size();
    const size_t steps = std::min(k, std::min(target_probs.size(), draft_probs.size()));
    res.accepted_tokens.reserve(steps);

    for (size_t i = 0; i < steps; ++i) {
        const int32_t tok = draft_ids[i];
        const auto& tp = target_probs[i];
        const auto& dp = draft_probs[i];
        const float p = (tok >= 0 && static_cast<size_t>(tok) < tp.size())
                            ? tp[static_cast<size_t>(tok)]
                            : 0.0f;
        const float q = (tok >= 0 && static_cast<size_t>(tok) < dp.size())
                            ? dp[static_cast<size_t>(tok)]
                            : 0.0f;
        const float alpha = (q <= 0.0f) ? (p > 0.0f ? 1.0f : 0.0f) : std::min(1.0f, p / q);
        const float r = (i < uniform_r.size()) ? uniform_r[i] : 0.5f;

        if (alpha >= 1.0f || (alpha > 0.0f && r < alpha)) {
            res.accepted_tokens.push_back(tok);
            res.num_accepted += 1;
            continue;
        }

        // Reject at position i: sample correction token from normalized max(0, p - q).
        const size_t vocab = tp.size();
        std::vector<float> residual(vocab, 0.0f);
        double res_sum = 0.0;
        for (size_t v = 0; v < vocab; ++v) {
            const float qv = (v < dp.size()) ? dp[v] : 0.0f;
            const float diff = std::max(0.0f, tp[v] - qv);
            residual[v] = diff;
            res_sum += static_cast<double>(diff);
        }
        const float r_corr = (k < uniform_r.size()) ? uniform_r[k] : r;
        if (res_sum > 0.0) {
            res.bonus_or_correction_token = sample_categorical(residual, r_corr);
        } else {
            res.bonus_or_correction_token = sample_categorical(tp, r_corr);
        }
        res.all_accepted = false;
        return res;
    }

    res.all_accepted = (static_cast<size_t>(res.num_accepted) == k);
    if (res.all_accepted && target_probs.size() > k) {
        const float r_bonus = (k < uniform_r.size()) ? uniform_r[k] : 0.5f;
        res.bonus_or_correction_token = sample_categorical(target_probs[k], r_bonus);
    }
    return res;
}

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

    // Sprint 4 U27: chunked prefill, radix prefix cache, and speculative tracking.
    int32_t prefill_offset = 0;
    int32_t prefix_cached_tokens = 0;
    uint64_t provenance_hash = 0;
    std::string session_id;
    uint64_t prefix_leaf_node_id = 0;
    std::vector<int32_t> draft_tokens;
    int32_t total_draft_tokens = 0;
    int32_t total_accepted_tokens = 0;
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

    // Sprint 4 U27: chunked prefill metadata aligned with prefill_reqs.
    std::vector<int32_t> prefill_chunk_offsets;
    std::vector<int32_t> prefill_chunk_lens;
    std::vector<bool> prefill_is_final_chunk;
    int32_t total_step_tokens = 0;

    bool empty() const { return prefill_ids.empty() && decode_ids.empty(); }
    size_t size() const { return prefill_ids.size() + decode_ids.size(); }
};

struct StepTokenResult {
    uint64_t req_id = 0;
    std::vector<int32_t> tokens;
    bool hit_eos = false;
    std::vector<float> draft_probs;

    // Sprint 4 U27: chunked prefill and speculative accounting.
    int32_t prefill_tokens_processed = 0;
    bool prefill_complete = true;
    int32_t spec_drafted = 0;
    int32_t spec_accepted = 0;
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

        for (size_t i = 0; i < step.prefill_reqs.size(); ++i) {
            const auto& req = step.prefill_reqs[i];
            const int32_t chunk_len =
                (i < step.prefill_chunk_lens.size())
                    ? step.prefill_chunk_lens[i]
                    : static_cast<int32_t>(std::max<size_t>(1, req->prompt_tokens.size()));
            const bool is_final =
                (i < step.prefill_is_final_chunk.size()) ? step.prefill_is_final_chunk[i] : true;
            if (!is_final) {
                StepTokenResult res;
                res.req_id = req->req_id;
                res.prefill_tokens_processed = chunk_len;
                res.prefill_complete = false;
                out.push_back(std::move(res));
            } else {
                emit_for(req);
                out.back().prefill_tokens_processed = chunk_len;
                out.back().prefill_complete = true;
            }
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

    // Sprint 4 U27: opt-in chunked prefill & radix prefix cache defaults
    // (0 / false preserve exact legacy single-step prefill behavior).
    int32_t prefill_chunk_size = 0;
    int32_t max_tokens_per_step = 0;
    bool enable_prefix_cache = false;
    int32_t prefix_chunk_size = 16;
    EvictionPolicy prefix_eviction_policy = EvictionPolicy::RrEvict;
};

class BatchScheduler {
public:
    explicit BatchScheduler(SchedulerConfig cfg = {})
        : cfg_(cfg),
          prefix_cache_(
              std::max<int32_t>(1, cfg.max_kv_pages),
              std::max<int32_t>(1, cfg.prefix_chunk_size),
              cfg.prefix_eviction_policy
          ) {
        if (cfg_.max_batch_size < 1) cfg_.max_batch_size = 1;
        if (cfg_.max_kv_pages < 1) cfg_.max_kv_pages = 1;
        if (cfg_.page_size < 1) cfg_.page_size = 32;
        if (cfg_.max_spec_k < 1) cfg_.max_spec_k = 1;
        if (cfg_.prefix_chunk_size < 1) cfg_.prefix_chunk_size = 16;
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

    RadixPrefixCache& prefix_cache() { return prefix_cache_; }
    const RadixPrefixCache& prefix_cache() const { return prefix_cache_; }

    uint64_t chunked_prefill_steps() const {
        std::lock_guard<std::mutex> lock(mu_);
        return chunked_prefill_steps_;
    }

    uint64_t mixed_prefill_decode_steps() const {
        std::lock_guard<std::mutex> lock(mu_);
        return mixed_prefill_decode_steps_;
    }

    uint64_t total_spec_drafted() const {
        std::lock_guard<std::mutex> lock(mu_);
        return total_spec_drafted_;
    }

    uint64_t total_spec_accepted() const {
        std::lock_guard<std::mutex> lock(mu_);
        return total_spec_accepted_;
    }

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
        req.prefill_offset = 0;
        req.prefix_cached_tokens = 0;
        req.prefix_leaf_node_id = 0;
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
            if (req->prefix_leaf_node_id != 0) {
                prefix_cache_.unpin_chain(req->prefix_leaf_node_id);
                req->prefix_leaf_node_id = 0;
            }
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
            if (!step.empty()) {
                if (!step.prefill_ids.empty() && !step.decode_ids.empty()) {
                    mixed_prefill_decode_steps_ += 1;
                }
                if (cfg_.prefill_chunk_size > 0 && !step.prefill_ids.empty()) {
                    chunked_prefill_steps_ += 1;
                }
            }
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

                if (res.spec_drafted > 0) {
                    req->total_draft_tokens += res.spec_drafted;
                    total_spec_drafted_ += static_cast<uint64_t>(res.spec_drafted);
                }
                if (res.spec_accepted > 0) {
                    req->total_accepted_tokens += res.spec_accepted;
                    total_spec_accepted_ += static_cast<uint64_t>(res.spec_accepted);
                }

                if (req->status == RequestStatus::Prefill) {
                    if (res.prefill_tokens_processed > 0) {
                        req->prefill_offset += res.prefill_tokens_processed;
                    }
                    if (!res.prefill_complete) {
                        continue;
                    }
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
                    if (req->prefix_leaf_node_id != 0) {
                        prefix_cache_.unpin_chain(req->prefix_leaf_node_id);
                        req->prefix_leaf_node_id = 0;
                    }
                    if (cfg_.enable_prefix_cache && !req->prompt_tokens.empty()) {
                        prefix_cache_.insert_prefix(
                            req->prompt_tokens,
                            req->provenance_hash,
                            req->session_id
                        );
                    }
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

    void append_prefill_chunk_locked(
        BatchStep& step,
        uint64_t id,
        const std::shared_ptr<RequestState>& req,
        int32_t& token_budget
    ) const {
        const int32_t prompt_len = std::max<int32_t>(1, static_cast<int32_t>(req->prompt_tokens.size()));
        const int32_t offset = std::clamp<int32_t>(req->prefill_offset, 0, prompt_len - 1);
        const int32_t rem = std::max<int32_t>(1, prompt_len - offset);
        int32_t take = rem;
        if (cfg_.prefill_chunk_size > 0) {
            take = std::min<int32_t>(take, cfg_.prefill_chunk_size);
        }
        if (cfg_.max_tokens_per_step > 0) {
            take = std::min<int32_t>(take, std::max<int32_t>(1, token_budget));
        }
        const bool is_final = (offset + take >= prompt_len);

        step.prefill_ids.push_back(id);
        step.prefill_reqs.push_back(req);
        step.prefill_chunk_offsets.push_back(offset);
        step.prefill_chunk_lens.push_back(take);
        step.prefill_is_final_chunk.push_back(is_final);
        step.total_step_tokens += take;
        if (cfg_.max_tokens_per_step > 0) {
            token_budget = std::max<int32_t>(0, token_budget - take);
        }
    }

    BatchStep build_batch_step_locked() {
        BatchStep step;
        step.draft_k = last_draft_k_;
        int32_t token_budget = (cfg_.max_tokens_per_step > 0)
                                   ? cfg_.max_tokens_per_step
                                   : std::numeric_limits<int32_t>::max();

        // 1. Keep active decode requests running first so in-flight generations finish cleanly.
        for (uint64_t id : active_) {
            if (static_cast<int32_t>(step.size()) >= cfg_.max_batch_size || token_budget <= 0) {
                break;
            }
            auto it = requests_.find(id);
            if (it == requests_.end()) continue;
            auto& req = it->second;
            if (req->status != RequestStatus::Decode) {
                continue;
            }
            const int32_t next_total = static_cast<int32_t>(
                req->prompt_tokens.size() + req->generated_tokens.size() + 1
            );
            if (!reserve_pages_locked(*req, next_total)) {
                continue;
            }
            step.decode_ids.push_back(id);
            step.decode_reqs.push_back(req);
            step.total_step_tokens += 1;
            if (cfg_.max_tokens_per_step > 0) {
                token_budget -= 1;
            }
        }

        // 2. Continue active in-progress chunked prefills while batch slots and token budget allow.
        for (uint64_t id : active_) {
            if (static_cast<int32_t>(step.size()) >= cfg_.max_batch_size || token_budget <= 0) {
                break;
            }
            auto it = requests_.find(id);
            if (it == requests_.end()) continue;
            auto& req = it->second;
            if (req->status != RequestStatus::Prefill) {
                continue;
            }
            const int32_t next_total = static_cast<int32_t>(
                req->prompt_tokens.size() + req->generated_tokens.size() + 1
            );
            if (!reserve_pages_locked(*req, next_total)) {
                continue;
            }
            append_prefill_chunk_locked(step, id, req, token_budget);
        }

        // 3. Admit queued requests into prefill while batch slots, token budget, and KV pages permit.
        size_t q_idx = 0;
        while (q_idx < queue_.size() &&
               static_cast<int32_t>(step.size()) < cfg_.max_batch_size &&
               token_budget > 0) {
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
            if (cfg_.enable_prefix_cache && !req->prompt_tokens.empty()) {
                const PrefixMatch m = prefix_cache_.match_prefix(
                    req->prompt_tokens,
                    req->provenance_hash,
                    true
                );
                const int32_t max_skip =
                    std::max<int32_t>(0, static_cast<int32_t>(req->prompt_tokens.size()) - 1);
                const int32_t cached = std::min<int32_t>(m.matched_tokens, max_skip);
                req->prefix_cached_tokens = cached;
                req->prefill_offset = cached;
                req->prefix_leaf_node_id = m.leaf_node_id;
            }
            req->status = RequestStatus::Prefill;
            queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(q_idx));
            active_.push_back(id);
            append_prefill_chunk_locked(step, id, req, token_budget);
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
    RadixPrefixCache prefix_cache_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    uint64_t next_req_id_ = 1;
    std::unordered_map<uint64_t, std::shared_ptr<RequestState>> requests_;
    std::vector<uint64_t> queue_;
    std::vector<uint64_t> active_;
    std::vector<int32_t> free_pages_;
    int32_t last_draft_k_ = 1;
    uint64_t chunked_prefill_steps_ = 0;
    uint64_t mixed_prefill_decode_steps_ = 0;
    uint64_t total_spec_drafted_ = 0;
    uint64_t total_spec_accepted_ = 0;
    bool worker_running_ = false;
    bool worker_stop_ = false;
    std::thread worker_thread_;
};

}  // namespace mate::runtime
