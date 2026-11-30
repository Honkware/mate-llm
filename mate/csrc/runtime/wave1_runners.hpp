#pragma once

#include "arena.hpp"
#include "jinja.hpp"
#include "safetensors_mmap.hpp"
#include "scheduler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#ifdef MATE_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace mate::runtime {

enum class ArchKind : uint8_t {
    DenseGqa = 0,
    HybridGdn = 1,
    Gemma4 = 2,
    LoopedMoe = 3,
};

inline const char* arch_kind_name(ArchKind kind) noexcept {
    switch (kind) {
        case ArchKind::DenseGqa: return "dense_gqa";
        case ArchKind::HybridGdn: return "hybrid_gdn";
        case ArchKind::Gemma4: return "gemma4";
        case ArchKind::LoopedMoe: return "looped_moe";
    }
    return "unknown";
}

struct QuantConfig {
    std::string quant_method;
    int32_t bits = 0;
    int32_t group_size = 0;
    int32_t lm_head_bits = 0;
    int32_t format_version = 0;
    bool has_folded_hadamard = false;
    bool enabled = false;
};

struct ModelConfig {
    ArchKind arch = ArchKind::DenseGqa;
    std::string model_type;
    std::string architecture_name;

    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    int32_t intermediate_size = 0;
    int32_t num_hidden_layers = 0;
    int32_t num_attention_heads = 0;
    int32_t num_key_value_heads = 0;
    int32_t head_dim = 0;
    int32_t max_position_embeddings = 4096;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool tie_word_embeddings = false;
    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;
    std::vector<int32_t> eos_token_ids;

    // Hybrid GDN (Qwen3.5 / Qwen3-Next) fields.
    int32_t linear_num_key_heads = 0;
    int32_t linear_num_value_heads = 0;
    int32_t linear_key_head_dim = 0;
    int32_t linear_value_head_dim = 0;
    int32_t linear_conv_kernel_dim = 4;
    int32_t full_attention_interval = 4;
    std::vector<std::string> layer_types;

    // Gemma-4 fields.
    int32_t sliding_window = 0;
    int32_t sliding_window_pattern = 6;
    int32_t global_head_dim = 0;
    bool attention_k_eq_v = false;
    bool has_layer_scalar = false;
    float final_logit_softcapping = 0.0f;

    // Looped MoE (Inkling-2) fields.
    int32_t num_experts = 0;
    int32_t num_experts_per_tok = 0;
    int32_t num_recurrent_steps = 1;
    int32_t moe_intermediate_size = 0;

    QuantConfig quant;

    bool is_eos(int32_t tok) const noexcept {
        if (tok == eos_token_id) return true;
        for (int32_t id : eos_token_ids) {
            if (id == tok) return true;
        }
        return false;
    }

    static ArchKind detect_arch(std::string_view mtype, std::string_view arch_name) {
        auto to_lower = [](std::string_view sv) {
            std::string s;
            s.reserve(sv.size());
            for (unsigned char c : sv) {
                s.push_back(static_cast<char>(std::tolower(c)));
            }
            return s;
        };
        const std::string mt = to_lower(mtype);
        const std::string an = to_lower(arch_name);

        if (mt.find("qwen3_5") != std::string::npos ||
            mt.find("qwen3_next") != std::string::npos ||
            an.find("qwen3_5") != std::string::npos ||
            an.find("qwen3next") != std::string::npos) {
            return ArchKind::HybridGdn;
        }
        if (mt.find("gemma4") != std::string::npos ||
            an.find("gemma4") != std::string::npos) {
            return ArchKind::Gemma4;
        }
        if (mt.find("inkling") != std::string::npos ||
            an.find("inkling") != std::string::npos) {
            return ArchKind::LoopedMoe;
        }
        return ArchKind::DenseGqa;
    }

    static ModelConfig from_hf_config_json(const std::string& path_or_dir) {
        namespace fs = std::filesystem;
        fs::path p(path_or_dir);
        if (fs::is_directory(p)) {
            p /= "config.json";
        }
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("ModelConfig failed to open config.json: " + p.string());
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const json::Value root = json::parse(oss.str());
        if (!root.is_object()) {
            throw std::runtime_error("config.json root must be a JSON object");
        }

        // Multimodal configs (Gemma-4, Qwen3.5) may nest language fields under text_config.
        const json::Value* tc = root.find("text_config");
        const json::Value& cfg = (tc && tc->is_object()) ? *tc : root;

        auto find_field = [&](std::string_view key) -> const json::Value* {
            if (const auto* v = cfg.find(key)) return v;
            return root.find(key);
        };

        ModelConfig mc;
        if (const auto* v = find_field("model_type"); v && v->is_string()) {
            mc.model_type = v->str_val;
        }
        if (const auto* v = root.find("architectures");
            v && v->is_array() && !v->arr_val.empty() && v->arr_val[0].is_string()) {
            mc.architecture_name = v->arr_val[0].str_val;
        }
        mc.arch = detect_arch(mc.model_type, mc.architecture_name);

        if (const auto* v = find_field("vocab_size"); v && v->is_number()) {
            mc.vocab_size = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("hidden_size"); v && v->is_number()) {
            mc.hidden_size = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("intermediate_size"); v && v->is_number()) {
            mc.intermediate_size = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("num_hidden_layers"); v && v->is_number()) {
            mc.num_hidden_layers = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("num_attention_heads"); v && v->is_number()) {
            mc.num_attention_heads = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("num_key_value_heads"); v && v->is_number()) {
            mc.num_key_value_heads = static_cast<int32_t>(v->as_int());
        } else {
            mc.num_key_value_heads = mc.num_attention_heads;
        }
        if (const auto* v = find_field("head_dim"); v && v->is_number()) {
            mc.head_dim = static_cast<int32_t>(v->as_int());
        } else if (mc.num_attention_heads > 0) {
            mc.head_dim = mc.hidden_size / mc.num_attention_heads;
        }
        if (const auto* v = find_field("max_position_embeddings"); v && v->is_number()) {
            mc.max_position_embeddings = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("rms_norm_eps"); v && v->is_number()) {
            mc.rms_norm_eps = static_cast<float>(v->as_double(1e-6));
        }
        if (const auto* v = find_field("rope_theta"); v && v->is_number()) {
            mc.rope_theta = static_cast<float>(v->as_double(10000.0));
        }
        if (const auto* v = find_field("tie_word_embeddings"); v && v->is_bool()) {
            mc.tie_word_embeddings = v->bool_val;
        }
        if (const auto* v = find_field("bos_token_id"); v && v->is_number()) {
            mc.bos_token_id = static_cast<int32_t>(v->as_int(1));
        }
        if (const auto* v = find_field("eos_token_id")) {
            if (v->is_number()) {
                mc.eos_token_id = static_cast<int32_t>(v->as_int(2));
                mc.eos_token_ids.push_back(mc.eos_token_id);
            } else if (v->is_array() && !v->arr_val.empty()) {
                for (const auto& elem : v->arr_val) {
                    if (elem.is_number()) {
                        mc.eos_token_ids.push_back(static_cast<int32_t>(elem.as_int()));
                    }
                }
                if (!mc.eos_token_ids.empty()) {
                    mc.eos_token_id = mc.eos_token_ids[0];
                }
            }
        }
        if (mc.eos_token_ids.empty()) {
            mc.eos_token_ids.push_back(mc.eos_token_id);
        }

        // Hybrid GDN fields.
        if (const auto* v = find_field("linear_num_key_heads"); v && v->is_number()) {
            mc.linear_num_key_heads = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("linear_num_value_heads"); v && v->is_number()) {
            mc.linear_num_value_heads = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("linear_key_head_dim"); v && v->is_number()) {
            mc.linear_key_head_dim = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("linear_value_head_dim"); v && v->is_number()) {
            mc.linear_value_head_dim = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("linear_conv_kernel_dim"); v && v->is_number()) {
            mc.linear_conv_kernel_dim = static_cast<int32_t>(v->as_int(4));
        }
        if (const auto* v = find_field("full_attention_interval"); v && v->is_number()) {
            mc.full_attention_interval = static_cast<int32_t>(v->as_int(4));
        }
        if (const auto* v = find_field("layer_types"); v && v->is_array()) {
            for (const auto& lt : v->arr_val) {
                if (lt.is_string()) {
                    mc.layer_types.push_back(lt.str_val);
                }
            }
        }

        // Gemma-4 fields.
        if (const auto* v = find_field("sliding_window"); v && v->is_number()) {
            mc.sliding_window = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("sliding_window_pattern"); v && v->is_number()) {
            mc.sliding_window_pattern = static_cast<int32_t>(v->as_int(6));
        }
        if (const auto* v = find_field("global_head_dim"); v && v->is_number()) {
            mc.global_head_dim = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("attention_k_eq_v"); v && v->is_bool()) {
            mc.attention_k_eq_v = v->bool_val;
        } else if (const auto* v2 = find_field("k_eq_v"); v2 && v2->is_bool()) {
            mc.attention_k_eq_v = v2->bool_val;
        } else if (mc.arch == ArchKind::Gemma4) {
            mc.attention_k_eq_v = true;
        }
        if (const auto* v = find_field("use_layer_scalar"); v && v->is_bool()) {
            mc.has_layer_scalar = v->bool_val;
        } else if (mc.arch == ArchKind::Gemma4) {
            mc.has_layer_scalar = true;
        }
        if (const auto* v = find_field("final_logit_softcapping"); v && v->is_number()) {
            mc.final_logit_softcapping = static_cast<float>(v->as_double(0.0));
        }

        // Looped MoE fields.
        if (const auto* v = find_field("num_local_experts"); v && v->is_number()) {
            mc.num_experts = static_cast<int32_t>(v->as_int());
        } else if (const auto* v2 = find_field("num_experts"); v2 && v2->is_number()) {
            mc.num_experts = static_cast<int32_t>(v2->as_int());
        }
        if (const auto* v = find_field("num_experts_per_tok"); v && v->is_number()) {
            mc.num_experts_per_tok = static_cast<int32_t>(v->as_int());
        }
        if (const auto* v = find_field("num_recurrent_steps"); v && v->is_number()) {
            mc.num_recurrent_steps = static_cast<int32_t>(v->as_int(1));
        } else if (const auto* v2 = find_field("num_loops"); v2 && v2->is_number()) {
            mc.num_recurrent_steps = static_cast<int32_t>(v2->as_int(1));
        }
        if (const auto* v = find_field("moe_intermediate_size"); v && v->is_number()) {
            mc.moe_intermediate_size = static_cast<int32_t>(v->as_int());
        }

        // Optional quantization_config.
        if (const auto* qc = root.find("quantization_config"); qc && qc->is_object()) {
            mc.quant.enabled = true;
            if (const auto* v = qc->find("quant_method"); v && v->is_string()) {
                mc.quant.quant_method = v->str_val;
            }
            if (const auto* v = qc->find("bits"); v && v->is_number()) {
                mc.quant.bits = static_cast<int32_t>(v->as_int());
            }
            if (const auto* v = qc->find("group_size"); v && v->is_number()) {
                mc.quant.group_size = static_cast<int32_t>(v->as_int());
            }
            if (const auto* v = qc->find("lm_head_bits"); v && v->is_number()) {
                mc.quant.lm_head_bits = static_cast<int32_t>(v->as_int());
            }
            if (const auto* v = qc->find("format_version"); v && v->is_number()) {
                mc.quant.format_version = static_cast<int32_t>(v->as_int());
            }
            if (const auto* v = qc->find("folded_hadamard"); v && v->is_bool()) {
                mc.quant.has_folded_hadamard = v->bool_val;
            }
        }

        return mc;
    }
};

struct StagedTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    void* device_ptr = nullptr;
    size_t nbytes = 0;
    bool mmap_was_64b_aligned = false;
    size_t shard_index = 0;
};

// Memory-maps .mate.safetensors v1/v2 shards and stages weights into VramArena.
class Wave1CheckpointLoader {
public:
    Wave1CheckpointLoader() = default;

    static std::vector<std::string> discover_shards(const std::string& model_dir) {
        namespace fs = std::filesystem;
        std::vector<std::string> mate_shards;
        std::vector<std::string> generic_shards;

        if (fs::is_regular_file(model_dir)) {
            return {model_dir};
        }
        if (!fs::is_directory(model_dir)) {
            throw std::runtime_error("Checkpoint path does not exist: " + model_dir);
        }

        for (const auto& entry : fs::directory_iterator(model_dir)) {
            if (!entry.is_regular_file()) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.size() >= 17 &&
                fname.compare(fname.size() - 17, 17, ".mate.safetensors") == 0) {
                mate_shards.push_back(entry.path().string());
            } else if (fname.size() >= 12 &&
                       fname.compare(fname.size() - 12, 12, ".safetensors") == 0) {
                generic_shards.push_back(entry.path().string());
            }
        }
        std::sort(mate_shards.begin(), mate_shards.end());
        std::sort(generic_shards.begin(), generic_shards.end());
        return !mate_shards.empty() ? mate_shards : generic_shards;
    }

    // Opens all shards, computes required arena size, and stages tensors into arena.
    void load(
        const std::string& model_dir,
        VramArena& weight_arena,
        bool require_64b_aligned = false,
        void* cuda_stream = nullptr
    ) {
        shards_.clear();
        tensors_.clear();
        layers_.clear();
        total_staged_bytes_ = 0;
        unaligned_count_ = 0;
        format_version_ = 0;
        has_folded_hadamard_ = false;
        folded_hadamard_json_.clear();
        svh_layer_count_ = 0;

        const auto shard_paths = discover_shards(model_dir);
        if (shard_paths.empty()) {
            throw std::runtime_error("No .safetensors shards found in: " + model_dir);
        }

        size_t total_required_bytes = 0;
        shards_.reserve(shard_paths.size());
        for (const auto& sp : shard_paths) {
            SafetensorsMmap st(sp);
            if (st.format_version() > format_version_) {
                format_version_ = st.format_version();
            }
            if (st.has_folded_hadamard()) {
                has_folded_hadamard_ = true;
                if (folded_hadamard_json_.empty()) {
                    folded_hadamard_json_ = st.folded_hadamard_json();
                }
            }
            for (const auto& kv : st.layers()) {
                layers_[kv.first] = kv.second;
            }
            for (const auto& name : st.tensor_names()) {
                const TensorInfo& info = st.tensor(name);
                if (!info.is_64b_aligned) {
                    ++unaligned_count_;
                    if (require_64b_aligned) {
                        throw std::runtime_error(
                            "Checkpoint tensor is not 64-byte aligned in mmap: " + name);
                    }
                }
                total_required_bytes += align_up(info.nbytes, kDefaultArenaAlignment);
            }
            shards_.push_back(std::move(st));
        }

        if (weight_arena.capacity() < weight_arena.used() + total_required_bytes) {
            const size_t cap = align_up(total_required_bytes + 4096, kDefaultArenaAlignment);
            weight_arena.init(cap);
        }

        for (size_t s = 0; s < shards_.size(); ++s) {
            const SafetensorsMmap& st = shards_[s];
            for (const auto& name : st.tensor_names()) {
                const TensorInfo& info = st.tensor(name);
                void* dst = nullptr;
                if (info.nbytes > 0) {
                    dst = weight_arena.alloc(info.nbytes, kDefaultArenaAlignment);
                    st.upload_to_device(name, dst, cuda_stream);
                }
                StagedTensor staged;
                staged.name = name;
                staged.dtype = info.dtype;
                staged.shape = info.shape;
                staged.device_ptr = dst;
                staged.nbytes = info.nbytes;
                staged.mmap_was_64b_aligned = info.is_64b_aligned;
                staged.shard_index = s;
                total_staged_bytes_ += info.nbytes;
                tensors_.emplace(name, std::move(staged));
            }
        }

        for (const auto& kv : layers_) {
            if (kv.second.has_svh) {
                ++svh_layer_count_;
            }
        }
        // Also count standalone .svh tensors when layers metadata was omitted.
        if (svh_layer_count_ == 0) {
            for (const auto& kv : tensors_) {
                if (kv.first.size() >= 4 &&
                    kv.first.compare(kv.first.size() - 4, 4, ".svh") == 0) {
                    ++svh_layer_count_;
                }
            }
        }
    }

    const StagedTensor* find_tensor(const std::string& name) const noexcept {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    const MateLayerMeta* find_layer_meta(const std::string& layer_name) const noexcept {
        const auto it = layers_.find(layer_name);
        return it == layers_.end() ? nullptr : &it->second;
    }

    size_t num_shards() const noexcept { return shards_.size(); }
    size_t num_tensors() const noexcept { return tensors_.size(); }
    size_t total_staged_bytes() const noexcept { return total_staged_bytes_; }
    size_t unaligned_tensor_count() const noexcept { return unaligned_count_; }
    bool all_tensors_64b_aligned() const noexcept { return unaligned_count_ == 0; }
    int format_version() const noexcept { return format_version_; }
    bool has_folded_hadamard() const noexcept { return has_folded_hadamard_; }
    const std::string& folded_hadamard_json() const noexcept { return folded_hadamard_json_; }
    size_t svh_layer_count() const noexcept { return svh_layer_count_; }

private:
    std::vector<SafetensorsMmap> shards_;
    std::unordered_map<std::string, StagedTensor> tensors_;
    std::unordered_map<std::string, MateLayerMeta> layers_;
    size_t total_staged_bytes_ = 0;
    size_t unaligned_count_ = 0;
    int format_version_ = 0;
    bool has_folded_hadamard_ = false;
    std::string folded_hadamard_json_;
    size_t svh_layer_count_ = 0;
};

#if defined(MATE_HAS_CUDA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
inline constexpr bool kHasCudaGraphConditional = true;
#else
inline constexpr bool kHasCudaGraphConditional = false;
#endif

// Fixed-address 64-byte aligned plan buffer for PolyGraph single-graph execution.
// Updated in-place before each graph replay so one captured CUDA Graph serves
// varying batch sizes, token counts, tile counts, and active expert counts.
struct alignas(64) PolyGraphPlanBuffer {
    static constexpr uint32_t kDaMoeSwitchBucketCount = 3;

    int32_t active_batch = 1;
    int32_t max_batch = 1;
    int32_t active_tokens = 1;
    int32_t max_tokens = 1;
    int32_t start_pos = 0;
    int32_t seq_len = 0;
    int32_t active_tiles = 1;
    int32_t max_tiles = 1;
    int32_t active_experts = 0;
    int32_t total_experts = 0;
    uint32_t mode_flags = 0;
    uint32_t plan_generation = 0;

    constexpr bool should_tile_exit(int32_t tile_idx) const noexcept {
        return (tile_idx < 0) || (tile_idx >= active_tiles);
    }

    // Deterministic DA-MoE SWITCH bucket selection:
    //   0 = sparse (active <= 25% of total, or empty)
    //   1 = medium (25% < active <= 50% of total)
    //   2 = dense  (active > 50% of total)
    constexpr uint32_t select_damoe_switch_bucket() const noexcept {
        if (total_experts <= 0 || active_experts <= 0) {
            return 0u;
        }
        const int64_t total = static_cast<int64_t>(total_experts);
        const int64_t clamped = (active_experts > total_experts)
            ? total
            : static_cast<int64_t>(active_experts);
        if (clamped * 4 <= total) {
            return 0u;
        }
        if (clamped * 2 <= total) {
            return 1u;
        }
        return 2u;
    }
};

static_assert(sizeof(PolyGraphPlanBuffer) == 64, "PolyGraphPlanBuffer must be 64 bytes");
static_assert(alignof(PolyGraphPlanBuffer) == 64, "PolyGraphPlanBuffer must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<PolyGraphPlanBuffer>, "PolyGraphPlanBuffer must be trivially copyable");

// Direct CUDA Graph capture/replay wrapper keyed by decode batch size, plus
// PolyGraph single plan-buffered capture/replay (run_with_plan).
// On CPU builds, tracks capture and replay counts for unit verification.
class CudaGraphRunner {
public:
    CudaGraphRunner() = default;

    ~CudaGraphRunner() {
        clear();
    }

    CudaGraphRunner(const CudaGraphRunner&) = delete;
    CudaGraphRunner& operator=(const CudaGraphRunner&) = delete;

    template <typename Fn>
    void run_or_replay(int32_t batch_size, Fn&& fn) {
#ifdef MATE_HAS_CUDA
        auto it = graphs_.find(batch_size);
        if (it != graphs_.end() && it->second != nullptr) {
            cudaGraphLaunch(it->second, stream_);
            ++replay_count_;
            return;
        }
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal);
        fn(stream_);
        cudaGraph_t graph = nullptr;
        cudaStreamEndCapture(stream_, &graph);
        if (graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                graphs_[batch_size] = exec;
                cudaGraphLaunch(exec, stream_);
                ++capture_count_;
            }
            cudaGraphDestroy(graph);
        }
#else
        if (captured_batches_.count(batch_size) == 0) {
            captured_batches_[batch_size] = true;
            ++capture_count_;
        } else {
            ++replay_count_;
        }
        fn(nullptr);
#endif
    }

    // Single-graph PolyGraph execution: updates the fixed-address PlanBuffer
    // and replays one captured graph across varying runtime shapes.
    template <typename Fn>
    void run_with_plan(const PolyGraphPlanBuffer& plan, Fn&& fn) {
        host_plan_ = plan;
        host_plan_.plan_generation = ++poly_generation_;
#ifdef MATE_HAS_CUDA
        if (device_plan_ == nullptr) {
            if (cudaMalloc(reinterpret_cast<void**>(&device_plan_), sizeof(PolyGraphPlanBuffer)) != cudaSuccess) {
                device_plan_ = nullptr;
            }
        }
        if (device_plan_ != nullptr) {
            cudaMemcpyAsync(
                device_plan_,
                &host_plan_,
                sizeof(PolyGraphPlanBuffer),
                cudaMemcpyHostToDevice,
                stream_);
        }
        if (poly_graph_exec_ != nullptr) {
            cudaGraphLaunch(poly_graph_exec_, stream_);
            ++poly_replay_count_;
            return;
        }
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal);
        invoke_plan_fn(fn, stream_, device_plan_);
        cudaGraph_t graph = nullptr;
        cudaStreamEndCapture(stream_, &graph);
        if (graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                poly_graph_exec_ = exec;
                cudaGraphLaunch(poly_graph_exec_, stream_);
                ++poly_capture_count_;
            }
            cudaGraphDestroy(graph);
        }
#else
        if (!poly_captured_) {
            poly_captured_ = true;
            ++poly_capture_count_;
        } else {
            ++poly_replay_count_;
        }
        invoke_plan_fn(fn, nullptr, &host_plan_);
#endif
    }

    void clear() noexcept {
#ifdef MATE_HAS_CUDA
        for (auto& kv : graphs_) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        graphs_.clear();
        if (poly_graph_exec_ != nullptr) {
            cudaGraphExecDestroy(poly_graph_exec_);
            poly_graph_exec_ = nullptr;
        }
        if (device_plan_ != nullptr) {
            cudaFree(device_plan_);
            device_plan_ = nullptr;
        }
#else
        captured_batches_.clear();
        poly_captured_ = false;
#endif
    }

    uint64_t capture_count() const noexcept { return capture_count_; }
    uint64_t replay_count() const noexcept { return replay_count_; }
    uint64_t poly_capture_count() const noexcept { return poly_capture_count_; }
    uint64_t poly_replay_count() const noexcept { return poly_replay_count_; }
    const PolyGraphPlanBuffer& last_plan() const noexcept { return host_plan_; }
    const PolyGraphPlanBuffer* plan_buffer_ptr() const noexcept {
#ifdef MATE_HAS_CUDA
        return device_plan_;
#else
        return &host_plan_;
#endif
    }

private:
    template <typename Fn, typename StreamT>
    static void invoke_plan_fn(Fn&& fn, StreamT stream, const PolyGraphPlanBuffer* plan_ptr) {
        if constexpr (std::is_invocable_v<Fn&, StreamT, const PolyGraphPlanBuffer*>) {
            fn(stream, plan_ptr);
        } else if constexpr (std::is_invocable_v<Fn&, const PolyGraphPlanBuffer*>) {
            fn(plan_ptr);
        } else {
            fn(stream);
        }
    }

#ifdef MATE_HAS_CUDA
    cudaStream_t stream_ = nullptr;
    std::unordered_map<int32_t, cudaGraphExec_t> graphs_;
    cudaGraphExec_t poly_graph_exec_ = nullptr;
    PolyGraphPlanBuffer* device_plan_ = nullptr;
#else
    std::unordered_map<int32_t, bool> captured_batches_;
    bool poly_captured_ = false;
#endif
    PolyGraphPlanBuffer host_plan_{};
    uint64_t capture_count_ = 0;
    uint64_t replay_count_ = 0;
    uint64_t poly_capture_count_ = 0;
    uint64_t poly_replay_count_ = 0;
    uint32_t poly_generation_ = 0;
};

// DA-MoE conditional SWITCH graph runner.
// On CUDA >= 12.8, builds a single cudaGraphNodeTypeConditional SWITCH node
// (cudaGraphCondTypeSwitch) with one child graph per expert-density bucket.
// On CPU and CUDA < 12.8, dispatches directly to the matching branch callback.
class DaMoeConditionalSwitchRunner {
public:
    static constexpr uint32_t kNumBuckets = PolyGraphPlanBuffer::kDaMoeSwitchBucketCount;

    DaMoeConditionalSwitchRunner() = default;

    ~DaMoeConditionalSwitchRunner() {
        clear();
    }

    DaMoeConditionalSwitchRunner(const DaMoeConditionalSwitchRunner&) = delete;
    DaMoeConditionalSwitchRunner& operator=(const DaMoeConditionalSwitchRunner&) = delete;

    static constexpr bool has_native_conditional() noexcept {
        return kHasCudaGraphConditional;
    }

#if defined(MATE_HAS_CUDA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    // Build a native CUDA 12.8+ conditional SWITCH graph with 3 branches:
    //   0 = sparse, 1 = medium, 2 = dense.
    // selector_fn(root_graph, cond_handle, &selector_node) adds the device node
    // that invokes cudaGraphSetConditional(cond_handle, bucket).
    // branch_builder(bucket_idx, child_graph) populates each SWITCH case graph.
    template <typename SelectorBuilderFn, typename BranchBuilderFn>
    bool build_switch_graph(SelectorBuilderFn&& selector_builder, BranchBuilderFn&& branch_builder) {
        clear();
        if (cudaGraphCreate(&root_graph_, 0) != cudaSuccess) {
            root_graph_ = nullptr;
            return false;
        }
        if (cudaGraphConditionalHandleCreate(
                &cond_handle_,
                root_graph_,
                0u,
                cudaGraphCondAssignDefault) != cudaSuccess) {
            clear();
            return false;
        }
        cudaGraphNode_t selector_node = nullptr;
        selector_builder(root_graph_, cond_handle_, &selector_node);

        cudaGraphNodeParams cond_params{};
        cond_params.type = cudaGraphNodeTypeConditional;
        cond_params.conditional.handle = cond_handle_;
        cond_params.conditional.type = cudaGraphCondTypeSwitch;
        cond_params.conditional.size = static_cast<unsigned int>(kNumBuckets);

        const cudaGraphNode_t* deps = (selector_node != nullptr) ? &selector_node : nullptr;
        const size_t num_deps = (selector_node != nullptr) ? 1u : 0u;
        cudaGraphNode_t cond_node = nullptr;
        if (cudaGraphAddNode(&cond_node, root_graph_, deps, num_deps, &cond_params) != cudaSuccess) {
            clear();
            return false;
        }
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            branch_builder(b, cond_params.conditional.phGraph_out[b]);
        }
        if (cudaGraphInstantiate(&graph_exec_, root_graph_, nullptr, nullptr, 0) != cudaSuccess) {
            graph_exec_ = nullptr;
            clear();
            return false;
        }
        return true;
    }

    bool launch_switch_graph(cudaStream_t stream = nullptr) noexcept {
        if (graph_exec_ == nullptr) {
            return false;
        }
        if (cudaGraphLaunch(graph_exec_, stream) != cudaSuccess) {
            return false;
        }
        ++dispatch_count_;
        return true;
    }
#endif

    // Dispatch using plan.select_damoe_switch_bucket() to the matching branch.
    // On CUDA >= 12.8 with a built switch graph, callers may launch directly via
    // launch_switch_graph(); dispatch() always provides exact branch fallback.
    template <typename SparseFn, typename MediumFn, typename DenseFn>
    uint32_t dispatch(
        const PolyGraphPlanBuffer& plan,
        SparseFn&& sparse_fn,
        MediumFn&& medium_fn,
        DenseFn&& dense_fn) {
        const uint32_t bucket = plan.select_damoe_switch_bucket();
        last_bucket_ = bucket;
        ++dispatch_count_;
        if (bucket < kNumBuckets) {
            ++bucket_counts_[bucket];
        }
        if (bucket == 0u) {
            invoke_branch(sparse_fn, plan);
        } else if (bucket == 1u) {
            invoke_branch(medium_fn, plan);
        } else {
            invoke_branch(dense_fn, plan);
        }
        return bucket;
    }

    void clear() noexcept {
#if defined(MATE_HAS_CUDA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        if (graph_exec_ != nullptr) {
            cudaGraphExecDestroy(graph_exec_);
            graph_exec_ = nullptr;
        }
        if (root_graph_ != nullptr) {
            cudaGraphDestroy(root_graph_);
            root_graph_ = nullptr;
        }
        cond_handle_ = 0;
#endif
    }

    void reset_stats() noexcept {
        last_bucket_ = 0;
        dispatch_count_ = 0;
        bucket_counts_.fill(0);
    }

    uint32_t last_bucket() const noexcept { return last_bucket_; }
    uint64_t dispatch_count() const noexcept { return dispatch_count_; }
    uint64_t bucket_count(uint32_t bucket) const noexcept {
        return (bucket < kNumBuckets) ? bucket_counts_[bucket] : 0;
    }

private:
    template <typename BranchFn>
    static void invoke_branch(BranchFn&& fn, const PolyGraphPlanBuffer& plan) {
        if constexpr (std::is_invocable_v<BranchFn&, const PolyGraphPlanBuffer&>) {
            fn(plan);
        } else {
            fn();
        }
    }

#if defined(MATE_HAS_CUDA) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    cudaGraph_t root_graph_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
    cudaGraphConditionalHandle cond_handle_ = 0;
#endif
    uint32_t last_bucket_ = 0;
    uint64_t dispatch_count_ = 0;
    std::array<uint64_t, kNumBuckets> bucket_counts_{};
};

namespace detail {

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            float f = static_cast<float>(mant) / 1024.0f;
            f *= std::ldexp(1.0f, -14);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(float));
    return res;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float res = 0.0f;
    std::memcpy(&res, &bits, sizeof(float));
    return res;
}

inline float read_staged_elem(const StagedTensor& t, size_t idx) noexcept {
    const auto* raw = static_cast<const uint8_t*>(t.device_ptr);
    if (t.dtype == "F32") {
        float v = 0.0f;
        std::memcpy(&v, raw + idx * 4, 4);
        return v;
    }
    if (t.dtype == "BF16") {
        uint16_t b = 0;
        std::memcpy(&b, raw + idx * 2, 2);
        return bf16_to_f32(b);
    }
    if (t.dtype == "F16") {
        uint16_t h = 0;
        std::memcpy(&h, raw + idx * 2, 2);
        return f16_to_f32(h);
    }
    return 0.0f;
}

inline bool is_float_tensor(const StagedTensor* t) noexcept {
    if (!t || !t->device_ptr) return false;
    return t->dtype == "F32" || t->dtype == "BF16" || t->dtype == "F16";
}

inline void rms_norm(
    const float* x,
    const StagedTensor* weight,
    float* out,
    int32_t dim,
    float eps,
    bool add_one_offset = false
) {
    double sum_sq = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
    for (int32_t i = 0; i < dim; ++i) {
        float w = 1.0f;
        if (is_float_tensor(weight)) {
            w = read_staged_elem(*weight, static_cast<size_t>(i));
            if (add_one_offset) w += 1.0f;
        }
        out[i] = x[i] * inv_rms * w;
    }
}

inline void linear_matvec(
    const float* x,
    const StagedTensor& w,
    float* out,
    int32_t out_dim,
    int32_t in_dim,
    const StagedTensor* svh = nullptr
) {
    const bool has_svh = is_float_tensor(svh);
    for (int32_t o = 0; o < out_dim; ++o) {
        double acc = 0.0;
        const size_t row_off = static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        for (int32_t i = 0; i < in_dim; ++i) {
            acc += static_cast<double>(x[i]) *
                   static_cast<double>(read_staged_elem(w, row_off + static_cast<size_t>(i)));
        }
        if (has_svh) {
            acc *= static_cast<double>(read_staged_elem(*svh, static_cast<size_t>(o)));
        }
        out[o] = static_cast<float>(acc);
    }
}

inline void apply_rope_inplace(float* vec, int32_t num_heads, int32_t head_dim, int32_t pos, float theta) {
    const int32_t half = head_dim / 2;
    for (int32_t h = 0; h < num_heads; ++h) {
        float* head = vec + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        for (int32_t i = 0; i < half; ++i) {
            const double freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
            const double angle = static_cast<double>(pos) * freq;
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            const float x0 = head[i];
            const float x1 = head[i + half];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x0 * s + x1 * c;
        }
    }
}

}  // namespace detail

enum class ExecutionBackendKind : uint8_t {
    Auto = 0,
    ScalarCpu = 1,
    MojoCpu = 2,
    CudaGpu = 3,
};

inline const char* execution_backend_name(ExecutionBackendKind kind) noexcept {
    switch (kind) {
        case ExecutionBackendKind::Auto: return "auto";
        case ExecutionBackendKind::ScalarCpu: return "scalar_cpu";
        case ExecutionBackendKind::MojoCpu: return "mojo_cpu";
        case ExecutionBackendKind::CudaGpu: return "cuda_gpu";
    }
    return "unknown";
}

// RAII dynamic loader for the compiled Mojo CPU kernel library (libmate.so).
// Resolves exact C ABI symbols via dlopen/dlsym + std::memcpy (zero -Wpedantic warnings)
// and falls back cleanly when libmate.so is unavailable.
class MojoCpuLibrary {
public:
    using FwhtRowsFn = void (*)(float*, int64_t, int64_t, int64_t);
    using SignedFwhtRowsFn = void (*)(const float*, const int8_t*, float*, int64_t, int64_t, int64_t, int64_t);
    using RmsNormF32Fn = void (*)(const float*, const float*, float*, int64_t, int64_t, float, float);
    using RopeApplyFn = void (*)(float*, const int32_t*, int64_t, int64_t, int64_t, int64_t, float, int64_t);
    using SwigluFwdFn = void (*)(const float*, const float*, float*, int64_t);
    using ArgmaxF32Fn = int64_t (*)(const float*, int64_t);
    using CptcTqirGemvSimdFn = void (*)(
        const int8_t*, const float*, const uint8_t*, const float*, const int8_t*,
        float, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t
    );
    using CptcTqirDecodeTileI8SimdFn = void (*)(
        const uint8_t*, const int8_t*, int8_t*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t
    );
    using TrellisLinearFwdF32Fn = void (*)(
        const float*, const uint8_t*, const float*, const float*, const int8_t*,
        float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t
    );
    using HrqGemvPoolFn = int32_t (*)(
        int32_t, const uint8_t*, const uint16_t*, int64_t, const float*, float*,
        int32_t, int32_t, int32_t, int32_t, int32_t
    );
    using CpuPoolCreateFn = int64_t (*)(int64_t);
    using CpuPoolDestroyFn = void (*)(int64_t);

    MojoCpuLibrary() = default;
    ~MojoCpuLibrary() { unload(); }

    MojoCpuLibrary(const MojoCpuLibrary&) = delete;
    MojoCpuLibrary& operator=(const MojoCpuLibrary&) = delete;

    MojoCpuLibrary(MojoCpuLibrary&& other) noexcept { *this = std::move(other); }
    MojoCpuLibrary& operator=(MojoCpuLibrary&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        unload();
        handle_ = other.handle_;
        other.handle_ = nullptr;
        loaded_path_ = std::move(other.loaded_path_);
        fn_fwht_rows_ = other.fn_fwht_rows_;
        fn_signed_fwht_rows_ = other.fn_signed_fwht_rows_;
        fn_rmsnorm_f32_ = other.fn_rmsnorm_f32_;
        fn_rope_apply_ = other.fn_rope_apply_;
        fn_swiglu_fwd_ = other.fn_swiglu_fwd_;
        fn_argmax_f32_ = other.fn_argmax_f32_;
        fn_cptc_tqir_gemv_simd_ = other.fn_cptc_tqir_gemv_simd_;
        fn_cptc_tqir_decode_tile_i8_simd_ = other.fn_cptc_tqir_decode_tile_i8_simd_;
        fn_trellis_linear_fwd_f32_ = other.fn_trellis_linear_fwd_f32_;
        fn_hrq_gemv_pool_ = other.fn_hrq_gemv_pool_;
        fn_cpu_pool_create_ = other.fn_cpu_pool_create_;
        fn_cpu_pool_destroy_ = other.fn_cpu_pool_destroy_;
        other.clear_ptrs();
        return *this;
    }

    bool load(const std::string& explicit_path = "") {
        unload();
#if defined(__unix__) || defined(__APPLE__)
        std::vector<std::string> candidates;
        if (!explicit_path.empty()) {
            candidates.push_back(explicit_path);
        } else {
            if (const char* env_path = std::getenv("MATE_LIBMATE_PATH"); env_path && env_path[0] != '\0') {
                candidates.emplace_back(env_path);
            }
#ifdef MATE_DEFAULT_MOJO_LIB_PATH
            candidates.emplace_back(MATE_DEFAULT_MOJO_LIB_PATH);
#endif
            candidates.emplace_back("mate/libmate.so");
            candidates.emplace_back("./libmate.so");
            candidates.emplace_back("../lib/libmate.so");
            candidates.emplace_back("../../mate/libmate.so");
        }

        for (const auto& path : candidates) {
            if (path.empty()) {
                continue;
            }
            void* h = ::dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!h) {
                continue;
            }
            handle_ = h;
            loaded_path_ = path;
            resolve_symbols();
            if (has_any_core_symbol()) {
                return true;
            }
            unload();
        }
#else
        (void)explicit_path;
#endif
        return false;
    }

    void unload() noexcept {
#if defined(__unix__) || defined(__APPLE__)
        if (handle_) {
            ::dlclose(handle_);
            handle_ = nullptr;
        }
#endif
        loaded_path_.clear();
        clear_ptrs();
    }

    bool is_loaded() const noexcept { return handle_ != nullptr; }
    const std::string& loaded_path() const noexcept { return loaded_path_; }

    bool has_fwht() const noexcept { return fn_fwht_rows_ != nullptr; }
    bool has_signed_fwht() const noexcept { return fn_signed_fwht_rows_ != nullptr; }
    bool has_rmsnorm() const noexcept { return fn_rmsnorm_f32_ != nullptr; }
    bool has_rope() const noexcept { return fn_rope_apply_ != nullptr; }
    bool has_swiglu() const noexcept { return fn_swiglu_fwd_ != nullptr; }
    bool has_argmax() const noexcept { return fn_argmax_f32_ != nullptr; }
    bool has_cptc_tqir_gemv() const noexcept { return fn_cptc_tqir_gemv_simd_ != nullptr; }
    bool has_cptc_tqir_decode() const noexcept { return fn_cptc_tqir_decode_tile_i8_simd_ != nullptr; }
    bool has_trellis_linear() const noexcept { return fn_trellis_linear_fwd_f32_ != nullptr; }
    bool has_hrq_gemv_pool() const noexcept { return fn_hrq_gemv_pool_ != nullptr; }
    bool has_cpu_pool() const noexcept {
        return fn_cpu_pool_create_ != nullptr && fn_cpu_pool_destroy_ != nullptr;
    }

    bool fwht_rows(float* data, int64_t rows, int64_t cols, int64_t block_size) const {
        if (!fn_fwht_rows_ || !data || rows <= 0 || cols <= 0 || block_size <= 0) {
            return false;
        }
        fn_fwht_rows_(data, rows, cols, block_size);
        fwht_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool signed_fwht_rows(
        const float* src,
        const int8_t* signs,
        float* dst,
        int64_t rows,
        int64_t cols,
        int64_t block_size,
        int64_t inverse
    ) const {
        if (!fn_signed_fwht_rows_ || !src || !signs || !dst || rows <= 0 || cols <= 0 || block_size <= 0) {
            return false;
        }
        fn_signed_fwht_rows_(src, signs, dst, rows, cols, block_size, inverse);
        fwht_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool rmsnorm_f32(
        const float* x,
        const float* weight,
        float* out_y,
        int64_t rows,
        int64_t cols,
        float eps,
        float weight_offset = 0.0f
    ) const {
        if (!fn_rmsnorm_f32_ || !x || !weight || !out_y || rows <= 0 || cols <= 0) {
            return false;
        }
        fn_rmsnorm_f32_(x, weight, out_y, rows, cols, eps, weight_offset);
        rmsnorm_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool rope_apply(
        float* x,
        const int32_t* positions,
        int64_t batch,
        int64_t seq_len,
        int64_t n_heads,
        int64_t head_dim,
        float theta,
        int64_t inverse = 0
    ) const {
        if (!fn_rope_apply_ || !x || !positions || batch <= 0 || seq_len <= 0 || n_heads <= 0 || head_dim <= 0) {
            return false;
        }
        fn_rope_apply_(x, positions, batch, seq_len, n_heads, head_dim, theta, inverse);
        rope_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool swiglu_fwd(const float* gate, const float* up, float* out_y, int64_t n) const {
        if (!fn_swiglu_fwd_ || !gate || !up || !out_y || n <= 0) {
            return false;
        }
        fn_swiglu_fwd_(gate, up, out_y, n);
        swiglu_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool argmax_f32(const float* logits, int64_t vocab_size, int64_t& out_idx) const {
        if (!fn_argmax_f32_ || !logits || vocab_size <= 0) {
            return false;
        }
        out_idx = fn_argmax_f32_(logits, vocab_size);
        argmax_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool cptc_tqir_gemv_simd(
        const int8_t* x_i8,
        const float* x_scales,
        const uint8_t* packed_w,
        const float* tile_scales,
        const int8_t* lut_i8,
        float lut_i8_scale,
        float* y_out,
        int64_t batch_m,
        int64_t out_n,
        int64_t in_k,
        int64_t bits,
        int64_t trellis_depth,
        int64_t a0,
        int64_t a1,
        int64_t subspace_dim
    ) const {
        if (!fn_cptc_tqir_gemv_simd_ || !x_i8 || !x_scales || !packed_w || !tile_scales || !lut_i8 || !y_out) {
            return false;
        }
        fn_cptc_tqir_gemv_simd_(
            x_i8, x_scales, packed_w, tile_scales, lut_i8, lut_i8_scale, y_out,
            batch_m, out_n, in_k, bits, trellis_depth, a0, a1, subspace_dim
        );
        cptc_gemv_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool cptc_tqir_decode_tile_i8_simd(
        const uint8_t* packed,
        const int8_t* lut_i8,
        int8_t* out_buf,
        int64_t num_tiles,
        int64_t tile_len,
        int64_t bits,
        int64_t trellis_depth,
        int64_t a0,
        int64_t a1
    ) const {
        if (!fn_cptc_tqir_decode_tile_i8_simd_ || !packed || !lut_i8 || !out_buf) {
            return false;
        }
        fn_cptc_tqir_decode_tile_i8_simd_(
            packed, lut_i8, out_buf, num_tiles, tile_len, bits, trellis_depth, a0, a1
        );
        cptc_gemv_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool trellis_linear_fwd_f32(
        const float* x,
        const uint8_t* packed_w,
        const float* tile_scales,
        const float* lut_f32,
        const int8_t* signs_in,
        float* y_out,
        int64_t batch_m,
        int64_t out_n,
        int64_t in_k,
        int64_t bits,
        int64_t trellis_depth,
        int64_t a0,
        int64_t a1,
        int64_t subspace_dim
    ) const {
        if (!fn_trellis_linear_fwd_f32_ || !x || !packed_w || !tile_scales || !lut_f32 || !y_out) {
            return false;
        }
        fn_trellis_linear_fwd_f32_(
            x, packed_w, tile_scales, lut_f32, signs_in, y_out,
            batch_m, out_n, in_k, bits, trellis_depth, a0, a1, subspace_dim
        );
        cptc_gemv_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool hrq_gemv_pool(
        int32_t fmt,
        const uint8_t* packed_ptr,
        const uint16_t* scales_f16_ptr,
        int64_t signs_in_ptr,
        const float* x_f32_ptr,
        float* y_f32_ptr,
        int32_t n_out,
        int32_t k_in,
        int32_t m_batch,
        int32_t apply_fwht,
        int32_t n_threads,
        int32_t& out_rc
    ) const {
        if (!fn_hrq_gemv_pool_ || !packed_ptr || !scales_f16_ptr || !x_f32_ptr || !y_f32_ptr) {
            return false;
        }
        out_rc = fn_hrq_gemv_pool_(
            fmt, packed_ptr, scales_f16_ptr, signs_in_ptr, x_f32_ptr, y_f32_ptr,
            n_out, k_in, m_batch, apply_fwht, n_threads
        );
        hrq_gemv_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    int64_t create_cpu_pool(int64_t num_threads) const {
        if (!fn_cpu_pool_create_) {
            return 0;
        }
        return fn_cpu_pool_create_(num_threads);
    }

    void destroy_cpu_pool(int64_t pool_ptr) const {
        if (fn_cpu_pool_destroy_ && pool_ptr != 0) {
            fn_cpu_pool_destroy_(pool_ptr);
        }
    }

    uint64_t fwht_calls() const noexcept { return fwht_calls_.load(std::memory_order_relaxed); }
    uint64_t rmsnorm_calls() const noexcept { return rmsnorm_calls_.load(std::memory_order_relaxed); }
    uint64_t rope_calls() const noexcept { return rope_calls_.load(std::memory_order_relaxed); }
    uint64_t swiglu_calls() const noexcept { return swiglu_calls_.load(std::memory_order_relaxed); }
    uint64_t argmax_calls() const noexcept { return argmax_calls_.load(std::memory_order_relaxed); }
    uint64_t cptc_gemv_calls() const noexcept { return cptc_gemv_calls_.load(std::memory_order_relaxed); }
    uint64_t hrq_gemv_calls() const noexcept { return hrq_gemv_calls_.load(std::memory_order_relaxed); }

private:
    template <typename Fn>
    static void load_sym(void* handle, const char* name, Fn& out) noexcept {
        out = nullptr;
#if defined(__unix__) || defined(__APPLE__)
        if (!handle) {
            return;
        }
        void* raw = ::dlsym(handle, name);
        if (raw) {
            std::memcpy(&out, &raw, sizeof(out));
        }
#else
        (void)handle;
        (void)name;
#endif
    }

    void resolve_symbols() noexcept {
        load_sym(handle_, "mate_fwht_rows", fn_fwht_rows_);
        load_sym(handle_, "mate_signed_fwht_rows", fn_signed_fwht_rows_);
        load_sym(handle_, "mate_cpu_rmsnorm_f32", fn_rmsnorm_f32_);
        load_sym(handle_, "mate_rope_apply", fn_rope_apply_);
        load_sym(handle_, "mate_swiglu_fwd", fn_swiglu_fwd_);
        load_sym(handle_, "mate_cpu_argmax_f32", fn_argmax_f32_);
        load_sym(handle_, "mate_cptc_tqir_gemv_simd", fn_cptc_tqir_gemv_simd_);
        load_sym(handle_, "mate_cptc_tqir_decode_tile_i8_simd", fn_cptc_tqir_decode_tile_i8_simd_);
        load_sym(handle_, "mate_trellis_linear_fwd_f32", fn_trellis_linear_fwd_f32_);
        load_sym(handle_, "mate_hrq_gemv_pool", fn_hrq_gemv_pool_);
        load_sym(handle_, "mate_cpu_pool_create", fn_cpu_pool_create_);
        load_sym(handle_, "mate_cpu_pool_destroy", fn_cpu_pool_destroy_);
    }

    bool has_any_core_symbol() const noexcept {
        return fn_fwht_rows_ != nullptr ||
               fn_rmsnorm_f32_ != nullptr ||
               fn_rope_apply_ != nullptr ||
               fn_swiglu_fwd_ != nullptr ||
               fn_argmax_f32_ != nullptr ||
               fn_cptc_tqir_gemv_simd_ != nullptr;
    }

    void clear_ptrs() noexcept {
        fn_fwht_rows_ = nullptr;
        fn_signed_fwht_rows_ = nullptr;
        fn_rmsnorm_f32_ = nullptr;
        fn_rope_apply_ = nullptr;
        fn_swiglu_fwd_ = nullptr;
        fn_argmax_f32_ = nullptr;
        fn_cptc_tqir_gemv_simd_ = nullptr;
        fn_cptc_tqir_decode_tile_i8_simd_ = nullptr;
        fn_trellis_linear_fwd_f32_ = nullptr;
        fn_hrq_gemv_pool_ = nullptr;
        fn_cpu_pool_create_ = nullptr;
        fn_cpu_pool_destroy_ = nullptr;
    }

    void* handle_ = nullptr;
    std::string loaded_path_;
    FwhtRowsFn fn_fwht_rows_ = nullptr;
    SignedFwhtRowsFn fn_signed_fwht_rows_ = nullptr;
    RmsNormF32Fn fn_rmsnorm_f32_ = nullptr;
    RopeApplyFn fn_rope_apply_ = nullptr;
    SwigluFwdFn fn_swiglu_fwd_ = nullptr;
    ArgmaxF32Fn fn_argmax_f32_ = nullptr;
    CptcTqirGemvSimdFn fn_cptc_tqir_gemv_simd_ = nullptr;
    CptcTqirDecodeTileI8SimdFn fn_cptc_tqir_decode_tile_i8_simd_ = nullptr;
    TrellisLinearFwdF32Fn fn_trellis_linear_fwd_f32_ = nullptr;
    HrqGemvPoolFn fn_hrq_gemv_pool_ = nullptr;
    CpuPoolCreateFn fn_cpu_pool_create_ = nullptr;
    CpuPoolDestroyFn fn_cpu_pool_destroy_ = nullptr;

    mutable std::atomic<uint64_t> fwht_calls_{0};
    mutable std::atomic<uint64_t> rmsnorm_calls_{0};
    mutable std::atomic<uint64_t> rope_calls_{0};
    mutable std::atomic<uint64_t> swiglu_calls_{0};
    mutable std::atomic<uint64_t> argmax_calls_{0};
    mutable std::atomic<uint64_t> cptc_gemv_calls_{0};
    mutable std::atomic<uint64_t> hrq_gemv_calls_{0};
};

#ifdef MATE_HAS_CUDA
extern "C" {
int32_t mate_cuda_rt_device_available();
int32_t mate_cuda_rt_rmsnorm_f32(
    const float* x, const float* w, float* out,
    int32_t rows, int32_t cols, float eps, float weight_offset, void* stream
);
int32_t mate_cuda_rt_swiglu_f32(
    const float* gate, const float* up, float* out, int32_t n, void* stream
);
int32_t mate_cuda_rt_rope_f32(
    float* x, int32_t n_heads, int32_t head_dim, int32_t pos, float theta, void* stream
);
int32_t mate_cuda_rt_linear_f32(
    const float* x, const float* w, const float* svh, float* out,
    int32_t out_dim, int32_t in_dim, void* stream
);
int32_t mate_cuda_rt_argmax_f32(
    const float* logits, int32_t vocab_size, int32_t* out_idx, void* stream
);
}
#endif

// Optional pure-CUDA kernel dispatcher for bare-metal mate-serve.
// When built without MATE_HAS_CUDA, all checks return false with zero CUDA headers.
struct CudaKernelDispatcher {
    static constexpr bool compiled_with_cuda() noexcept {
#ifdef MATE_HAS_CUDA
        return true;
#else
        return false;
#endif
    }

    bool is_available() const noexcept {
#ifdef MATE_HAS_CUDA
        return mate_cuda_rt_device_available() != 0;
#else
        return false;
#endif
    }

    bool rmsnorm_f32(
        const float* x,
        const float* w,
        float* out,
        int32_t rows,
        int32_t cols,
        float eps,
        float weight_offset = 0.0f,
        void* stream = nullptr
    ) const {
#ifdef MATE_HAS_CUDA
        if (mate_cuda_rt_rmsnorm_f32(x, w, out, rows, cols, eps, weight_offset, stream) == 0) {
            cuda_dispatches_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
#else
        (void)x;
        (void)w;
        (void)out;
        (void)rows;
        (void)cols;
        (void)eps;
        (void)weight_offset;
        (void)stream;
        return false;
#endif
    }

    bool swiglu_f32(
        const float* gate,
        const float* up,
        float* out,
        int32_t n,
        void* stream = nullptr
    ) const {
#ifdef MATE_HAS_CUDA
        if (mate_cuda_rt_swiglu_f32(gate, up, out, n, stream) == 0) {
            cuda_dispatches_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
#else
        (void)gate;
        (void)up;
        (void)out;
        (void)n;
        (void)stream;
        return false;
#endif
    }

    bool rope_f32(
        float* x,
        int32_t n_heads,
        int32_t head_dim,
        int32_t pos,
        float theta,
        void* stream = nullptr
    ) const {
#ifdef MATE_HAS_CUDA
        if (mate_cuda_rt_rope_f32(x, n_heads, head_dim, pos, theta, stream) == 0) {
            cuda_dispatches_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
#else
        (void)x;
        (void)n_heads;
        (void)head_dim;
        (void)pos;
        (void)theta;
        (void)stream;
        return false;
#endif
    }

    bool linear_f32(
        const float* x,
        const float* w,
        const float* svh,
        float* out,
        int32_t out_dim,
        int32_t in_dim,
        void* stream = nullptr
    ) const {
#ifdef MATE_HAS_CUDA
        if (mate_cuda_rt_linear_f32(x, w, svh, out, out_dim, in_dim, stream) == 0) {
            cuda_dispatches_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
#else
        (void)x;
        (void)w;
        (void)svh;
        (void)out;
        (void)out_dim;
        (void)in_dim;
        (void)stream;
        return false;
#endif
    }

    bool argmax_f32(
        const float* logits,
        int32_t vocab_size,
        int32_t* out_idx,
        void* stream = nullptr
    ) const {
#ifdef MATE_HAS_CUDA
        if (mate_cuda_rt_argmax_f32(logits, vocab_size, out_idx, stream) == 0) {
            cuda_dispatches_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
#else
        (void)logits;
        (void)vocab_size;
        (void)out_idx;
        (void)stream;
        return false;
#endif
    }

    uint64_t dispatch_count() const noexcept {
        return cuda_dispatches_.load(std::memory_order_relaxed);
    }

private:
    mutable std::atomic<uint64_t> cuda_dispatches_{0};
};

struct Wave1BackendOptions {
    std::string model_dir;
    std::string model_alias;
    int32_t max_kv_pages = 256;
    int32_t page_size = 32;
    bool require_64b_aligned = false;

    // Sprint 4 U27: Mojo CPU libmate.so & optional CUDA dispatch options.
    std::string mojo_lib_path;
    bool enable_mojo_cpu = true;
    bool enable_cuda = true;
    ExecutionBackendKind preferred_backend = ExecutionBackendKind::Auto;
};

// Wave 1 C++20 StepBackend integrating SafetensorsMmap, VramArena, KvPagePool,
// HfTokenizer, JinjaTemplate, CudaGraphRunner, MojoCpuLibrary, CudaKernelDispatcher,
// and an exact CPU reference forward.
class Wave1Backend final : public StepBackend {
public:
    explicit Wave1Backend(const Wave1BackendOptions& opts)
        : opts_(opts) {
        namespace fs = std::filesystem;
        config_ = ModelConfig::from_hf_config_json(opts_.model_dir);
        model_id_ = !opts_.model_alias.empty()
                        ? opts_.model_alias
                        : fs::path(opts_.model_dir).filename().string();
        if (model_id_.empty()) {
            model_id_ = opts_.model_dir;
        }

        loader_.load(opts_.model_dir, weight_arena_, opts_.require_64b_aligned, nullptr);

        // Allocate scratch arena and KV cache page pool.
        const int32_t n_layers = std::max<int32_t>(1, config_.num_hidden_layers);
        const int32_t n_kv_heads = std::max<int32_t>(1, config_.num_key_value_heads);
        const int32_t hdim = std::max<int32_t>(1, config_.head_dim);
        const int32_t page_toks = std::max<int32_t>(1, opts_.page_size);
        const int32_t num_pages = std::max<int32_t>(1, opts_.max_kv_pages);
        // 2 (K and V) * n_layers * page_toks * n_kv_heads * hdim * sizeof(float).
        const size_t page_bytes =
            2u * static_cast<size_t>(n_layers) * static_cast<size_t>(page_toks) *
            static_cast<size_t>(n_kv_heads) * static_cast<size_t>(hdim) * sizeof(float);
        kv_pool_.init_owned(static_cast<uint32_t>(num_pages), page_bytes, kDefaultArenaAlignment);

        const size_t scratch_bytes =
            align_up(static_cast<size_t>(std::max<int32_t>(64, config_.hidden_size)) * 64u * sizeof(float),
                     kDefaultArenaAlignment);
        scratch_arena_.init(scratch_bytes);

        init_execution_backend();
        load_tokenizer_and_template(opts_.model_dir);
    }

    std::string model_name() const override { return model_id_; }
    int32_t eos_token_id() const override { return config_.eos_token_id; }

    const ModelConfig& config() const noexcept { return config_; }
    const Wave1CheckpointLoader& loader() const noexcept { return loader_; }
    const CudaGraphRunner& graph_runner() const noexcept { return graph_runner_; }
    const VramArena& weight_arena() const noexcept { return weight_arena_; }
    const KvPagePool& kv_pool() const noexcept { return kv_pool_; }
    bool has_tokenizer() const noexcept { return tokenizer_ != nullptr; }
    bool has_chat_template() const noexcept { return chat_template_ != nullptr; }
    uint64_t chat_template_renders() const noexcept { return chat_template_renders_.load(); }

    ExecutionBackendKind active_backend() const noexcept { return active_backend_; }
    const MojoCpuLibrary& mojo_lib() const noexcept { return mojo_lib_; }
    const CudaKernelDispatcher& cuda_dispatcher() const noexcept { return cuda_dispatcher_; }

    bool dispatch_fwht_rows(float* data, int64_t rows, int64_t cols, int64_t block_size) const {
        return mojo_lib_.fwht_rows(data, rows, cols, block_size);
    }

    bool dispatch_cptc_tqir_gemv_simd(
        const int8_t* x_i8,
        const float* x_scales,
        const uint8_t* packed_w,
        const float* tile_scales,
        const int8_t* lut_i8,
        float lut_i8_scale,
        float* y_out,
        int64_t batch_m,
        int64_t out_n,
        int64_t in_k,
        int64_t bits,
        int64_t trellis_depth,
        int64_t a0,
        int64_t a1,
        int64_t subspace_dim
    ) const {
        return mojo_lib_.cptc_tqir_gemv_simd(
            x_i8, x_scales, packed_w, tile_scales, lut_i8, lut_i8_scale, y_out,
            batch_m, out_n, in_k, bits, trellis_depth, a0, a1, subspace_dim
        );
    }

    std::string render_chat_messages(
        const std::vector<std::pair<std::string, std::string>>& messages,
        bool add_generation_prompt = true
    ) const {
        if (!chat_template_) {
            std::ostringstream oss;
            for (const auto& m : messages) {
                oss << m.first << ": " << m.second << "\n";
            }
            return oss.str();
        }
        JinjaArray arr;
        arr.reserve(messages.size());
        for (const auto& m : messages) {
            JinjaObject msg_obj;
            msg_obj.emplace_back("role", JinjaValue::from_string(m.first));
            msg_obj.emplace_back("content", JinjaValue::from_string(m.second));
            arr.push_back(JinjaValue::from_object(std::move(msg_obj)));
        }
        JinjaObject ctx;
        ctx.emplace_back("messages", JinjaValue::from_array(std::move(arr)));
        ctx.emplace_back("add_generation_prompt", JinjaValue::from_bool(add_generation_prompt));
        ctx.emplace_back("bos_token", JinjaValue::from_string(bos_token_str_));
        ctx.emplace_back("eos_token", JinjaValue::from_string(eos_token_str_));
        chat_template_renders_.fetch_add(1);
        return chat_template_->render(JinjaValue::from_object(std::move(ctx)));
    }

    std::vector<int32_t> tokenize(const std::string& text) const override {
        std::string input = text;
        bool add_special = true;
        if (chat_template_) {
            std::vector<std::pair<std::string, std::string>> parsed;
            if (try_parse_chat_lines(text, parsed)) {
                input = render_chat_messages(parsed, true);
                add_special = false;
            }
        }
        if (tokenizer_) {
            auto ids = tokenizer_->encode(input, add_special);
            if (ids.empty()) {
                ids.push_back(config_.bos_token_id);
            }
            return ids;
        }
        // Fallback when tokenizer.json is absent.
        std::vector<int32_t> ids;
        ids.push_back(config_.bos_token_id);
        const int32_t vocab = std::max<int32_t>(4, config_.vocab_size);
        for (unsigned char c : input) {
            ids.push_back(static_cast<int32_t>(3 + (static_cast<int32_t>(c) % (vocab - 3))));
        }
        return ids;
    }

    std::string detokenize(int32_t token_id) const override {
        if (config_.is_eos(token_id)) {
            return "";
        }
        if (tokenizer_) {
            return tokenizer_->decode({token_id}, true);
        }
        return " tok" + std::to_string(token_id);
    }

    std::vector<StepTokenResult> run_step(const BatchStep& step) override {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<StepTokenResult> out;
        out.reserve(step.size());

        const int32_t batch_size = static_cast<int32_t>(step.size());
        graph_runner_.run_or_replay(batch_size, [&](void* /*stream*/) {
            for (size_t i = 0; i < step.prefill_reqs.size(); ++i) {
                const auto& req = step.prefill_reqs[i];
                if (i < step.prefill_chunk_lens.size() && step.prefill_chunk_lens[i] > 0) {
                    const int32_t offset =
                        (i < step.prefill_chunk_offsets.size()) ? step.prefill_chunk_offsets[i] : 0;
                    const int32_t len = step.prefill_chunk_lens[i];
                    const bool is_final =
                        (i < step.prefill_is_final_chunk.size()) ? step.prefill_is_final_chunk[i] : true;
                    out.push_back(run_prefill_chunk_for(*req, offset, len, is_final));
                } else {
                    out.push_back(run_prefill_for(*req));
                }
            }
            for (const auto& req : step.decode_reqs) {
                out.push_back(run_decode_for(*req));
            }
        });
        return out;
    }

private:
    struct SeqKvState {
        std::vector<int32_t> page_ids;
        int32_t seq_len = 0;
        std::mt19937_64 rng;
    };

    static bool try_parse_chat_lines(
        const std::string& text,
        std::vector<std::pair<std::string, std::string>>& out
    ) {
        out.clear();
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            const size_t colon = line.find(": ");
            if (colon == std::string::npos) {
                out.clear();
                return false;
            }
            const std::string role = line.substr(0, colon);
            if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
                out.clear();
                return false;
            }
            out.emplace_back(role, line.substr(colon + 2));
        }
        return !out.empty();
    }

    void load_tokenizer_and_template(const std::string& model_dir) {
        namespace fs = std::filesystem;
        const fs::path dir = fs::is_directory(model_dir)
                                 ? fs::path(model_dir)
                                 : fs::path(model_dir).parent_path();

        const fs::path tok_path = dir / "tokenizer.json";
        if (fs::exists(tok_path)) {
            tokenizer_ = std::make_unique<HfTokenizer>(HfTokenizer::from_file(tok_path.string()));
        }

        std::string tmpl_src;
        const fs::path jinja_path = dir / "chat_template.jinja";
        if (fs::exists(jinja_path)) {
            std::ifstream ifs(jinja_path, std::ios::binary);
            std::ostringstream oss;
            oss << ifs.rdbuf();
            tmpl_src = oss.str();
        }

        const fs::path tok_cfg_path = dir / "tokenizer_config.json";
        if (fs::exists(tok_cfg_path)) {
            std::ifstream ifs(tok_cfg_path, std::ios::binary);
            std::ostringstream oss;
            oss << ifs.rdbuf();
            try {
                const json::Value tcfg = json::parse(oss.str());
                if (tcfg.is_object()) {
                    if (tmpl_src.empty()) {
                        if (const auto* ct = tcfg.find("chat_template"); ct && ct->is_string()) {
                            tmpl_src = ct->str_val;
                        }
                    }
                    if (const auto* bt = tcfg.find("bos_token"); bt && bt->is_string()) {
                        bos_token_str_ = bt->str_val;
                    }
                    if (const auto* et = tcfg.find("eos_token"); et && et->is_string()) {
                        eos_token_str_ = et->str_val;
                    }
                }
            } catch (...) {
                // Ignore malformed optional tokenizer_config.json fields.
            }
        }

        if (!tmpl_src.empty()) {
            chat_template_ = std::make_unique<JinjaTemplate>(tmpl_src);
        }
    }

    void release_seq(uint64_t req_id) {
        auto it = seq_states_.find(req_id);
        if (it == seq_states_.end()) return;
        for (int32_t pid : it->second.page_ids) {
            kv_pool_.free_page(pid);
        }
        seq_states_.erase(it);
    }

    float* kv_slot_ptr(SeqKvState& st, int32_t layer, int32_t pos, bool is_v) {
        const int32_t page_toks = std::max<int32_t>(1, opts_.page_size);
        const size_t page_idx = static_cast<size_t>(pos / page_toks);
        const size_t in_page = static_cast<size_t>(pos % page_toks);
        while (st.page_ids.size() <= page_idx) {
            const int32_t pid = kv_pool_.alloc_page();
            if (pid == KvPagePool::kInvalidPage) {
                return nullptr;
            }
            st.page_ids.push_back(pid);
        }
        auto* base = static_cast<float*>(kv_pool_.page_ptr(st.page_ids[page_idx]));
        if (!base) return nullptr;
        const size_t kv_dim = static_cast<size_t>(config_.num_key_value_heads) *
                              static_cast<size_t>(config_.head_dim);
        const size_t per_layer = 2u * static_cast<size_t>(page_toks) * kv_dim;
        const size_t layer_off = static_cast<size_t>(layer) * per_layer;
        const size_t kv_off = is_v ? (static_cast<size_t>(page_toks) * kv_dim) : 0u;
        return base + layer_off + kv_off + in_page * kv_dim;
    }

    void init_execution_backend() {
        active_backend_ = ExecutionBackendKind::ScalarCpu;
        if (opts_.preferred_backend == ExecutionBackendKind::ScalarCpu) {
            return;
        }
        if ((opts_.preferred_backend == ExecutionBackendKind::Auto ||
             opts_.preferred_backend == ExecutionBackendKind::CudaGpu) &&
            opts_.enable_cuda && cuda_dispatcher_.is_available()) {
            active_backend_ = ExecutionBackendKind::CudaGpu;
            return;
        }
        if ((opts_.preferred_backend == ExecutionBackendKind::Auto ||
             opts_.preferred_backend == ExecutionBackendKind::MojoCpu) &&
            opts_.enable_mojo_cpu && mojo_lib_.load(opts_.mojo_lib_path)) {
            active_backend_ = ExecutionBackendKind::MojoCpu;
        }
    }

    void apply_rms_norm(
        const float* x,
        const StagedTensor* weight,
        float* out,
        int32_t dim,
        float eps,
        bool add_one_offset
    ) const {
        if (active_backend_ == ExecutionBackendKind::MojoCpu && mojo_lib_.has_rmsnorm()) {
            const float offset = add_one_offset ? 1.0f : 0.0f;
            if (detail::is_float_tensor(weight) && weight->dtype == "F32") {
                if (mojo_lib_.rmsnorm_f32(
                        x,
                        static_cast<const float*>(weight->device_ptr),
                        out,
                        1,
                        static_cast<int64_t>(dim),
                        eps,
                        offset)) {
                    return;
                }
            } else {
                std::vector<float> w_tmp(static_cast<size_t>(dim), 1.0f);
                float eff_offset = 0.0f;
                if (detail::is_float_tensor(weight)) {
                    for (int32_t i = 0; i < dim; ++i) {
                        w_tmp[static_cast<size_t>(i)] =
                            detail::read_staged_elem(*weight, static_cast<size_t>(i));
                    }
                    eff_offset = offset;
                }
                if (mojo_lib_.rmsnorm_f32(
                        x,
                        w_tmp.data(),
                        out,
                        1,
                        static_cast<int64_t>(dim),
                        eps,
                        eff_offset)) {
                    return;
                }
            }
        }
        detail::rms_norm(x, weight, out, dim, eps, add_one_offset);
    }

    void apply_rope(
        float* vec,
        int32_t num_heads,
        int32_t head_dim,
        int32_t pos,
        float theta
    ) const {
        if (active_backend_ == ExecutionBackendKind::MojoCpu && mojo_lib_.has_rope()) {
            const int32_t pos_arr[1] = {pos};
            if (mojo_lib_.rope_apply(
                    vec,
                    pos_arr,
                    1,
                    1,
                    static_cast<int64_t>(num_heads),
                    static_cast<int64_t>(head_dim),
                    theta,
                    0)) {
                return;
            }
        }
        detail::apply_rope_inplace(vec, num_heads, head_dim, pos, theta);
    }

    void forward_token_cpu(SeqKvState& st, int32_t token_id, std::vector<float>& logits_out) {
        const int32_t hidden = std::max<int32_t>(1, config_.hidden_size);
        const int32_t vocab = std::max<int32_t>(1, config_.vocab_size);
        const int32_t n_layers = std::max<int32_t>(0, config_.num_hidden_layers);
        const int32_t n_heads = std::max<int32_t>(1, config_.num_attention_heads);
        const int32_t n_kv_heads = std::max<int32_t>(1, config_.num_key_value_heads);
        const int32_t head_dim = std::max<int32_t>(1, config_.head_dim);
        const int32_t kv_dim = n_kv_heads * head_dim;
        const int32_t q_dim = n_heads * head_dim;
        const int32_t inter = std::max<int32_t>(1, config_.intermediate_size);
        const int32_t pos = st.seq_len;

        std::vector<float> h(static_cast<size_t>(hidden), 0.0f);
        const StagedTensor* embed = loader_.find_tensor("model.embed_tokens.weight");
        const int32_t safe_tok = (token_id >= 0 && token_id < vocab) ? token_id : 0;
        if (detail::is_float_tensor(embed)) {
            const size_t row_off = static_cast<size_t>(safe_tok) * static_cast<size_t>(hidden);
            for (int32_t i = 0; i < hidden; ++i) {
                h[static_cast<size_t>(i)] = detail::read_staged_elem(*embed, row_off + static_cast<size_t>(i));
            }
        } else {
            // Deterministic fallback if checkpoint has no float embedding table.
            for (int32_t i = 0; i < hidden; ++i) {
                h[static_cast<size_t>(i)] =
                    std::sin(static_cast<float>((safe_tok + 1) * (i + 1)) * 0.1f);
            }
        }

        std::vector<float> norm_buf(static_cast<size_t>(hidden), 0.0f);
        std::vector<float> q(static_cast<size_t>(q_dim), 0.0f);
        std::vector<float> k(static_cast<size_t>(kv_dim), 0.0f);
        std::vector<float> v(static_cast<size_t>(kv_dim), 0.0f);
        std::vector<float> attn_out(static_cast<size_t>(q_dim), 0.0f);
        std::vector<float> proj_out(static_cast<size_t>(hidden), 0.0f);
        std::vector<float> gate(static_cast<size_t>(inter), 0.0f);
        std::vector<float> up(static_cast<size_t>(inter), 0.0f);
        std::vector<float> swiglu_out(static_cast<size_t>(inter), 0.0f);

        const bool gemma_norm_offset = (config_.arch == ArchKind::Gemma4);
        const int32_t repeats = (config_.arch == ArchKind::LoopedMoe)
                                    ? std::max<int32_t>(1, config_.num_recurrent_steps)
                                    : 1;

        for (int32_t rep = 0; rep < repeats; ++rep) {
            for (int32_t layer = 0; layer < n_layers; ++layer) {
                const std::string pfx = "model.layers." + std::to_string(layer) + ".";
                const StagedTensor* w_q = loader_.find_tensor(pfx + "self_attn.q_proj.weight");
                const StagedTensor* w_k = loader_.find_tensor(pfx + "self_attn.k_proj.weight");
                const StagedTensor* w_v = loader_.find_tensor(pfx + "self_attn.v_proj.weight");
                const StagedTensor* w_o = loader_.find_tensor(pfx + "self_attn.o_proj.weight");
                const StagedTensor* in_ln = loader_.find_tensor(pfx + "input_layernorm.weight");

                if (detail::is_float_tensor(w_q) && detail::is_float_tensor(w_k) &&
                    detail::is_float_tensor(w_o)) {
                    apply_rms_norm(h.data(), in_ln, norm_buf.data(), hidden, config_.rms_norm_eps, gemma_norm_offset);
                    detail::linear_matvec(norm_buf.data(), *w_q, q.data(), q_dim, hidden,
                                          loader_.find_tensor(pfx + "self_attn.q_proj.svh"));
                    detail::linear_matvec(norm_buf.data(), *w_k, k.data(), kv_dim, hidden,
                                          loader_.find_tensor(pfx + "self_attn.k_proj.svh"));
                    if (config_.attention_k_eq_v && !detail::is_float_tensor(w_v)) {
                        v = k;
                    } else if (detail::is_float_tensor(w_v)) {
                        detail::linear_matvec(norm_buf.data(), *w_v, v.data(), kv_dim, hidden,
                                              loader_.find_tensor(pfx + "self_attn.v_proj.svh"));
                    } else {
                        v = k;
                    }

                    apply_rope(q.data(), n_heads, head_dim, pos, config_.rope_theta);
                    apply_rope(k.data(), n_kv_heads, head_dim, pos, config_.rope_theta);

                    float* k_dst = kv_slot_ptr(st, layer, pos, false);
                    float* v_dst = kv_slot_ptr(st, layer, pos, true);
                    if (k_dst && v_dst) {
                        std::memcpy(k_dst, k.data(), static_cast<size_t>(kv_dim) * sizeof(float));
                        std::memcpy(v_dst, v.data(), static_cast<size_t>(kv_dim) * sizeof(float));
                    }

                    const int32_t gqa_ratio = std::max<int32_t>(1, n_heads / n_kv_heads);
                    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
                    std::fill(attn_out.begin(), attn_out.end(), 0.0f);

                    std::vector<float> scores(static_cast<size_t>(pos + 1), 0.0f);
                    for (int32_t head = 0; head < n_heads; ++head) {
                        const int32_t kv_head = head / gqa_ratio;
                        const float* qh = q.data() + static_cast<size_t>(head) * static_cast<size_t>(head_dim);
                        float max_s = -std::numeric_limits<float>::infinity();
                        for (int32_t t = 0; t <= pos; ++t) {
                            const float* kt = kv_slot_ptr(st, layer, t, false);
                            double dot = 0.0;
                            if (kt) {
                                const float* kh = kt + static_cast<size_t>(kv_head) * static_cast<size_t>(head_dim);
                                for (int32_t d = 0; d < head_dim; ++d) {
                                    dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
                                }
                            }
                            const float s = static_cast<float>(dot) * inv_sqrt_d;
                            scores[static_cast<size_t>(t)] = s;
                            if (s > max_s) max_s = s;
                        }
                        double denom = 0.0;
                        for (int32_t t = 0; t <= pos; ++t) {
                            scores[static_cast<size_t>(t)] = std::exp(scores[static_cast<size_t>(t)] - max_s);
                            denom += static_cast<double>(scores[static_cast<size_t>(t)]);
                        }
                        const float inv_denom = denom > 0.0 ? static_cast<float>(1.0 / denom) : 0.0f;
                        float* oh = attn_out.data() + static_cast<size_t>(head) * static_cast<size_t>(head_dim);
                        for (int32_t t = 0; t <= pos; ++t) {
                            const float w_att = scores[static_cast<size_t>(t)] * inv_denom;
                            const float* vt = kv_slot_ptr(st, layer, t, true);
                            if (vt) {
                                const float* vh = vt + static_cast<size_t>(kv_head) * static_cast<size_t>(head_dim);
                                for (int32_t d = 0; d < head_dim; ++d) {
                                    oh[d] += w_att * vh[d];
                                }
                            }
                        }
                    }

                    detail::linear_matvec(attn_out.data(), *w_o, proj_out.data(), hidden, q_dim,
                                          loader_.find_tensor(pfx + "self_attn.o_proj.svh"));
                    for (int32_t i = 0; i < hidden; ++i) {
                        h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];
                    }
                }

                const StagedTensor* w_gate = loader_.find_tensor(pfx + "mlp.gate_proj.weight");
                const StagedTensor* w_up = loader_.find_tensor(pfx + "mlp.up_proj.weight");
                const StagedTensor* w_down = loader_.find_tensor(pfx + "mlp.down_proj.weight");
                const StagedTensor* post_ln = loader_.find_tensor(pfx + "post_attention_layernorm.weight");

                if (detail::is_float_tensor(w_gate) && detail::is_float_tensor(w_up) &&
                    detail::is_float_tensor(w_down)) {
                    apply_rms_norm(h.data(), post_ln, norm_buf.data(), hidden, config_.rms_norm_eps, gemma_norm_offset);
                    detail::linear_matvec(norm_buf.data(), *w_gate, gate.data(), inter, hidden,
                                          loader_.find_tensor(pfx + "mlp.gate_proj.svh"));
                    detail::linear_matvec(norm_buf.data(), *w_up, up.data(), inter, hidden,
                                          loader_.find_tensor(pfx + "mlp.up_proj.svh"));
                    const float* down_in = gate.data();
                    if (active_backend_ == ExecutionBackendKind::MojoCpu &&
                        mojo_lib_.swiglu_fwd(gate.data(), up.data(), swiglu_out.data(), static_cast<int64_t>(inter))) {
                        down_in = swiglu_out.data();
                    } else {
                        for (int32_t i = 0; i < inter; ++i) {
                            const float g = gate[static_cast<size_t>(i)];
                            const float silu = g / (1.0f + std::exp(-g));
                            gate[static_cast<size_t>(i)] = silu * up[static_cast<size_t>(i)];
                        }
                    }
                    detail::linear_matvec(down_in, *w_down, proj_out.data(), hidden, inter,
                                          loader_.find_tensor(pfx + "mlp.down_proj.svh"));
                    for (int32_t i = 0; i < hidden; ++i) {
                        h[static_cast<size_t>(i)] += proj_out[static_cast<size_t>(i)];
                    }
                }

                if (config_.has_layer_scalar) {
                    const StagedTensor* ls = loader_.find_tensor(pfx + "layer_scalar");
                    if (detail::is_float_tensor(ls)) {
                        const float scale = detail::read_staged_elem(*ls, 0);
                        for (int32_t i = 0; i < hidden; ++i) {
                            h[static_cast<size_t>(i)] *= scale;
                        }
                    }
                }
            }
        }

        const StagedTensor* final_ln = loader_.find_tensor("model.norm.weight");
        apply_rms_norm(h.data(), final_ln, norm_buf.data(), hidden, config_.rms_norm_eps, gemma_norm_offset);

        logits_out.assign(static_cast<size_t>(vocab), 0.0f);
        const StagedTensor* lm_head = loader_.find_tensor("lm_head.weight");
        if (!detail::is_float_tensor(lm_head) && config_.tie_word_embeddings) {
            lm_head = embed;
        }
        if (detail::is_float_tensor(lm_head)) {
            detail::linear_matvec(norm_buf.data(), *lm_head, logits_out.data(), vocab, hidden,
                                  loader_.find_tensor("lm_head.svh"));
        } else {
            for (int32_t v_idx = 0; v_idx < vocab; ++v_idx) {
                logits_out[static_cast<size_t>(v_idx)] =
                    norm_buf[static_cast<size_t>(v_idx % hidden)];
            }
        }

        if (config_.final_logit_softcapping > 0.0f) {
            const float cap = config_.final_logit_softcapping;
            for (float& l : logits_out) {
                l = cap * std::tanh(l / cap);
            }
        }

        st.seq_len += 1;
    }

    std::pair<int32_t, float> sample_token(
        const std::vector<float>& logits,
        const RequestState& req,
        std::mt19937_64& rng
    ) const {
        if (logits.empty()) {
            return {config_.eos_token_id, 1.0f};
        }

        float max_l = logits[0];
        int32_t argmax = 0;
        bool used_mojo_argmax = false;
        if (active_backend_ == ExecutionBackendKind::MojoCpu && mojo_lib_.has_argmax()) {
            int64_t idx = 0;
            if (mojo_lib_.argmax_f32(logits.data(), static_cast<int64_t>(logits.size()), idx) &&
                idx >= 0 && static_cast<size_t>(idx) < logits.size()) {
                argmax = static_cast<int32_t>(idx);
                max_l = logits[static_cast<size_t>(argmax)];
                used_mojo_argmax = true;
            }
        }
        if (!used_mojo_argmax) {
            for (size_t i = 1; i < logits.size(); ++i) {
                if (logits[i] > max_l) {
                    max_l = logits[i];
                    argmax = static_cast<int32_t>(i);
                }
            }
        }

        const float temp = req.temperature;
        const float inv_t = (temp > 0.0f) ? (1.0f / temp) : 1.0f;
        std::vector<float> probs(logits.size(), 0.0f);
        double sum_p = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            const float p = std::exp((logits[i] - max_l) * inv_t);
            probs[i] = p;
            sum_p += static_cast<double>(p);
        }
        const float inv_sum = sum_p > 0.0 ? static_cast<float>(1.0 / sum_p) : 1.0f;
        for (float& p : probs) {
            p *= inv_sum;
        }
        const float top1_prob = probs[static_cast<size_t>(argmax)];

        if (temp <= 0.0f) {
            return {argmax, top1_prob};
        }

        // Apply min_p and top_p filtering.
        std::vector<std::pair<float, int32_t>> sorted;
        sorted.reserve(probs.size());
        const float min_thresh = req.min_p > 0.0f ? req.min_p * top1_prob : 0.0f;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] >= min_thresh) {
                sorted.emplace_back(probs[i], static_cast<int32_t>(i));
            }
        }
        if (sorted.empty()) {
            return {argmax, top1_prob};
        }
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });

        const float top_p = (req.top_p > 0.0f && req.top_p < 1.0f) ? req.top_p : 1.0f;
        float cum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < sorted.size(); ++i) {
            cum += sorted[i].first;
            keep = i + 1;
            if (cum >= top_p) break;
        }
        sorted.resize(keep);

        std::uniform_real_distribution<float> dist(0.0f, cum);
        const float r = dist(rng);
        float acc = 0.0f;
        for (const auto& kv : sorted) {
            acc += kv.first;
            if (r <= acc) {
                return {kv.second, top1_prob};
            }
        }
        return {sorted.back().second, top1_prob};
    }

    StepTokenResult run_prefill_chunk_for(
        const RequestState& req,
        int32_t chunk_offset,
        int32_t chunk_len,
        bool is_final_chunk
    ) {
        if (chunk_offset <= 0 || seq_states_.find(req.req_id) == seq_states_.end()) {
            release_seq(req.req_id);
            auto& init_st = seq_states_[req.req_id];
            init_st.seq_len = 0;
            init_st.rng.seed(0x9E3779B97F4A7C15ULL ^ req.req_id);
        }
        SeqKvState& st = seq_states_[req.req_id];

        std::vector<float> logits;
        int32_t processed = 0;
        if (req.prompt_tokens.empty()) {
            forward_token_cpu(st, config_.bos_token_id, logits);
            processed = 1;
        } else {
            const int32_t total = static_cast<int32_t>(req.prompt_tokens.size());
            const int32_t start = std::clamp<int32_t>(chunk_offset, 0, total);
            const int32_t end = std::clamp<int32_t>(start + std::max<int32_t>(1, chunk_len), start, total);
            for (int32_t idx = start; idx < end; ++idx) {
                forward_token_cpu(st, req.prompt_tokens[static_cast<size_t>(idx)], logits);
                processed += 1;
            }
        }

        StepTokenResult res;
        res.req_id = req.req_id;
        res.prefill_tokens_processed = processed;
        res.prefill_complete = is_final_chunk;
        if (!is_final_chunk) {
            return res;
        }

        const auto [next_tok, top1_prob] = sample_token(logits, req, st.rng);
        res.tokens.push_back(next_tok);
        res.hit_eos = config_.is_eos(next_tok);
        res.draft_probs = {top1_prob};
        if (res.hit_eos || req.max_tokens <= 1) {
            release_seq(req.req_id);
        }
        return res;
    }

    StepTokenResult run_prefill_for(const RequestState& req) {
        const int32_t total = std::max<int32_t>(1, static_cast<int32_t>(req.prompt_tokens.size()));
        return run_prefill_chunk_for(req, 0, total, true);
    }

    StepTokenResult run_decode_for(const RequestState& req) {
        auto it = seq_states_.find(req.req_id);
        if (it == seq_states_.end()) {
            return run_prefill_for(req);
        }
        SeqKvState& st = it->second;
        const int32_t last_tok = !req.generated_tokens.empty()
                                     ? req.generated_tokens.back()
                                     : config_.bos_token_id;
        std::vector<float> logits;
        forward_token_cpu(st, last_tok, logits);

        const auto [next_tok, top1_prob] = sample_token(logits, req, st.rng);
        StepTokenResult res;
        res.req_id = req.req_id;
        res.tokens.push_back(next_tok);
        res.hit_eos = config_.is_eos(next_tok);
        res.draft_probs = {top1_prob};
        const int32_t next_gen_count = static_cast<int32_t>(req.generated_tokens.size()) + 1;
        if (res.hit_eos || next_gen_count >= req.max_tokens) {
            release_seq(req.req_id);
        }
        return res;
    }

    Wave1BackendOptions opts_;
    ModelConfig config_;
    std::string model_id_;
    VramArena weight_arena_;
    VramArena scratch_arena_;
    KvPagePool kv_pool_;
    Wave1CheckpointLoader loader_;
    CudaGraphRunner graph_runner_;
    MojoCpuLibrary mojo_lib_;
    CudaKernelDispatcher cuda_dispatcher_;
    ExecutionBackendKind active_backend_ = ExecutionBackendKind::ScalarCpu;
    std::unique_ptr<HfTokenizer> tokenizer_;
    std::unique_ptr<JinjaTemplate> chat_template_;
    std::string bos_token_str_;
    std::string eos_token_str_;
    mutable std::atomic<uint64_t> chat_template_renders_{0};
    std::mutex mu_;
    std::unordered_map<uint64_t, SeqKvState> seq_states_;
};

}  // namespace mate::runtime
