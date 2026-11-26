#pragma once

#include <torch/extension.h>

namespace loom_moe {

void register_moe_ops(pybind11::module_& m);

}  // namespace loom_moe
