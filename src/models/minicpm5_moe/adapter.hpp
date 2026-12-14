// src/models/minicpm5_moe/adapter.hpp - the minicpm5_moe adapter (openbmb's MiniCPM5 mixture of experts).
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::minicpm5_moe {
std::unique_ptr<model::ModelAdapter> make_adapter();
}  // namespace basalt::models::minicpm5_moe
