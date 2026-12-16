// src/models/ling3/adapter.hpp - the ling3 adapter (inclusionAI's Ling 3.0 hybrid, Ling-3.0-tiny).
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::ling3 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}  // namespace basalt::models::ling3
