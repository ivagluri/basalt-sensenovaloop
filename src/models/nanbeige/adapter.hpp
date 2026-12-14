// src/models/nanbeige/adapter.hpp - the nanbeige (Nanbeige 4) adapter.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::nanbeige {
std::unique_ptr<model::ModelAdapter> make_adapter();
}  // namespace basalt::models::nanbeige
