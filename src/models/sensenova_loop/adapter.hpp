// src/models/sensenova_loop/adapter.hpp - the sensenova_loop (SenseNova Loop) adapter.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::sensenova_loop {
std::unique_ptr<model::ModelAdapter> make_adapter();
}  // namespace basalt::models::sensenova_loop
