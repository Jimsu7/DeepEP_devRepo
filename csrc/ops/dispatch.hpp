// Copyright (c) 2026, Lu Lu
// Modified by lishaoxun 2026

#pragma once
#include <pybind11/pybind11.h>
#include <string>
namespace deepep {
void initialize_mesh_ht_jit(const std::string& package_root);
void bind_dispatch(pybind11::module_& module);
}  // namespace deepep
