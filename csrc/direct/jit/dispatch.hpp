#pragma once

#include <string>

namespace ascend_deepep::direct_jit {

void prepare(const std::string& package_root, bool udma, bool token_schedule);
void require_prepared(bool udma, bool token_schedule);

}  // namespace ascend_deepep::direct_jit
