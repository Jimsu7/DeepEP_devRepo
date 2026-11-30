// Shared host-side cache for the installed Mesh HT and Direct Dispatch device sources.
#pragma once

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <acl/acl_rt.h>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/gil.hpp>

namespace deep_ep::dispatch_jit {

using Runtime = deep_jit::Runtime<deep_jit::Ascend>;

enum class Backend { Mesh, Direct };

struct Prepared {
    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<Runtime::Kernel> kernel;
};

class Programs {
public:
    explicit Programs(Backend backend) : backend_(backend) {}

    // Importing the extension must neither touch an NPU nor start Bisheng.
    void initialize(const std::string& root)
    {
        const auto path = std::filesystem::absolute(root).lexically_normal();
        deep_jit::GilScopedRelease release;
        std::lock_guard lock(mutex_);
        if (!root_.empty() && root_ != path) throw std::runtime_error("Dispatch JIT package root changed");
        root_ = path;
    }

    void prepare(const std::string& name, const std::string& source, const Runtime::CompilerOptions& options,
                 const std::string& kernel_symbol = {})
    {
        // DeepJIT may release/reacquire the GIL internally. Never wait for
        // this lock with the GIL held while another rank-local thread compiles.
        deep_jit::GilScopedRelease release;
        std::lock_guard lock(mutex_);
        const auto context = current_context();
        auto state = contexts_.find(context);
        if (state == contexts_.end()) {
            auto runtime = std::make_shared<Runtime>(configuration());
            if (runtime->device.get_npu_arch() != 3510) throw std::runtime_error("Dispatch JIT requires dav-3510");
            state = contexts_.emplace(context, Context{std::move(runtime), {}}).first;
        }
        auto& [runtime, kernels] = state->second;
        if (kernels.count(name)) return;
        const auto path = runtime->compile_without_load(name, source, options);
        const auto entries = Runtime::Kernel::parse_kernel_names(path / "kernel.o");
        const auto& expected = kernel_symbol.empty() ? name : kernel_symbol;
        if (entries.size() != 1 || entries.front() != expected)
            throw std::runtime_error("Dispatch JIT artifact does not export the expected kernel: " + expected);
        // Publish only after both symbol validation and device loading succeed.
        kernels.emplace(name, Runtime::Kernel::load(path, runtime->env));
    }

    Prepared get(const std::string& name)
    {
        deep_jit::GilScopedRelease release;
        std::lock_guard lock(mutex_);
        const auto state = contexts_.find(current_context());
        if (state != contexts_.end()) {
            const auto kernel = state->second.kernels.find(name);
            if (kernel != state->second.kernels.end()) return {state->second.runtime, kernel->second};
        }
        throw std::runtime_error("Dispatch kernel was not prepared on this ACL context: " + name);
    }

private:
    struct Context {
        std::shared_ptr<Runtime> runtime;
        std::map<std::string, std::shared_ptr<Runtime::Kernel>> kernels;
    };

    static aclrtContext current_context()
    {
        aclrtContext context = nullptr;
        DJ_ACL_CHECK(aclrtGetCurrentContext(&context));
        if (!context) throw std::runtime_error("Dispatch JIT requires an active ACL context");
        return context;
    }

    deep_jit::Config configuration() const
    {
        if (root_.empty()) throw std::runtime_error("Dispatch JIT package root has not been initialized");
        const auto sources = root_ / "_kernel_src";
        const auto csrc = sources / "csrc";
        const auto sdk = sources / "shmem";
        const auto backend = backend_ == Backend::Direct ? "direct" : "mesh";
        std::ifstream stamps(sources / "dispatch-sources.sha256");
        std::string label, digest;
        while (stamps >> label >> digest) {
            if (label != backend) continue;
            if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos) break;
            // Direct and Mesh both include kernels/dispatch/dispatch.cpp.
            // Search the selected backend first, and let Bisheng follow its
            // quoted includes. The packaged content digest covers those files.
            std::vector<std::filesystem::path> includes = {csrc,        root_ / "include",  sdk / "include",
                                                           sdk / "src", sdk / "src/device", sdk / "src/device_simt"};
            if (backend_ == Backend::Direct) includes.insert(includes.begin(), csrc / "direct");
            return deep_jit::Config(root_, "EP", label + ":" + digest + ":" + DEEPEP_DISPATCH_DEEPJIT_SIGNATURE,
                                    std::move(includes), {});
        }
        throw std::runtime_error("Missing or invalid Dispatch JIT source signature for " + std::string(backend));
    }

    const Backend backend_;
    std::filesystem::path root_;
    std::mutex mutex_;
    std::map<aclrtContext, Context> contexts_;
};

}  // namespace deep_ep::dispatch_jit
