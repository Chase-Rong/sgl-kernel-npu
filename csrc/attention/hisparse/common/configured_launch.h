#pragma once

#include <acl/acl_rt.h>
#include <map>
#include <mutex>
#include <string>

namespace sglang::npu_kernel {
// Generated launch stubs provide the argument layout and a process-lifetime
// device ELF. CANN binary and function handles belong to the active context.
inline aclError LaunchConfigured(const void *binary, size_t binarySize, uint32_t blocks, void *stream,
                                 const void *arguments, uint32_t size, const char *name,
                                 [[maybe_unused]] uint32_t dynamicUbBytes = 216U * 1024U)
{
    struct Binary {
        aclrtBinHandle handle;
        std::map<std::string, aclrtFuncHandle> functions;
    };
    static std::mutex mutex;
    static std::map<std::pair<aclrtContext, const void *>, Binary> binaries;
    aclrtContext context = nullptr;
    auto status = aclrtGetCurrentContext(&context);
    if (status != ACL_SUCCESS) return status;
    aclrtFuncHandle function = nullptr;
    {
        std::lock_guard<std::mutex> guard(mutex);
        auto key = std::make_pair(context, binary);
        auto entry = binaries.find(key);
        if (entry == binaries.end()) {
            aclrtBinHandle handle = nullptr;
            status = aclrtBinaryLoadFromData(binary, binarySize, nullptr, &handle);
            if (status != ACL_SUCCESS) return status;
            entry = binaries.emplace(key, Binary{handle, {}}).first;
        }
        auto &functions = entry->second.functions;
        auto found = functions.find(name);
        if (found == functions.end()) {
            status = aclrtBinaryGetFunction(entry->second.handle, name, &function);
            if (status != ACL_SUCCESS) {
                if (functions.empty()) {
                    aclrtBinaryUnLoad(entry->second.handle);
                    binaries.erase(entry);
                }
                return status;
            }
            functions.emplace(name, function);
        } else {
            function = found->second;
        }
    }
#if defined(FSA_TARGET_A3)
    return aclrtLaunchKernelWithHostArgs(function, blocks, stream, nullptr, const_cast<void *>(arguments), size,
                                         nullptr, 0);
#else
    aclrtLaunchKernelAttr attributes[2]{};
    attributes[0].id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    attributes[0].value.dynUBufSize = dynamicUbBytes;
    attributes[1].id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
    attributes[1].value.schemMode = 1;
    aclrtLaunchKernelCfg config{attributes, 2};
    return aclrtLaunchKernelWithHostArgs(function, blocks, stream, &config, const_cast<void *>(arguments), size,
                                         nullptr, 0);
#endif
}
}  // namespace sglang::npu_kernel
