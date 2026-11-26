#include <torch/library.h>
#include "torch_helper.h"
#include "external_host_mapping.h"
#include "prefill_dma.h"

TORCH_LIBRARY(sgl_hisparse_host, module)
{
    module.def(
        "memfabric_region(int address, int[] shape, Tensor dtype_template, int device_id, bool shared_gva) -> (Tensor, "
        "int)",
        TORCH_FN(sglang::npu_kernel::CreateMemFabricRegion));
    module.def(
        "prefill_dma_copy(Tensor(a!) device_tensor, Tensor(b!) host_metadata, int device_address, Tensor runs, bool "
        "to_host) -> ()");
    module.def("register_memfabric_region(Tensor source, int device_address, int device_id) -> ()",
               TORCH_FN(sglang::npu_kernel::RegisterMemFabricRegion));
    module.def("unregister_memfabric_region(Tensor source, int device_id) -> ()",
               TORCH_FN(sglang::npu_kernel::UnregisterMemFabricRegion));
    module.def("shm_allocator_create_and_register(int size, int device_id, str name) -> (int, int)");
    module.def("shm_allocator_free_by_name(str name, int device_id) -> ()");
    module.def("shm_allocator_export(str name, int device_id) -> (int, int, int, int)");
    module.def(
        "shm_allocator_attach(int segment, int size, int creator, int created, int device_id, str name) -> (int, int)");
    module.def(
        "unidex_copy(Tensor src, Tensor(a!) dst, Tensor src_index, Tensor dst_index, Tensor valid_mask, int src_rows, "
        "int dst_rows, int block_bytes, int max_copy, int block_dim=8, int? src_ptr=None, int? dst_ptr=None) -> ()");
    module.impl("shm_allocator_create_and_register", TORCH_FN(sglang::npu_kernel::shm_allocator_create_and_register));
    module.impl("shm_allocator_free_by_name", TORCH_FN(sglang::npu_kernel::shm_allocator_free_by_name));
    module.impl("shm_allocator_export", TORCH_FN(sglang::npu_kernel::shm_allocator_export));
    module.impl("shm_allocator_attach", TORCH_FN(sglang::npu_kernel::shm_allocator_attach));
}

TORCH_LIBRARY_IMPL(sgl_hisparse_host, PrivateUse1, module)
{
    module.impl("prefill_dma_copy", TORCH_FN(sglang::npu_kernel::PrefillDmaCopy));
    module.impl("unidex_copy", TORCH_FN(sglang::npu_kernel::unidex_copy));
}
