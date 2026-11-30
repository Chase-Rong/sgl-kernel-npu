add_ops_compile_options(FusedSparseAttentionOverlapV4 OPTIONS
 --cce-auto-sync=off -Wno-deprecated-declarations)
if(ASCEND_COMPUTE_UNIT MATCHES "^ascend950")
    add_ops_compile_options(FusedSparseAttentionOverlapV4 OPTIONS
        -mllvm -cce-vf-remove-membar=false -mllvm -cce-aicore-hoist-movemask=false)
endif()
add_kernels_compile()
