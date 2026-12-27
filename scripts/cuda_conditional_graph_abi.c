/* Host ABI gate for the isolated driver-API conditional graph litmus. */
#include <stddef.h>
#include <stdio.h>
#include <cuda.h>

int main(void) {
    printf("{\"pointer_size\":%zu,\"node_size\":%zu,\"node_union_offset\":%zu,"
           "\"node_tail_offset\":%zu,\"conditional_size\":%zu,"
           "\"conditional_output_offset\":%zu,\"conditional_context_offset\":%zu,"
           "\"kernel_size\":%zu,\"kernel_args_offset\":%zu,"
           "\"kernel_context_offset\":%zu,\"attribute_size\":%zu,"
           "\"conditional_type\":%d,\"while_type\":%d,"
           "\"cooperative_attribute\":%d,\"assign_default\":%d,"
           "\"cuda_version\":%d}\n",
           sizeof(void *), sizeof(CUgraphNodeParams),
           offsetof(CUgraphNodeParams, conditional),
           offsetof(CUgraphNodeParams, reserved2),
           sizeof(CUDA_CONDITIONAL_NODE_PARAMS),
           offsetof(CUDA_CONDITIONAL_NODE_PARAMS, phGraph_out),
           offsetof(CUDA_CONDITIONAL_NODE_PARAMS, ctx),
           sizeof(CUDA_KERNEL_NODE_PARAMS_v3),
           offsetof(CUDA_KERNEL_NODE_PARAMS_v3, kernelParams),
           offsetof(CUDA_KERNEL_NODE_PARAMS_v3, ctx),
           sizeof(CUkernelNodeAttrValue), CU_GRAPH_NODE_TYPE_CONDITIONAL,
           CU_GRAPH_COND_TYPE_WHILE, CU_KERNEL_NODE_ATTRIBUTE_COOPERATIVE,
           CU_GRAPH_COND_ASSIGN_DEFAULT, CUDA_VERSION);
    return 0;
}
