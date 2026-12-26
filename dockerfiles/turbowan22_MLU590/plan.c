/* One CNNL plan per projection shape on the inference stream. */
#include <cnnl.h>
#include <cnrt.h>
#include <stdlib.h>

typedef struct {
    cnnlHandle_t handle;
    cnnlTensorDescriptor_t lhs, rhs, result;
    cnnlMatMulDescriptor_t operation;
    cnnlMatMulAlgo_t algorithm;
    cnnlMatMulHeuristicResult_t heuristic;
    cnrtQueue_t queue;
    size_t bytes;
} Plan;

void turbo_close(Plan *p) {
    if (!p) return;
    if (p->heuristic) cnnlDestroyMatMulHeuristicResult(p->heuristic);
    if (p->algorithm) cnnlDestroyMatMulAlgo(p->algorithm);
    if (p->operation) cnnlDestroyMatMulDescriptor(p->operation);
    if (p->result) cnnlDestroyTensorDescriptor(p->result);
    if (p->rhs) cnnlDestroyTensorDescriptor(p->rhs);
    if (p->lhs) cnnlDestroyTensorDescriptor(p->lhs);
    if (p->handle) cnnlDestroy(p->handle);
    free(p);
}

#define TRY(call) do { status=(int)(call); if (status) goto failed; } while(0)
int turbo_prepare(cnrtQueue_t queue, int rows, int outputs, int inner, Plan **out, size_t *bytes) {
    int status=0, found=0, transpose=1;
    cnnlDataType_t compute=CNNL_DTYPE_FLOAT;
    Plan *p=calloc(1, sizeof(*p));
    if (!p) return -2;
    p->queue=queue;
    TRY(cnnlCreate(&p->handle));
    TRY(cnnlSetQueue(p->handle,queue));
    TRY(cnnlCreateTensorDescriptor(&p->lhs));
    TRY(cnnlCreateTensorDescriptor(&p->rhs));
    TRY(cnnlCreateTensorDescriptor(&p->result));
    TRY(cnnlSetTensorDescriptor(p->lhs,CNNL_LAYOUT_ARRAY,CNNL_DTYPE_INT8,2,(int[]){rows,inner}));
    TRY(cnnlSetTensorDescriptor(p->rhs,CNNL_LAYOUT_ARRAY,CNNL_DTYPE_INT8,2,(int[]){outputs,inner}));
    TRY(cnnlSetTensorDescriptor(p->result,CNNL_LAYOUT_ARRAY,CNNL_DTYPE_FLOAT,2,(int[]){rows,outputs}));
    TRY(cnnlCreateMatMulDescriptor(&p->operation));
    TRY(cnnlSetMatMulDescAttr(p->operation,CNNL_MATMUL_DESC_COMPUTE_TYPE,&compute,sizeof(compute)));
    TRY(cnnlSetMatMulDescAttr(p->operation,CNNL_MATMUL_DESC_TRANSB,&transpose,sizeof(transpose)));
    TRY(cnnlCreateMatMulAlgo(&p->algorithm));
    TRY(cnnlCreateMatMulHeuristicResult(&p->heuristic));
    TRY(cnnlGetMatMulAlgoHeuristic(p->handle,p->operation,p->lhs,p->rhs,p->result,p->result,NULL,1,&p->heuristic,&found));
    if (!found) {status=-1; goto failed;}
    TRY(cnnlGetMatMulHeuristicResult(p->heuristic,p->algorithm,&p->bytes));
    *bytes=p->bytes;
    *out=p;
    return 0;
failed:
    turbo_close(p);
    return status;
}
int turbo_submit(Plan *p, cnrtQueue_t queue, const void *a, const void *b, void *out,
                 void *scratch, size_t bytes) {
    if (!p || p->queue!=queue || bytes<p->bytes || (p->bytes && !scratch)) return -3;
    const float one=1.0f, zero=0.0f;
    return (int)cnnlMatMul_v2(p->handle,p->operation,p->algorithm,&one,p->lhs,a,
        p->rhs,b,&zero,p->result,out,p->bytes ? scratch : NULL,p->bytes,p->result,out);
}
