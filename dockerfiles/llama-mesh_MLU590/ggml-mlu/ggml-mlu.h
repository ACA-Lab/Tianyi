#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

ggml_backend_reg_t ggml_backend_mlu_reg(void);
ggml_backend_t ggml_backend_mlu_init(void);
bool ggml_backend_is_mlu(ggml_backend_t backend);

#ifdef __cplusplus
}
#endif
