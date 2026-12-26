#include <torch/extension.h>

void forward(at::Tensor input, at::Tensor flow, at::Tensor output);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &forward);
}
