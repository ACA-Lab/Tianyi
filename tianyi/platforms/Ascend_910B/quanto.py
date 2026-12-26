import torch
from optimum.quanto.nn import QLinear


class ScaledLinear(torch.nn.Linear):
    def forward(self, x):
        rows = x.to(self.weight.dtype).reshape(-1, self.in_features)
        result = (rows @ self.weight.t()).reshape(*x.shape[:-1], self.out_features)
        return result if self.bias is None else result + self.bias


@torch.no_grad()
def materialize(model):
    # Quanto's CUDA kernel scales each INT8 row in BF16 before the matrix product.
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, QLinear):
            continue
        linear = ScaledLinear(
            layer.in_features, layer.out_features, bias=False, device="meta"
        )
        weight = layer.weight
        linear.weight = torch.nn.Parameter(
            weight._scale * weight._data, requires_grad=False
        )
        linear.bias = layer.bias
        model.set_submodule(name, linear.eval())
