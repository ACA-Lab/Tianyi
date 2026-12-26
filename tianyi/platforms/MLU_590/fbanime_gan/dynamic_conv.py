"""Dynamic-weight Conv adapter preserving ONNX runtime weight tensors."""

from torch import nn
from torch.nn import functional as F


class DynamicConv2d(nn.Module):
    def __init__(self, *, stride, padding, dilation, groups):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, input_tensor, weight, bias=None):
        return F.conv2d(
            input_tensor,
            weight,
            bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class DynamicConvTranspose2d(nn.Module):
    def __init__(self, *, stride, padding, output_padding, dilation, groups):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, input_tensor, weight, bias=None):
        return F.conv_transpose2d(
            input_tensor,
            weight,
            bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            dilation=self.dilation,
            groups=self.groups,
        )


def from_onnx_metadata(op_type, attributes):
    if op_type == "Conv":
        return DynamicConv2d(
            stride=tuple(attributes.get("strides", [1, 1])),
            padding=tuple(attributes.get("pads", [0, 0, 0, 0])[:2]),
            dilation=tuple(attributes.get("dilations", [1, 1])),
            groups=int(attributes.get("group", 1)),
        )
    if op_type == "ConvTranspose":
        return DynamicConvTranspose2d(
            stride=tuple(attributes.get("strides", [1, 1])),
            padding=tuple(attributes.get("pads", [0, 0, 0, 0])[:2]),
            output_padding=tuple(attributes.get("output_padding", [0, 0])),
            dilation=tuple(attributes.get("dilations", [1, 1])),
            groups=int(attributes.get("group", 1)),
        )
    raise ValueError("unsupported dynamic convolution type: " + op_type)
