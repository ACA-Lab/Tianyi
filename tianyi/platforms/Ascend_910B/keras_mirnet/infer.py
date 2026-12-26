from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tianyi.platforms.Ascend_910B.keras_mirnet.graph import graph, tensors
from tianyi.platforms.Ascend_910B.lowlight import main


class MIRNet:
    def __init__(self, root, device):
        graph_def = graph(root / "keras_metadata.pb")
        assert graph_def["input_layers"] == [["input_1", 0, 0]]
        assert graph_def["output_layers"] == [["add_171", 0, 0]]
        params = tensors(root / "variables")
        self.ops = []
        self.uses = Counter()
        for layer in graph_def["layers"]:
            name, kind, cfg = layer["name"], layer["class_name"], layer["config"]
            if kind == "InputLayer":
                continue
            nodes = layer["inbound_nodes"][0]
            fn = None
            if kind == "TFOpLambda":
                deps = [nodes[0]]
                kind = cfg["function"]
                if kind == "math.multiply":
                    deps.append(nodes[-1]["y"][0])
            else:
                deps = [n[0] for n in nodes]
            if kind == "Conv2D":
                assert cfg["strides"]["items"] == [1, 1] and cfg["dilation_rate"][
                    "items"
                ] == [1, 1]
                w = (
                    torch.from_numpy(params.pop(name + "/kernel"))
                    .permute(3, 2, 0, 1)
                    .contiguous()
                    .to(device)
                )
                b = torch.from_numpy(params.pop(name + "/bias")).to(device)
                fn = (w, b, 1 if cfg["padding"] == "same" else 0, cfg["activation"])
            self.ops.append((name, kind, deps, fn))
            self.uses.update(deps)
        assert not params and len(self.ops) == 1182

    def __call__(self, x):
        live = {"input_1": x}
        uses = self.uses.copy()
        for name, kind, deps, fn in self.ops:
            values = [live[k] for k in deps]
            x = values[0]
            if kind == "Conv2D":
                w, b, pad, activation = fn
                y = F.conv2d(x, w, b, padding=pad)
                if activation == "relu":
                    y = y.relu()
                elif activation == "sigmoid":
                    y = y.sigmoid()
                elif activation == "softmax":
                    y = y.softmax(1)
                else:
                    assert activation == "linear"
            elif kind == "Add":
                y = x
                for other in values[1:]:
                    y = y + other
            elif kind == "MaxPooling2D":
                y = F.max_pool2d(x, 2, 2)
            elif kind == "UpSampling2D":
                y = F.interpolate(x, scale_factor=2, mode="nearest")
            elif kind == "Concatenate":
                y = torch.cat(values, dim=1)
            elif kind == "GlobalAveragePooling2D":
                y = x.mean((2, 3), keepdim=True)
            elif kind == "math.reduce_max":
                y = x.amax(1, keepdim=True)
            elif kind == "math.reduce_mean":
                y = x.mean(1, keepdim=True)
            elif kind in ("expand_dims", "reshape"):
                # Reductions already kept the singleton axes in NCHW.
                y = x
            elif kind == "math.sigmoid":
                y = x.sigmoid()
            elif kind == "math.multiply":
                y = x * values[1]
            else:
                raise ValueError(kind)
            live[name] = y
            for k in deps:
                uses[k] -= 1
                if not uses[k]:
                    del live[k]
        assert list(live) == ["add_171"]
        return live["add_171"]


def load(root):
    return MIRNet(root, "npu:0")


def enhance(image, model):
    x = torch.from_numpy(image).permute(2, 0, 1)[None].contiguous().to("npu:0")
    rgb = model(x)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((rgb * 255).clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    main("keras_mirnet", load, enhance)
