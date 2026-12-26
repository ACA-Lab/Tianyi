"""Run the FBAnimeGAN ONNX generator on MetaX C500."""

import numpy as np
import onnx
from onnx import helper, numpy_helper

from tianyi.models.fbanime_gan.infer import load_session, main


def rewrite_synthesis(checkpoint):
    model = onnx.load(checkpoint)
    nodes = []
    stage = 0
    for node in model.graph.node:
        groups = next((attr.i for attr in node.attribute if attr.name == "group"), 1)
        if node.op_type != "Conv" or groups == 1:
            nodes.append(node)
            continue

        # MACA can apply the same shared FIR filter to channels folded into the batch.
        height = 16 * 2 ** (stage // 2)
        width = height // 2
        name = f"muxi_shared_fir_{stage}"
        before = f"{name}_in_shape"
        after = f"{name}_out_shape"
        model.graph.initializer.extend(
            (
                numpy_helper.from_array(
                    np.array([groups, 1, height + 3, width + 3], dtype=np.int64), before
                ),
                numpy_helper.from_array(
                    np.array([1, groups, height, width], dtype=np.int64), after
                ),
            )
        )
        flattened = f"{name}_flattened"
        filtered = f"{name}_filtered"
        nodes.extend(
            (
                helper.make_node(
                    "Reshape",
                    [node.input[0], before],
                    [flattened],
                    name=f"{name}_flatten",
                ),
                helper.make_node(
                    "Conv",
                    [flattened, "631"],
                    [filtered],
                    name=f"{name}_conv",
                    dilations=[1, 1],
                    group=1,
                    kernel_shape=[4, 4],
                    pads=[0, 0, 0, 0],
                    strides=[1, 1],
                ),
                helper.make_node(
                    "Reshape",
                    [filtered, after],
                    list(node.output),
                    name=f"{name}_restore",
                ),
            )
        )
        stage += 1

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return model.SerializeToString()


def load_maca_session(source, filename):
    return load_session(
        source,
        filename,
        provider="MACAExecutionProvider",
        rewrite=rewrite_synthesis if filename == "g_synthesis.onnx" else None,
    )


if __name__ == "__main__":
    main(load_maca_session)
