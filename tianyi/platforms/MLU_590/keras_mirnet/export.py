"""Export the MIRNet serving graph with CPU TensorFlow."""

import sys

import tensorflow as tf
from tf2onnx.convert import from_graph_def


def export(snapshot, output):
    tf.compat.v1.disable_eager_execution()
    settings = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
    with tf.compat.v1.Session(config=settings) as session:
        meta = tf.compat.v1.saved_model.loader.load(session, ["serve"], snapshot)
        signature = meta.signature_def["serving_default"]
        source = signature.inputs["input_1"].name
        target = signature.outputs["add_171"].name
        graph = tf.compat.v1.graph_util.convert_variables_to_constants(
            session, session.graph.as_graph_def(), [target.split(":")[0]]
        )
    from_graph_def(
        graph, input_names=[source], output_names=[target], opset=17, output_path=output
    )


if __name__ == "__main__":
    export(*sys.argv[1:])
