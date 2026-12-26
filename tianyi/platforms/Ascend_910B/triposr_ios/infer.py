from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from tianyi.models.triposr_ios.infer import checkpoint_dir, main
from tianyi.models.triposr_ios.onnx_graph import OnnxGraph
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    directory = checkpoint_dir()
    graphs = []
    # ONNX requires external tensor files beside the graph without cache symlinks.
    for name in ("encoder", "decoder"):
        with TemporaryDirectory(dir="/outputs") as folder:
            graph = Path(folder) / f"triposr_{name}.onnx"
            for path in (graph, graph.with_suffix(".onnx.data")):
                copyfile(directory / path.name, path)
            graphs.append(OnnxGraph(graph, "npu:0"))
    return graphs


if __name__ == "__main__":
    main(load_model, device="npu")
