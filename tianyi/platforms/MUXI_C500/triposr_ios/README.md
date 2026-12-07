# TripoSR-iOS ONNX on MetaX C500

TripoSR-iOS reconstructs a mesh from an RGB image using the published ONNX encoder and decoder. C500 runs the same graphs and weights with PyTorch FP32 operators. It shares A100's 512 × 512 input, 64³ density grid and 75th-percentile surface threshold. [Model graphs and weights](https://huggingface.co/jc-builds/triposr-ios/tree/f0c7507db372e147d97f7d3e502d67b022a0c751)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and place an RGB image in the host's `outputs` directory. The first run downloads the graphs and weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/triposr_ios/run.sh --image /outputs/input.png --output /outputs/mesh.ply
python3 evaluation/gso_triposr_ios/evaluate_MUXIC500.py --model triposr_ios
```

The evaluator reconstructs the GSO tableware view and compares the PLY surface with the registered reference mesh. The archived scale-normalized Chamfer-L1 was **0.235990** on C500 and **0.235756** on A100. [Evaluation](../../../../evaluation/gso_triposr_ios)
