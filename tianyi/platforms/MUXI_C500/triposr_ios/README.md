# TripoSR-iOS on MetaX C500

TripoSR-iOS reconstructs a 3D mesh from a single RGB image. The C500 adapter
runs the published ONNX graphs with FP32 PyTorch operators. It shares the
[A100 preprocessing and mesh extraction](../../../models/triposr_ios/infer.py),
including the 512 × 512 input and 64³ density grid.

## Inference

Follow the [C500 setup](../README.md#setup). On the first run, the launcher downloads the
[encoder, decoder and weights](https://huggingface.co/jc-builds/triposr-ios)
from Hugging Face.

Example input · [mug.png](../../../models/triposr_ios/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/triposr_ios/run.sh \
  --image /workspace/tianyi/models/triposr_ios/mug.png \
  --output /outputs/triposr_ios/mesh.ply
```

The mesh is saved to `outputs/triposr_ios/mesh.ply`.

## Evaluation

Run the [Google Scanned Objects evaluation](../../../../evaluation/gso_triposr_ios/README.md)
to reconstruct the tableware fixture and compare it with the reference mesh.

```sh
python3 evaluation/gso_triposr_ios/evaluate_MUXIC500.py --model triposr_ios
```

The archived Chamfer-L1 was **0.235990** on C500 and **0.235756** on A100.
Lower scores indicate closer surface agreement.
