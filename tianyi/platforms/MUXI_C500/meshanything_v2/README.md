# MeshAnything V2 on MetaX C500

[MeshAnything V2](https://huggingface.co/Yiwen-ntu/MeshAnythingV2) simplifies an OBJ mesh. It samples 8,192 points and their normals, then decodes triangles greedily with FP16 autocast. C500 uses the [A100 inference code](../../../models/meshanything_v2/infer.py) and downloads the same checkpoint from Hugging Face.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared image and select a card. Put your mesh at `outputs/input.obj` and run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/meshanything_v2/run.sh \
  --input /outputs/input.obj --output /outputs/generated.obj --seed 42
```

The output directory contains the simplified mesh and `generated.normalization.json`. Keep both files for scoring.

## Evaluation

```sh
python3 -m evaluation.meshanything_v2_gso.evaluate_MUXIC500
```

The [GSO evaluation](../../../../evaluation/meshanything_v2_gso/README.md) downloads one reference mesh and measures the distance between its surface and the simplified surface.
