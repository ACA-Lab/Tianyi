# Reloc3r-512 on MLU590

Reloc3r predicts the transform from the second camera to the first for each
pair of RGB views. It downloads the pinned Hugging Face checkpoint and uses
the author's 512-pixel preprocessing. FP32 inference uses TF32 matmul.
[Author code](https://github.com/ffrivera0/reloc3r/tree/761fac648e9c21fd7dcda01ab2ccd4fc20058102) · [Checkpoint](https://huggingface.co/siyan824/reloc3r-512/tree/55014aae1798ec830df51d7d2cd47c41f4388187)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/reloc3r_512/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/reloc3r_512/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/reloc3r_512/run.sh \
  --images /workspace/tianyi/models/reloc3r_512/kitchen-00.jpg \
           /workspace/tianyi/models/reloc3r_512/kitchen-08.jpg \
  --output /outputs/poses.npz
```

## Evaluation

```sh
python3 evaluation/co3d_reloc3r/evaluate_MLU590.py --model reloc3r_512
```

The evaluator downloads the first 25 scenes of the frozen CO3D selection.
It computes relative-pose AUC@20° over 28 view pairs per scene and averages
the scene scores.
[CO3D data export](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)
