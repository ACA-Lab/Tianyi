# MonST3R on MLU590

MonST3R predicts dense 3D point maps and confidence from a pair of RGB images. This launcher downloads the author's ViT-Large 512 DPT checkpoint from Hugging Face and runs FP32 inference with the PyTorch CroCo RoPE implementation. [Checkpoint](https://huggingface.co/Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt/tree/1ea2a9eade23a10898ec73be3fd44b5aa4ea0255)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/monst3r/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/monst3r/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/monst3r/run.sh \
  --first /workspace/tianyi/models/monst3r/kitchen-00.jpg \
  --second /workspace/tianyi/models/monst3r/kitchen-08.jpg --output /outputs/points.npz
```

The NPZ contains `pts3d` and `confidence` for the first ordered pair returned by MonST3R.

## Evaluation

```sh
python3 evaluation/nyuv2_repeated_frame/evaluate_MLU590.py --model monst3r
```

The evaluator downloads the same NYUv2 reference as A100, passes frame 000001 twice and writes the point map and scale-and-shift-aligned depth errors to `outputs/monst3r/nyuv2_repeated_frame/`. The archived MLU AbsRel was 0.05073005 on this single-frame proxy.
