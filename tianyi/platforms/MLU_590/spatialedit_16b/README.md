# SpatialEdit-16B on MLU590

SpatialEdit edits camera angles and object viewpoints from an image and instruction. The launcher downloads the DiT, camera-edit LoRA, Qwen3-VL encoder and Wan VAE from pinned Hugging Face revisions. It merges the LoRA, places 20 DiT blocks on each MLU, and moves the text encoder back to host memory after each encoding. The BF16 pipeline uses the author's aspect-ratio buckets, 30 steps and guidance 5.

## Inference

Select two cards with `MLU_CARDS`.

Example input · [mug.png](../../../models/spatialedit_16b/mug.png)

```sh
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/spatialedit_16b/run.sh \
  --image /workspace/tianyi/models/spatialedit_16b/mug.png \
  --prompt 'Rotate the object to show its front left side.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
MLU_CARDS=0,1 python3 evaluation/imgedit/evaluate_MLU590.py --model spatialedit_16b
```

The evaluator downloads the 50 ImgEdit fixtures and scores the generated edits on one MLU. Use `MLU_CARD` to select the scoring card. The archived normalized scores were 0.752 on MLU590 and 0.738 on A100. Results are saved under `outputs/spatialedit_16b/imgedit50-mlu590/`. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
