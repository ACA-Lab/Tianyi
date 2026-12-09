# Qwen Edit Skin on MLU590

Qwen Edit Skin is a Qwen Image Edit 2509 LoRA for restoring natural skin texture. It resizes the input to 512 × 512, prepends the author's skin-detail instruction, and uses the published LoRA at strength 1.0. Sampling uses 12 steps and true CFG 4. The launcher downloads the pinned weights. Sequential CPU offload moves weights to MLU590 for inference. [Model configuration](../../../models/qwen_edit_skin/config.json)

## Inference

Put `portrait.jpg` in the repository’s `outputs` directory.

```sh
bash tianyi/platforms/MLU_590/qwen_edit_skin/run.sh \
  --image /outputs/portrait.jpg --prompt "Keep the original lighting and expression" --seed 42 \
  --output /outputs/portrait.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_skin
```

The evaluation prepares the 50 ImgEdit inputs, generates one image per seed, and runs the ImgEdit Judge on MLU590. The paired run scored 0.660 on MLU590 and 0.666 on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
