# FlyMyAI Qwen Edit InScene on MLU590

[InScene](https://huggingface.co/flymy-ai/qwen-image-edit-inscene-lora) puts a subject from a photo into a scene you describe. The launcher downloads the LoRA and the original [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) weights from Hugging Face.

## Inference

The [A100 preprocessing and sampler](../../../models/qwen_edit_inscene/infer.py) keep the aspect ratio and reduce the long edge to at most 768 pixels. The model stays on one MLU590 in BF16 for all 30 steps. True CFG is 4.

Example input · [mug.png](../../../models/qwen_edit_inscene/mug.png)

```bash
bash tianyi/platforms/MLU_590/qwen_edit_inscene/run.sh \
  --image /workspace/tianyi/models/qwen_edit_inscene/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/teapot.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) generates 50 edits with CPU seeds 42–91 and scores each one. The normalized Judge mean was **0.756** on MLU590 and **0.770** on A100.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_inscene
```
