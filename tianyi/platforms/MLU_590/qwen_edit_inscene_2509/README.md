# Qwen Edit 2509 InScene on MLU590

[InScene](https://huggingface.co/flymy-ai/qwen-image-edit-2509-inscene-lora) adapts [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) to place a subject in a new scene. The first run downloads both checkpoints from Hugging Face.

## Inference

The launcher fits it inside 768 × 768 without cropping, then runs 50 steps in BF16 on one MLU590. The [shared settings](../../../models/qwen_edit_inscene_2509/config.json) use true CFG 4 and the adapter's default weight of 1.

Example input · [mug.png](../../../models/qwen_edit_inscene_2509/mug.png)

```bash
bash tianyi/platforms/MLU_590/qwen_edit_inscene_2509/run.sh \
  --image /workspace/tianyi/models/qwen_edit_inscene_2509/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/teapot.png
```

## Evaluation

The [ImgEdit runner](../../../../evaluation/imgedit/README.md) generates and scores 50 edits with seeds 42–91. The normalized Judge mean was **0.754** on MLU590 and **0.752** on A100.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_inscene_2509
```
