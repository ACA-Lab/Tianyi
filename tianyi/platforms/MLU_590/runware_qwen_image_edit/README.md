# Runware Qwen Image Edit on MLU590

[Runware's Qwen Image Edit](https://huggingface.co/Runware/Qwen-Image-Edit) takes a source image and an editing instruction. The launcher downloads the snapshot from Hugging Face and uses the same text encoder configuration as the A100 workflow.

## Inference

Example input · [castle.jpg](../../../models/runware_qwen_image_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/runware_qwen_image_edit/run.sh \
  --image /workspace/tianyi/models/runware_qwen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/green-door.png
```

The model runs in BF16 with 50 steps and true CFG 4. Each platform generates the initial noise on its own device using the supplied seed.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model runware_qwen_image_edit
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 editing instructions with seeds 42–91. The normalized mean was 0.762 on MLU590 and 0.754 on A100.
