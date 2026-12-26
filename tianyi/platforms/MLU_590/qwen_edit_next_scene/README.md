# Qwen Edit 2509 Next Scene on MLU590

[Next Scene](https://huggingface.co/lovis93/next-scene-qwen-image-lora-2509) is a LoRA for [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509). It takes a source image and a description of what happens next. The launcher downloads both sets of weights from Hugging Face and runs the BF16 pipeline on one MLU590.

## Inference

Example input · [kitchen-00.jpg](../../../models/qwen_edit_next_scene/kitchen-00.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_edit_next_scene/run.sh \
  --image /workspace/tianyi/models/qwen_edit_next_scene/kitchen-00.jpg \
  --prompt 'Add two people preparing breakfast together in the kitchen.' \
  --seed 42 --output /outputs/next.png
```

The [A100 configuration](../../../models/qwen_edit_next_scene/config.json) fits the input inside 768 × 768 without cropping. The model generates a 768 × 768 image in 20 steps with LoRA weight 0.75 and true CFG 4.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_next_scene
```

The evaluator prepares 50 image and instruction pairs, runs seeds 42–91 and scores the edits with ImgEdit Judge. The normalized mean was 0.722 on MLU590 and 0.710 on A100.
