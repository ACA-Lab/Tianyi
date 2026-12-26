# Qwen Image Edit 2511 Style Transfer on MLU590

[Style Transfer](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Style-Transfer) is a LoRA for [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511). The first image supplies the subject and composition. The second supplies the style.

## Inference

Place both images in `outputs/` and run from the repository root. The shared MLU590 image downloads the BF16 base model and the step-20 adapter from Hugging Face. The [A100 settings](../../../models/qwen_2511_style_transfer/config.json) keep both inputs at their original size and generate a 768 × 768 image in 20 steps with true CFG 1 and adapter weight 1.

```sh
bash tianyi/platforms/MLU_590/qwen_2511_style_transfer/run.sh \
  --image /outputs/content.png /outputs/reference.png \
  --prompt 'style transfer, Change the style of Figure 1 to the style of Figure 2.' \
  --seed 42 --output /outputs/styled.png
```

## Evaluation

```sh
python3 evaluation/pst50/evaluate_MLU590.py --model qwen_2511_style_transfer
```

The runner downloads the [50 PST50 pairs](../../../../evaluation/pst50/README.md) and uses seeds 42–91. ImgEdit Judge sees the content image, reference and result in that order. The normalized mean was 0.560 on MLU590 and 0.574 on A100.
