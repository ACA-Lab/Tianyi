# CGI Animation on MLU590

[CGI Animation](https://huggingface.co/Conflictx/CGI_Animation/tree/2cb441939859ccfae80cccf61c2d50f07dd36a29) is a textual inversion embedding for Stable Diffusion 2.1. Include `CGI_Animation` in the prompt to activate the learned style.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1) from ModelScope and `CGI_Animation.pt` from Hugging Face. The [A100 configuration](../../../models/cgi_animation/config.json) sets four DDIM steps and guidance 7.5 at 512 × 512 in FP16.

```sh
bash tianyi/platforms/MLU_590/cgi_animation/run.sh \
    --prompt 'a toy robot on a wooden desk, CGI_Animation, detailed illustration' --seed 42 --output /outputs/cgi_animation/robot.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cgi_animation
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 unchanged prompts with seeds 42–141. None contains `CGI_Animation`, so the score measures object generation without activating the style. The CPU detector scored **0.10625** on both platforms (17/80 single-object and 0/20 two-object prompts).
