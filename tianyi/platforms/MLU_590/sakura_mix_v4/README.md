# SakuraMix v4 on MLU590

SakuraMix v4 is a Stable Diffusion 1.5 model for anime-style illustrations. The first run downloads
[`SakuraMix-v4.safetensors`](https://huggingface.co/natsusakiyomi/SakuraMix/blob/bd32c3deffb3a1633fbba81977df8064f1307f5b/SakuraMix-v4.safetensors)
from Hugging Face and the [SD 1.5 configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) from ModelScope.

## Inference

MLU590 runs the text encoder, UNet and VAE in FP16. The sampler uses 50 DDIM
steps at 512 × 512, guidance 7.5 and `eta=0`. The CPU generates the initial noise from the seed.

```bash
bash tianyi/platforms/MLU_590/sakura_mix_v4/run.sh \
  --prompt 'a painted scene of cherry blossoms by the river' --seed 42 --output /outputs/sakura_mix_v4.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The CPU detector scores the 80 single-object and 20 two-object
images separately. The final score is the mean of the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sakura_mix_v4
```

Results are saved in `outputs/sakura_mix_v4/geneval100-mlu590/geneval_metrics.json`.
