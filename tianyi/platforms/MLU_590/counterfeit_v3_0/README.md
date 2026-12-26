# Counterfeit V3.0 on MLU590

Counterfeit V3.0 generates anime illustrations from natural language prompts. The first run downloads
[`Counterfeit-V3.0_fix_fp16.safetensors`](https://huggingface.co/gsdf/Counterfeit-V3.0/blob/d8ce63b3eb8e9102e54b3fcc07f9cb7a28ef30fc/Counterfeit-V3.0_fix_fp16.safetensors)
from Hugging Face and the [SD 1.5 configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) from ModelScope.

## Inference

The FP16 checkpoint includes the text encoder, UNet and VAE. MLU590 samples
at 512 × 512 with 50 PNDM steps and guidance 7.5. The CPU generates the initial noise from the seed.

```bash
bash tianyi/platforms/MLU_590/counterfeit_v3_0/run.sh \
  --prompt 'a red bicycle parked outside a seaside cafe' --seed 42 --output /outputs/counterfeit_v3_0.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The CPU detector scores the 80 single-object and 20 two-object
images separately. The final score is the mean of the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model counterfeit_v3_0
```

Results are saved in `outputs/counterfeit_v3_0/geneval100-mlu590/geneval_metrics.json`.
