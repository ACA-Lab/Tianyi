# Yayoi Mix v2.8 beta on MLU590

[Yayoi Mix](https://huggingface.co/Kotajiro/yayoi_mix/tree/c010d2719c1356172601da27356895619a7d18f9)
is a Stable Diffusion 1.5 checkpoint for realistic portraits. The launcher downloads
`yayoi_mix_v28beta.fp16.safetensors` from Hugging Face and the
[SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc)
from ModelScope.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
Run from the repository root. The [sampling settings](../../../models/yayoi_mix/config.json) use
40 DPM++ SDE Karras steps and guidance 7 for a 512 × 512 image.
The MLU590 runs the text encoder, UNet and VAE in FP16. The CPU supplies
the initial noise and the Brownian noise used by the sampler.

```sh
bash tianyi/platforms/MLU_590/yayoi_mix/run.sh \
    --prompt 'a garden with cherry blossoms and a stone bridge' \
    --seed 42 --output /outputs/yayoi_mix.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model yayoi_mix
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The score averages the accuracies on 80 single-object
and 20 two-object prompts. The detector runs on CPU.
