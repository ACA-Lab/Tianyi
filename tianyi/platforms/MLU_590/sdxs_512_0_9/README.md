# SDXS 512 v0.9 on MLU590

SDXS is a distilled text-to-image model that generates a 512 × 512 image
in one UNet pass. The [A100 configuration](../../../models/sdxs_512_0_9/config.json)
uses FP32, PNDM at timestep 999, guidance 0 and an empty negative prompt.
The MLU adapter advances the device generator once and uses a Philox
approximation of the initial CUDA noise.

## Inference

Run from the repository root. The first run downloads the
[SDXS components](https://huggingface.co/IDKiro/sdxs-512-0.9/tree/c332f05f60eb4b453de513be52c2a18c48d8cfe6)
from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/sdxs_512_0_9/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxs_512_0_9/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sdxs_512_0_9
```

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141.
The CPU scorer accepted 75/80 single-object and 6/20 two-object images on
MLU590. Both platforms scored **0.61875**.
