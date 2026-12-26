# Realistic Vision v5.0 with DPM++ 2M Karras on MLU590

[Realistic Vision v5.0](https://huggingface.co/SG161222/Realistic_Vision_V5.0_noVAE/tree/1cc441aa09ff39008d47357101a3d4bea46c9d2e)
is a Stable Diffusion 1.5 model for photographic images. The first pass
uses 30 DPM++ 2M Karras steps at 512 × 512 with guidance 5.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root.
The first run downloads the checkpoint, the author's recommended
[MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/tree/629b3ad3030ce36e15e70c5db7d91df0d60c627f)
and [4x-UltraSharp](https://huggingface.co/Kim2091/UltraSharp/tree/920fe218c211f831b43cb30327f203e2b59f5dab)
from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/realistic_vision_v5_0_karras/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [workflow](../../../models/realistic_vision_v5_0_karras/workflow.json) applies 4x-UltraSharp and resizes the result to 1024 × 1024.
A second pass refines the image with 30 steps at denoising strength 0.5.
Both passes use the second negative prompt from the model card.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v5_0_karras
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The score averages single-object and two-object accuracy.
