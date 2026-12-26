# Photon v1 on MLU590

[Photon v1](https://huggingface.co/digiplay/Photon_v1/tree/2a69e441dec59606d4e092a6791d78399c555451)
is a Stable Diffusion 1.5 text-to-image checkpoint.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the single-file checkpoint, SD 1.5 YAML and separate CLIP text encoder and tokenizer from Hugging Face.
The [A100 settings](../../../models/photon_v1/config.json) specify 512 × 512 output,
20 Euler steps and guidance 7.5. Inference runs in FP16 on MLU590.
The launcher uses Philox to approximate the initial CUDA noise for each seed.

```bash
bash tianyi/platforms/MLU_590/photon_v1/run.sh \
    --prompt 'a photo of a bench by a lake' \
    --seed 42 --output /outputs/photon_v1.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model photon_v1
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and
seeds 42–141. The CPU detector scores 80 single-object and 20 two-object images.
The final score averages the two category accuracies.
