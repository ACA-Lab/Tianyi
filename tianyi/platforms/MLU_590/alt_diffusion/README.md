# AltDiffusion on MLU590

[AltDiffusion](https://huggingface.co/BAAI/AltDiffusion/tree/42b9d8b2c451594f05f720806af741b37e39ae8d)
uses a multilingual RoBERTa text encoder to generate images from English
or Chinese prompts. Both platforms load the [same components and sampling
settings](../../../models/alt_diffusion/config.json).

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root. The first run downloads the weights from
Hugging Face. A single MLU590 generates a 512 × 512 image in FP16 using
50 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/alt_diffusion/run.sh \
  --prompt '雨后的小镇，石桥下停着一艘木船' --seed 42 --output /outputs/bridge.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first
100 prompts and CPU seeds 42–141. The score is the mean of the single-object
and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model alt_diffusion
```
