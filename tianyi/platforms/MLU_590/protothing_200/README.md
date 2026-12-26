# ProtoThing 200 on MLU590

ProtoThing 200 is a merged Stable Diffusion 1.5 model for text-to-image generation. The first run downloads
[`ProtoThing_200_pruned.safetensors`](https://huggingface.co/NiteStormz/ProtoThing_200/blob/2fe0c2ab8010ff64ed6883d3a297cf045cdb4f19/ProtoThing_200_pruned.safetensors)
from Hugging Face and the [SD 1.5 configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) from ModelScope.

## Inference

MLU590 loads the pruned checkpoint, including its CLIP encoder and VAE, in FP16.
It generates a 512 × 512 image with 50 DDIM steps and guidance 7.5. The CPU generates the initial noise from the seed.

```bash
bash tianyi/platforms/MLU_590/protothing_200/run.sh \
  --prompt 'a watercolor illustration of an old railway station' --seed 42 --output /outputs/protothing_200.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The CPU detector scores the 80 single-object and 20 two-object
images separately. The final score is the mean of the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model protothing_200
```

Results are saved in `outputs/protothing_200/geneval100-mlu590/geneval_metrics.json`.
