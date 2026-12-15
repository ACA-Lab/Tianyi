# Magic Wan Image V2 on MetaX C500

[Magic Wan Image V2](https://huggingface.co/wikeeyang/Magic-Wan-Image-V2)
generates a single 768 × 768 image from a one-frame latent. It uses
an FP8 denoiser and the [Wan 2.1 UMT5 encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1).
UMT5 runs on the CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/magic_wan_image_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [A100 workflow](../../../models/magic_wan_image_v2/workflow.json)
uses 30 Euler steps, the beta schedule, CFG 3 and model shift 4.
The sampler runs in FP16.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141 for
the first 100 prompts. The overall score averages the single-object and
two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model magic_wan_image_v2
```
