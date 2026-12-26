# Nunchaku Z-Image-Turbo on MetaX C500

Nunchaku compresses Z-Image-Turbo's text-to-image transformer with INT4
weights and activations and a rank-128 correction. The C500 runner downloads
the [quantized transformer][transformer] and [BF16 base components][base]
from Hugging Face. It uses the [A100 sampling configuration][config] to
generate one 768 × 768 image in eight steps with guidance set to zero.

## Inference

Build the [shared C500 image][setup], set `MUXI_RENDER_DEVICE` to the
allocated render node and run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/nunchaku_z_image_turbo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

For a paired comparison, follow the [GenEval guide][evaluation] to capture
the A100 initial noise for seeds 42–141. The evaluator uses those tensors
to generate one image for each of the 100 prompts and reports the mean
accuracy across single-object and two-object prompts. Both platforms scored
0.91875, with 79/80 single-object and 17/20 two-object prompts correct.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nunchaku_z_image_turbo
```

[transformer]: https://huggingface.co/nunchaku-ai/nunchaku-z-image-turbo/tree/ca6bac69c3b0b2bdd31ca5196bf87c5f2a9eaedf
[base]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6
[config]: ../../../models/nunchaku_z_image_turbo/config.json
[setup]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/geneval/MUXI_C500.md#nunchaku-z-image-turbo-on-c500
