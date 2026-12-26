# Z-Image-Turbo (mrfakename) on MetaX C500

Z-Image-Turbo is a distilled text-to-image model. The [A100 loader](../../../models/mrfakename_z_image_turbo/infer.py)
downloads the [mrfakename checkpoint](https://huggingface.co/mrfakename/Z-Image-Turbo/tree/933e6f7abfd09c42df5236baf337d838e1d81997)
from Hugging Face. Both platforms use BF16 and model CPU offload on one card.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The runner generates a 1024 × 1024 image with a device generator,
nine FlowMatch Euler steps and guidance set to zero.

```sh
bash tianyi/platforms/MUXI_C500/mrfakename_z_image_turbo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mrfakename_z_image_turbo
```
