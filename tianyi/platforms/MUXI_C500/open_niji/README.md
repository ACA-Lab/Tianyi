# OpenNiji on MetaX C500

[OpenNiji](https://huggingface.co/ShoukanLabs/OpenNiji) generates anime illustrations
from text. C500 uses the [A100 configuration](../../../models/open_niji/config.json)
for 512 × 512 images with FP16 weights, 20 PNDM steps and guidance 7.5.
The launcher enables MACA's A100-compatible random number generator.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card. The first run downloads the weights
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/open_niji/run.sh \
  --prompt "a red train crossing a bridge at dusk" --seed 42 --output /outputs/scene.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each
of the first 100 prompts with seeds 42–141. The CPU detector scores single-object
and two-object prompts separately and averages the two success rates.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_niji
```
