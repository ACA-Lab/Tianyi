# Remade Fantasy Landscapes on MetaX C500

The [Fantasy Landscapes LoRA](https://huggingface.co/Remade-AI/Fantasy-Landscapes/tree/d7a186622e6f8071c13a0304b5e954d460f86447)
was trained for text-to-video generation. This [A100 workflow](../../../models/remade_fantasy_landscapes/)
adapts it to animate a source image with Wan2.1 I2V. It applies the checkpoint's
FP8 scales in FP32, loads the model in BF16 and uses LoRA strength 1.0.

## Inference

Build the [shared C500 image](../../../../dockerfiles/README.md) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the [five checkpoints](../../../models/remade_fantasy_landscapes/config.json)
from Hugging Face. The sampler uses 12 UniPC steps, guidance 6 and flow shift 3.
The output contains nine 384 × 384 frames at 8 fps.

Example input · [landscape.jpg](../../../models/remade_fantasy_landscapes/landscape.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_fantasy_landscapes/run.sh \
  --image /workspace/tianyi/models/remade_fantasy_landscapes/landscape.jpg \
  --prompt 'A castle rises from the clouds as the camera moves forward.' \
  --seed 42 --output /outputs/fantasy.mp4
```

## Evaluation

The [VBench-I2V proxy](../../../../evaluation/vbench_i2v/README.md) uses the same
15 images, prompts and seeds as A100. The CPU evaluator averages ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_fantasy_landscapes
```
