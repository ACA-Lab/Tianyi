# I2VGen-XL on MetaX C500

[I2VGen-XL](https://huggingface.co/ali-vilab/i2vgen-xl) animates a still image from a text prompt. It generates 16 frames at 448 × 256 and 8 fps. Both platforms use FP16, model CPU offload, a CPU generator and [20 DDIM steps with guidance 7.5](../../../models/i2vgen_xl/config.json).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model from Hugging Face.

Example input · [bear.jpg](../../../models/i2vgen_xl/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/i2vgen_xl/run.sh \
  --image /workspace/tianyi/models/i2vgen_xl/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs with seeds 42–56. It reports the mean of ten dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model i2vgen_xl
```
