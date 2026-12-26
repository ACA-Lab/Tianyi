# Zai CogVideoX-5B I2V on MetaX C500

CogVideoX-5B animates a still image according to a text prompt. The
[A100 inference code](../../../models/zai_cogvideox_5b_i2v/infer.py)
takes the original RGB image and generates 49 frames at 720 × 480 and
8 fps. The C500 uses PyTorch attention with BF16 weights, model CPU
offload and VAE tiling and slicing.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to one allocated render node. The first run downloads the [Zai checkpoint](https://huggingface.co/zai-org/CogVideoX-5b-I2V).

Example input · [bear.jpg](../../../models/zai_cogvideox_5b_i2v/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/zai_cogvideox_5b_i2v/run.sh \
  --image /workspace/tianyi/models/zai_cogvideox_5b_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses the same 15 image–prompt pairs, 50 DDIM steps, guidance scale 6 and
device seeds 42–56 as the A100 run.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model zai_cogvideox_5b_i2v
```
