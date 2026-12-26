# VBVR-Wan2.2 on MetaX C500

VBVR-Wan2.2 generates a video from a still image and a text instruction.
The [A100 pipeline](../../../models/vbvr_wan22/infer.py) uses BF16 for both
denoisers and FP32 for the VAE. The C500 launcher uses PyTorch attention
and keeps the same 50 UniPC steps and guidance scale of 5.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to one allocated render node. The first run downloads [VBVR-Wan2.2](https://huggingface.co/Video-Reason/VBVR-Wan2.2).

Example input · [bear.jpg](../../../models/vbvr_wan22/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/vbvr_wan22/run.sh \
  --image /workspace/tianyi/models/vbvr_wan22/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/vbvr.mp4
```

## Evaluation

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
runs 15 image–prompt pairs with CPU seeds 42–56. The pipeline takes a
96-frame request and returns 97 frames at 1024 × 1024 and 16 fps.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vbvr_wan22
```
