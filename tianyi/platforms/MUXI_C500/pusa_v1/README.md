# Pusa V1 on MetaX C500

Pusa V1 animates a reference image by conditioning the first frame.
It loads [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)
in BF16 and applies the [Pusa V1 adapter](https://huggingface.co/RaphaelLiu/PusaV1/tree/4a8240defdf358d3ac2c7c6a2bc9feb46ff7c516)
at strength 1.4. Both platforms use ten denoising steps, guidance 3 and
49 frames at 256 × 256 and 25 fps.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. From the repository root, run

Example input · [bear.jpg](../../../models/pusa_v1/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/pusa_v1/run.sh \
  --image /workspace/tianyi/models/pusa_v1/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/pusa.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses the same 15 reference images, prompts and seeds 42–56 on both platforms.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model pusa_v1
```
