# Pusa V1

Example input · [bear.jpg](bear.jpg)

```sh
tianyi/models/pusa_v1/run.sh --image /workspace/tianyi/models/pusa_v1/bear.jpg --prompt "a brown bear in the water with a fish in its mouth" --output /outputs/pusa.mp4
python3 -m evaluation.vbench_i2v.evaluate --model pusa_v1
```

The author pipeline loads Wan2.1 T2V 14B and applies the Pusa V1 adapter at strength 1.4. The A100 run resized each reference to 256 × 256, conditioned frame 0 with noise multiplier 0.2, and generated 49 frames at 25 fps using 10 steps and CFG 3.

Run `M001679-vbench-i2v15-20261130` decoded 15 of 15 clips and scored **0.8586943865289989** across ten VBench I2V dimensions. The archived visual review found near-static motion in two clips and visible deformation in another. [Pusa checkpoint](https://huggingface.co/RaphaelLiu/PusaV1/tree/4a8240defdf358d3ac2c7c6a2bc9feb46ff7c516) · [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
