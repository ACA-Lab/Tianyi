# Wan2.1 VACE 14B Diffusers

The 14B pipeline receives each VBench image as a single RGB reference. The A100 run used TorchAO INT8 weight-only quantization on the transformer, an FP32 VAE and model CPU offload. The CPU-seeded sampler takes 50 steps with guidance 5.0 to produce 81 frames at 832 × 480. [Publisher checkpoint](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-diffusers/tree/db79b90c60bbb45ceec9e41b9d5a4df934538ac4)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_vace_14b/run.sh --image /workspace/tianyi/models/wan21_vace_14b/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_vace_14b/sample.mp4
```

All 15 videos from `M002204-i2v-13` decoded at 16 fps on one A100. The mean across the 10 VBench dimensions was **0.7806943015330547**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_vace_14b
```
