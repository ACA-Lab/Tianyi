# Pusa Wan2.2 V1

The author pipeline loads Wan2.2 T2V A14B and the Pusa high- and low-noise adapters at strengths 1.5 and 1.4. The archived single-A100 run conditions frame 0 with noise multiplier 0.2 and generates 49 frames at 256 × 256 and 24 fps. It uses 30 steps, CFG 3 and switches denoisers at 0.875. [Pusa weights](https://huggingface.co/RaphaelLiu/Pusa-Wan2.2-V1/tree/d66132768e8783a60a53fb05e64938c75e21b2a4) · [Sampling settings](config.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/pusa_wan22_v1/run.sh --image /workspace/tianyi/models/pusa_wan22_v1/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/pusa.mp4
python3 evaluation/vbench_i2v/evaluate.py --model pusa_wan22_v1
```

Run `M001678-vbench-i2v15-20261130` scored **0.8519029504356844** across 10 VBench I2V dimensions on 15 reference-image and prompt pairs. [Evaluation](../../../evaluation/vbench_i2v/README.md)
