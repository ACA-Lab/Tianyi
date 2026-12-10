# Wan2.1 I2V 14B 720P Diffusers

The 720P run offloaded one transformer block per group without asynchronous streaming. The FP32 image encoder and VAE accompany the BF16 text encoder and unquantized transformer. The author’s aspect-ratio rule resizes each reference on a 16-pixel grid. All 15 square reference images produced 960 × 960 clips. On one A100, sampling takes 50 UniPC steps with guidance 5.0 and a CPU generator to produce 81 frames at 16 fps. [Publisher checkpoint](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers/tree/eb849f76dfa246545b65774a9e25943ee69b3fa3)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_i2v_14b_720p/run.sh --image /workspace/tianyi/models/wan21_i2v_14b_720p/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_i2v_14b_720p/sample.mp4
```

All 15 videos from `M002196-i2v-11` decoded successfully. The mean across the 10 VBench dimensions was **0.7830360994536399**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_i2v_14b_720p
```
