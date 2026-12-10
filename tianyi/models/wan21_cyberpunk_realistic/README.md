# Wan2.1 Cyberpunk Realistic LoRA

Animate a reference image with the Q4_K_M Wan2.1 I2V 14B 480P model and the Cyberpunk Realistic adapter. The frozen prompts were submitted verbatim. The adapter was applied to 480 targets at strength 1. Each clip has 17 frames at 832 × 480 and 8 fps, with 12 UniPC steps, CFG 5 and shift 5. The scorer reads lossless FFV1 Matroska videos whose decoded RGB frames match the generated WebPs. [Publisher weights](https://huggingface.co/fofr/wan-14b-cyberpunk-realistic/tree/ffd831435c495c94cef8004d80adfd2bac5d12d7) · [Graph](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_cyberpunk_realistic/run.sh --image /workspace/tianyi/models/wan21_cyberpunk_realistic/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_cyberpunk_realistic/sample.mkv
```

Run `M000682-wan-i2v-vbench-15-proxy_17f_1of5-Q4_K_M-prompt_contract-retest-20261124` decoded all 15 videos. Its 10-dimension VBench proxy score was **0.780645** using one sample per prompt. [Frozen inputs and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_cyberpunk_realistic
```
