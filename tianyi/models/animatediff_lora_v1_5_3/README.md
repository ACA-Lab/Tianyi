# AnimateDiff Motion LoRA v1.5.3

Generate 16 frames at 512 × 512 and 6.25 fps on one A100. The run applied the LoRA at strength 1 to Motion Adapter v1.5.3, with Realistic Vision V5.1 and the MSE VAE. It used 25 DDIM steps, guidance 7.5 and FLOAT32 sampling. [Motion LoRA](https://huggingface.co/guoyww/animatediff-motion-lora-v1-5-3/tree/8b5ff2775000d82040bf595e66f14db7246c1534) · [Inference settings](config.json)

```sh
bash tianyi/models/animatediff_lora_v1_5_3/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_lora_v1_5_3/sample.mp4
```

The 15-prompt run scored **0.701196** across 16 VBench dimensions. [Evaluation protocol and dataset](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animatediff_lora_v1_5_3
```
