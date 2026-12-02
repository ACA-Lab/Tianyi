# AnimateDiff Motion LoRA Pan Right

Generate 16 frames at 512 × 512 and 8 fps on one A100. The run applied the LoRA at strength 1 to Motion Adapter v1.5.2, with Realistic Vision V5.1 and the MSE VAE. It used 25 DDIM steps, guidance 7.5 and FLOAT16 sampling. [Motion LoRA](https://huggingface.co/guoyww/animatediff-motion-lora-pan-right/tree/cbca17e1fc506ace6b9d943d4a3371d1270f6479) · [Inference settings](config.json)

```sh
bash tianyi/models/animatediff_lora_pan_right/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_lora_pan_right/sample.mp4
```

The 15-prompt run scored **0.379387** across 16 VBench dimensions. [Evaluation protocol and dataset](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animatediff_lora_pan_right
```
