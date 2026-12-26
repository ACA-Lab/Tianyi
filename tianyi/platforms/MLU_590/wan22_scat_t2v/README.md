# Wan 2.2 ScatMaster V2 T2V on MLU590

ScatMaster V2 adds separate high- and low-noise LoRAs to Wan 2.2 T2V A14B. The BF16 model runs on one MLU590 and keeps idle model components in CPU memory. The benchmark recipe uses eight UniPC steps, guidance 5 and shift 4 to produce 81 frames at 832 × 480 and 16 fps. [LoRA weights](https://huggingface.co/obsxrver/wan2.2-t2v-scat/tree/924e0edc3cc8e1c55ae3151189c95e002b3c5726) · [Wan 2.2 base](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)

Use the shared `tianyi:mlu590-comfyui` image.

```sh
tianyi/platforms/MLU_590/wan22_scat_t2v/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/wan22-scat.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_scat_t2v
```

The evaluation uses the same 15 prompts, seeds and 16 VBench dimensions as A100. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
