# Wan2.2 Kinestasis Concept LoRA on MLU590

Kinestasis adds a text-to-video LoRA at strength 0.9 to the high-noise expert of Wan2.2 T2V A14B. It generates 49 frames at 848 × 480 and 16 fps. The BF16 pipeline uses 30 UniPC steps, flow shift 4, guidance 7.5 and model CPU offload. [Publisher adapter](https://huggingface.co/Cseti/wan2.2-14B-Kinestasis_concept-lora-v1/tree/6673353d321ae6eb2fdd82fc1df826635a48c56e) · [Base model](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)

Use the shared `tianyi:mlu590-comfyui` image.

```sh
tianyi/platforms/MLU_590/wan22_kinestasis_lora/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/kinestasis.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_kinestasis_lora
```

The evaluation runs the same 15 prompts and seeds as A100 and reports the 16-dimension VBench macro mean. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
