# Wan2.2 Kinestasis Concept LoRA

Generate text-conditioned video using the Kinestasis adapter at strength 0.9 on the high-noise expert. The recorded loader applied 800 LoRA tensors to this expert and used the unmodified low-noise expert. Sampling uses BF16, CPU offload, 30 UniPC steps with flow shift 4, CFG 7.5 and a CPU seed generator. Each request runs on one A100. [Publisher adapter](https://huggingface.co/Cseti/wan2.2-14B-Kinestasis_concept-lora-v1/tree/6673353d321ae6eb2fdd82fc1df826635a48c56e) · [Base model](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)

```sh
bash tianyi/models/wan22_kinestasis_lora/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_kinestasis_lora/sample.mp4
```

Run `M000425-b1-vbench15-20261113` distributed its 15 prompts among independent single-GPU workers. All 15 videos decoded at 848 × 480, 49 frames and 16 fps. The 16-dimension VBench macro mean was **0.682324**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_kinestasis_lora
```
