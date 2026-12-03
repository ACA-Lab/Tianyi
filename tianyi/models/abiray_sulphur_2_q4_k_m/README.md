# Sulphur 2 Q4_K_M (Abiray)

The Abiray and aman5g Q4_K_M releases have identical transformer bytes. This run used the archived aman5g copy. The launcher downloads the matching Abiray release. The workflow generates synchronized video and audio, upscales the video latents by 2×, and refines the result at 1344 × 768. The first stage uses eight Euler ancestral CFG++ steps and a request-specific seed. The three-step LCM refinement uses the fixed seed 42. [Publisher weights](https://huggingface.co/Abiray/Sulphur-2-base-GGUF/tree/2f3c86a0099a35e2afe8b9f6e6f255900d4fd67b) · [Workflow](workflow.json)

```sh
bash tianyi/models/abiray_sulphur_2_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/abiray_sulphur_2_q4_k_m/sample.mp4
```

Run `M000024-t2v-06` decoded 15 videos of 241 frames at 24 fps and scored **0.569649** across 16 VBench dimensions. [Frozen prompts and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model abiray_sulphur_2_q4_k_m
```
