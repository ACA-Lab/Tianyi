# Sulphur 2 Q4_K_M (aman5g)

The Q4_K_M transformer uses the LTX-2.3 checkpoint for the audio and video VAEs and Gemma projection. The workflow generates synchronized video and audio, upscales the video latents by 2×, and refines the result at 1344 × 768. The first stage uses eight Euler ancestral CFG++ steps and a request-specific seed. The three-step LCM refinement uses the fixed seed 42. [Publisher weights](https://huggingface.co/aman5g/Sulphur-2-base-GGUF/tree/f218b279a41635f03149a8af024a3cfaabb02d0a) · [Workflow](workflow.json)

```sh
bash tianyi/models/sulphur_2_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur_2_q4_k_m/sample.mp4
```

Run `M000136-t2v-10` decoded 15 videos of 241 frames at 24 fps and scored **0.569649** across 16 VBench dimensions. [Frozen prompts and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model sulphur_2_q4_k_m
```
