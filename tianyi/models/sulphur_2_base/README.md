# Sulphur 2 Base FP8 Mixed

The FP8 mixed checkpoint supplies the transformer, video VAE, audio VAE and Gemma projection. The workflow generates synchronized video and audio, upscales the video latents by 2×, and refines the result at 1344 × 768. The first stage uses eight Euler ancestral CFG++ steps and a request-specific seed. The three-step LCM refinement uses the fixed seed 42. [Publisher weights](https://huggingface.co/SulphurAI/Sulphur-2-base/tree/65587bbb38c700622f9434a16e732c8b280c115e) · [Workflow](workflow.json)

```sh
bash tianyi/models/sulphur_2_base/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur_2_base/sample.mp4
```

Run `M001985-t2v-05` decoded 15 videos of 241 frames at 24 fps and scored **0.651859** across 16 VBench dimensions. [Frozen prompts and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model sulphur_2_base
```
