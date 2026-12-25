# Sulphur 2 Base FP8 Mixed

The FP8 mixed checkpoint supplies the transformer, video VAE, audio VAE and Gemma projection. The workflow generates synchronized video and audio, upscales the video latents by 2×, and refines the result at 1344 × 768. The first stage uses eight Euler ancestral CFG++ steps and a request-specific seed. The three-step LCM refinement uses the fixed seed 42. [Publisher weights](https://huggingface.co/SulphurAI/Sulphur-2-base/tree/65587bbb38c700622f9434a16e732c8b280c115e) · [Workflow](workflow.json)

## Inference

```sh
bash tianyi/models/sulphur_2_base/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur_2_base/sample.mp4
```

## Evaluation

[VBench](../../../evaluation/vbench_t2v/README.md) scores 15 clips of 241 frames at 24 fps.
Each stage-one seed from 42 to 56 produces one clip. The score averages 16 dimensions.
The background judge encodes one frame at a time. The color judge matches each
caption to the object label at the same detection index.

```sh
python3 evaluation/vbench_t2v/evaluate.py --model sulphur_2_base
```
