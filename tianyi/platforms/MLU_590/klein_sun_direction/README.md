# FLUX.2 Klein 9B Sun Direction on MLU590

Sun Direction relights an outdoor scene to match a reference sphere. The
ComfyUI workflow uses distilled FLUX.2 Klein 9B, the Qwen 3 8B text encoder,
and the author's LoRA at strength 1. It samples in BF16 with the Flux2
scheduler, four Euler steps, and CFG 1. The launcher downloads the pinned
weights from Hugging Face. Set `HF_TOKEN` after accepting the base model license.
[Author checkpoint and sphere](https://huggingface.co/eric-venti-seeds/Sun-Direction-Lora-Flux2Klein9B/tree/d9e7e4e2e82094b17155f5654ac3330f91ae449a)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
Pass the scene first and the light sphere second.

```bash
tianyi/platforms/MLU_590/klein_sun_direction/run.sh \
  --image /outputs/scene.png /outputs/sphere.png \
  --prompt "Match the sun direction and lighting shown in the reference sphere while preserving the scene." \
  --seed 42 --output /outputs/relit.png
```

Evaluation downloads the 50 Poly Haven panoramas and the author's reference
sphere. [Dataset and scoring rubric](../../../../evaluation/polyhaven_sun/README.md)

```bash
python3 evaluation/polyhaven_sun/evaluate_MLU590.py --model klein_sun_direction
```
