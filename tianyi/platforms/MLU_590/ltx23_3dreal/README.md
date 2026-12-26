# LTX-2.3 3DREAL on MLU590

3DREAL restyles rendered scenes as photorealistic video while preserving
their motion. The Strong v2 adapter processes 17 frames at 640 × 320
using eight Euler ancestral CFG++ steps and guidance 4. The base,
adapter and text encoder download from pinned Hugging Face revisions.
[Author model card](https://huggingface.co/fal/LTX-2.3-3DREAL-LoRA)

Run from the repository root with the shared MLU590 image. Put a
640 × 320 conditioning clip under `outputs`.

```bash
tianyi/platforms/MLU_590/ltx23_3dreal/run.sh --video /outputs/render.mp4 \
  --prompt "3DREAL. Make the rendered scene photorealistic and preserve its motion." \
  --seed 42 --output /outputs/stylized.mp4
```

The motion benchmark downloads the 15 Kubric inputs used on A100 and
measures how often the output preserves the input flow direction.
[Kubric evaluation](../../../../evaluation/kubric_motion_preservation/README.md)

```bash
python3 evaluation/kubric_motion_preservation/evaluate_MLU590.py --model ltx23_3dreal
```
