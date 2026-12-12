# LTX-2 19B Depth Control on MLU590

The [depth IC-LoRA](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Depth-Control)
guides camera motion and scene geometry with a sequence of relative-depth
maps. The runner downloads the FP8 LTX-2 base, Gemma encoder and LoRA from
Hugging Face. It uses 50 Euler steps, CFG 4 and LoRA strength 1.

Put 33 RGB depth maps at 576 × 320 in `outputs/guides`, named
`guide_000.png` through `guide_032.png`. The output is a 24 fps MP4.

```sh
bash tianyi/platforms/MLU_590/ltx2_depth_control/run.sh \
  --guides /outputs/guides --seed 42 \
  --prompt "A slow camera move through a city street" \
  --output /outputs/generated.mp4
```

Evaluation downloads the author's city clip and uses DepthCrafter to build
the guides. It compares generated and guide edges within two pixels over
all 33 frames. The original DepthCrafter run did not record a seed. Use
`--guides PATH` with the original PNGs to reproduce the scored input.

```sh
python3 evaluation/ltx_depth_alignment/evaluate_MLU590.py --model ltx2_depth_control
```
