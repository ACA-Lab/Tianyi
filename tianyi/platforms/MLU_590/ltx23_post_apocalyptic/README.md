# LTX 2.3 Post-Apocalyptic on MLU590

The Post-Apocalyptic LoRA adds abandoned environments and weathered
surfaces to LTX 2.3 clips. This workflow uses LoRA strength 1, eight
Euler ancestral CFG++ steps and guidance 4. It outputs 17 frames at
576 × 320 and 24 fps. The weights download from pinned Hugging Face
revisions.
[Author model card](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Post_Apocalyptic_Style_LoRa)

Run from the repository root with the shared MLU590 image.

```bash
tianyi/platforms/MLU_590/ltx23_post_apocalyptic/run.sh \
  --prompt "An explorer walks through an abandoned city." --seed 42 \
  --output /outputs/clip.mp4
```

VBench uses the same 15 prompts and 16 dimensions as A100.
[Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_post_apocalyptic
```
