# LTX-2.3 Bodypositivity on MLU590

Bodypositivity is an LTX-2.3 IC-LoRA that restyles the body shape of subjects
in a video. The runner uses a 17-frame slow zoom from a still image as its
video guide. For your own prompts, include the author's `bodypositivity`
trigger. Weights come from pinned Hugging Face revisions.
[Publisher weights](https://huggingface.co/TheBurgstall/ltx-2.3-bodypositivity-lora/tree/0a1870ed21ce7c7c563e4889be604334ea625283)

Run from the repository root with the shared MLU590 image.

Example input · [bear.jpg](../../../models/ltx23_bodypositivity/bear.jpg)

```bash
tianyi/platforms/MLU_590/ltx23_bodypositivity/run.sh \
  --image /workspace/tianyi/models/ltx23_bodypositivity/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/clip.mp4
```

VBench I2V uses the same 15 reference images and original prompts as A100.
It scores the 17-frame clips across 10 dimensions. The benchmark passes its
prompts through verbatim.
[VBench protocol](../../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_bodypositivity
```
