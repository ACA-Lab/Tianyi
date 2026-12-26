# LTX-2.3 Googly Eyes on MLU590

Googly Eyes is an LTX-2.3 IC-LoRA that adds cartoon googly eyes to subjects
in a video. The runner uses a 17-frame slow zoom from a still image as its
video guide. For your own prompts, include the author's `googlyeyes`
trigger. Weights come from pinned Hugging Face revisions.
[Publisher weights](https://huggingface.co/TheBurgstall/ltx-2.3-googlyeyes-lora/tree/74ad274b70e7d55a727f305d0163a11511fd89f1)

Run from the repository root with the shared MLU590 image.

Example input · [bear.jpg](../../../models/ltx23_googlyeyes/bear.jpg)

```bash
tianyi/platforms/MLU_590/ltx23_googlyeyes/run.sh \
  --image /workspace/tianyi/models/ltx23_googlyeyes/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/clip.mp4
```

VBench I2V uses the same 15 reference images and original prompts as A100.
It scores the 17-frame clips across 10 dimensions. The benchmark passes its
prompts through verbatim.
[VBench protocol](../../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_googlyeyes
```
