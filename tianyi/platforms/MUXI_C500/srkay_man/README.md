# SRKay Man on MetaX C500

Xhaheen used DreamBooth to fine-tune Stable Diffusion on portraits. Use the phrase `a photo of srkay man` to request the trained subject.

The first run downloads the [Diffusers weights](https://huggingface.co/Xhaheen/srkay-man_6-1-2022/tree/2f850e80389cace4e47b94381be012c246c19429)
from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/srkay_man/run.sh \
  --prompt 'a photo of srkay man' --seed 42 \
  --output /outputs/srkay_man/example.png
```

The runner uses the [A100 settings](../../../models/srkay_man/config.json)
for 512 × 512 images in FP16, with 50 PNDM steps, guidance 7.5 and an empty
negative prompt. A seeded CPU generator supplies the initial noise.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the 553 original
prompts and seeds 42–594. It does not add `a photo of srkay man`.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model srkay_man --full
```

The runner saves images and scores in
`outputs/srkay_man/geneval553_muxic500/`. Add `--score-only`
to reuse the generated images.
