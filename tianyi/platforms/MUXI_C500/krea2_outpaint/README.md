# Krea 2 Outpaint on MetaX C500

[Krea 2 Outpaint](https://huggingface.co/yijunwang2/krea2-outpaint) extends
a photo onto a 768 × 512 canvas. It fits the source into the upper-left
512 × 512 area without stretching it, then blends the source back into the
generated scene along a 32-pixel border.

## Inference

Follow the [C500 setup](../README.md#setup) for one card. Accept the
[Krea 2 Turbo license](https://huggingface.co/krea/Krea-2-Turbo) and set
`HF_TOKEN` for the first download.

Example input · [kitchen-00.jpg](../../../models/krea2_outpaint/kitchen-00.jpg)

```sh
bash tianyi/platforms/MUXI_C500/krea2_outpaint/run.sh \
  --image /workspace/tianyi/models/krea2_outpaint/kitchen-00.jpg \
  --prompt 'Extend the kitchen to the right.' \
  --seed 42 --output /outputs/beach.png
```

The BF16 pipeline uses the rank-32 LoRA at scale 1, eight steps, guidance 0
and a CPU generator.

## Evaluation

Run [ImgEdit](../../../../evaluation/imgedit/MUXI_C500.md#krea-2-outpaint-on-metax-c500)
on the 50 fixed inputs. Share the output directory between hosts or copy
it to the A100 host after generation.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_outpaint --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_outpaint --phase generate

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_outpaint --phase score
```
