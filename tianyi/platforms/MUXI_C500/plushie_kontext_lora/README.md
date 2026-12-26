# Plushie Kontext LoRA on MetaX C500

[Plushie Kontext](https://huggingface.co/fal/Plushie-Kontext-Dev-LoRA)
turns a subject into a stuffed toy. The C500 launcher runs the
[A100 pipeline](../../../models/plushie_kontext_lora/infer.py) with the same
BF16 [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
and CPU offload. It keeps the full RGB input and lets the pipeline choose
the output size up to 1,048,576 pixels.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set `MUXI_RENDER_DEVICE` to the allocated card.
The first run downloads the base and adapter. The pipeline adds
`Convert to plushie style` to the instruction and samples for 28 steps
at guidance 2.5 with a CPU generator.

Example input · [avatar.png](../../../models/plushie_kontext_lora/avatar.png)

```sh
tianyi/platforms/MUXI_C500/plushie_kontext_lora/run.sh \
  --image /workspace/tianyi/models/plushie_kontext_lora/avatar.png \
  --prompt 'Turn the character into a plush toy.' \
  --seed 42 --output /outputs/plushie.png
```

## Evaluation

Generate the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) edits on C500.
Share the complete output directory with the A100 host for scoring.
The Judge reads the original instructions without the style prefix.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model plushie_kontext_lora --phase prepare --output-dir outputs/plushie
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model plushie_kontext_lora --phase generate --output-dir outputs/plushie

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model plushie_kontext_lora --phase score --output-dir outputs/plushie
```
