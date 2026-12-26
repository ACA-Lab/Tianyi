# Glass Prism Kontext LoRA on MetaX C500

Glass Prism turns objects in a reference image into reflective glass. C500 and A100 use the full RGB input, BF16 weights, 25 denoising steps, guidance 3.5 and a CPU seed. C500 splits long VAE encoder attention queries into blocks while keeping all keys and values available to each block. The first run downloads the pinned [Glass Prism LoRA](https://huggingface.co/drbaph/GlassPrism-kontext-LoRA/tree/428cf65289540b0d1cc3654ce7ae8ad5dec73054) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/glass_prism_kontext_lora/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/glass_prism_kontext_lora/run.sh \
  --image /workspace/tianyi/models/glass_prism_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model glass_prism_kontext_lora --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model glass_prism_kontext_lora --phase generate
```

Share or copy `outputs/glass_prism_kontext_lora/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model glass_prism_kontext_lora --phase score --a100-judge
```

The accepted C500 run scored **0.478** on the same 50 samples as A100, which scored **0.466**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
