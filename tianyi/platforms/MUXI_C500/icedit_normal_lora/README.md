# ICEdit Normal LoRA on MetaX C500

[ICEdit](https://huggingface.co/RiverZ/normal-lora) places two copies of an
image side by side, edits the masked copy on the right and returns that half.
C500 uses the [A100 pipeline](../../../models/icedit_normal_lora/infer.py)
with BF16 weights, CPU offload, 28 steps and guidance 50. The VAE encoder
adds each bias after the convolution on C500.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to your card. Accept the [FLUX.1 Fill terms](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
and set `HF_TOKEN` for the first download.

Example input · [castle.jpg](../../../models/icedit_normal_lora/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/icedit_normal_lora/run.sh \
  --image /workspace/tianyi/models/icedit_normal_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Run the first two [ImgEdit](../../../../evaluation/imgedit/README.md) phases on
C500. Copy the entire output directory to the A100 host for scoring, or use
a shared directory. The same A100 Judge scores both sets of 50 edits.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model icedit_normal_lora --phase prepare --output-dir outputs/icedit
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model icedit_normal_lora --phase generate --output-dir outputs/icedit

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model icedit_normal_lora --phase score --output-dir outputs/icedit
```
