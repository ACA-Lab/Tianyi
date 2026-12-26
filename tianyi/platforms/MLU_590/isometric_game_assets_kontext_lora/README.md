# Isometric Game Assets Kontext LoRA on MLU590

The [fal LoRA](https://huggingface.co/fal/3D-Game-Assets-Kontext-Dev-LoRA) turns a photo into an isometric game illustration. The runner downloads the BF16 [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope and the LoRA from Hugging Face. It uses the [A100 loader](../../../models/kontext_dev/kohya.py) to fill the two missing normalization tensors with zeros.

## Inference

Use the shared [A100 math tables](../../../../scripts/build_mlu590_sincos.py) in `$HF_HOME/tianyi/a100-sincos`. The runner adds the adapter's trigger phrase to your prompt, crops the image to 512 × 512 and runs 20 steps with guidance 3.5.

Example input · [castle.jpg](../../../models/isometric_game_assets_kontext_lora/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/isometric_game_assets_kontext_lora/run.sh \
  --image /workspace/tianyi/models/isometric_game_assets_kontext_lora/castle.jpg \
  --prompt 'An isometric model of the castle.' \
  --seed 42 --output /outputs/cabin_asset.png
```

## Evaluation

Generate the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) edits on MLU590.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model isometric_game_assets_kontext_lora
```

Share the output directory with the A100 host or copy it there. The evaluator prints the command to run on that host.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/isometric_game_assets_kontext_lora/imgedit50-mlu590" \
  scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
```

The same A100 judge scored the A100 edits at 0.486 and the MLU590 edits at 0.484.
