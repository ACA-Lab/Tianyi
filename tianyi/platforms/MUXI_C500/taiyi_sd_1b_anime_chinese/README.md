# Taiyi Stable Diffusion 1B Anime Chinese v0.1

[IDEA-CCNL's anime checkpoint](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Anime-Chinese-v0.1/tree/dc7a5a44ec7fc89eea323f5191eeda0d29fce90b)
generates anime illustrations from Chinese text. It uses a BERT text encoder
and the tokenizer shipped with the model.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference),
set `MUXI_RENDER_DEVICE` to the allocated render node and run from the repository
root. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/taiyi_sd_1b_anime_chinese/run.sh \
  --prompt '黄昏的海边，灯塔和白色帆船' --seed 42 \
  --output /outputs/taiyi_sd_1b_anime_chinese/lighthouse.png
```

The [A100 configuration](../../../models/taiyi_sd_1b_anime_chinese/config.json)
sets a 512 × 512 output, 50 PNDM steps, guidance 7.5 and an empty negative
prompt. Both platforms use FP16 and seed a CPU generator for each image.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 original
English prompts and seeds 42–594. The results measure English prompt
alignment for this Chinese model.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model taiyi_sd_1b_anime_chinese --full
```

Images and scores go to `outputs/taiyi_sd_1b_anime_chinese/geneval553_muxic500/`.
Add `--score-only` to score existing images.
