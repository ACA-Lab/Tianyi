# Scrappy-Doo LTX-2.3 Pixar Toon

The single-stage workflow combines the development checkpoint, its distilled adapter at weight 0.5 and the Pixar Toon adapter at 1.0. CFG is 4. It uses the frozen prompts verbatim and decodes with a tiled CPU VAE. [Publisher weights](https://huggingface.co/Scrappy-Doo/LTX_2.3_Pixar_Toon_Style_LoRa/tree/c98a164e01d784c2b7873cb5e4850434cf94c5e1) · [Workflow](workflow.json)

```sh
bash tianyi/models/scrappy_pixar_toon/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/scrappy_pixar_toon/sample.mp4
```

Run `M001785-t2v-15-02` scored all 15 videos with 17 frames at 576 × 320 and 24 fps. The mean over 16 VBench dimensions was **0.570459** (17-frame resource-limited proxy). [Frozen inputs and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model scrappy_pixar_toon
```
