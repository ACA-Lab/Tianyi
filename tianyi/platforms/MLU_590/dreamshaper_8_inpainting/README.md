# DreamShaper 8 Inpainting on MLU590

[DreamShaper 8 Inpainting](https://huggingface.co/Lykon/dreamshaper-8-inpainting/tree/a09e9d0bb9849aaf46c8fc59dfa604796da15a39) edits masked regions of an image. The [A100 example](../../../models/dreamshaper_8_inpainting/README.md) resizes the input to 512 × 512 and covers the whole frame with a white mask. Both platforms use FP16, 25 DEIS steps, guidance 7.5 and strength 1.

## Inference

The launcher downloads the checkpoint from Hugging Face. The initial noise and the masked image's VAE sample use the [shared A100 tables](../chronoedit_14b/README.md#inference).

Example input · [castle.jpg](../../../models/dreamshaper_8_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/dreamshaper_8_inpainting/run.sh \
  --image /workspace/tianyi/models/dreamshaper_8_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/dreamshaper_8_inpainting/castle.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with seeds 42–91. The normalized judge mean was **0.462** on MLU590 and **0.450** on A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model dreamshaper_8_inpainting
```
