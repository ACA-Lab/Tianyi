# JoyAI-Image-Edit on four MLU590 cards

[JoyAI-Image-Edit](https://huggingface.co/jdopensource/JoyAI-Image-Edit/tree/20af57b100ab1f71b73daab5e96d293d8bf8ab5f) edits a photo from a text instruction. The launcher shares the [A100 entry point](../../../models/joyai_image_edit_native) and downloads the checkpoint on first use. FSDP shards the transformer across four cards. The [author’s pipeline](https://github.com/jd-opensource/JoyAI-Image/tree/0dc5673f3a124d8a064f06daecc4300a4eb76b98) uses BF16, 50 steps, guidance 4 and the 1024 resolution bucket.

## Inference

For a new cache, run this once on A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. The CPU uses these tables to reproduce the initial diffusion noise from the seed. The VAE keeps its own random stream on MLU.

```sh
python3 -m scripts.build_mlu590_sincos
```

The default cards are 0–3. Set `MLU_CARDS` to four card indices in ascending order if you need a different set.

Example input · [castle.jpg](../../../models/joyai_image_edit_native/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/joyai_image_edit_native/run.sh \
  --image /workspace/tianyi/models/joyai_image_edit_native/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/sketch.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model joyai_image_edit_native
```

The evaluator runs 50 [ImgEdit](../../../../evaluation/imgedit) instructions with seeds 42–91 and prints the scoring command. Share the output directory with the A100 host to score both sets of edits with the same Judge.
