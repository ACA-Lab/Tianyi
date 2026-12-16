# WAI Illustrious v8.0 on MetaX C500

[WAI Illustrious v8.0](https://huggingface.co/John6666/wai-nsfw-illustrious-v80-sdxl/tree/925cea128f774baa7fb31cbec79f043be15b18b4) is an SDXL model for anime-style images. The [A100 preset](../../../models/wai_illustrious_v80/config.json) runs in FP16 at 512 × 512 with 50 Euler Ancestral steps, guidance 7.5 and an empty negative prompt.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the checkpoint from Hugging Face.

~~~sh
bash tianyi/platforms/MUXI_C500/wai_illustrious_v80/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/wai_illustrious_v80/bench.png
~~~

C500 accumulates CLIP-G LayerNorm and 16 U-Net convolutions in FP32 and returns their outputs in FP16.

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) generates one image per prompt using CPU seeds 42 through 141.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wai_illustrious_v80
~~~
