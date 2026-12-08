# Segmind VegaRT

VegaRT is a LoRA that adapts Segmind Vega for text-to-image generation in four steps. The shared loader downloads the base and adapter from Hugging Face and fuses the LoRA into the FP16 pipeline. [Base checkpoint](https://huggingface.co/segmind/Segmind-Vega/tree/7714c4363e5856ff974a4f4b068e8691f26d0b40) · [VegaRT adapter](https://huggingface.co/segmind/Segmind-VegaRT/tree/3162e917016cef536fa040ceeeeadd9e09d93e7a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/segmind_vega_rt/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/vega-rt.png
```

GenEval uses the same 100 prompts on both platforms. The pipeline generates 1024 × 1024 images with four LCM steps, guidance 0 and CPU seeds 42–141. With the same scorer, the archived images scored 0.6625 on C500 and 0.6375 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model segmind_vega_rt
```
