# LCM-LoRA for Stable Diffusion 1.5 on MetaX C500

[LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5)
edits a source image from a text instruction in four sampling steps.
Both platforms resize the input to 512 × 512 with Lanczos and run SD 1.5
in FP16 with strength 0.6 and guidance 1.0.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your assigned card. The first run downloads the
[SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
from ModelScope and the adapter and CLIP encoder from Hugging Face.

Example input · [castle.jpg](../../../models/lcm_lora_sd15/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lcm_lora_sd15/run.sh \
  --image /workspace/tianyi/models/lcm_lora_sd15/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) downloads
the benchmark, generates the same 50 edits requested on A100 and scores
them on C500. It writes the normalized mean to
`outputs/lcm_lora_sd15/imgedit50_muxic500/metrics.json`.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_lora_sd15
```
