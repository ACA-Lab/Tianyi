# QuantStack Qwen-Image-Edit-2509 GGUF on MetaX C500

This Q6_K release of Qwen-Image-Edit-2509 edits an image from a text instruction. C500 runs the same ComfyUI workflow as A100 with BF16 sampling at 1024 × 1024, 40 Euler steps, the simple schedule and CFG 4. The first run downloads the pinned [GGUF checkpoint](https://huggingface.co/QuantStack/Qwen-Image-Edit-2509-GGUF/tree/84a3006979126011422eeeefe0c9485ddf431ef5), [text encoder](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) and [VAE](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE`.

Example input · [castle.jpg](../../../models/quantstack_qwen_image_edit_2509_gguf/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/quantstack_qwen_image_edit_2509_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_qwen_image_edit_2509_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model quantstack_qwen_image_edit_2509_gguf
```

[ImgEdit50](../../../../evaluation/imgedit/README.md) uses the same images, instructions, seeds and Judge settings as the A100 evaluation. The accepted C500 run scored **0.798**.
