# unsloth Qwen-Image-Edit-2511 GGUF on MetaX C500

This Q4_K_M release of Qwen-Image-Edit-2511 edits an image from a text instruction. C500 runs the A100 ComfyUI workflow, which scales the source to one megapixel and uses BF16 sampling, 40 Euler steps, the simple schedule and CFG 4. The first run downloads the pinned [GGUF checkpoint](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/tree/0d33d9692b4b26212297240d87b0d4719aa4fd06), [text encoder](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) and [VAE](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE`.

Example input · [castle.jpg](../../../models/unsloth_qwen_image_edit_2511_gguf/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/unsloth_qwen_image_edit_2511_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_qwen_image_edit_2511_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_qwen_image_edit_2511_gguf
```

[ImgEdit50](../../../../evaluation/imgedit/README.md) uses the same images, instructions, seeds and Judge settings as the A100 evaluation. The accepted C500 run scored **0.770**.
