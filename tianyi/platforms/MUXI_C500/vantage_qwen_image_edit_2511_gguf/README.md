# vantagewithai Qwen-Image-Edit-2511 GGUF on MetaX C500

This Q4_K_M checkpoint edits an image from a text instruction. The shared A100 workflow scales the input to one megapixel and runs 40 Euler steps with the simple schedule, guidance 4 and an AuraFlow shift of 3. [Published checkpoint](https://huggingface.co/vantagewithai/Qwen-Image-Edit-2511-GGUF/tree/e46674c6c19a2de7a7f7e0a42227c5bb70f114cd)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [castle.jpg](../../../models/vantage_qwen_image_edit_2511_gguf/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/vantage_qwen_image_edit_2511_gguf/run.sh \
  --image /workspace/tianyi/models/vantage_qwen_image_edit_2511_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) uses the same 50 images, instructions, seeds and Judge rubric as A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model vantage_qwen_image_edit_2511_gguf
```
