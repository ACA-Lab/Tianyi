# Stable Diffusion v1.5 image-to-image on MetaX C500

This model edits a source image using a text prompt. Both platforms use the same FP16 EMA-only checkpoint, CLIP-L encoder and original OpenAI tokenizer. They resize each source to 512 × 512 and request 20 PNDM steps with strength 0.75, guidance 7.5 and the fixture's GPU seed. The first run downloads the pinned assets. [Checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318) · [CLIP-L encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560) · [Tokenizer](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/stable_diffusion_v1_5_img2img/run.sh \
  --image /assets/input.jpg --prompt "Transfer the image into a hand-sculpted claymation style." \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model stable_diffusion_v1_5_img2img
```

The 50 C500 edits scored **0.466** and the 50 A100 edits scored **0.464** when scored together with the original A100 Judge. [ImgEdit dataset and scoring](../../../../evaluation/imgedit/README.md)
