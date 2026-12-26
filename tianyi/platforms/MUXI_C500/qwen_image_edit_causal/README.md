# Qwen Image Edit Causal on MetaX C500

[Qwen Image Edit Causal](https://github.com/ModelTC/Qwen-Image-Edit-Causal)
uses block-causal attention to edit a photo in four sampling steps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the [causal weights](https://huggingface.co/lightx2v/Qwen-Image-Edit-Causal)
and the [tokenizer](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_image_edit_causal/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_edit_causal/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_causal/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The pipeline uses the Qwen Image Edit 2511 tokenizer, BF16 weights, sequential CPU offload
and true CFG 1. The CPU generator takes the seed passed to the launcher.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores the 50 source images and edit instructions with seeds 42 through 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_causal
```
