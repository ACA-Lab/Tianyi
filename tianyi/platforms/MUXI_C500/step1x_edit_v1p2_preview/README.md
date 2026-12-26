# Step1X-Edit v1.2 Preview on MetaX C500

[Step1X-Edit v1.2 Preview](https://huggingface.co/stepfun-ai/Step1X-Edit-v1p2-preview)
edits an RGB image from a text instruction. The model plans the edit
and reviews the generated result with reflection enabled.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/step1x_edit_v1p2_preview/run.sh \
  --image /outputs/input.jpg --prompt 'Change the blue sky to a sunset.' \
  --seed 42 --output /outputs/result.png
```

The launcher selects the author's preview pipeline. It uses the
[A100 sampling settings](../../../models/step1x_edit_v1p2_preview/config.json)
of 28 steps and true CFG 4, with BF16 weights, CPU offload and a CPU generator.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and seeds 42–91. ImgEdit Judge
rates the first returned image for each instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model step1x_edit_v1p2_preview
```
