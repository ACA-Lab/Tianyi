# FLUX.2 Klein 9B True V2 on MetaX C500

True V2 edits a photo with FLUX.2 Klein 9B and uses LCS nodes to adjust sharpness and color.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` to the two allocated render nodes.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_9b_true_v2/run.sh \
  --image /outputs/input.jpg --prompt 'Change the coat to dark green and keep the fabric texture.' \
  --seed 42 --output /outputs/result.png
```

The first card runs the BF16 diffusion model. The second runs the Qwen3 8B text encoder and VAE. The workflow uses 25 DPM++ 2M steps at CFG 1.0.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs all 50 edits on the same two cards. The judge scores each result on the first card.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_true_v2
```
