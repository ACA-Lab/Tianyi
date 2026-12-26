# LTX-2.3 Ungrade on MetaX C500

[Ungrade](https://huggingface.co/oumoumad/LTX-2.3-22b-IC-LoRA-Ungrade)
corrects warm color casts in video. The [A100 workflow](../../../models/ltx_restoration.json)
applies the adapter twice at strength 1 to LTX-2.3 22B dev. It uses
50 Euler steps, guidance 4 and CPU VAE decoding.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The runner downloads the checkpoint,
text encoder and adapter from Hugging Face and writes a 24 fps clip.

Example input · [warm-frames](../../../models/ltx23_ungrade/warm-frames/)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_ungrade/run.sh \
  --frames /workspace/tianyi/models/ltx23_ungrade/warm-frames --seed 42 \
  --output /outputs/restored.mp4
```

## Evaluation

The [DAVIS restoration evaluation](../../../../evaluation/davis_video_restoration/README.md)
adds a synthetic orange cast to five clips from DAVIS 2017. It compares
the restored frames with the clean targets using RGB PSNR and SSIM.

```sh
python3 -m evaluation.davis_video_restoration.evaluate_MUXIC500 --model ltx23_ungrade
```
