# DAVIS video VAE reconstruction

```sh
python3 evaluation/davis_video_vae/evaluate.py --model wan21_vae
python3 evaluation/davis_video_vae/evaluate.py --model prunavaed
```

The first 15 sequences in the DAVIS 2017 validation list each contribute a 16-frame clip. The frame at sample index `i` is `round(i * (sequence_length - 1) / 15)`. Preprocessing resizes to 512 × 288 with Lanczos and writes quality-95 JPEGs with 4:4:4 chroma. FFmpeg 4.4.2 encodes them at 8 fps with x264 CRF 18 and YUV 4:2:0. The evaluator checks each MP4 against the scored input. [DAVIS 2017](https://davischallenge.org/davis2017/code.html) · [Validation archive](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip)

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluator prepares the same clips and scores unrounded reconstructions on the selected card.

```sh
python3 -m evaluation.davis_video_vae.evaluate_MUXIC500 --model wan21_vae
python3 -m evaluation.davis_video_vae.evaluate_MUXIC500 --model prunavaed
```

The default output directory is `outputs/<model>/davis_video_vae_muxic500/`. [Wan 2.1 VAE inference](../../tianyi/platforms/MUXI_C500/wan21_vae/README.md) · [PrunaVAED inference](../../tianyi/platforms/MUXI_C500/prunavaed/README.md)

The VAE receives the first nine frames of each decoded clip, resized with Lanczos to the model’s evaluation resolution. Each clip contributes one PSNR value using peak 255 and the RGB MSE over all nine float reconstructions before rounding or MP4 encoding. The final score is the arithmetic mean over 15 clips. The evaluator also saves 16 fps H.264 previews.
