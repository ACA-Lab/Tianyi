# DAVIS video VAE reconstruction

```sh
python3 evaluation/davis_video_vae/evaluate.py --model wan21_vae
```

The first 15 sequences in the DAVIS 2017 validation list each contribute a 16-frame clip. The frame at sample index `i` is `round(i * (sequence_length - 1) / 15)`. Preprocessing resizes to 512 × 288 with Lanczos and writes quality-95 JPEGs with 4:4:4 chroma. FFmpeg 4.4.2 encodes them at 8 fps with x264 CRF 18 and YUV 4:2:0. The evaluator checks each MP4 against the scored input. [DAVIS 2017](https://davischallenge.org/davis2017/code.html) · [Validation archive](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip)

The VAE receives the first nine frames of each decoded clip, resized with Lanczos to the model’s evaluation resolution. Each clip contributes one PSNR value using peak 255 and the RGB MSE over all nine float reconstructions before rounding or MP4 encoding. The final score is the arithmetic mean over 15 clips. The evaluator also saves 16 fps H.264 previews.
