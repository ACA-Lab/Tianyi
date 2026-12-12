# AVSpeech reconstruction

```bash
python3 evaluation/avspeech/evaluate_MLU590.py --model v_express
```

The evaluator reads the [AVSpeech test annotations](https://looking-to-listen.github.io/avspeech/download.html)
from [Hugging Face](https://huggingface.co/datasets/bbrothers/avspeech-metadata).
It uses the 15 intervals in [segments.csv](segments.csv) and downloads each
1.2-second clip from YouTube. Availability depends on the uploader and region.

The working directory is `outputs/v_express/avspeech/`. You can supply the same
trimmed clips as `raw/AVS01.mp4` through `raw/AVS15.mp4`. The evaluator also
accepts prepared samples under `inputs/AVS01/` through `inputs/AVS15/`, each
with `reference.jpg`, `audio_16k_mono.wav`, `kps.pth` and `target_facecrop_30fps.mp4`.

The pipeline fits one 24-frame window to the audio, so the output is 20 fps.
The scorer resamples the 30 fps face crop to 20 fps and computes RGB SSIM
and PSNR on the 24 aligned pairs. `metrics.json` reports frame scores and the
mean across clips. This same-source reconstruction test uses different metrics
from the V-Express paper.
