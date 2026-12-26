# Yahoo photo background generation on MLU590

Yahoo replaces the background while keeping the foreground subject in place.
The CPU [mask predictor](https://github.com/plemeri/transparent-background/releases/tag/1.2.12)
runs on a centered 512 × 512 photo. Its inverted foreground mask guides both
inpainting and ControlNet. The [Yahoo pipeline and weights](https://huggingface.co/yahoo-inc/photo-background-generation/tree/719f1ac136b76609d8bd371606d0eaeda731b0dd)
run on MLU590 in FP32 with 20 UniPC steps, guidance 7.5 and ControlNet scale 1.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

The first run downloads the mask predictor from GitHub and the inpainting
weights from Hugging Face.

Example input · [portrait.jpg](../../../models/yahoo_photo_background/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/yahoo_photo_background/run.sh \
  --image /workspace/tianyi/models/yahoo_photo_background/portrait.jpg \
  --prompt 'Isolate the person from the background.' \
  --seed 42 --output /outputs/lake.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/) downloads 50 source photos and checks each predicted mask against
the A100 reference. The Judge scores the edit against the original photo
and instruction.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model yahoo_photo_background
```

Results go to `outputs/yahoo_photo_background/imgedit50-mlu590/`.
