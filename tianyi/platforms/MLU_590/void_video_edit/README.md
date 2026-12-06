# Netflix VOID on MLU590

VOID pass 1 removes an object and its interactions from a video using a four-class mask. The input directory contains `input_video.mp4`, `quadmask_0.mp4`, and `prompt.json` with a `bg` field describing the desired scene. This runner uses the BF16 checkpoint with model CPU offload and runs 30 DDIM steps. The author pipeline pads the clip to an 85-frame window at 672 × 384 and 12 fps. [Author code](https://github.com/netflix/void-model/tree/e3914f8f551dd4b880661991fd6b28cd1699a97a) · [Weights](https://huggingface.co/netflix/void-model/tree/1a0ed95d55ff6a85b7501ce82cde21d3be695943)

## Inference

Run from the repository root. The first run downloads the VOID and CogVideoX-Fun checkpoints from Hugging Face. With the default output mount, the following commands download the author's sample and write the edit and a comparison video to `outputs/void/result/`.

```sh
python3 evaluation/void_lime/evaluate.py prepare --work-dir outputs/void
bash tianyi/platforms/MLU_590/void_video_edit/run.sh \
  --input-dir /outputs/void/lime --output-dir /outputs/void/result --seed 42
```

## Evaluation

The evaluator runs the same lime clip and measures background preservation with PSNR on the 46 source frames. It uses the RGB tensor before encoding and excludes the 39 padding frames. The archived MLU590 score was **36.46 dB**. [Sample and scoring](../../../../evaluation/void_lime/README.md)

```sh
python3 evaluation/void_lime/evaluate_MLU590.py --model void_video_edit
```

Find the output videos and `frames.pt` in `outputs/void_video_edit/void-lime-mlu590/result/` and the scores in `metrics.json` in the parent directory.
