# Step1X-Edit-v1p2-preview on MLU590

Step1X-Edit changes an image from a text instruction. This preview checkpoint
uses BF16, 28 denoising steps, and true CFG 4. Thinking and reflection are
enabled. The launcher downloads the pinned checkpoint from Hugging Face and
uses model CPU offload while running on MLU590.
[Checkpoint](https://huggingface.co/stepfun-ai/Step1X-Edit-v1p2-preview/tree/f77b8edcde2d8fad57e6c515439e1a242e2e748e)

## Inference

Save the image to edit as `outputs/source.jpg` in the repository root.

```sh
bash tianyi/platforms/MLU_590/step1x_edit_v1p2_preview/run.sh --image /outputs/source.jpg --prompt "Turn this into a clay model." --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model step1x_edit_v1p2_preview
```

The evaluator runs 50 fixed ImgEdit-Bench instructions and scores the first
edited image for each instruction with the ImgEdit judge.
[Evaluation protocol](../../../../evaluation/imgedit/README.md)
