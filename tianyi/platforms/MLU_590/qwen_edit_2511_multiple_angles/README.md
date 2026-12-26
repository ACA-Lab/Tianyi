# Qwen Image Edit 2511 Multiple Angles on MLU590

The [Multiple Angles LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA/tree/e3066224ab74263f4a5b6179cd1a3b0a15577e44)
changes the viewpoint of an input image. It runs on the BF16 Qwen Image Edit
2511 pipeline with 20 steps, true CFG 1 and a 768 × 768 output. The runner
downloads the pinned base and adapter and uses CPU offload for idle modules.

Put the source image in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2511_multiple_angles/run.sh \
  --image /outputs/input.jpg --prompt "Show the subject from the left" \
  --seed 42 --output /outputs/left-view.png
```

ImgEdit runs 50 image and instruction pairs and scores the edited images.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_multiple_angles
```
