# VidToMe on MLU590

VidToMe edits a source video with cross-frame token merging and Stable Diffusion 1.5. It uses FP16 weights on one MLU590 and performs 30 DDIM inversion steps followed by 30 editing steps with CFG 7.5. The input clip is resized and center-cropped to 512 × 512. [Source](https://huggingface.co/jadechoghari/VidToMe/tree/b87f024a28fdd0ce40251f7ad4b71351d6ab8eeb) · [SD 1.5 checkpoint](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

Use the shared `tianyi:mlu590-comfyui` image. The output directory contains both the individual PNG frames and the H.264 video.

```sh
tianyi/platforms/MLU_590/vidtome/run.sh --video /outputs/bicycle.mp4 \
  --source-prompt "A cyclist riding a bicycle along an outdoor path" \
  --edit-prompt "A cyclist riding a bicycle along an outdoor path, rendered as a detailed watercolor illustration" \
  --output-dir /outputs/watercolor
```

```sh
python3 evaluation/davis_vidtome/evaluate_MLU590.py --model vidtome
```

The evaluation uses the same 15 DAVIS clips and fixed prompts as A100. It reports the mean CLIP similarity to the editing prompt and the similarity to corresponding source frames. [DAVIS evaluation](../../../../evaluation/davis_vidtome)
