# LTX-2 19B Depth Control

The A100 run used one GPU, the FP8 LTX-2 base, and the depth IC-LoRA at strength 1.0. The sampler produces 33 frames at 576 × 320 and 24 fps. Inference takes numbered relative-depth PNGs. [Author checkpoint](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Depth-Control)

~~~bash
bash tianyi/models/ltx2_depth_control/run.sh --guides /outputs/guides \
    --prompt 'A slow camera move through a city street' --output /outputs/generated.mp4
python3 evaluation/ltx_depth_alignment/evaluate.py
~~~

The archived score is **0.15520387117374324** on the first 33 frames of the author's city clip. The metric pools precision and recall of Sobel edges from the output and relative-depth guides within two pixels. It measures structural alignment for this clip.

The evaluation downloads the author clip and regenerates its depth maps with DepthCrafter. Pass the archived PNG directory via `--guides` to reuse the exact reference maps. The original preprocessing run did not record a seed, so regenerated maps may differ.
