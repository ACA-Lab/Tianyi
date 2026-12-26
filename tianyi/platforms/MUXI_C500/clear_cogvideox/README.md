# CLEAR CogVideoX-2b on MetaX C500

CLEAR removes burned-in subtitles from video with a learned conditioning projection and a rank-64 LoRA on CogVideoX-2b. It processes 49 frames at 720 × 480 with FP16 and 50 DPM-Solver++ steps. The command writes the decoded PNG frames alongside the 24 fps MP4. It downloads the [base weights][base] and [CLEAR adapter][adapter] from Hugging Face.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node. Place the 49-frame input in the repository's `outputs` directory.

~~~sh
tianyi/platforms/MUXI_C500/clear_cogvideox/run.sh \
  --video /outputs/subtitled.mp4 --output /outputs/clean.mp4 --seed 42
~~~

The [DAVIS evaluation][evaluation] reports PSNR and SSIM for the full frame and the subtitle region. For a paired run, use the 15 subtitled MP4s from the A100 evaluation. Omit `--input-dir` to generate the clips locally.

~~~sh
python3 -m evaluation.davis_subtitle_removal.evaluate_MUXIC500 \
  --input-dir outputs/clear_cogvideox/davis_subtitle_removal
~~~

[base]: https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01
[adapter]: https://huggingface.co/charlesw09/CLEAR-mask-free-video-subtitle-removal-CogvideoX/tree/95f38e7d6014fe1e64c1dd7f57c0fc2d0bebee3a
[image]: ../whitebox_cartoonizer/README.md#inference
[evaluation]: ../../../../evaluation/davis_subtitle_removal/README.md
