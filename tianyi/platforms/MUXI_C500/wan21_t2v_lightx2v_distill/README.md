# Wan2.1 T2V LightX2V Step Distill on MetaX C500

This distilled Wan2.1 model generates an 81-frame video from a text prompt. It uses BF16, PyTorch SDPA, four DMD2 steps, guidance 1 and shift 5. The launcher downloads the [denoiser, VAE and text encoder][weights] from Hugging Face.

Build the [shared C500 image][image], then set `MUXI_RENDER_DEVICE` to the allocated render node.

~~~sh
tianyi/platforms/MUXI_C500/wan21_t2v_lightx2v_distill/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
~~~

The [VBench evaluation][evaluation] generates 15 videos at 832 × 480 and 16 fps and scores 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_lightx2v_distill
~~~

[weights]: https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v/tree/14734f864b35505d8abf94dcca65b96642fa618f
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/vbench_t2v/README.md
