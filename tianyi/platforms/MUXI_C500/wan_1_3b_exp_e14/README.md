# Wan 1.3B Experimental E14 on MetaX C500

This text-to-video model uses an
[experimental epoch-14 transformer](https://huggingface.co/NSFW-API/NSFW_Wan_1.3b/tree/4d8db25317335b4a0cfbefad9877b893f08dbc67)
with the [Wan2.1 1.3B pipeline](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b).
Both platforms use BF16, model CPU offload, a CPU noise generator and 16
denoising steps at guidance 4.5. Each clip has 17 frames at 832 × 480 and
8 fps.

Run from the repository root with the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
tianyi/platforms/MUXI_C500/wan_1_3b_exp_e14/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The [VBench-T2V evaluation](../../../../evaluation/vbench_t2v/README.md)
uses the same 15 prompts and seeds 42–56 as A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_1_3b_exp_e14
```
