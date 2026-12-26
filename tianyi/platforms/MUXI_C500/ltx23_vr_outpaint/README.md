# LTX 2.3 VR-Outpaint IC-LoRA on MetaX C500

VR-Outpaint is a panoramic outpainting adapter for LTX 2.3. This entry point runs
its text-to-video recipe with LTX 2.3 Distilled 1.1. At adapter strength 1 and
CFG 1, it generates 97 frames with audio at 768 × 512 and 24 fps using eight
Euler ancestral CFG++ steps.

With the shared C500 image and an allocated render node, run from the repository root.

```sh
tianyi/platforms/MUXI_C500/ltx23_vr_outpaint/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/video.mp4
```

The launcher downloads the published weights on first use. [Adapter](https://huggingface.co/Muapi/vr-outpaint-ic-lora-ltx2.3-equirectangular-outpaint-lora) · [LTX 2.3](https://huggingface.co/Lightricks/LTX-2.3) · [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_vr_outpaint
```

The VBench proxy uses the same 15 text prompts and seeds as A100. It scores
text-to-video quality with 16 judges. [Evaluation](../../../../evaluation/vbench_t2v/README.md)
