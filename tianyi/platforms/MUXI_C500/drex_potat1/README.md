# DREX Potat1 on MetaX C500

DREX Potat1 turns text into a 256 × 256 video of 16 frames at 8 fps. Both platforms use the native ModelScope 1.4.2 pipeline, 50 DDIM steps, guidance 9, the checkpoint's default negative prompt and seeded CPU noise. [DREX weights](https://huggingface.co/DREX-Institute/potat1.pth/tree/a7543f11ae5b17e50972c01bc4b6ae93ca8eec57) · [DAMO components](https://huggingface.co/ali-vilab/modelscope-damo-text-to-video-synthesis/tree/be1226886fc784c82239d75da687258d78cfd3bd) · [A100 runner](../../../models/drex_potat1/README.md)

## Inference

Build the shared C500 image and select a render node. The first run downloads the pinned Potat1 denoiser, DAMO VQGAN and OpenCLIP weights. The DAMO base weights use CC BY-NC 4.0. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/drex_potat1/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/potat1.mp4
```

## Evaluation

VBench evaluates the same 15 prompts with seeds 42 through 56. The archived mean across all 16 dimensions was **0.649692** on C500 and **0.622550** on A100. [Evaluation instructions](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model drex_potat1
```
