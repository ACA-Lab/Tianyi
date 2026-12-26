# MoviiGen1.1 Q4_K_M on MetaX C500

MoviiGen1.1 generates video from text. This workflow uses the publisher's
[Q4_K_M checkpoint](https://huggingface.co/wsbagnsv1/MoviiGen1.1-GGUF/blob/4d5d13fca60d24c5604693ef7ab0c06ef786a4f1/MoviiGen1.1-Q4_K_M.gguf)
with the FP16 UMT5 encoder and Wan2.1 VAE. The shared C500 Docker image
includes ComfyUI and its GGUF loader. The launcher downloads the checkpoints
from Hugging Face on the first run.

The workflow generates 81 frames at 1280 × 720 and 16 fps with 40 UniPC
steps, the simple schedule, CFG 5.0, shift 5.0 and tiled VAE decoding.

```sh
bash tianyi/platforms/MUXI_C500/moviigen_1_1_q4_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/moviigen.mp4
```

Run the [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md)
with the shared C500 image. The frozen protocol produces one clip for each
of 15 prompts and scores all 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model moviigen_1_1_q4_k_m
```
