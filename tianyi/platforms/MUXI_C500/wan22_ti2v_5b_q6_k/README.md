# Wan2.2 TI2V 5B Q6_K on MetaX C500

This quantized Wan2.2 model generates video from text. The shared A100
workflow produces 121 frames at 1280 × 704 and 16 fps using 50 Euler steps,
the simple scheduler, CFG 5 and shift 5.
[Model weights](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/tree/57437632ddd08bdcbd1508c866aa22e126ed51d2) ·
[Shared workflow and dependencies](../../../models/wan22_ti2v_5b_q6_k/README.md)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.
The launcher downloads the checkpoints from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/wan22_ti2v_5b_q6_k/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same
15 prompts and seeds 42–56 as A100. The 16-dimension CPU evaluation gave
C500 0.67573 and A100 0.67398.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_ti2v_5b_q6_k
```
