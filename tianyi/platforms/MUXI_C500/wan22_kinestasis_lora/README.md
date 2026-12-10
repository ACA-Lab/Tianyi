# Wan2.2 Kinestasis on MetaX C500

Kinestasis generates video from text. The launcher downloads
[Wan2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)
and the [Kinestasis adapter](https://huggingface.co/Cseti/wan2.2-14B-Kinestasis_concept-lora-v1/tree/6673353d321ae6eb2fdd82fc1df826635a48c56e)
from Hugging Face. It applies the adapter at strength 0.9 to the high-noise
expert.

The BF16 pipeline uses model CPU offload, 30 UniPC steps, flow shift 4,
guidance 7.5 and CPU-seeded noise. It produces 49 frames at 848 × 480 and
16 fps.

```sh
bash tianyi/platforms/MUXI_C500/wan22_kinestasis_lora/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/kinestasis.mp4
```

Run the [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md)
with the same shared C500 image.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_kinestasis_lora
```
