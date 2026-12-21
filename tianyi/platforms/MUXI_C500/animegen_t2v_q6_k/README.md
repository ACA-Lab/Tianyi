# AnimeGen T2V Q6_K on MetaX C500

[AnimeGen Q6_K](https://huggingface.co/NullpoLab/AnimeGen-T2V-GGUF) generates anime clips from text. The [A100 workflow](../../../models/animegen_t2v_q6_k/workflow.json) runs four Euler steps per expert with guidance 1 and shift 3. The high-noise and low-noise experts use [Lightning adapters](https://huggingface.co/lightx2v/Wan2.2-Lightning) at strengths 2 and 1. The second expert continues the same latent without adding noise.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights from Hugging Face on first use and writes an 81-frame video at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/animegen_t2v_q6_k/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates 15 clips and scores all 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animegen_t2v_q6_k
```
