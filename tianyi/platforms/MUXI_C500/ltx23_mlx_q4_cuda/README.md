# LTX-2.3 Distilled INT4 on MetaX C500

LTX-2.3 generates video with synchronized audio from a text prompt. The benchmark lists the
[MLX Q4 release](https://huggingface.co/gajesh/LTX-2.3-mlx-q4/tree/d0dbaea606cf4edf8fb13e993fe453ba0ab90178).
Both platforms run the separately published [INT4 convrot checkpoint](https://huggingface.co/Hippotes/LTX-2.3-quants/tree/a33479850859ba43185520e6b05c36dee3f38dee)
with the same
[ComfyUI workflow](../../../models/ltx23_mlx_q4_cuda/workflow.json).

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the
shared image and select a card. The first run downloads the checkpoint and
[Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37/split_files/text_encoders)
from Hugging Face. ComfyUI reserves 8 GiB of device memory on C500 and
disables dynamic VRAM allocation. The sampler runs eight Euler ancestral CFG++
steps with the LTX scheduler and CFG 1.

```sh
bash tianyi/platforms/MUXI_C500/ltx23_mlx_q4_cuda/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_int4.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the video stream
of 15 clips with seeds 42–56. Each clip has 121 frames at 960 × 544 and
24 fps. The mean over 16 dimensions was **0.613573** on C500 and **0.588605**
on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_mlx_q4_cuda
```
