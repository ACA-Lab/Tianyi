# UltraWan 1K on MetaX C500

UltraWan is a text-to-video LoRA for Wan2.1 T2V 1.3B. The shared inference
script applies it at strength 0.25 and runs 50 BF16 denoising steps with
guidance 5 and a flow shift of 5. It writes 81 frames at 1920 × 1088 and
30 fps. [UltraWan LoRA](https://huggingface.co/APRIL-AIGC/UltraWan/tree/a0306a75235c08a8fb603df08d6b605c53138c5b)
· [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

Build the shared image from the repository root and select the render node
for your C500. The launcher downloads the base, tokenizer and LoRA on
first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/ultrawan_1k/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ultrawan.mp4
```

The evaluation runs the same 15 prompt and seed pairs as A100 and scores
all 16 VBench dimensions on CPU. [VBench fixtures and setup](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ultrawan_1k
```
