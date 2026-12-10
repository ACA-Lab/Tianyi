# Wan2.1 I2V 480p Q4_K_M on MetaX C500

Wan2.1 I2V animates a reference image from a text prompt. This workflow
uses the Q4_K_M checkpoint with FP16 sampling, 30 UniPC steps, the simple
scheduler, guidance 5 and shift 5. The BF16 Wan VAE decodes 49 frames at
832 × 480 and 16 fps. [GGUF weights](https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf/tree/b4b6b3b3f0f64975fb33b1d5d1a46ca24e065f03)
· [Wan encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Build the shared image from the repository root and put the reference image
in the host `outputs` directory. The launcher downloads the published
weights on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/wan21_i2v_480p_q4_k_m/run.sh \
  --image /outputs/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21-i2v.mp4
```

The evaluator downloads the official condition images and runs the same 15
image, prompt and seed combinations as A100. It averages ten VBench I2V
scores. [VBench I2V fixtures and setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_480p_q4_k_m
```
