# HunyuanDiT v1.2 on MetaX C500

[HunyuanDiT v1.2](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers) generates images from text with BERT and T5 encoders and a diffusion transformer. The C500 launcher uses the [A100 configuration](../../../models/hunyuandit_v1_2/config.json) with FP16 weights, 50 DDPM steps and guidance 5.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. Place `a100-trig.npz` in `outputs/` using the [one-time A100 export](../pyramid_flow_sd3/README.md#inference). The initial latent and the DDPM variance samples use this table for the same seed and generator offsets.

~~~sh
bash tianyi/platforms/MUXI_C500/hunyuandit_v1_2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/hunyuandit_v1_2/bench.png
~~~

The first run downloads the checkpoint from Hugging Face. The default image size is 1024 × 1024.

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md) with seeds 42 through 141.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hunyuandit_v1_2
~~~
