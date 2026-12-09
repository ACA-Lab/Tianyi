# CogVideoX-Fun V1.5 HPS2.1 on MetaX C500

The HPS2.1 reward LoRA adapts the CogVideoX-Fun 5B InP checkpoint for video generation. It generates 85 frames at 512 × 512 and 8 fps using 50 DDIM steps, guidance 7 and LoRA strength 0.7. The transformer and text encoder run in BF16 and the VAE decodes in FP32. [Reward LoRA][lora] · [CogVideoX-Fun base][base]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`. The launcher downloads the model and LoRA on first use.

~~~sh
tianyi/platforms/MUXI_C500/cogvideox_fun_v15_hps21/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
~~~

The [VBench evaluation][evaluation] scores one clip per frozen prompt and averages the 16 dimension scores.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cogvideox_fun_v15_hps21
~~~

[lora]: https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-Reward-LoRAs/tree/0a15aba363449e08f24cf713190b55255c3fd444
[base]: https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP/tree/85e5c23b6e864261d86dd9f26cd1cd96621d811e
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/vbench_t2v/README.md
