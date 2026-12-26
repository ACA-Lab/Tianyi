# LTXV 0.9 Q4_K_M on MetaX C500

This quantized LTX-Video model animates a photograph using a text prompt. The shared A100 workflow uses the Q4_K_M denoiser, 30 res_multistep steps, guidance 3 and 97 frames at 768 × 512. ComfyUI saves an animated WebP, and the launcher encodes its frames as a 24 fps MP4. [Published weights](https://huggingface.co/city96/LTX-Video-gguf/tree/5483c60ee17af446cbbdb95a939946ae4747b648)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [bear.jpg](../../../models/ltxv_09_q4_k_m/bear.jpg)

~~~sh
tianyi/platforms/MUXI_C500/ltxv_09_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_09_q4_k_m/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
~~~

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses the same 15 reference images, prompts and seeds as A100 and reports the mean across ten dimensions.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_09_q4_k_m
~~~
