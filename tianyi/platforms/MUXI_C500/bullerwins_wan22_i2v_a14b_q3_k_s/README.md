# Bullerwins Wan2.2 I2V A14B Q3_K_S on MetaX C500

This image-to-video model animates a reference image with two Q3_K_S experts.
It uses the shared A100 ComfyUI workflow with FP16 computation, 20 UniPC steps
per expert, the simple schedule, and guidance 5. The output is an 81-frame
portrait clip at 480 × 832 and 16 fps.
[Quantized checkpoints](https://huggingface.co/bullerwins/Wan2.2-I2V-A14B-GGUF/tree/c95ab6c210a60ff915aa3f7cb0fa07300b0b2f36) · [Workflow](../../../models/bullerwins_wan22_i2v_a14b_q3_k_s/workflow.json)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The
launcher downloads the experts, text encoder, and VAE on first use.

Example input · [bear.jpg](../../../models/bullerwins_wan22_i2v_a14b_q3_k_s/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/bullerwins_wan22_i2v_a14b_q3_k_s/run.sh \
  --image /workspace/tianyi/models/bullerwins_wan22_i2v_a14b_q3_k_s/bear.jpg \
  --prompt 'A bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

VBench I2V downloads the same 15 official reference images used on A100. The
C500 acceptance score across 10 dimensions was **0.876249**.
[VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model bullerwins_wan22_i2v_a14b_q3_k_s
```
