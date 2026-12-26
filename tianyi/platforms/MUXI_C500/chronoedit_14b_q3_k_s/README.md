# ChronoEdit 14B Q3_K_S on MetaX C500

ChronoEdit makes a short transition from an image and an instruction.
The shared A100 workflow uses the Q3_K_S weights with FP16 denoising
and BF16 VAE decoding, 20 UniPC steps, CFG 4, shift 5 and temporal RoPE
scale 7. It keeps five 720 × 720 frames and writes them at 5 fps.
[Weights](https://huggingface.co/QuantStack/ChronoEdit-14B-GGUF/tree/9a286c72e292ac9efa9e88c84cd1c95c11b3ec73) ·
[Workflow](../../../models/chronoedit_14b_q3_k_s/workflow.json)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [reference.png](../../../models/chronoedit_14b_q3_k_s/reference.png)

```sh
tianyi/platforms/MUXI_C500/chronoedit_14b_q3_k_s/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b_q3_k_s/reference.png \
  --prompt 'Add bubbles around the mug.' \
  --seed 42 --output /outputs/transition.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) evaluates the
same 15 image and prompt pairs at seeds 42–56. Scoring uses the CPU and
reports the mean over ten dimensions for the one-second clips. The
paired scores were 0.76345 on C500 and 0.76283 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model chronoedit_14b_q3_k_s
```
