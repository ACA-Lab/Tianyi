# Versatile Diffusion Dual Guided on MetaX C500

[Versatile Diffusion](https://huggingface.co/shi-labs/versatile-diffusion)
combines text and image guidance to edit a source photo. The first run
downloads the model weights from Hugging Face.

## Inference

Follow the [C500 setup](../README.md#setup) and place the shared
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) in `outputs/`.

Example input · [castle.jpg](../../../models/versatile_diffusion_dual_guided/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/versatile_diffusion_dual_guided/run.sh \
  --image /workspace/tianyi/models/versatile_diffusion_dual_guided/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The [A100 settings](../../../models/versatile_diffusion_dual_guided/config.json)
give the text branch a weight of 0.75. The FP16 pipeline runs 50 DDIM
steps at 512 × 512 with guidance 7.5 and eta 0.

## Evaluation

ImgEdit downloads 50 images and instructions from
[Hugging Face](https://huggingface.co/datasets/sysuyy/ImgEdit).
Each edit uses the original RGB input and its assigned seed from 42–91.
The command below generates and scores the edits on C500. To compare with
the A100 reference, [score both sets on the original A100 Judge](../../../../evaluation/imgedit/MUXI_C500.md#versatile-diffusion-dual-guided-on-metax-c500).

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model versatile_diffusion_dual_guided
```
