# FLUX.2 Klein RefControl Depth

The launcher computes a depth map for each original source with the author's Depth Anything V2 large detector on CPU. It uses the pinned ComfyUI ControlNet Aux implementation, resolution 512, inference size 518 and maximum depth 1. The detector normalizes every image independently. The emitted map remains in the output directory. The depth checkpoint uses the CC BY-NC 4.0 license. [Preprocessor source](https://github.com/Fannovel16/comfyui_controlnet_aux/tree/12f35647f0d510e03b45a47fb420fe1245a575df/src/custom_controlnet_aux/depth_anything_v2) · [Depth weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Large/tree/c88f92d49d0b635fb6c088199cce0c969807dccc)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/klein_refcontrol_depth/run.sh \
  --image /workspace/tianyi/models/klein_refcontrol_depth/castle.jpg \
  --prompt 'refcontrol, render the castle as a clay model.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_refcontrol_depth
```

Klein receives the depth map first and the original RGB image second, both resized to 512 × 512. The archived benchmark uses each original instruction, a CPU seed, 30 steps and guidance 4. The BF16 pipeline uses model CPU offload on one A100 with Diffusers 0.39.0 and Transformers 4.56.0. Accept the gated base-model license before running. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Adapter revision](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-depth-lora/tree/6a3cfaeac4125428486b10a2eabc103b0f119d40)

Archived run `M002067-edit-12` generated and scored 50 images. Its ImgEdit Judge mean was **3.79/5 (0.758)**. The 15 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
