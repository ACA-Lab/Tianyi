# MetaX C500

Each model directory contains a Python inference entry point and a `run.sh`
launcher. Run the commands below in Bash from the repository root.

## Setup

For [Isotropic3D](isotropic3d/README.md#inference), follow its build instructions
and then [select one GPU](#single-gpu). Its inference and GSO evaluation use
a separate image with MACA builds of tiny-cuda-nn and nerfacc.

For all other models, build the [shared image](../../../dockerfiles/Dockerfile_MUXIC500)
once on a MetaX host with Docker Buildx and a local `mx-model-adapter:3.5.3` image.
The [launcher](../../../scripts/run_muxic500.sh) mounts the host's MACA 3.5.3
runtime, driver and CUDA bridge for both images.

```bash
docker buildx build --builder default --load \
  -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
```

Check the model README for the number of cards. Select them in the shell
where you run inference and evaluation. [En3D animation](en3d_animation/)
runs on CPU and skips device selection.

### Single GPU

Copy the full PCI address of your assigned card from `mx-smi` when prompted.

```bash
mx-smi
unset MUXI_RENDER_DEVICE MUXI_RENDER_DEVICES MUXI_SECOND_RENDER_DEVICE
read -rp 'PCI address of the assigned card > ' pci &&
  MUXI_RENDER_DEVICE=$(readlink -e "/dev/dri/by-path/pci-${pci}-render") &&
  export MUXI_RENDER_DEVICE
```

### Multiple GPUs

Enter the render node paths for your assigned cards in rank order, separated
by commas without spaces. Use the PCI addresses from `mx-smi` to match each
card to its render node.

```bash
mx-smi
ls -l /dev/dri/by-path/*-render
unset MUXI_RENDER_DEVICE MUXI_RENDER_DEVICES MUXI_SECOND_RENDER_DEVICE
read -rp 'Assigned render nodes, separated by commas > ' MUXI_RENDER_DEVICES &&
  export MUXI_RENDER_DEVICES
```

If the model README calls for `MUXI_SECOND_RENDER_DEVICE`, as in
[AnyPose](anypose/), split the two paths you entered above before running
inference or evaluation.

```bash
IFS=, read -r MUXI_RENDER_DEVICE MUXI_SECOND_RENDER_DEVICE <<< "$MUXI_RENDER_DEVICES"
export MUXI_RENDER_DEVICE MUXI_SECOND_RENDER_DEVICE
unset MUXI_RENDER_DEVICES
```

## Inference

[HighRiseMixV2](highrise_mix/) generates an image from a text prompt.
Set `work` to a writable directory on your data volume. The example assumes
the repository is on that volume.

```bash
work="$PWD/outputs"
export HF_HOME="$work/huggingface"
export TIANYI_OUTPUT_DIR="$work/images"
bash tianyi/platforms/MUXI_C500/highrise_mix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The image appears at `$work/images/bench.png`. For models that take input
files, set `TIANYI_ASSET_DIR` to the host directory. The launcher mounts it
read-only at `/assets`. See [White-box Cartoonizer](whitebox_cartoonizer/)
for a photo editing example.

## Evaluation

Run [GenEval](../../../evaluation/geneval/README.md) on the first 100 prompts
with seeds 42–141. Use `--output-dir` to keep the generated images and
`geneval_metrics.json` together.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model highrise_mix \
  --output-dir "$work/highrise_mix/geneval100"
```
