# M000658 C500 replay

The archived run `repair-20261231-det658` uses a single MetaX C500,
MACA 3.5.3, cu-bridge 3.5.3.18, Torch 2.8.0+metax3.5.3.9, Diffusers 0.36.0
and Transformers 4.51.3. Its 100 inputs come from GenEval. A CPU generator
uses seeds 42–141. The model adds the `Microscopic ` prefix once and uses
512 × 512 FP16 images, 50 PNDM steps and guidance scale 7.5. The detector
reads the original prompts. Both launchers pass
`MCDNN_USE_DETERMINISTIC_ALGO=1` to the container before Python starts.
The preflight checks the flag and the 100 calls against the A100 trace.

## Prepare a separate workspace

Run from the repository root on the C500 worker. The host needs Git, Bash,
Python 3, Docker, rclone, tar, zstd, `/dev/mxcd`, `/opt/maca-3.5.3`,
`/opt/mxdriver` and `/opt/muxi-runtime/cu-bridge-3.5.3.18`. Use a new path
outside any Git checkout. Supply your own rclone remote with read access
to the Shanghai AOSS bucket. Credentials stay in the host configuration.

```bash
work=/mnt/afs/tianyi-m000658/run01
bash tianyi/platforms/MUXI_C500/microscopic_diffusion/replay/prepare.sh "$work"
cd "$work"
bash fetch.sh shanghai
source runtime/env.sh
mkdir preflight
bash preflight.sh "$PWD/preflight"
```

[The object manifest](aoss.tsv) lists SHA-256, AOSS URI and local path.
It includes the image archive, operator layer, 13 checkpoint files,
GenEval prompts, two detector weights and the A100 math table archive.
The image is loaded by digest. The preparation step verifies the frozen
source files, applies [the original launcher patch](Tianyi-v2.patch) in the
The archived observer is kept as `observe.py.orig` and copied byte-for-byte to `observe.py`.
new workspace and checks the resulting file hashes. The offline CPU check
validates request arguments before denoising.

## Run on an assigned standalone device

Set the render node to the device assigned by your scheduler. Use a new
output directory for each run and keep the logs. This option is for hosts
without the production GPU controller.

```bash
set -o pipefail
source runtime/env.sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD134
mkdir full
bash standalone.sh "$PWD/full" 2>&1 | tee full.log
python3 -B summary.py "$PWD/full"
```

On a managed worker the production controller provides its lock, the
device selection and the health status paths. With those variables set,
use the archived entry points from the prepared directory.

```bash
source runtime/env.sh
mkdir single full
bash run_single.sh "$PWD/single"
bash run_full.sh "$PWD/full"
bash score.sh "$PWD/full"
python3 -B summary.py "$PWD/full" >full/geneval_metrics.json
```

The score is the mean of the single-object accuracy over 80 cases and the
two-object accuracy over 20 cases. The deterministic C500 run yielded 7 and 1 hits
respectively, giving 0.06875. The paired A100 reference uses the same
prefix. Compare new results using the unrounded score. Keep the per-image
hashes, call trace, CLIP digests and detector decisions for every run.
