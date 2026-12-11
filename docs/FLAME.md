# Running CMAQ-JAX on Drexel FLAME

FLAME schedules work with Kubernetes and Kueue, not Slurm. This page covers the container
image, the 12SE1 benchmark data, preemption-safe forward runs, and the GPU test procedure.
Files referenced here:

| File | Purpose |
| :--- | :--- |
| `docker/flame/Dockerfile` | Image built FROM FLAME's `urcf/pytorch` base, cmaq-jax in a separate uv venv |
| `scripts/flame/download_12se1.sh` | Fetches the v6.0 12SE1 benchmark inputs and the cb6r5_ae7_aq reference output |
| `k8s/flame/cmaq-jax-12se1-prep-job.yaml` | CPU Job: download + `preprocess_12se1.py` |
| `k8s/flame/cmaq-jax-12se1-forward-job.yaml` | GPU Job: 48 h forward run with `--auto-resume` |
| `k8s/flame/cmaq-jax-gpu-tests-job.yaml` | GPU Job: full pytest suite |
| `k8s/flame/cmaq-jax-12se1-eval-job.yaml` | CPU Job: `evaluate_12se1.py` vs. EPA reference output |
| [FLAME_RUNBOOK.md](FLAME_RUNBOOK.md) | Copy-paste steps for the full benchmark and comparison |

Items marked **unverified** are not covered by FLAME's public documentation
(docs.flamecluster.io, read 2026-12-11) and need a check on the cluster.

## 1. Build the image

FLAME builds images only from a Forgejo repository whose root contains a `Dockerfile`
that starts `FROM` a URCF base image. Every push to `main` triggers a Tekton build for
amd64 and arm64 and pushes
`registry.flamecluster.io/<workspace>/<repo>:<first 12 chars of commit>`; a git tag adds
`:<tag>` as a fixed release name.

```bash
git clone git@git.flamecluster.io:<workspace>/cmaq-jax-image.git   # created on first push
cp docker/flame/Dockerfile cmaq-jax-image/Dockerfile
cd cmaq-jax-image
# Pin the build: edit the ARG defaults (BASE_IMAGE tag, CMAQ_JAX_REF commit SHA, JAX_VERSION)
git add Dockerfile && git commit -m "cmaq-jax <sha>, jax 0.12.1" && git push origin main
git tag cmaq-jax-<sha12>-jax0.12.1 && git push origin --tags        # stable image name
```

Build logs are in the Tekton Dashboard or `kubectl -n <workspace>-builds get pipelineruns`.

What the image contains:

- The URCF PyTorch base, untouched. cmaq-jax and JAX live in `/opt/cmaq-jax/venv`
  (Python 3.12, uv-managed) with `jax[cuda12]` pip CUDA wheels, so JAX and PyTorch never
  share libraries.
- cmaq-jax cloned from `CMAQ_JAX_REPO` at `CMAQ_JAX_REF` and installed editable with the
  `dev` extras (pytest, netCDF4, matplotlib).
- Upstream EPA CMAQ sources at tag `CMAQv6.0_9Oct2026` in
  `/opt/cmaq-jax/src/external/CMAQ`, which the Fortran-parity tests look for.
- `/usr/local/bin/cmaq-jax-python`, which runs the venv interpreter with the base image's
  `LD_LIBRARY_PATH` unset so JAX loads its own CUDA libraries.
- `/opt/cmaq-jax/BUILD_INFO` and `/opt/cmaq-jax/pip-freeze.txt` recording the exact
  commit, versions and architecture.

Things to settle before the first build:

- **Base tag (unverified).** `2026.07.5` is the example tag in FLAME's docs. Pick a
  current tag from `git.flamecluster.io/urcf/-/packages`.
- **Driver (unverified).** `jax[cuda12]` needs a driver that supports CUDA 12;
  `JAX_CUDA=cuda13` needs driver 580 or newer. Check `nvidia-smi` in a FLAME pod.
- **JAX version.** The repository does not record the JAX version it was validated with.
  `JAX_VERSION=0.12.1` (latest on PyPI, 2026-12-11) imports cleanly with cmaq-jax, but the
  numerical suite has not been run with it. Run section 5 before production runs and pin
  whichever version passes.
- **`CMAQ_JAX_REF`.** The default `main` resolves at build time. Pin a commit SHA. The
  auto-resume feature requires a commit that includes it.
- **Builder network access (unverified).** The build fetches from github.com, pypi.org,
  files.pythonhosted.org and, when the base lacks Python 3.12, uv's Python download host.

The Dockerfile was smoke-built here (amd64, stand-in Debian base, `JAX_CUDA=cpu`); it has
not been built on FLAME or on arm64.

## 2. Test data: CMAQ v6.0 12SE1, cb6r5_ae7_aq

The default mechanism and the parity config (`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`,
`preprocess.mech: cb6r5_ae7_aq`) match the **"v6 cb6r5_ae7_aq, 12SE1, July 1-2, 2022"**
entries in EPA's
[CMAQ v6.0 data table](https://github.com/USEPA/CMAQ/blob/main/DOCS/CMAQ_Data.md#v60_input_data):

- Input, 46.3 GB, `s3://cmas-cmaq/CMAQv6.0_2022_12SE1_Benchmark_2day/` (one input set
  serves both cb6r5_ae7_aq and CRACMM3; DOI 10.15139/S3/C0VKIR).
- Output, 1.9 GB, `.../benchmark_outputs/output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq/`,
  the reference for `evaluate_12se1.py`.

`scripts/flame/download_12se1.sh /workspace/cmaq-jax/data` syncs both into the paths
the config expects (ISAM and the other benchmark outputs are excluded). Re-running it
resumes. Store data under `/workspace`, which persists and is shared with the
workspace; container-local paths are lost when the pod ends.

## 3. Preprocess (CPU)

Fill in the `<...>` fields of `k8s/flame/cmaq-jax-12se1-prep-job.yaml` and
`kubectl apply -f` it. It runs the download and then `preprocess_12se1.py`, writing the
bundle to `/workspace/cmaq-jax/data/bundle_12se1_48h`. **Unverified:** whether your
Kueue queue admits CPU-only Jobs. If not, run the same two commands from a JupyterHub
terminal started on this image.

## 4. Forward run with preemption handling

Borrowed GPUs can be reclaimed at any time: Kueue suspends the Job, the pod receives
`SIGTERM`, and after the grace period `SIGKILL`; the Job is later re-admitted with the
same pod spec. `run_12se1_gpu.py` handles this in forward mode:

- On `SIGTERM` it finishes the hour in flight, writes `restart_hour_NNNN.npz`, writes
  `run_summary.json` with `"status": "preempted"`, and exits 143 (`--preempt-exit-code`).
- With `--auto-resume` it scans `output_dir` for the newest readable
  `restart_hour_NNNN.npz` inside the requested window and continues from it. If the
  final checkpoint already exists it exits 0 without work. Truncated files are skipped.
- Restart files are now written atomically (temporary file, then rename), so a kill
  during a write cannot leave a corrupt checkpoint under the final name.
- `--restart-every` counts from the originally requested start hour, so checkpoint
  hours do not shift after a resume.
- In `adjoint`/`hvp` modes, `--auto-resume` turns on the existing `--resume` (it needs
  `--checkpoint-dir`); those modes already checkpoint every hour. `ddm`/`hddm` have no
  on-disk checkpoints and reject `--auto-resume`.

`k8s/flame/cmaq-jax-12se1-forward-job.yaml` runs the parity config with `--auto-resume`
and `--restart-every 1` (each restart file is one full float64 state, so 48 of them cost
some disk; raise the interval if that matters). Its `podFailurePolicy` keeps preemption
exits and node disruptions from counting against `backoffLimit`.
`terminationGracePeriodSeconds: 600` must cover one simulated hour plus a checkpoint
write; the repo reports about 28 s per hour on H100 fp64, and GH200 timing is not yet
measured. **Unverified:** the local queue name, the node label that pins the `gh200`
flavor, and whether FLAME caps the grace period. Read them with
`kubectl get localqueues -n <workspace>` and `kubectl get resourceflavor gh200 -o yaml`.

Known limitation: `run_summary.json` and per-run timing cover only the last segment of
a resumed run. Hourly `aconc_aelmo_hour_*.npz` outputs from earlier segments stay in
place. `--save-forward-checkpoints` is relative to the segment start and should not be
combined with `--auto-resume`.

## 5. GPU test procedure

Project rule: run the test suite on GPUs only. Apply
`k8s/flame/cmaq-jax-gpu-tests-job.yaml`. The Job prints `BUILD_INFO` and `nvidia-smi`,
asserts that JAX sees a GPU (`JAX_PLATFORMS=cuda` prevents a silent CPU fallback), then
runs `pytest tests` from `/opt/cmaq-jax/src` with `external/CMAQ` present, and writes the
log to `/workspace/cmaq-jax/test-logs/`. Run it once per image tag and per GPU type you
plan to use (GH200 is arm64; B200 and RTX A6000 are amd64, so they use different builds
of the same image).

New tests added with the preemption work:

- `tests/test_preemption.py`: restart discovery, truncated-file skipping, atomic write,
  and the `SIGTERM` guard. These do no JAX computation.
- `tests/test_12se1_cli.py`, step 2b: an end-to-end forward run that is "preempted"
  after hour 0, resumed with `--auto-resume`, compared against the uninterrupted run,
  and relaunched once more to confirm the no-op exit.

Tests whose tolerances were set on CPU may show small fp64 differences on GPU; treat a
failure there as a tolerance question before treating it as a bug.
