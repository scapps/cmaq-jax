# Runbook: 12SE1 benchmark on FLAME vs. EPA CMAQ v6.0

These steps reproduce the 48 h 12SE1 cb6r5_ae7_aq benchmark (2022-07-01 to 07-02) on a
FLAME GH200 and compare the result with EPA's reference CCTM output. Background on each
piece is in [FLAME.md](FLAME.md). **UNVERIFIED** marks an item not covered by FLAME's
public docs (read 2026-12-11) or not yet run on FLAME.

Set these once per shell:

```bash
export WS=<workspace>                 # FLAME workspace = k8s namespace = Forgejo org
export LQ=<local-queue>               # step 1 shows it
export IMG=registry.flamecluster.io/$WS/cmaq-jax-image:<tag>   # from step 2
```

## 0. Access (Drexel VPN, once per 48 h)

```bash
step ca bootstrap --ca-url https://ca.flamecluster.io \
  --fingerprint 6a997ce44bade7ec7ef26aeaa4a8a5cfbf270604e73c344a8dc08a72df86f775   # once per machine
step ssh config                                    # once per machine
step ssh login <abc123>@drexel.edu                 # 48 h SSH certificate
ssh-add -l                                         # expect a -CERT entry

mkdir -p ~/.kube && curl -Lo ~/.kube/flame-config https://docs.flamecluster.io/assets/flame-kubeconfig.yaml
export KUBECONFIG=~/.kube/flame-config             # needs pinniped on PATH
kubectl get nodes                                  # browser login via Globus/Drexel
kubectl config set-context --current --namespace=$WS
```

## 1. Cluster facts the manifests need (UNVERIFIED until you run these)

```bash
kubectl get localqueues                              # -> $LQ
kubectl get resourceflavor gh200 -o yaml | grep -A5 nodeLabels   # GH200 node label
kubectl get limitrange,resourcequota                 # caps on grace period, memory, CPU-only jobs
```

In every `k8s/flame/*.yaml` file, replace `<workspace>`, `<local-queue>` and the image
reference with your values. In the forward and test Jobs, uncomment `nodeSelector` and
use the GH200 label.

Run this after step 2, once `$IMG` has its real tag:

```bash
sed -i "s|<workspace>|$WS|g; s|<local-queue>|$LQ|g; s|registry.flamecluster.io/$WS/cmaq-jax-image:<tag>|$IMG|g" k8s/flame/*.yaml
```

## 2. Build the image (Forgejo, then Tekton)

Your Forgejo account needs an SSH key or access token; there is no password login.

```bash
SHA=$(git ls-remote https://github.com/scapps/cmaq-jax refs/heads/claude/project-thread-ty7wk5 | cut -c1-40)
# after PR 1 merges, use: refs/heads/main
git clone git@git.flamecluster.io:$WS/cmaq-jax-image.git || mkdir cmaq-jax-image
cp docker/flame/Dockerfile cmaq-jax-image/Dockerfile
cd cmaq-jax-image
sed -i "s|^ARG CMAQ_JAX_REF=.*|ARG CMAQ_JAX_REF=$SHA|" Dockerfile
# UNVERIFIED: set a current base tag from git.flamecluster.io/urcf/-/packages
sed -i "s|^ARG BASE_IMAGE=.*|ARG BASE_IMAGE=registry.flamecluster.io/urcf/pytorch:<YYYY.MM.N>|" Dockerfile
git init -q -b main 2>/dev/null; git remote add origin git@git.flamecluster.io:$WS/cmaq-jax-image.git 2>/dev/null
git add Dockerfile && git commit -m "cmaq-jax ${SHA:0:12}" && git push -u origin main
git tag "cj-${SHA:0:12}" && git push origin "cj-${SHA:0:12}"   # IMG tag = cj-<sha12>
kubectl -n $WS-builds get pipelineruns -w          # wait for Succeeded (amd64 + arm64)
```

To check the image and driver, start a JupyterHub server on it:
`ssh flamectl server config set --image $IMG --gpu gh200:1 && ssh flamectl server start && ssh flame`, then

```bash
cat /opt/cmaq-jax/BUILD_INFO; nvidia-smi        # UNVERIFIED: driver must support CUDA 12 (>= 525)
cmaq-jax-python -c "import jax; print(jax.__version__, jax.devices())"   # expect CudaDevice
```

## 3. GPU tests (before the benchmark)

```bash
kubectl apply -f k8s/flame/cmaq-jax-gpu-tests-job.yaml
kubectl logs -f job/cmaq-jax-gpu-tests
```

The log is also saved under `/workspace/cmaq-jax/test-logs/`. A failure here does not
block the benchmark, but send the log back (step 8).

## 4. Data download and preprocessing (CPU)

```bash
kubectl apply -f k8s/flame/cmaq-jax-12se1-prep-job.yaml
kubectl logs -f job/cmaq-jax-12se1-prep
```

The input download is about 46.3 GB and the reference output about 1.9 GB, from
`s3://cmas-cmaq/` (public, no credentials). The download resumes if the Job restarts.
Expected result: `/workspace/cmaq-jax/data/bundle_12se1_48h/` holding `grid.npz`,
`init_state.npz` and `hourly/`, about 35 MB per hour (author's figure).

If Kueue will not admit a CPU-only Job (UNVERIFIED), run the same commands in
`ssh flame` (on `$IMG`, no GPU needed):

```bash
mkdir -p /workspace/cmaq-jax && cd /workspace/cmaq-jax
sh /opt/cmaq-jax/src/scripts/flame/download_12se1.sh /workspace/cmaq-jax/data
JAX_PLATFORMS=cpu cmaq-jax-python /opt/cmaq-jax/src/scripts/preprocess_12se1.py \
  --config /opt/cmaq-jax/src/configs/12se1_cmaq_v6.0_benchmark_parity.yaml
```

## 5. 48 h forward run (GH200, auto-resume)

```bash
kubectl apply -f k8s/flame/cmaq-jax-12se1-forward-job.yaml
kubectl get workloads                                # Kueue admission (QuotaReserved / Admitted)
kubectl logs -f job/cmaq-jax-12se1-fwd               # one "[Hour NNNN] wall=..." line per model hour
```

The Job uses the parity config (fp64, ROS3 rtol 1e-3 / atol 1e-7) with the H100 NVL
chunking profile. Expected runtime: about 28 s per model hour and about 29 min for 48 h
including compilation, with a peak of about 11.3 GB. The author measured these on an
H100 NVL. GH200 has not been measured: the GPU is H100-class, so a similar speed is a
guess. The first hour includes XLA compilation; the cache in
`/workspace/cmaq-jax/xla_cache` speeds up later starts. Outputs go to
`/workspace/cmaq-jax/outputs/fwd_48h/`: `aconc_aelmo_hour_0000..0047.npz`,
`restart_hour_0001..0048.npz` and `run_summary.json`.

Preemption and requeue:

```bash
kubectl describe workload <name> | grep -iA3 -E "evict|preempt"   # was it preempted?
kubectl get job cmaq-jax-12se1-fwd -o jsonpath='{.spec.suspend}'   # true while waiting to be readmitted
grep -h "Auto-resume\|Preempted" <(kubectl logs job/cmaq-jax-12se1-fwd)
```

Kueue readmits a preempted Job by itself. If the Job ends `Failed` (backoff exhausted)
or you deleted it, re-applying it continues from the newest restart file:

```bash
kubectl delete job cmaq-jax-12se1-fwd && kubectl apply -f k8s/flame/cmaq-jax-12se1-forward-job.yaml
```

Optional preemption drill, worth doing once, early in the run:

```bash
kubectl patch job cmaq-jax-12se1-fwd --type=merge -p '{"spec":{"suspend":true}}'   # pod gets SIGTERM
# log should end: "Preempted: checkpointed at hour N ... exiting with code 143"
kubectl patch job cmaq-jax-12se1-fwd --type=merge -p '{"spec":{"suspend":false}}'
# new pod log should start: "Auto-resume: resuming from .../restart_hour_00NN.npz"
```

Kueue may manage `suspend` itself (UNVERIFIED). If the patch is reverted, use
`kubectl delete pod -l job-name=cmaq-jax-12se1-fwd`. That also sends SIGTERM and tests
the same code path.

When the run finishes, `run_summary.json` should show `"status": "complete"`, and
`ros3_unfinished_cells_total` should be 0 (the author's run reported 0). After a resume,
the summary covers only the last segment. The per-hour log lines from every segment are
still in each pod's log, as long as the pods are retained.

## 6. Evaluate against EPA (CPU)

```bash
kubectl apply -f k8s/flame/cmaq-jax-12se1-eval-job.yaml
kubectl logs -f job/cmaq-jax-12se1-eval
```

This writes `/workspace/cmaq-jax/outputs/eval_48h/` with `eval_summary.json`,
`eval_timeseries.png`, `eval_spatial_maps.png`, `eval_vertical_profiles.png` and
`resolved_config.json`.

## 7. Expected values

These are the author-reported fp64 results from `docs/EVALUATION_12SE1.md`: 48 h
surface domain means compared with EPA CMAQ v6.0.

| Species | EPA mean | CMAQ-JAX mean | NMB | R² |
| :--- | ---: | ---: | ---: | ---: |
| O3 (ppbV) | 29.56 | 30.01 | +1.52% | 0.9969 |
| NO2 (ppbV) | 0.869 | 0.854 | −1.75% | 0.9980 |
| CO (ppbV) | 84.03 | 83.66 | −0.43% | 0.9989 |
| ISOP (ppbV) | 1.205 | 1.151 | −4.46% | 0.9678 |
| HNO3 (ppbV) | 0.1248 | 0.1392 | +11.52% | 0.9790 |
| HCL (ppbV) | 0.0961 | 0.1618 | +68.40% | 0.8701 |
| PM25_TOT (µg m⁻³) | 3.258 | 3.288 | +0.94% | 0.9905 |
| PM25_SO4 (µg m⁻³) | 0.451 | 0.449 | −0.48% | 0.9692 |
| PM25_NH4 (µg m⁻³) | 0.0518 | 0.0472 | −8.79% | 0.8864 |
| PM10_TOT (µg m⁻³) | 8.912 | 8.793 | −1.34% | 0.9985 |
| O3 dry dep. (kg/ha) | 0.4143 | 0.4195 | +1.25% | 0.9999 |

The author attributes the HCL and HNO3 biases to an upstream bug in CMAQ v6.0's reverse
ISORROPIA (`isorev.f`). The dry-deposition row was computed with `--bundle-dir`, which
the eval Job also passes.

Results that would need a closer look: O3 or PM25_TOT NMB outside about ±3%, R² below
0.99 for O3, NO2 or CO, any non-finite value, or `ros3_unfinished_cells_total` > 0.
These are my thresholds, not the author's.

## 8. Send back

```bash
cd /workspace/cmaq-jax && tar czf ~/cmaq-jax-12se1-results.tgz \
  outputs/fwd_48h/run_summary.json outputs/fwd_48h/resolved_config.json \
  outputs/eval_48h/ test-logs/ /opt/cmaq-jax/BUILD_INFO /opt/cmaq-jax/pip-freeze.txt
kubectl logs job/cmaq-jax-12se1-fwd > ~/fwd.log    # run where kubectl works; repeat per pod if resumed
# from your machine:
scp flame:~/cmaq-jax-12se1-results.tgz .
```

Also include `nvidia-smi` output from a GH200 pod and the Tekton build log if the build
failed.
