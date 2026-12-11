#!/bin/sh
# Download the EPA CMAQ v6.0 12SE1 2-day benchmark (2022-07-01..02) for cb6r5_ae7_aq
# from the public CMAS bucket, into the directory layout that
# configs/12se1_cmaq_v6.0_benchmark_parity.yaml expects.
#
#   sh scripts/flame/download_12se1.sh [DATA_ROOT]      (default ./data)
#
# Source: https://github.com/USEPA/CMAQ/blob/main/DOCS/CMAQ_Data.md#v60_input_data
#   "v6 cb6r5_ae7_aq | Input (46.3 GB) | 12SE1 | July 1-2, 2022"  -> s3://cmas-cmaq/CMAQv6.0_2022_12SE1_Benchmark_2day/
#   "v6 cb6r5_ae7_aq, STAGE | Output (1.9 GB)"                     -> .../benchmark_outputs/output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq/
# The input set is shared with CRACMM3; ISAM and the other benchmark outputs are skipped.
# Re-running resumes: `aws s3 sync` only fetches missing or changed objects.
set -eu

DATA_ROOT=${1:-./data}
BUCKET=s3://cmas-cmaq/CMAQv6.0_2022_12SE1_Benchmark_2day
IN_DIR="$DATA_ROOT/12se1_raw/CMAQv6.0_2022_12SE1_Benchmark_2day_Input"
REF_DIR="$DATA_ROOT/12se1_ref_output/CMAQv6.0_2022_12SE1_Benchmark_2day/output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq"

if command -v aws >/dev/null 2>&1; then
  AWS="aws"
elif command -v uvx >/dev/null 2>&1 || command -v uv >/dev/null 2>&1; then
  AWS="uv tool run --from awscli aws"
else
  echo "Need the AWS CLI or uv on PATH." >&2
  exit 1
fi

mkdir -p "$IN_DIR" "$REF_DIR"
echo "Inputs  (~46.3 GB) -> $IN_DIR"
$AWS s3 sync --no-sign-request --only-show-errors \
  --exclude "benchmark_outputs/*" --exclude "ISAM/*" \
  "$BUCKET/" "$IN_DIR/"
echo "Reference CCTM output, cb6r5_ae7_aq (~1.9 GB) -> $REF_DIR"
$AWS s3 sync --no-sign-request --only-show-errors \
  "$BUCKET/benchmark_outputs/output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq/" "$REF_DIR/"
du -sh "$IN_DIR" "$REF_DIR"
