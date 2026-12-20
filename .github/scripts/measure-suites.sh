# Source only in the isolated test shell. Usage: bic_measure_command label command args...
# Capture the step setting before a test suite disables its own internal telemetry.
bic_suite_directory=''
if [[ "${BIC_METRICS_MODE:-off}" == basic ]]; then
  if mkdir -p "$RUNNER_TEMP/bic-pipeline-metrics"; then
    bic_suite_directory="$RUNNER_TEMP/bic-pipeline-metrics"
  fi
fi

bic_measure_command() {
  local label=$1 start=$EPOCHREALTIME status=0
  shift
  "$@" || status=$?
  if [[ -n "$bic_suite_directory" ]]; then
    printf '%s\t%s\t%s\t%s\n' "$label" "$start" "$EPOCHREALTIME" "$status" >> "$bic_suite_directory/suites.tsv" || true
  fi
  return "$status"
}

bic_measure_node_tests() {
  local label=$1
  shift
  local reporters=()
  if [[ -n "$bic_suite_directory" ]]; then
    reporters=(
      --test-reporter=tap --test-reporter-destination=stdout
      --test-reporter=./build/tooling/.github/tests/duration-reporter.test-support.js
      "--test-reporter-destination=$bic_suite_directory/tests-$label.jsonl"
    )
  fi
  bic_measure_command "$label" node --test "${reporters[@]}" "$@"
}
