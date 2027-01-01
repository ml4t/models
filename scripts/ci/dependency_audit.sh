#!/usr/bin/env bash
set -euo pipefail

mkdir -p audit-reports
scanner="$PWD/.venv-audit-scanner"
setup_profile=contributor
if [[ "${1:-}" == --strict ]]; then setup_profile=$2; fi
setup_scanner() {
  if [[ ! -d "$scanner" ]]; then
    uv venv "$scanner" --python "$UV_PYTHON" || return "$?"
  fi
  uv pip install --python "$scanner" pip-audit
}
setup_status=0
setup_scanner > "audit-reports/$setup_profile-scanner-setup.stdout" \
  2> "audit-reports/$setup_profile-scanner-setup.stderr" || setup_status=$?
printf '%s\n' "$setup_status" > "audit-reports/$setup_profile-scanner-setup.status"
[[ "$setup_status" == 0 ]] || exit 2

scan() {
  local profile=$1 requirements=$2 status=0
  : > "audit-reports/$profile.json"
  uv run --no-project --python "$scanner" python -m pip_audit --strict --disable-pip --no-deps \
    --progress-spinner off --format json --requirement "$requirements" \
    --output "audit-reports/$profile.json" 2> "audit-reports/$profile.stderr" || status=$?
  printf '%s\n' "$status" > "audit-reports/$profile.status"
  # Only vulnerability findings may proceed to comparison; malformed reports fail there.
  [[ "$status" == 0 || "$status" == 1 ]] || return 2
  test -s "audit-reports/$profile.json" || return 2
  return "$status"
}

if [[ "${1:-}" == --strict ]]; then
  scan "$2" "$3"
  exit 0
fi

if [[ -z "$RELEASE_VERSION" && ( "$GITHUB_EVENT_NAME" == pull_request || \
      "$GITHUB_EVENT_NAME" == push && "${BASE_SHA:-}" != 0000000000000000000000000000000000000000 ) ]]; then
  [[ "${BASE_SHA:-}" =~ ^[0-9a-f]{40}$ ]]
  [[ "$BASE_SHA" != 0000000000000000000000000000000000000000 ]]
fi

resolve() {
  local profile=$1 project=$2 status=0
  {
    uv sync --project "$project" --locked --dev --extra docs --no-install-project --python "$UV_PYTHON" &&
      uv pip freeze --python "$project/.venv" --exclude ml4t-models > "audit-reports/$profile-requirements.txt"
  } > "audit-reports/$profile-resolution.stdout" 2> "audit-reports/$profile-resolution.stderr" || status=$?
  printf '%s\n' "$status" > "audit-reports/$profile-resolution.status"
  [[ "$status" == 0 ]] || return 2
}

resolve candidate .
candidate_status=0
scan candidate audit-reports/candidate-requirements.txt || candidate_status=$?
if [[ -n "$RELEASE_VERSION" || "$GITHUB_EVENT_NAME" != pull_request && "$GITHUB_EVENT_NAME" != push || \
      "$GITHUB_EVENT_NAME" == push && "${BASE_SHA:-}" == 0000000000000000000000000000000000000000 ]]; then
  test "$candidate_status" = 0
else
  resolve base .audit-base
  base_status=0
  scan base audit-reports/base-requirements.txt || base_status=$?
  test "$candidate_status" -le 1
  test "$base_status" -le 1
  python .ci-policy/scripts/dependency_audit.py --scope models/contributor \
    --candidate audit-reports/candidate.json --baseline audit-reports/base.json \
    > audit-reports/decision.jsonl
fi
