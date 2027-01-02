#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == --base ]]; then
  snapshot="${RUNNER_TEMP:?}/ml4t-audit-baseline/trusted-base.sha"
  [[ "$BASE_SHA" =~ ^[0-9a-f]{40}$ ]] || {
    printf 'Invalid trusted base SHA: expected a full lowercase commit SHA\n' >&2
    exit 2
  }
  mkdir -p audit-reports "$(dirname "$snapshot")"
  printf '%s\n' "$BASE_SHA" > "$snapshot"
  printf '%s\n' "$BASE_SHA" > audit-reports/trusted-base.sha
  printf 'sha=%s\n' "$BASE_SHA" >> "$GITHUB_OUTPUT"
  exit 0
fi

mkdir -p audit-reports
record_resolution() {
  local profile=$1 status=0
  shift
  "$@" > "audit-reports/$profile-resolution.stdout" \
    2> "audit-reports/$profile-resolution.stderr" || status=$?
  printf '%s\n' "$status" > "audit-reports/$profile-resolution.status"
  cat "audit-reports/$profile-resolution.stdout"
  cat "audit-reports/$profile-resolution.stderr" >&2
  [[ "$status" == 0 ]] || return 2
}

if [[ "${1:-}" == --resolve ]]; then
  record_resolution "$2" "${@:3}"
  exit 0
fi

trusted_uv() {
  local variable
  local options=()
  while IFS= read -r variable; do
    case "$variable" in UV_*|PIP_*|PYTHON*) options+=(-u "$variable");; esac
  done < <(compgen -e)
  env "${options[@]}" uv --no-config "$@"
}

new_audit_directory() (
  cd "${RUNNER_TEMP:-${TMPDIR:-/tmp}}" && mktemp -d "$PWD/ml4t-audit.XXXXXX"
)

absolute_path() {
  python -I -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$1"
}

trusted_python() (
  local directory
  directory="$(new_audit_directory)" || return "$?"
  trap 'rm -rf -- "$directory"' EXIT
  cd "$directory" || return "$?"
  trusted_uv run --no-project --python "$scanner" python -I "$@"
)

scanner_root=""
trap 'if [[ -n "$scanner_root" ]]; then rm -rf -- "$scanner_root"; fi' EXIT
setup_profile=contributor
if [[ "${1:-}" == --strict || "${1:-}" == --optional ]]; then setup_profile=$2; fi
if [[ "${1:-}" == --build ]]; then setup_profile=build; fi
if [[ "${1:-}" == --test-tools ]]; then setup_profile=test-tools; fi
setup_scanner() {
  scanner_root="$(new_audit_directory)" || return "$?"
  scanner="$scanner_root/scanner"
  trusted_uv venv "$scanner" --python "$UV_PYTHON" || return "$?"
  trusted_uv pip install --python "$scanner" --default-index https://pypi.org/simple pip-audit
}
setup_status=0
setup_scanner > "audit-reports/$setup_profile-scanner-setup.stdout" \
  2> "audit-reports/$setup_profile-scanner-setup.stderr" || setup_status=$?
printf '%s\n' "$setup_status" > "audit-reports/$setup_profile-scanner-setup.status"
[[ "$setup_status" == 0 ]] || exit 2

scan() {
  local profile=$1 requirements=$2 status=0 validation_status=0
  requirements="$(absolute_path "$requirements")" || return 2
  local report="$PWD/audit-reports/$profile.json" validator policy
  validator="$(absolute_path "$(dirname "${BASH_SOURCE[0]}")/candidate.py")" || return 2
  policy="$(absolute_path "${ML4T_DEPENDENCY_AUDIT_SCRIPT:-.audit-policy/scripts/dependency_audit.py}")" || return 2
  : > "audit-reports/$profile.json"
  trusted_python -m pip_audit --strict --disable-pip --no-deps \
    --progress-spinner off --format json --requirement "$requirements" \
    --output "$report" > "audit-reports/$profile.stdout" \
    2> "audit-reports/$profile.stderr" || status=$?
  printf '%s\n' "$status" > "audit-reports/$profile.status"
  trusted_python "$validator" validate-audit "$report" "$requirements" --policy "$policy" \
    > "audit-reports/$profile-validation.stdout" \
    2> "audit-reports/$profile-validation.stderr" || validation_status=$?
  printf '%s\n' "$validation_status" > "audit-reports/$profile-validation.status"
  cat "audit-reports/$profile.stderr" "audit-reports/$profile-validation.stderr" >&2
  [[ "$status" == 0 || "$status" == 1 ]] && [[ "$validation_status" == "$status" ]] || return 2
  return "$status"
}

if [[ "${1:-}" == --strict ]]; then
  scan "$2" "$3"
  exit 0
fi

copy_build_inventory() {
  local source=$1 destination=$2
  if [[ ! -f "${source%.txt}.status" || "$(cat "${source%.txt}.status")" != 0 ]]; then
    printf 'Missing or failed build inventory: %s\n' "$source" >&2
    if [[ -f "${source%.txt}.stderr" ]]; then cat "${source%.txt}.stderr" >&2; fi
    return 2
  fi
  cp "$source" "$destination"
}

if [[ "${1:-}" == --build || "${1:-}" == --test-tools ]]; then
  copy_inventory="cp"
  if [[ "$1" == --build ]]; then
    copy_inventory="copy_build_inventory"
    [[ "$#" == 2 || "$#" == 3 && "$3" == sdist ]] || {
      printf 'Build auditing accepts a directory and optional sdist phase\n' >&2
      exit 2
    }
    profiles=(build build-wheel-hook)
    if [[ "${3:-}" == sdist ]]; then profiles+=(build-sdist build-sdist-hook); fi
  else
    [[ "$#" == 3 && ( "$3" == full || "$3" == integration || "$3" == core ) ]] || {
      printf 'Test-tool auditing accepts a directory and core/full/integration mode\n' >&2
      exit 2
    }
    profiles=(test-tools-core test-tools-renderer)
    if [[ "$3" == full ]]; then profiles+=(test-tools-all); fi
    if [[ "$3" == integration ]]; then profiles+=(test-tools-integration); fi
  fi
  status=0
  for profile in "${profiles[@]}"; do
    result=0
    record_resolution "$profile" "$copy_inventory" "$2/$profile-requirements.txt" \
      "audit-reports/$profile-requirements.txt" || result=$?
    if [[ "$result" == 0 ]]; then
      scan "$profile" "audit-reports/$profile-requirements.txt" || result=$?
    fi
    if [[ "$result" -gt "$status" ]]; then status=$result; fi
  done
  exit "$status"
fi

resolve_contributor() {
  local profile=$1 project=$2
  uv sync --project "$project" --locked --dev --extra docs --no-install-project \
    --python "$UV_PYTHON" || return "$?"
  uv pip freeze --python "$project/.venv" --exclude ml4t-models > "audit-reports/$profile-requirements.txt"
}

resolve_base() (
  local profile=$1 project=$2 extra=${3:-} directory requirements cache
  requirements="$PWD/audit-reports/$profile-requirements.txt"
  directory="$(new_audit_directory)" || return "$?"
  trap 'rm -rf -- "$directory"' EXIT
  git -C "$project" archive "$BASE_SHA" | tar -x -C "$directory" || return "$?"
  cache="$(mktemp -d "$directory/resolver-cache.XXXXXX")" || return "$?"
  if [[ -z "$extra" ]]; then
    trusted_uv --directory "$directory" export --frozen --no-default-groups --group dev --extra docs \
      --no-emit-project --no-hashes --no-header --no-annotate --output-file "$requirements"
  else
    python -I - "$directory/pyproject.toml" <<'PYTHON' || return 2
import sys, tomllib
from pathlib import Path

project = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["project"]
if {"dependencies", "optional-dependencies"}.intersection(project.get("dynamic", [])):
    raise ValueError("Trusted-base dependency auditing requires static dependency metadata")
PYTHON
    trusted_uv --cache-dir "$cache" --directory "$directory" pip compile "$directory/pyproject.toml" --extra "$extra" \
      --no-build --no-sources --default-index https://pypi.org/simple --index-strategy first-index \
      --resolution highest --upgrade --python "$UV_PYTHON" --no-annotate --no-header \
      --output-file "$requirements"
  fi
)

resolve() {
  local profile=$1 project=$2
  if [[ "$profile" == runtime-all-base || "$profile" == runtime-integration-base ]]; then
    local extra=${profile#runtime-}
    extra=${extra%-base}
    record_resolution "$profile" resolve_base "$profile" "$project" "$extra"
  elif [[ "$profile" == base ]]; then
    record_resolution "$profile" resolve_base "$profile" "$project"
  else
    record_resolution "$profile" resolve_contributor "$profile" "$project"
  fi
}

copy_candidate_inventory() {
  [[ "${CANDIDATE_AVAILABLE:-true}" == true ]] || {
    printf 'Candidate preparation did not succeed; inventory cannot be consumed\n' >&2
    return 2
  }
  cp "$@"
}

printf '%s\n' "${BASE_SHA:-}" > audit-reports/trusted-base.sha
candidate_profile=candidate
base_profile=base
decision=decision
candidate_status=0
if [[ "${1:-}" == --optional ]]; then
  [[ "$2" == runtime-all || "$2" == runtime-integration ]]
  candidate_profile="$2-candidate"
  base_profile="$2-base"
  decision="$2-decision"
  : > "audit-reports/$candidate_profile.json"
  record_resolution "$candidate_profile" copy_candidate_inventory "$3" "audit-reports/$candidate_profile-requirements.txt" || candidate_status=$?
else
  : > "audit-reports/$candidate_profile.json"
  resolve candidate . || candidate_status=$?
fi
if [[ "$candidate_status" == 0 ]]; then
  scan "$candidate_profile" "audit-reports/$candidate_profile-requirements.txt" || candidate_status=$?
fi
decision_status=$candidate_status
if [[ -n "$RELEASE_VERSION" || "$GITHUB_EVENT_NAME" != pull_request && "$GITHUB_EVENT_NAME" != push || \
      "$GITHUB_EVENT_NAME" == push && "${BASE_SHA:-}" == 0000000000000000000000000000000000000000 ]]; then
  :
else
  [[ "${BASE_SHA:-}" =~ ^[0-9a-f]{40}$ && \
     "${BASE_SHA:-}" != 0000000000000000000000000000000000000000 ]] || {
    : > "audit-reports/$decision.jsonl"
    printf 'Missing or invalid trusted baseline SHA; comparison cannot proceed\n' > "audit-reports/$decision.stderr"
    printf '2\n' > "audit-reports/$decision.status"
    cat "audit-reports/$decision.stderr" >&2
    exit 2
  }
  : > "audit-reports/$base_profile.json"
  base_status=0
  resolve "$base_profile" .audit-base || base_status=$?
  if [[ "$base_status" == 0 ]]; then
    scan "$base_profile" "audit-reports/$base_profile-requirements.txt" || base_status=$?
  fi
  if [[ "$candidate_status" -gt 1 || "$base_status" -gt 1 ]]; then
    : > "audit-reports/$decision.jsonl"
    printf 'Cannot compare invalid audit inputs: candidate=%s baseline=%s\n' \
      "$candidate_status" "$base_status" > "audit-reports/$decision.stderr"
    printf '2\n' > "audit-reports/$decision.status"
    cat "audit-reports/$decision.stderr" >&2
    exit 2
  fi
  decision_status=0
  policy="$(absolute_path "${ML4T_DEPENDENCY_AUDIT_SCRIPT:-.audit-policy/scripts/dependency_audit.py}")" || exit 2
  trusted_python "$policy" --scope models/contributor \
    --candidate "$PWD/audit-reports/$candidate_profile.json" --baseline "$PWD/audit-reports/$base_profile.json" \
    > "audit-reports/$decision.jsonl" 2> "audit-reports/$decision.stderr" || decision_status=$?
  printf '%s\n' "$decision_status" > "audit-reports/$decision.status"
  cat "audit-reports/$decision.stderr" >&2
fi
[[ "$decision_status" -le 1 ]] || exit "$decision_status"
test "$decision_status" = 0
