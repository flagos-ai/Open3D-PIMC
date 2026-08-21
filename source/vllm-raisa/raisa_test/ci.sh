#!/usr/bin/env bash
# Copyright (c) 2026 TsingMicro Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# CI test script for vllm_raisa / TXDA stack.
#
# Steps (8 total):
#   1. Clone repos
#   2. Create docker container
#   3. Patch setup.sh and cache toolchain
#   4. Install vllm/vllm_raisa
#   5. Build and install txops/torch_txda
#   6. Run 1block test (batch=1)
#   7. Run 1block test (batch=2)
#   8. Run full network test
#
# Usage:
#   bash ci.sh                       # run all 8 steps
#   bash ci.sh --skip-build         # skip steps 1-5 (env already prepared)
#   bash ci.sh --only-test          # only run steps 6-8
#   bash ci.sh --from 5             # resume from step 5
#   bash ci.sh --only 7,8           # run only the listed steps
#   bash ci.sh --no-stop-on-error   # continue even if a step fails
#
# Environment variables (override via `KEY=value bash ci.sh`):
#   DOCKER_IMAGE        base image to build on (default: ubuntu:22.04)
#   DOCKER_TAG          resulting image tag (default: raisa-ci)
#   VLLM_VERSION        vllm version to install (default: 0.20.2)
#   VLLM_RAISA_REPO     git URL of vllm_raisa (SSH form)
#   TXOPS_REPO          git URL of txops
#   TORCH_TXDA_REPO     git URL of torch_txda (now renamed torch_raisa upstream)
#   MODEL_DIR_1BLOCK    path to 1-block Qwen3-32B model dir
#   MODEL_DIR_FULL      path to full Qwen3-32B model dir
#   PROXY               HTTP proxy for pip/apt (e.g. http://host:port)
#   LOG_DIR             where per-step logs go (default: ./ci_logs)
#
# Exit codes:
#   0   all selected steps passed
#   N   step N failed (when --no-stop-on-error is on, this is the last failing step)
#

set -eo pipefail
set -u

# ---- Configuration (override via env) ----
DOCKER_IMAGE="${DOCKER_IMAGE:-ubuntu:22.04}"
DOCKER_TAG="${DOCKER_TAG:-raisa-ci}"
DOCKER_IMAGE_FULL="${DOCKER_IMAGE_FULL:-hub.tsingmicro.com/tx8/ubuntu/v5.7.0.0430:tsingmicro_release}"
CONTAINER_NAME="${CONTAINER_NAME:-ci_raisa_container}"
VLLM_VERSION="${VLLM_VERSION:-0.20.2}"
VLLM_RAISA_REPO="${VLLM_RAISA_REPO:-}"
# NOTE: TXOPS_REPO and TORCH_TXDA_REPO are intentionally unused — step_5
# uses Google's `repo` tool with a manifest, not direct git clones. Kept
# here as documentation of the original intent; remove if the manifest
# approach is permanent.
TXOPS_REPO="${TXOPS_REPO:-}"
TORCH_TXDA_REPO="${TORCH_TXDA_REPO:-}"
# Common pip options used by every external install (vllm, requirements,
# build_requirements). Keep them in one place; PIP_OPTS is appended after
# the package list when calling pip. Does NOT apply to editable installs
# (e.g. `pip install -e .`) which have their own options.
PIP_OPTS="${PIP_OPTS:---extra-index-url https://download.pytorch.org/whl/cpu -i https://pypi.tuna.tsinghua.edu.cn/simple --proxy=http://192.168.100.225:8889}"
MODEL_DIR_1BLOCK="${MODEL_DIR_1BLOCK:-$HOME/models/qwen3-32b-1block/}"
MODEL_DIR_FULL="${MODEL_DIR_FULL:-$HOME/models/Qwen3-32B/}"
# Default proxy URL. Aligned with the --proxy value embedded in
# PIP_OPTS below so apt / wget / curl etc. (which read $PROXY directly)
# match what pip does. Override via env: `PROXY=... bash ci.sh`.
PROXY="${PROXY:-http://192.168.100.225:8889}"
LOG_DIR="${LOG_DIR:-$(pwd)/ci_logs}"
# Base directory for CI's code checkouts. All repos cloned by step_3
# (vllm_raisa) and step_5 (txops / torch_txda via repo) land under this
# dir, and step_4 / step_6 also cd into subdirs of it.
CI_CODE_DIR="${CI_CODE_DIR:-$HOME/ci_raisa_code}"
# Bind-mount source for the docker container. Defaults to the conventional
# `/login_home` path used in our env; override for machines that mount the
# user home under a different path.
LOGIN_HOME="${LOGIN_HOME:-/login_home}"
# Important: every `$HOME` / `$CI_CODE_DIR` / `$MODEL_DIR_*` below is
# expanded by the HOST shell BEFORE being passed to `docker exec` (either
# as a positional arg, `-w`, or `-e`). The container's inner shell runs
# as root with `$HOME=/root`, so any `$HOME` inside a `bash -c` string
# would resolve to /root — but we never do that. All inner-container
# references use absolute paths (e.g. `$CI_CODE_DIR/vllm-raisa/...`)
# inside single-quoted `bash -c` strings, expanded by the host.
# LD_LIBRARY_PATH shared by every docker exec that runs Python (steps 2-5).
# Contains txops + cmodel libs that pyradnn and torch_raisa dlopen on import.
# Promoted from a step-2 local after step 3 failed with
# "libradnn.so: cannot open shared object file" — the test steps need
# the same LD_LIBRARY_PATH as the build step. The empty entry ("::")
# preserves the original meaning (current directory).
build_ld_path="/usr/local/kuiper/lib:/usr/local/kuiper/tsm8-profiler/lib::$CI_CODE_DIR/programming/txops/tx82/./output/install/txops/lib/:$CI_CODE_DIR/programming/txops/tx82/./download_packages/tx82-cmodel/lib/"

# ---- Step registry ----
# Format: "step_num:step_name:short_description"
# Steps 2-7 are intentionally collapsed into a single "setup" step that
# runs in one docker exec. Per-step granularity (status.txt / commits.txt
# / per-step timing) is lost — the trade-off is much simpler script. If
# finer granularity is needed later, split step 2 back into 2..7.
# ---- Step registry ----
# Format: "step_num:step_name:short_description"
STEPS=(
    "1:clone_repos:Clone repos"
    "2:create_docker:Create docker container"
    "3:prepare_toolchain:Patch setup.sh and cache toolchain"
    "4:setup_env:Install vllm/vllm_raisa"
    "5:build_backend:Build and install txops/torch_txda"
    "6:test_1block:Run 1block test, batch=1"
    "7:test_1block_multibatch:Run 1block test, batch=2"
    "8:test_full:Run full network test"
)

# ---- Argument parsing ----
SKIP_BUILD=false
ONLY_TEST=false
NO_STOP_ON_ERROR=false
ONLY_STEPS=""
FROM_STEP=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build)        SKIP_BUILD=true; shift ;;
        --only-test)         ONLY_TEST=true; shift ;;
        --no-stop-on-error)  NO_STOP_ON_ERROR=true; shift ;;
        --from)              FROM_STEP="$2"; shift 2 ;;
        --only)              ONLY_STEPS="$2"; shift 2 ;;
        -h|--help)           sed -n '2,38p' "$0" | sed 's/^# //; s/^#//'; exit 0 ;;
        *)                   echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

# ---- Helpers ----
mkdir -p "$LOG_DIR"
log()  { printf "\n=== [STEP %s] %s — %s ===\n" "$1" "$2" "$(date '+%H:%M:%S')"; }
warn() { printf "WARN: %s\n" "$*" >&2; }
die()  { printf "ERROR: %s\n" "$*" >&2; exit 1; }
record_failure() { FAILED_STEPS+=("$1"); }

# Build `docker exec` proxy args strictly:
#   - When $PROXY is non-empty: emit 4 `-e KEY=VAL` pairs (lowercase +
#     uppercase variants, since some tools only check one form), plus
#     a `no_proxy` for internal networks (192.168.0.0/16) so internal
#     URLs (gerrit, internal artifactory, etc.) bypass the proxy.
#     Also includes tsingmicro internal CDN domains (toolchain-jfrog.*)
#     which are reachable directly but blocked by the external proxy.
#   - When $PROXY is empty: emit NOTHING (so `docker exec $(...) ...`
#     collapses to `docker exec ...` with no spurious "use empty proxy"
#     set inside the container).
# Use as:
#   sudo docker exec $(docker_proxy_args) "$CONTAINER_NAME" apt-get update
docker_proxy_args() {
    [[ -n "$PROXY" ]] || return 0
    local no_proxy_list="localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8,toolchain-jfrog.tsingmicro.xyz,gitlab.tsingmicro.com,hub.tsingmicro.com,.tsingmicro.com,.tsingmicro.xyz"
    printf -- '-e http_proxy=%s -e https_proxy=%s -e HTTP_PROXY=%s -e HTTPS_PROXY=%s -e no_proxy=%s -e NO_PROXY=%s' \
        "$PROXY" "$PROXY" "$PROXY" "$PROXY" "$no_proxy_list" "$no_proxy_list"
}

# Per-step status record (assoc array). Keys: 1..9, values: passed/failed/skipped
declare -A STEP_STATUS
# Per-step start/end time (seconds since epoch)
declare -A STEP_START STEP_END

# Record commit info for a git repo path. Appends to $LOG_DIR/commits.txt
# in a parseable "key: value" format. Pass the local path of the cloned
# repo (e.g. the workdir after `git clone`).
record_commit() {
    local label="$1" repo_path="$2"
    local commits_file="$LOG_DIR/commits.txt"
    {
        echo "=== $label ==="
        echo "path: $repo_path"
        if [[ ! -d "$repo_path/.git" ]]; then
            echo "  (not a git repo)"
            echo
            return
        fi
        ( cd "$repo_path" && \
          echo "remote_url: $(git config --get remote.origin.url 2>/dev/null || echo N/A)" && \
          echo "branch:    $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo N/A)" && \
          echo "commit:    $(git rev-parse HEAD 2>/dev/null || echo N/A)" && \
          echo "short:     $(git rev-parse --short HEAD 2>/dev/null || echo N/A)" && \
          echo "date:      $(git log -1 --format='%ci' 2>/dev/null || echo N/A)" && \
          echo "author:    $(git log -1 --format='%an <%ae>' 2>/dev/null || echo N/A)" && \
          echo "subject:   $(git log -1 --format='%s' 2>/dev/null || echo N/A)" && \
          echo "dirty:     $([[ -n "$(git status --porcelain 2>/dev/null)" ]] && echo yes || echo no)" \
        )
        echo
    } >> "$commits_file"
}

# Write a manifest of per-step results to $LOG_DIR/status.txt
write_status_manifest() {
    local status_file="$LOG_DIR/status.txt"
    {
        echo "CI run status"
        echo "============="
        echo "started:  $(date -d "@$RUN_START" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "$RUN_START" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "$RUN_START")"
        echo "finished: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "host:     $(hostname)"
        echo "user:     $(whoami)"
        echo
        printf "%-4s %-22s %-8s %-8s %s\n" "step" "name" "status" "secs" "log"
        printf "%-4s %-22s %-8s %-8s %s\n" "----" "----------------------" "--------" "--------" "---"
        for entry in "${STEPS[@]}"; do
            IFS=':' read -r n name _ <<< "$entry"
            local status="${STEP_STATUS[$n]:-not_run}"
            local secs="n/a"
            if [[ -n "${STEP_START[$n]:-}" && -n "${STEP_END[$n]:-}" ]]; then
                secs=$(( STEP_END[$n] - STEP_START[$n] ))
            fi
            printf "%-4s %-22s %-8s %-8s step_%s_%s.log\n" \
                "$n" "$name" "$status" "$secs" "$n" "$name"
        done
        if [[ ${#FAILED_STEPS[@]} -gt 0 ]]; then
            echo
            echo "FAILED STEPS: ${FAILED_STEPS[*]}"
        fi
    } > "$status_file"
}

should_run() {
    local n="$1"
    # --only overrides everything
    if [[ -n "$ONLY_STEPS" ]]; then
        [[ ",$ONLY_STEPS," == *",$n,"* ]] && return 0 || return 1
    fi
    # --from N means skip steps < N
    if [[ -n "$FROM_STEP" ]] && [[ "$n" -lt "$FROM_STEP" ]]; then
        return 1
    fi
    # --skip-build: skip env setup + backend build (steps 1-5), only run tests (steps 6-8)
    if $SKIP_BUILD && [[ "$n" -le 5 ]]; then return 1; fi
    # --only-test: only run the test cases (steps 6-8)
    if $ONLY_TEST && [[ "$n" -le 5 ]]; then return 1; fi
    return 0
}

run_step() {
    local n="$1" name="$2" desc="$3"
    if ! should_run "$n"; then
        printf "  [STEP %s] %s — SKIPPED\n" "$n" "$name"
        STEP_STATUS["$n"]="skipped"
        return 0
    fi
    log "$n" "$name"
    STEP_START["$n"]=$(date +%s)
    local logfile="$LOG_DIR/step_${n}_${name}.log"
    local step_rc=0
    (
        # Each step runs in a subshell so set -e aborts only that step.
        # The case body is the only place to edit per step; the wrapping
        # run_step / should_run / record_commit plumbing is shared.
        set -e
        case "$n" in
            1)
                # ---- Step 1: Clone repos on HOST ----
                # Done on host so we use host's ssh keys/config (no need to
                # copy ~/.ssh into the container).
                sudo rm -rf "$CI_CODE_DIR" || true
                mkdir -p "$CI_CODE_DIR"
                cd "$CI_CODE_DIR"

                # Clone vllm_raisa
                # git clone "ssh://${GIT_SSH_USER:-$USER}@192.168.100.107:29418/tx8_developers/vllm-raisa"

                # repo init/sync for txops + torch_txda. Uses host's ssh keys
                # / ~/.ssh/config; --no-proxy because the repo binary host is
                # internal and unreachable through the external HTTP proxy.
                wget --no-proxy http://192.168.1.153:9999/software/repo_tc/repo
                chmod +x repo
                ./repo init -u git@gitlab.tsingmicro.com:manifests/toolchain_manifests.git -b tx8-master -g tx8_ops --no-repo-verify
                ./repo sync -j8

                # ---- Record commit info (host has git, paths just synced) ----
                record_commit "vllm_raisa" "$CI_CODE_DIR/inference/vllm-raisa"
                local txops_path torch_path
                # NOTE: repo sync places txops under programming/txops/tx82/
                # (or tx81/). The git workdir is the tx82/ subdir, not the
                # parent txops/ dir, because .git lives at tx82/.git.
                txops_path=$(find "$CI_CODE_DIR/programming/txops" -maxdepth 1 -type d -name "tx82"  2>/dev/null | head -1)
                [ -n "$txops_path" ] && record_commit "txops" "$txops_path"
                torch_path=$(find "$CI_CODE_DIR" -maxdepth 3 -type d \( -name "torch_txda" -o -name "torch_raisa" \) 2>/dev/null | head -1)
                [ -n "$torch_path" ] && record_commit "torch_txda (or torch_raisa)" "$torch_path"
                ;;

            2)
                # ---- Step 2: Create docker container on HOST ----
                # The container bind-mounts /login_home (which contains
                # $CI_CODE_DIR with all the source already), so later steps
                # only need to install pip packages, build, and run tests.
                local image="${DOCKER_IMAGE_FULL}"
                local cname="${CONTAINER_NAME}"
                echo "  image: $image"
                echo "  container: $cname"
                sudo docker rm -f "$cname" 2>/dev/null || true
                if sudo docker image inspect "$image" >/dev/null 2>&1; then
                    echo "  image already present locally, skipping pull"
                else
                    sudo docker pull "$image"
                fi
                sudo docker run -d \
                    --name "$cname" \
                    --privileged --ipc=host \
                    -v /dev:/dev \
                    -v /tmp:/tmp \
                    -v /lib/modules:/lib/modules \
                    -v /sys:/sys \
                    -v /qw-tcdata:/qw-tcdata \
                    -v /usr/local/kuiper:/usr/local/kuiper \
                    -v ${LOGIN_HOME}:${LOGIN_HOME} \
                    "$image"
                local i state
                for i in $(seq 1 30); do
                    state=$(sudo docker inspect -f '{{.State.Running}}' "$cname" 2>/dev/null || echo "false")
                    if [[ "$state" == "true" ]]; then
                        echo "  container $cname is up (after ${i}s)"
                        break
                    fi
                    sleep 1
                done
                if [[ "$state" != "true" ]]; then
                    echo "  ERROR: container $cname did not reach Running state within 30s" >&2
                    sudo docker ps -a --filter "name=$cname"
                    return 1
                fi
                ;;

            3)
                # ---- Step 3: Patch setup.sh bug + cache tx82 toolchain on HOST ----
                #
                # Root cause: tx82fw-sdk's setup.sh uses `wget -N` to download
                # the toolchain tarball. When the file is missing locally but
                # the server returns 304 (Not Modified), wget exits with code 8.
                # setup.sh treats exit 8 as "local file is up to date" and
                # skips extraction, leaving the toolchain directory absent.
                # This breaks downstream CMake with a cryptic
                # "string REGEX REPLACE needs at least 6 arguments" error
                # because ${CMAKE_C_COMPILER} is empty.
                #
                # Fix #1 (temporary): sed patch setup.sh to use plain `wget`
                # instead of `wget -N`. This is done here so every CI run
                # benefits without waiting for an upstream SDK release.
                #
                # Fix #2 (cache): Download the toolchain once and cache it
                # outside $CI_CODE_DIR so step 1's `rm -rf` does not wipe it.
                # `tar --strip-components=1` normalizes both flat and wrapped
                # tarball layouts without manual mktemp + mv dances.
                #
                local ci_sdk="$CI_CODE_DIR/basetools/tx82/tx82fw-scp"
                local sdk_setup="$ci_sdk/setup.sh"
                if [ -f "$sdk_setup" ]; then
                    sed -i 's/wget -N/wget/' "$sdk_setup"
                    echo "  patched setup.sh: wget -N -> wget"
                fi

                local toolchain_url_base="${TOOLCHAIN_DOWNLOAD_BASE:-http://172.25.31.24:8082/artifactory/tx8-generic-dev/tx82}"
                local toolchain_tarball="tx82-compile-toolchain-llvm21-linux-musl.tar.gz"
                local toolchain_url="$toolchain_url_base/$toolchain_tarball"
                local ci_toolchain_dir="$ci_sdk/artifactory/tx82fw-ts-andes-linux-musl-sdk/tx82-toolchain-linux-musl"

                # Cache inside CI_CODE_DIR so everything stays in one place.
                local toolchain_cache="${TOOLCHAIN_CACHE:-$CI_CODE_DIR/.ci_cache/tx82-toolchain}"
                mkdir -p "$toolchain_cache"
                local cached_tarball="$toolchain_cache/$toolchain_tarball"

                # Download if not cached.
                if [[ ! -f "$cached_tarball" ]]; then
                    echo "  downloading toolchain from $toolchain_url"
                    if ! wget --show-progress --tries=3 --timeout=60 \
                            -O "$cached_tarball.part" \
                            "$toolchain_url"; then
                        rm -f "$cached_tarball.part"
                        die "toolchain download failed from $toolchain_url"
                    fi
                    mv "$cached_tarball.part" "$cached_tarball"
                else
                    echo "  using cached toolchain: $cached_tarball"
                fi

                # Extract if not already present.
                # Note: the tarball has no wrapper dir (top-level is bin/),
                # so do NOT use --strip-components.
                if [[ ! -d "$ci_toolchain_dir" ]]; then
                    echo "  extracting toolchain to $ci_toolchain_dir"
                    mkdir -p "$ci_toolchain_dir"
                    if ! tar -xzf "$cached_tarball" -C "$ci_toolchain_dir"; then
                        rm -rf "$ci_toolchain_dir"
                        die "toolchain tar extraction failed"
                    fi
                fi

                # Run setup.sh (non-interactive) to register the TX8FW SDK
                # CMake package. Without this, downstream firmware CMake
                # cannot find the compiler and fails with
                # "string REGEX REPLACE needs at least 6 arguments".
                # setup.sh expects sdk_version (used for banner only); create
                # it from VERSION if missing so -c registration proceeds.
                if [ ! -f "$ci_sdk/sdk_version" ] && [ -f "$ci_sdk/VERSION" ]; then
                    cp "$ci_sdk/VERSION" "$ci_sdk/sdk_version"
                    echo "  created sdk_version from VERSION"
                fi
                cd "$ci_sdk"
                if ! bash setup.sh -c; then
                    echo "  ERROR: setup.sh failed" >&2
                    return 1
                fi
                echo "  setup.sh completed: TX8FW SDK registered"

                # Patch regression.sh on HOST (safer than inside docker exec's
                # bash -c where sed quoting is fragile).
                # Fix #1: wget -N bug (same root cause as setup.sh).
                # Fix #2: curl|grep pipefail aborts under set -e when jfrog is
                # unreachable and X-Checksum-Md5 header is absent.
                local regression_sh="$CI_CODE_DIR/basetools/tx82/tx82fw-scp/scripts/regression.sh"
                if [ -f "$regression_sh" ]; then
                    if grep -q 'wget  --show-progress -N' "$regression_sh"; then
                        sed -i 's|wget  --show-progress -N|wget  --show-progress|' "$regression_sh"
                        echo "  patched regression.sh: wget -N -> wget"
                    fi
                    if grep -q 'grep -i "X-Checksum-Md5"' "$regression_sh"; then
                        sed -i 's|grep -i "X-Checksum-Md5"|grep -i "X-Checksum-Md5" || true|' "$regression_sh"
                        echo "  patched regression.sh: curl grep pipefail"
                    fi
                fi
                ;;

            4)
                # ---- Step 4: Install vllm/vllm_raisa inside docker ----
                # The container image already has python3.10 + pip + git + rsync.
                # No apt-get needed; pip runs directly with system Python.
                local txops_root="$CI_CODE_DIR/programming/txops/tx82"
                local torch_root="$CI_CODE_DIR/programming/torch_txda"
                if ! sudo docker exec -w $HOME \
                        $(docker_proxy_args) \
                        -e LD_LIBRARY_PATH="$build_ld_path" \
                        -e SPIKE_LOG_LEVEL=3 \
                        -e ENABLE_N3D=1 \
                        "$CONTAINER_NAME" bash -c '
                            set -e
                            apt-get update
                            apt-get install -y git rsync
                            git config --global --add safe.directory "*"
                            python3 -m pip install vllm==0.20.2 '"$PIP_OPTS"'
                            python3 -m pip install --force-reinstall --no-deps pandas '"$PIP_OPTS"'
                            cd '"$CI_CODE_DIR"'/inference/vllm-raisa
                            python3 -m pip install -r requirements-raisa.txt '"$PIP_OPTS"'
                            python3 -m pip install -e . --no-build-isolation
                        '
                then
                    echo "  ERROR: step 4 (setup env) failed; see log" >&2
                    return 1
                fi
                ;;

            5)
                # ---- Step 5: Build and install txops/torch_txda ----
                local txops_root="$CI_CODE_DIR/programming/txops/tx82"
                local torch_root="$CI_CODE_DIR/programming/torch_txda"
                if ! sudo docker exec -w $HOME \
                        $(docker_proxy_args) \
                        -e LD_LIBRARY_PATH="$build_ld_path" \
                        -e SPIKE_LOG_LEVEL=3 \
                        -e ENABLE_N3D=1 \
                        "$CONTAINER_NAME" bash -c '
                            set -e
			                apt-get install -y nlohmann-json3-dev
                            # Copy TX8FW SDK CMake package registry from host
                            # (registered by step 3 on host) to container root home.
                            mkdir -p /root/.cmake/packages/TX8FW
                            if [ -d '"$HOME"'/.cmake/packages/TX8FW ]; then
                                cp -r '"$HOME"'/.cmake/packages/TX8FW/* /root/.cmake/packages/TX8FW/ 2>/dev/null || true
                            fi
                            cd '"$txops_root"'
                            python3 -m pip install -r build_requirements.txt '"$PIP_OPTS"'
                            bash build.sh
                            test -d output/install
                            ls output/install/dist/raops-*.whl >/dev/null
                            python3 -m pip install output/install/dist/raops-*.whl
                            site_pkg=$(python3 -c "import site; print(site.getsitepackages()[0])")
                            printf "%s\n" "from txops import *" > "$site_pkg/raops.py"
                            cd '"$torch_root"'
                            python3 -m pip install -r build_requirements.txt '"$PIP_OPTS"'
                            bash build.sh
                            ls dist/torch_raisa-*.whl >/dev/null
                            python3 -m pip install dist/torch_raisa-*.whl
                            #python3 -m pip install --force-reinstall --no-deps torchvision torchaudio '"$PIP_OPTS"'
                        '
                then
                    echo "  ERROR: step 5 (build backend) failed; see log" >&2
                    return 1
                fi
                ;;

            6)
                # ---- Step 6: Run 1block test (batch=1) ----
                if ! sudo docker exec -w "$CI_CODE_DIR/inference/vllm-raisa/raisa_test" \
                        $(docker_proxy_args) \
                        -e LD_LIBRARY_PATH="$build_ld_path" \
                        -e SPIKE_LOG_LEVEL=3 \
                        -e ENABLE_N3D=1 \
                        "$CONTAINER_NAME" \
                        python3 test_model_offline.py \
                            --model-id $MODEL_DIR_1BLOCK --dtype bfloat16 \
                            --batch 1 --input-length 7 --max_new_tokens 3 --tp_size 1
                then
                    echo "  ERROR: step 6 (test_1block batch=1) failed; see log" >&2
                    return 1
                fi
                ;;

            7)
                # ---- Step 7: Run 1block test (batch=2, multi-batch) ----
                if ! sudo docker exec -w "$CI_CODE_DIR/inference/vllm-raisa/raisa_test" \
                        $(docker_proxy_args) \
                        -e LD_LIBRARY_PATH="$build_ld_path" \
                        -e SPIKE_LOG_LEVEL=3 \
                        -e ENABLE_N3D=1 \
                        "$CONTAINER_NAME" \
                        python3 test_model_offline.py \
                            --model-id $MODEL_DIR_1BLOCK --dtype bfloat16 \
                            --batch 2 --input-length 7 --max_new_tokens 3 --tp_size 1
                then
                    echo "  ERROR: step 7 (test_1block batch=2) failed; see log" >&2
                    return 1
                fi
                ;;

            8)
                # ---- Step 8: Run full network test ----
                if ! sudo docker exec -w "$CI_CODE_DIR/inference/vllm-raisa/raisa_test" \
                        $(docker_proxy_args) \
                        -e LD_LIBRARY_PATH="$build_ld_path" \
                        -e SPIKE_LOG_LEVEL=3 \
                        -e ENABLE_N3D=1 \
                        "$CONTAINER_NAME" \
                        python3 test_model_offline.py \
                            --model-id $MODEL_DIR_FULL --dtype bfloat16 \
                            --batch 1 --input-length 7 --max_new_tokens 10 --tp_size 1
                then
                    echo "  ERROR: step 8 (test_full) failed; see log" >&2
                    return 1
                fi
                ;;

            *)
                echo "  ERROR: no body for step $n" >&2
                exit 1
                ;;
        esac
    ) > >(tee "$logfile") 2>&1 || step_rc=$?
    if [[ $step_rc -eq 0 ]]; then
        STEP_STATUS["$n"]="passed"
        STEP_END["$n"]=$(date +%s)
        printf "  [STEP %s] %s — PASSED\n" "$n" "$name"
    else
        STEP_STATUS["$n"]="failed"
        STEP_END["$n"]=$(date +%s)
        printf "  [STEP %s] %s — FAILED (see %s)\n" "$n" "$name" "$logfile" >&2
        record_failure "$n"
        if ! $NO_STOP_ON_ERROR; then
            die "step $n failed; aborting (use --no-stop-on-error to continue)"
        fi
    fi
}

FAILED_STEPS=()


# ====================================================================
# Main dispatch
# ====================================================================

banner() {
    cat <<EOF
============================================================
 vllm_raisa CI test
 steps: ${ONLY_STEPS:-all}
 build : $(if $SKIP_BUILD; then echo "skip"; elif $ONLY_TEST; then echo "skip"; else echo "run"; fi)
 test  : $(if $ONLY_TEST || [[ -n "$ONLY_STEPS" || -n "$FROM_STEP" ]]; then echo "run"; else echo "run"; fi)
 proxy : ${PROXY:-(none)}
 logs  : $LOG_DIR
============================================================
EOF
}

banner

RUN_START=$(date +%s)

# Run steps in order
for entry in "${STEPS[@]}"; do
    IFS=':' read -r n name desc <<< "$entry"
    run_step "$n" "$name" "$desc"
done

# Always write the status manifest (even on failure) so CI can collect it
write_status_manifest

# ---- Summary ----
echo
echo "============================================================"
echo " status manifest: $LOG_DIR/status.txt"
echo " commits:         $LOG_DIR/commits.txt"
echo " logs:            $LOG_DIR/step_*.log"
if [[ ${#FAILED_STEPS[@]} -eq 0 ]]; then
    echo " ALL STEPS PASSED"
else
    echo " FAILED STEPS: ${FAILED_STEPS[*]}"
    exit "${FAILED_STEPS[-1]}"  # exit with last failing step number
fi
echo "============================================================"
