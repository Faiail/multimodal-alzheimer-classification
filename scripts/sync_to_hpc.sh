#!/bin/bash
set -euo pipefail

# Run this script DIRECTLY ON THE HPC inside the repository.
# It pulls preprocessed datasets from your local workstation to this HPC
# via rsync over SSH (with optional ProxyJump -J) and --delete to ensure
# all synced files/directories on the HPC match the latest version.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_DATA="${REPO_ROOT}/data/processed"
DEFAULT_SRC_REPO="/home/raffaele/art/multimodal-alzheimer-classification"

ALL_ITEMS=(
    "all_features_multimodal.csv"
    "all_features_multiatlas.csv"
    "multimodal_raw_dataset.csv"
    "splits"
    "multimodal-tensors"
    "roi-features"
    "brain_graphs"
    "population_topology"
    "mm_gnn"
    "multi_atlas_safetensors"
    "song_graphs"
)

PROXY_JUMP="${PROXY_JUMP:-}"
SSH_PORT=""
DRY_RUN=""
ONLY_ITEMS=""
SRC_SPEC=""

usage() {
    cat <<EOF
Usage (run FROM the HPC):
  $0 -J <user>@<jump_host> <user>@<source_host>[:<source_repo_path>] [options]

Arguments:
  <user>@<source_host>[:<source_repo_path>]
      Remote workstation to pull data FROM.
      If :<source_repo_path> is omitted, defaults to:
      ${DEFAULT_SRC_REPO}

Options:
  -J, --jump <jump_host>      SSH ProxyJump host (e.g. user@bastion.example.it or hop1,hop2)
  -p, --port <port>           SSH port on the target source host (optional)
  -n, --dry-run               Preview transfers and deletions without modifying files
      --only <a,b,c>          Comma-separated subset of items under data/processed/ to sync
  -h, --help                  Show this help message

Examples:
  # Pull everything via ProxyJump (recommended)
  $0 -J user@jump.host.it raffaele@workstation.internal:${DEFAULT_SRC_REPO}

  # Dry-run first to verify what would be updated/deleted
  $0 -J user@jump.host.it raffaele@workstation.internal --dry-run

  # Pull only song_graphs and splits
  $0 -J user@jump.host.it raffaele@workstation.internal --only song_graphs,splits
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -J|--jump)
            [ "$#" -ge 2 ] || { echo "Error: $1 requires an argument" >&2; exit 1; }
            PROXY_JUMP="$2"
            shift 2
            ;;
        -p|--port)
            [ "$#" -ge 2 ] || { echo "Error: $1 requires an argument" >&2; exit 1; }
            SSH_PORT="$2"
            shift 2
            ;;
        -n|--dry-run)
            DRY_RUN="--dry-run"
            shift
            ;;
        --only)
            [ "$#" -ge 2 ] || { echo "Error: $1 requires an argument" >&2; exit 1; }
            ONLY_ITEMS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Error: unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
        *)
            if [ -z "$SRC_SPEC" ]; then
                SRC_SPEC="$1"
            elif [ -z "$PROXY_JUMP" ]; then
                # Allow passing jump host as 2nd positional argument
                PROXY_JUMP="$1"
            else
                echo "Error: unexpected positional argument '$1'" >&2
                usage >&2
                exit 1
            fi
            shift
            ;;
    esac
done

if [ -z "$SRC_SPEC" ]; then
    usage >&2
    exit 1
fi

# Split <user>@<host>[:<repo_path>]
if [[ "$SRC_SPEC" == *:* ]]; then
    SRC_HOST="${SRC_SPEC%%:*}"
    SRC_REPO="${SRC_SPEC#*:}"
    SRC_REPO="${SRC_REPO%/}"
else
    SRC_HOST="$SRC_SPEC"
    SRC_REPO="$DEFAULT_SRC_REPO"
fi
SRC_DATA="${SRC_REPO}/data/processed"

if [ -n "$ONLY_ITEMS" ]; then
    IFS=',' read -r -a ITEMS <<< "$ONLY_ITEMS"
else
    ITEMS=("${ALL_ITEMS[@]}")
fi

# Build SSH transport command
SSH_CMD="ssh"
if [ -n "$PROXY_JUMP" ]; then
    SSH_CMD="${SSH_CMD} -J ${PROXY_JUMP}"
fi
if [ -n "$SSH_PORT" ]; then
    SSH_CMD="${SSH_CMD} -p ${SSH_PORT}"
fi

# Build single-session multi-source rsync arguments:
#   host:/path/item1 :/path/item2 :/path/item3 ...
# Single rsync invocation => single SSH authentication even with 2FA/password.
SOURCES=()
for i in "${!ITEMS[@]}"; do
    item="${ITEMS[$i]#/}"
    if [ "$i" -eq 0 ]; then
        SOURCES+=("${SRC_HOST}:${SRC_DATA}/${item}")
    else
        SOURCES+=(":${SRC_DATA}/${item}")
    fi
done

mkdir -p "${LOCAL_DATA}"

RSYNC_OPTS=(
    -avhL
    --no-o
    --no-g
    --delete
    --partial
    --progress
)
if [ -n "$DRY_RUN" ]; then
    RSYNC_OPTS+=(--dry-run)
fi

echo "========================================================================"
echo "Pulling preprocessed datasets onto HPC"
echo "  Source      : ${SRC_HOST}:${SRC_DATA}"
echo "  ProxyJump   : ${PROXY_JUMP:-<none>}"
echo "  Destination : ${LOCAL_DATA}/"
echo "  Mode        : ${DRY_RUN:-LIVE (--delete enabled)}"
echo "  Items (${#ITEMS[@]}) : ${ITEMS[*]}"
echo "========================================================================"

rsync "${RSYNC_OPTS[@]}" -e "${SSH_CMD}" "${SOURCES[@]}" "${LOCAL_DATA}/"

echo ""
echo "Sync complete! All selected items in ${LOCAL_DATA}/ are now up to date."
