#!/usr/bin/env bash
# ============================================================
#  One-time setup on macOS and Linux: llama.cpp, cloudflared,
#  models/ and kiln on PATH. ./kiln.sh setup runs it for this
#  machine; install_mac.sh, install_linux.sh and install_fedora.sh
#  run it for theirs.
#
#    install.sh mac|linux|fedora
#
#  llama.cpp comes from lib_llama_bin.sh, which reads the bNNNN
#  nightlies: /releases/latest is the empty v0.x line, and the Mac
#  builds are now .tar.gz. NVIDIA gets the CUDA build matched to the
#  driver, with its cudart tarball (Fedora does not ship libcudart,
#  and the build looks for it beside the binary); anything else gets
#  Vulkan, then CPU. That holds under WSL too: WSL passes CUDA through
#  (libcuda is in /usr/lib/wsl/lib), while its Vulkan sees no GPU at
#  all, so the Vulkan build ran on the CPU. On a 5090 the WSL CUDA
#  build matched the Windows one: 63 vs 65 tok/s generating, 3,680 vs
#  3,646 tok/s on a 4K prompt (b11669).
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.."

PLATFORM="${1:-}"
case "$PLATFORM" in
    mac|linux|fedora) ;;
    *) echo "usage: install.sh mac|linux|fedora  (./kiln.sh setup picks one)" >&2; exit 1 ;;
esac
CF_URL="https://github.com/cloudflare/cloudflared/releases/latest/download"

echo "============================================================"
case "$PLATFORM" in
    mac)
        ARCH=$(uname -m)   # arm64 = Apple Silicon, x86_64 = Intel
        # A shell running under Rosetta says x86_64 on Apple Silicon too,
        # which would pick the Intel build and lose Metal.
        if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
            ARCH=arm64
        fi
        echo " Local Model Runtime - macOS Install (Metal)"
        echo " Architecture: $ARCH" ;;
    linux)  echo " Local Model Runtime - Linux Install" ;;
    fedora) echo " Local Model Runtime - Fedora Install" ;;
esac
echo "============================================================"
echo

# ── CUDA check ───────────────────────────────────────────────
if [ "$PLATFORM" = mac ]; then
    :
elif command -v nvidia-smi &>/dev/null; then
    echo "[OK] NVIDIA GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
elif [ "$PLATFORM" = fedora ]; then
    echo "WARNING: nvidia-smi not found. Install the NVIDIA driver first."
    echo "         Continuing with the Vulkan build, or CPU if that is missing."
else
    echo "WARNING: nvidia-smi not found, so this installs the Vulkan build, which"
    echo "         can still drive a GPU outside WSL. Without one it falls through"
    echo "         to the CPU build."
fi

# ── llama-bin ────────────────────────────────────────────────
# shellcheck source=lib_llama_bin.sh
. "$SCRIPT_DIR/lib_llama_bin.sh"
if [ "$PLATFORM" = mac ]; then
    kiln_install_llama_bin macos "$ARCH"
else
    kiln_install_llama_bin auto
fi

# ── cloudflared ──────────────────────────────────────────────
if command -v cloudflared &>/dev/null; then
    echo "[OK] cloudflared already installed."
elif [ "$PLATFORM" = mac ] && command -v brew &>/dev/null; then
    # homebrew-core has it. Cloudflare's own tap moved it there.
    echo "[*] Installing cloudflared via Homebrew..."
    brew install cloudflared
    echo "[OK] cloudflared installed."
elif [ "$PLATFORM" = mac ]; then
    echo "[*] Installing cloudflared (direct download)..."
    if [ "$ARCH" = "arm64" ]; then
        CF_URL="$CF_URL/cloudflared-darwin-arm64.tgz"
    else
        CF_URL="$CF_URL/cloudflared-darwin-amd64.tgz"
    fi
    # A new Apple Silicon Mac may not have /usr/local/bin yet.
    sudo mkdir -p /usr/local/bin
    curl -fsSL "$CF_URL" | sudo tar -xz -C /usr/local/bin cloudflared
    sudo chmod +x /usr/local/bin/cloudflared
    echo "[OK] cloudflared installed to /usr/local/bin/cloudflared"
elif [ "$PLATFORM" = linux ]; then
    echo "[*] Installing cloudflared..."
    CF_BIN="${HOME}/.local/bin/cloudflared"
    mkdir -p "$(dirname "$CF_BIN")"
    curl -fsSL "$CF_URL/cloudflared-linux-amd64" -o "$CF_BIN"
    chmod +x "$CF_BIN"
    echo "[OK] cloudflared installed to $CF_BIN (ensure ~/.local/bin is on PATH)"
else
    echo "[*] Installing cloudflared..."
    SUDO=""
    if [ ! -w /usr/local/bin ]; then
        echo "[*] Need sudo to install to /usr/local/bin..."
        SUDO=sudo
    fi
    $SUDO curl -fsSL "$CF_URL/cloudflared-linux-amd64" -o /usr/local/bin/cloudflared
    $SUDO chmod +x /usr/local/bin/cloudflared
    echo "[OK] cloudflared installed to /usr/local/bin/cloudflared"
fi

# ── models dir ───────────────────────────────────────────────
mkdir -p models
echo "[OK] models/ directory ready."

# ── kiln on PATH ─────────────────────────────────────────────
# A ~/.local/bin/kiln link, so `kiln` works from any directory.
# Not fatal: ./kiln.sh still works from here without it.
bash scripts/unix/kiln_path.sh || true

echo
echo "============================================================"
echo " Setup complete! Next steps:"
echo "   1. ./kiln.sh get     -- downloads the ~30 GB model"
echo "   2. ./kiln.sh start   -- launches server + tunnel"
echo "============================================================"
if [ "$PLATFORM" != mac ]; then
    :
elif [ "$ARCH" = "arm64" ]; then
    echo
    echo "NOTE: On Apple Silicon, models run in unified memory (shared RAM/GPU)."
    echo "      A 30 GB model requires a Mac with at least 36 GB of memory."
else
    echo
    echo "NOTE: llama.cpp's Intel macOS build has no Metal backend, so models"
    echo "      run on the CPU."
fi
