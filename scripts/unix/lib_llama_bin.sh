# shellcheck shell=bash
# ============================================================
#  Install a current llama.cpp build into ./llama-bin.
#
#  Sourced by install.sh, which ./kiln.sh setup runs. The caller
#  has already cd'd to the repo root.
#
#    kiln_install_llama_bin auto     NVIDIA: CUDA build matched to
#                                    the driver, plus the cudart
#                                    libs that tarball does not ship.
#                                    Otherwise Vulkan, then CPU.
#    kiln_install_llama_bin vulkan   Vulkan, then CPU. Not for WSL:
#                                    its Vulkan sees no GPU, so Vulkan
#                                    is the wrong package there.
#    kiln_install_llama_bin macos ARCH
#                                    arm64: the Metal build. Any
#                                    other ARCH gets the x64 build,
#                                    which upstream compiles without
#                                    Metal, so Intel runs on the CPU.
#
#  GitHub's /releases/latest is the v0.x stable line, which ships
#  no llama-server tarball. The nightly builds are still tagged
#  bNNNN. Same rule as scripts/windows/update.bat.
#
#  The CUDA tarball links libcudart and libcublas with RUNPATH
#  $ORIGIN and does not contain them. Fedora has no CUDA toolkit
#  by default, so those libs have to sit beside llama-server or
#  the binary loads and then cannot see the GPU. The matching
#  cudart-llama-*-bin-ubuntu-cuda-*-x64.tar.gz is that set.
#
#  The macOS tarball needs nothing extra. Its dylibs sit beside
#  llama-server, linked as @rpath/libggml-metal.0.dylib and so on
#  with @rpath = @loader_path, and the .0.dylib names are symlinks.
#  So the folder is copied whole with cp -a, which keeps them.
# ============================================================

kiln_install_llama_bin() {
    local mode="${1:-auto}" arch="${2:-}"
    if [ -f "llama-bin/llama-server" ]; then
        echo "[OK] llama-bin/ already populated, skipping download."
        return 0
    fi
    # A Windows checkout used from WSL has the Windows build here. Setup
    # would replace it with a Linux one, so stop before downloading.
    # A clone inside WSL is the fix to recommend. WSL reads the Windows
    # drive over 9p, where dd read 119-212 MB/s, so a Linux build here
    # would take about 100-175 s to read a 21 GB model, against about
    # 5 s from WSL's own ext4 disk.
    if [ -f "llama-bin/llama-server.exe" ]; then
        echo "ERROR: llama-bin/ in this checkout holds the Windows build (llama-server.exe)."
        echo "       Setup would replace it with a Linux build, so nothing was changed."
        echo "       Clone kiln inside WSL and run setup there:"
        echo "         git clone https://github.com/Lampsdad/kiln-local-llm ~/kiln-local-llm"
        echo "         cd ~/kiln-local-llm && ./kiln.sh setup"
        echo "       A Linux build in this checkout would read its models from the Windows"
        echo "       drive, which WSL does many times slower than its own disk. To do that"
        echo "       anyway, move the Windows build aside and run setup again:"
        echo "         mv llama-bin llama-bin-windows"
        return 1
    fi

    local py cuda=""
    # shellcheck source=lib_python.sh
    . "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib_python.sh"
    py="$KILN_PY"
    if [ -z "$py" ]; then
        echo "ERROR: no working Python found. Install Python 3.8+ first."
        return 1
    fi

    # The driver's CUDA version, from nvidia-smi's header. Newer
    # nvidia-smi (615.65 here) prints "CUDA UMD Version: 13.4" where
    # it printed "CUDA Version: 13.4"; missing that sent every NVIDIA
    # card to Vulkan.
    if command -v nvidia-smi >/dev/null 2>&1; then
        # A driver that does not match its libraries makes nvidia-smi exit
        # non-zero. Under pipefail that would end setup here with no message.
        cuda="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: \([0-9][0-9.]*\).*/\2/p' | head -1)" || true
        if [ -z "$cuda" ]; then
            echo "WARNING: could not read the driver's CUDA version from nvidia-smi, so this"
            echo "         installs the Vulkan build, or the CPU one. If nvidia-smi fails, fix the"
            echo "         driver and run setup again for the CUDA build."
        fi
    fi

    echo "[*] Fetching the newest llama.cpp build (bNNNN, not /releases/latest)..."
    local rel_json
    rel_json="$(curl -fsSL "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20")" || {
        echo "ERROR: could not reach the GitHub API."
        return 1
    }

    local plan
    plan="$(printf '%s' "$rel_json" | "$py" -c '
import json, re, sys
mode, cuda, arch = sys.argv[1], sys.argv[2], sys.argv[3]
rels = json.load(sys.stdin)
plat = "macos" if mode == "macos" else "ubuntu"

def ver(s):
    return tuple(int(x) for x in s.split(".") if x.isdigit())

for rel in rels:
    if not str(rel.get("tag_name", "")).startswith("b"):
        continue
    assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets") or []}
    if not any(plat in n for n in assets):
        continue

    def find(pat):
        rx = re.compile(pat)
        hits = sorted(n for n in assets if rx.search(n))
        return hits[-1] if hits else ""

    def cuda_pair():
        # The newest CUDA build whose major version the driver speaks.
        # A build runs on any driver of its own major version (CUDA
        # minor version compatibility): b12600 built for 13.5 ran on a
        # driver reporting 13.4 (RTX 5090, 2026-11-21). Under NVIDIA
        # rules a 13.x build cannot start on a 12.x driver (not tested
        # here), so that gets the newest 12.x build, or Vulkan when
        # there is none. No apostrophes: this is inside a bash
        # single-quoted string. The toolkit versions
        # move (13.4, then 13.5), so none is named here. Only a build
        # whose matching cudart tarball is in the release counts.
        major = ver(cuda)[0] if ver(cuda) else 0
        pairs = {}
        for name in assets:
            m = re.match(r"^llama-b\d+-bin-ubuntu-cuda-(\d+\.\d+)-x64\.tar\.gz$", name)
            if not m or ver(m.group(1))[0] > major:
                continue
            cudart = find(r"^cudart-llama-b\d+-bin-ubuntu-cuda-" + re.escape(m.group(1)) + r"-x64\.tar\.gz$")
            if cudart:
                pairs[ver(m.group(1))] = (name, cudart)
        if not pairs:
            return "", ""
        return pairs[max(pairs)]

    kind, bin_name, cudart_name = "", "", ""
    if mode == "macos":
        # Only arm64 is built with Metal. The x64 tarball has no
        # libggml-metal, so an Intel Mac gets a CPU build.
        if arch == "arm64":
            bin_name, kind = find(r"^llama-b\d+-bin-macos-arm64\.tar\.gz$"), "metal"
        else:
            bin_name, kind = find(r"^llama-b\d+-bin-macos-x64\.tar\.gz$"), "cpu"
        if not bin_name:
            continue
    if mode == "auto" and cuda:
        bin_name, cudart_name = cuda_pair()
        kind = "cuda" if bin_name else ""
    if not bin_name and mode in ("auto", "vulkan"):
        bin_name = find(r"^llama-b\d+-bin-ubuntu-vulkan-x64\.tar\.gz$")
        kind = "vulkan" if bin_name else ""
        cudart_name = ""
    if not bin_name:
        bin_name = find(r"^llama-b\d+-bin-ubuntu-x64\.tar\.gz$")
        kind = "cpu" if bin_name else ""
        cudart_name = ""
    if not bin_name:
        continue
    print("TAG=" + rel["tag_name"])
    print("KIND=" + kind)
    print("BIN=" + assets[bin_name])
    if cudart_name:
        print("CUDART=" + assets[cudart_name])
    raise SystemExit(0)
sys.exit(1)
' "$mode" "$cuda" "$arch")" || {
        if [ "$mode" = macos ]; then
            echo "ERROR: no macOS $arch llama.cpp build in the newest releases."
        else
            echo "ERROR: no Ubuntu x64 llama.cpp build in the newest releases."
        fi
        echo "       https://github.com/ggml-org/llama.cpp/releases"
        return 1
    }

    local tag="" kind="" bin_url="" cudart_url="" line k v
    while IFS='=' read -r k v; do
        case "$k" in
            TAG)    tag="$v" ;;
            KIND)   kind="$v" ;;
            BIN)    bin_url="$v" ;;
            CUDART) cudart_url="$v" ;;
        esac
    done <<EOF
$plan
EOF

    echo "[*] Build $tag ($kind)"
    local stage
    stage="$(mktemp -d)"
    # shellcheck disable=SC2064
    trap "rm -rf '$stage'" RETURN

    echo "[*] Downloading $(basename "$bin_url")..."
    curl -fL "$bin_url" -o "$stage/bin.tgz"
    mkdir -p "$stage/bin"
    tar -xzf "$stage/bin.tgz" -C "$stage/bin"

    if [ -n "$cudart_url" ]; then
        echo "[*] Downloading $(basename "$cudart_url") (CUDA runtime, not in the server tarball)..."
        curl -fL "$cudart_url" -o "$stage/cudart.tgz"
        mkdir -p "$stage/cudart"
        tar -xzf "$stage/cudart.tgz" -C "$stage/cudart"
    elif [ "$kind" = "cuda" ]; then
        echo "ERROR: this CUDA build needs the matching cudart tarball and it was not in the release."
        return 1
    fi

    local server dest
    server="$(find "$stage/bin" -type f -name llama-server | head -1)"
    if [ -z "$server" ]; then
        echo "ERROR: llama-server was not in $(basename "$bin_url")."
        return 1
    fi
    dest="$stage/out"
    mkdir -p "$dest"
    cp -a "$(dirname "$server")/." "$dest/"
    if [ -d "$stage/cudart" ]; then
        find "$stage/cudart" -type f -name 'lib*.so*' -exec cp -a {} "$dest/" \;
    fi
    chmod +x "$dest/llama-server" "$dest/llama-cli" 2>/dev/null || true

    if [ "$kind" = "cuda" ]; then
        if ldd "$dest/libggml-cuda.so" 2>/dev/null | grep -q 'not found'; then
            echo "ERROR: CUDA libraries are still missing next to llama-server:"
            ldd "$dest/libggml-cuda.so" | grep 'not found' || true
            return 1
        fi
    fi

    # The old build moves aside rather than being deleted first, so a
    # failed move leaves a working llama.cpp in llama-bin/, not none.
    local old="llama-bin.old.$$" had_old=0
    if [ -e llama-bin ] || [ -L llama-bin ]; then
        if ! mv llama-bin "$old"; then
            echo "ERROR: could not move the existing llama-bin/ aside. Nothing was changed."
            return 1
        fi
        had_old=1
    fi
    if ! mv "$dest" llama-bin; then
        # A move across filesystems copies, so a failed one can leave a partial llama-bin/.
        rm -rf llama-bin
        echo "ERROR: could not move the new llama.cpp $tag into llama-bin/."
        if [ "$had_old" = 1 ]; then
            if mv "$old" llama-bin; then
                echo "       The previous llama-bin/ is back in place."
            else
                echo "       The previous llama-bin/ is still at $old."
            fi
        fi
        return 1
    fi
    rm -rf "$old"
    echo "[OK] llama.cpp $tag ($kind) installed to llama-bin/."
    # Captured first. With pipefail, grep -q stopping at the first match
    # makes the server's SIGPIPE count as a failure, so the check would
    # wrongly report no MTP.
    local server_help
    server_help="$(./llama-bin/llama-server --help 2>&1 || true)"
    case "$server_help" in
        *draft-mtp*) ;;
        *) echo "WARNING: this build does not advertise draft-mtp. Qwen3.8 MTP will be off." ;;
    esac
}
