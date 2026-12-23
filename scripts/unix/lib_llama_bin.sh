# shellcheck shell=bash
# ============================================================
#  Install a current llama.cpp build into ./llama-bin.
#
#  Sourced by install.sh, which ./kiln.sh setup runs, and by
#  update.sh, which ./kiln.sh update runs. The caller has already
#  cd'd to the repo root.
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
#    kiln_update_llama_bin MODE [ARCH]
#                                    The same, over a build that is
#                                    already there: kiln update. The
#                                    build it replaces is kept by its
#                                    number, in llama-bin-bNNNNN/, and
#                                    nothing is downloaded when the
#                                    newest build is installed whole
#                                    already.
#    kiln_mac_arch                   The ARCH for this Mac.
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
#  So the folder is moved whole, which keeps them.
#
#  A server running from llama-bin/ keeps running through an
#  update: the folder is renamed, not deleted, and the new build
#  is used from the server's next start.
# ============================================================

kiln_update_llama_bin() {
    # Read by kiln_install_llama_bin, which this call can see.
    local _kiln_update=1
    kiln_install_llama_bin "$@"
}

kiln_mac_arch() {
    # A shell running under Rosetta says x86_64 on Apple Silicon too,
    # which would pick the Intel build and lose Metal.
    if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
        echo arm64
    else
        uname -m
    fi
}

# _kiln_llama_bin_whole KIND CUDA_MAJOR: llama-bin/ has the backend a
# KIND build brings. llama-server --version still answers with the CUDA
# libraries gone, and then finds no GPU, so the build number alone
# cannot say. The cudart major is checked too, so a driver that has
# moved from CUDA 12 to 13 gets the 13 build, as update.bat does.
_kiln_llama_bin_whole() {
    local f libs
    case "$1" in
        cuda)
            [ -f llama-bin/libggml-cuda.so ] || return 1
            # Captured, not piped into grep -q: see the MTP check below.
            libs="$(ldd llama-bin/libggml-cuda.so 2>/dev/null || true)"
            case "$libs" in *"not found"*) return 1 ;; esac
            for f in llama-bin/libcudart.so."$2"*; do
                [ -e "$f" ] && return 0
            done
            return 1 ;;
        vulkan)
            [ -f llama-bin/libggml-vulkan.so ] ;;
        metal)
            for f in llama-bin/libggml-metal*.dylib; do
                [ -e "$f" ] && return 0
            done
            return 1 ;;
        *)
            return 0 ;;
    esac
}

# Clears what kiln_install_llama_bin was building, and puts back what it
# had moved aside if it was stopped halfway. Its variables are in reach.
_kiln_unstage() {
    if [ ! -e llama-bin ] && [ -e "$old" ]; then mv "$old" llama-bin || true; fi
    if [ -n "$prior" ] && [ -e "$prior" ] && [ ! -e "$old" ]; then mv "$prior" "$old" || true; fi
    rm -rf "$stage"
}

kiln_install_llama_bin() {
    local mode="${1:-auto}" arch="${2:-}" update="${_kiln_update:-0}"
    if [ "$update" != 1 ] && [ -f "llama-bin/llama-server" ]; then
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
        echo "       A Linux build would replace it, so nothing was changed."
        echo "       Clone kiln inside WSL and run setup there:"
        echo "         git clone https://github.com/Lampsdad/kiln-local-llm ~/kiln-local-llm"
        echo "         cd ~/kiln-local-llm && ./kiln.sh setup"
        echo "       A Linux build in this checkout would read its models from the Windows"
        echo "       drive, which WSL does many times slower than its own disk. To do that"
        echo "       anyway, move the Windows build aside and run setup again:"
        echo "         mv llama-bin llama-bin-windows"
        return 1
    fi

    local py cuda="" here have=0
    here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # shellcheck source=lib_python.sh
    . "$here/lib_python.sh"
    py="$KILN_PY"
    if [ -z "$py" ]; then
        echo "ERROR: no working Python found. Install Python 3.8+ first."
        return 1
    fi

    # The build an update would replace. 0 when it cannot be read, which
    # never matches the newest, so that build is reinstalled.
    if [ "$update" = 1 ] && [ -f llama-bin/llama-server ]; then
        have="$("$py" "$here/../../kiln/__main__.py" hardware --build llama-bin/llama-server 2>/dev/null |
                kiln_strip_cr | sed -n 's/^BUILD=//p' | head -1)" || true
        have="${have:-0}"
        if [ "$have" -gt 0 ] 2>/dev/null; then
            echo "[*] Installed: llama.cpp b$have"
        else
            echo "[*] Installed: a llama.cpp build whose number cannot be read"
        fi
    fi

    # The driver's CUDA version, from nvidia-smi's header. Newer
    # nvidia-smi (615.65 here) prints "CUDA UMD Version: 13.4" where
    # it printed "CUDA Version: 13.4"; missing that sent every NVIDIA
    # card to Vulkan.
    if command -v nvidia-smi >/dev/null 2>&1; then
        # A driver that does not match its libraries makes nvidia-smi exit
        # non-zero. Under pipefail that would end setup here with no message.
        cuda="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: \([0-9][0-9.]*\).*/\2/p' | head -1)" || true
        # A driver that is down now, after a kernel update say, is no
        # reason to swap a working CUDA build for a Vulkan one.
        if [ -z "$cuda" ] && [ "$update" = 1 ] && [ -f llama-bin/libggml-cuda.so ]; then
            echo "ERROR: the NVIDIA driver did not answer nvidia-smi, so kiln cannot tell which"
            echo "       CUDA build it takes. llama-bin/ was left as it was. Fix the driver"
            echo "       (a restart often does), then run kiln update again."
            return 1
        fi
        if [ -z "$cuda" ]; then
            echo "WARNING: could not read the driver's CUDA version from nvidia-smi, so this"
            echo "         installs the Vulkan build, or the CPU one. If nvidia-smi fails, fix the"
            echo "         driver and run kiln update for the CUDA build."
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
            return "", "", ""
        best = max(pairs)
        return pairs[best] + (str(best[0]),)

    kind, bin_name, cudart_name, cuda_major = "", "", "", ""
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
        bin_name, cudart_name, cuda_major = cuda_pair()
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
        print("CUDA_MAJOR=" + cuda_major)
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

    local tag="" kind="" bin_url="" cudart_url="" cuda_major="" k v
    while IFS='=' read -r k v; do
        case "$k" in
            TAG)    tag="$v" ;;
            KIND)   kind="$v" ;;
            BIN)    bin_url="$v" ;;
            CUDART) cudart_url="$v" ;;
            CUDA_MAJOR) cuda_major="$v" ;;
        esac
    done <<EOF
$plan
EOF

    echo "[*] Build $tag ($kind)"
    # kiln update is how a damaged llama-bin/ gets repaired too, so the
    # newest build is skipped only when it is whole.
    if [ "$update" = 1 ] && [ "$have" = "${tag#b}" ] &&
       _kiln_llama_bin_whole "$kind" "$cuda_major"; then
        echo "[OK] Already on the newest llama.cpp build ($tag). Nothing to download."
        return 0
    fi
    # Beside llama-bin/, so that putting the new build in place is a rename
    # and takes no time and no second copy. One left by a kiln that was
    # killed goes first.
    local stage="llama-bin-build.$$" old="llama-bin.old.$$" had_old=0 prior="" d
    for d in llama-bin-build.*; do
        if [ -d "$d" ] && ! kill -0 "${d##*.}" 2>/dev/null; then rm -rf "$d"; fi
    done
    mkdir "$stage" || return 1
    trap '_kiln_unstage; exit 130' INT TERM HUP
    trap '_kiln_unstage; trap - RETURN INT TERM HUP' RETURN

    # Each failure returns rather than leaving it to set -e, which would
    # exit past the RETURN trap and leave the stage there.
    echo "[*] Downloading $(basename "$bin_url")..."
    curl -fL "$bin_url" -o "$stage/bin.tgz" || {
        echo "ERROR: the download failed. llama-bin/ was left as it was."
        return 1
    }
    mkdir -p "$stage/bin"
    tar -xzf "$stage/bin.tgz" -C "$stage/bin" || {
        echo "ERROR: $(basename "$bin_url") would not unpack. llama-bin/ was left as it was."
        return 1
    }

    if [ -n "$cudart_url" ]; then
        echo "[*] Downloading $(basename "$cudart_url") (CUDA runtime, not in the server tarball)..."
        curl -fL "$cudart_url" -o "$stage/cudart.tgz" || {
            echo "ERROR: the download failed. llama-bin/ was left as it was."
            return 1
        }
        mkdir -p "$stage/cudart"
        tar -xzf "$stage/cudart.tgz" -C "$stage/cudart" || {
            echo "ERROR: $(basename "$cudart_url") would not unpack. llama-bin/ was left as it was."
            return 1
        }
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
    mv "$(dirname "$server")" "$dest"
    if [ -d "$stage/cudart" ]; then
        find "$stage/cudart" -type f -name 'lib*.so*' -exec mv {} "$dest/" \;
    fi
    chmod +x "$dest/llama-server" "$dest/llama-cli" 2>/dev/null || true

    if [ "$kind" = "cuda" ]; then
        if ldd "$dest/libggml-cuda.so" 2>/dev/null | grep -q 'not found'; then
            echo "ERROR: CUDA libraries are still missing next to llama-server:"
            ldd "$dest/libggml-cuda.so" | grep 'not found' || true
            return 1
        fi
    fi
    # Run before it goes anywhere near llama-bin/, so a build that cannot
    # start here never replaces one that can.
    if ! "$dest/llama-server" --version >/dev/null 2>&1; then
        echo "ERROR: the new llama-server will not run on this machine:"
        "$dest/llama-server" --version 2>&1 | tail -n 3 || true
        echo "       llama-bin/ was left as it was."
        return 1
    fi

    # The old build moves aside rather than being deleted first, so a
    # failed move leaves a working llama.cpp in llama-bin/, not none.
    # An update keeps it by its number, in llama-bin-bNNNNN/, since a
    # model can run faster on one build than the next; a build whose
    # number cannot be read goes to llama-bin-backup/. A folder already
    # at that name (the same build reinstalled) is set aside, not
    # deleted, until the new build is in place.
    if [ -e llama-bin ] || [ -L llama-bin ]; then
        if [ "$update" = 1 ]; then
            if [ "$have" -gt 0 ] 2>/dev/null; then
                old="llama-bin-b$have"
            else
                old="llama-bin-backup"
            fi
            if [ -e "$old" ] || [ -L "$old" ]; then
                prior="$old.prior.$$"
                if ! mv "$old" "$prior"; then
                    echo "ERROR: could not move the old $old/ aside to make room. Nothing was changed."
                    return 1
                fi
            fi
        fi
        if ! mv llama-bin "$old"; then
            if [ -n "$prior" ]; then mv "$prior" "$old" || true; fi
            echo "ERROR: could not move the existing llama-bin/ aside. Nothing was changed."
            return 1
        fi
        had_old=1
    fi
    if ! mv "$dest" llama-bin; then
        echo "ERROR: could not move the new llama.cpp $tag into llama-bin/."
        if [ "$had_old" = 1 ]; then
            if mv "$old" llama-bin; then
                echo "       The previous llama-bin/ is back in place."
                if [ -n "$prior" ]; then mv "$prior" "$old" || true; fi
            else
                echo "       The previous llama-bin/ is still at $old."
            fi
        fi
        return 1
    fi
    if [ -n "$prior" ]; then rm -rf "$prior"; fi
    echo "[OK] llama.cpp $tag ($kind) installed to llama-bin/."
    if [ "$update" != 1 ]; then
        rm -rf "$old"
    elif [ "$had_old" = 1 ] && [ "$old" = "llama-bin-$tag" ]; then
        # The same build, reinstalled to repair it: nothing to go back to.
        echo "     The copy it replaced is in $old/. Delete it once this one works."
    elif [ "$had_old" = 1 ]; then
        # A name not taken yet: going back once before can have left
        # llama-bin-$tag/ behind, and mv would put llama-bin inside it.
        local aside="llama-bin-$tag"
        if [ -e "$aside" ] || [ -L "$aside" ]; then aside="llama-bin-$tag.new"; fi
        echo "     The build it replaced is in $old/. A model can run faster on"
        echo "     one build than another; to go back to it:"
        echo "       mv llama-bin $aside && mv $old llama-bin"
        echo "     Delete $old/ once you no longer need it. A server already"
        echo "     running keeps the old build until it is next started."
    fi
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
