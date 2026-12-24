@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
call "%~dp0lib_ui.bat"

:: ============================================================
::  Qwen3.8-27B on RTX 5090 (32 GB) -- tuned launch
::
::  Takes the variant to run as argument 1 ("base", "ablit", or
::  any family in kiln\core\hardware.py); launch.bat is the picker
::  that supplies it. Everything that differs by family -- files,
::  sizing, sampling, draft length -- comes from the registry
::  through lib_variants.bat, so the rest of this is the same for
::  all of them. The notes below are for Qwen3.8-27B, which this
::  was tuned on.
::
::  Hardware this is sized for:
::    GPU  RTX 5090, 32606 MiB VRAM, Blackwell sm_120
::    CPU  Ryzen 9 9900X3D, 12C/24T
::    RAM  61.6 GB
::
::  Architecture notes that drive the settings below:
::    - 64 layers: 16 x (3 x GatedDeltaNet -> 1 x GatedAttention).
::      Only the 16 full-attention layers hold a KV cache; the 48
::      linear-attention layers carry a small fixed recurrent state.
::      That makes long context unusually cheap here.
::    - KV cost: 16 layers x 4 KV heads x 256 head-dim x 2 (K+V)
::      = 32,768 elem/token -> 64 KiB/token at f16, 34 KiB at q8_0.
::    - MTP (multi-token prediction) heads are trained into the
::      model and shipped as a SEPARATE GGUF, loaded as a draft
::      model. This is the single biggest generation speedup.
:: ============================================================

:: ---- arguments ---------------------------------------------
:: An explicit variant wins. With none, run whichever variant is
:: actually on disk, preferring the stock one when both are.
::
:: --no-mtp trades the MTP draft head for context. The head costs
:: ~2.9 GB of VRAM, which on a 32 GB card is ~90,000 tokens of KV
:: cache: 118,784 ctx with it against 208,896 without. Generation
:: is roughly 1.5-2x slower without it, so this is the right trade
:: only when the window matters more than tok/s -- the usual case
:: for a Cursor agent loop.
::
:: Test %1 UNQUOTED, not %~1: a genuinely absent argument ends the
:: loop, and an empty quoted one is skipped. A second model is refused:
:: ignored, a typo in the line would start something else.
set "NO_MTP=0"
set "WANT="
:parse_args
if "%1"=="" goto args_done
set "EXTRA="
if defined WANT set "EXTRA=%~1"
if /I "%EXTRA%"=="--no-mtp" set "EXTRA="
if /I "%~1"=="--no-mtp" (
    set "NO_MTP=1"
) else (
    if not "%~1"=="" if not defined WANT set "WANT=%~1"
)
:: A mistyped --no-mtp is not a model, and not to be ignored either.
set "OPT=%~1"
if /I "%OPT%"=="--no-mtp" set "OPT="
if defined OPT if "%OPT:~0,1%"=="-" (
    echo  ERROR: unknown start option "%OPT%" -- use --no-mtp, or see kiln help.
    exit /b 1
)
if defined EXTRA (
    echo  ERROR: kiln start takes one model, and got "%WANT%" and "%EXTRA%".
    exit /b 1
)
:: shift /1, NEVER a bare shift: a bare shift renumbers %0 as well,
:: so every later %~dp0 in this script resolves to the directory of
:: the first ARGUMENT instead of the script. The failure is remote
:: from the cause -- lib_variants.bat is looked up in the repo root
:: and the script reports `unknown variant "ablit"`. /1 starts the
:: shift at %1 and leaves %0 alone.
shift /1
goto parse_args
:args_done
if not defined WANT call :autopick_variant
call "%~dp0lib_variants.bat" "%WANT%"
if errorlevel 1 (
    echo  ERROR: unknown variant "%WANT%" -- see kiln help for the list.
    pause & exit /b 1
)

:: Last-resort context when hardware.py could not read the GPU at
:: all. It assumes the 32 GB card this repo was tuned on -- wrong on anything smaller,
:: but it only applies when there is no information to be right
:: with, and llama.cpp's own error is clearer than a guess at zero.
set CTX_FALLBACK=114688

set BINARY=llama-bin\llama-server.exe
set PORT=8080
set LOG=server.log
set CF_LOG=cloudflared-err.log
set CF_EXE=C:\Program Files (x86)\cloudflared\cloudflared.exe
:: Where kiln setup puts it. One on PATH will do, as from winget.
if not exist "%CF_EXE%" for %%I in (cloudflared.exe) do if not "%%~$PATH:I"=="" set "CF_EXE=%%~$PATH:I"
:: The alias is the name Cursor lists, so the two variants must not
:: share one -- quietly talking to the wrong model is the exact
:: failure this picker exists to prevent.
set ALIAS=%V_ALIAS%

:: ---- pick whichever weight file is present, best first ----
:: The ladder comes from the registry (V_QUANTS) rather than being
:: spelled out here, so adding a quant means editing hardware.py
:: and nothing else. :pick prepends the variant's filename prefix
:: and the first match wins, so registry order IS preference order.
set "MODEL="
set "EMPTY="
for %%Q in (%V_QUANTS%) do call :pick "%%Q"

:: As a full disk or an interrupted copy leaves it. Here, before anything
:: that serves is stopped.
if not defined MODEL if defined EMPTY (
    echo  ERROR: %EMPTY% is empty ^(0 bytes^), so it cannot be loaded.
    echo  To download it again: kiln get %V_ID%
    pause & exit /b 1
)
if not defined MODEL (
    echo  ERROR: no %V_LABEL% weights found in models\
    if defined QUANT echo  QUANT=!QUANT! was asked for, and only that quant was looked for.
    echo  Run: kiln get %V_ID%
    pause & exit /b 1
)

:: ---- MTP head and vision projector -------------------------
:: The family lists its own, better precision first; take
:: whichever is on disk. Qwen's q4_0 head is 1.4 GB smaller than
:: q8_0, which on a 24 GB card is the difference between keeping
:: speculative decoding and losing it -- kiln get downloads
:: whichever one the card had room for.
set "MTP="
set "MMPROJ="
for %%F in (%V_MTP_FILES%) do if not defined MTP call :has_bytes "models\%%F" && set "MTP=models\%%F"

:: --no-mtp: clear the head so USE_MTP stays 0 AND hardware.py is
:: probed without it. The probe is what raises the context ceiling
:: -- it converts the freed VRAM straight into KV cache.
if "!NO_MTP!"=="1" set "MTP="
for %%F in (%V_MMPROJ_FILES%) do if not defined MMPROJ call :has_bytes "models\%%F" && set "MMPROJ=models\%%F"

if not exist "%BINARY%" (
    echo  ERROR: %BINARY% not found. Run: kiln setup  ^(or kiln update^)
    pause & exit /b 1
)

:: ---- some families need a newer llama.cpp than any MTP probe ----
:: Gemma 4's draft head and its tool-call grammar were fixed well
:: after draft-mtp first appeared, so the --help probe below would
:: pass on a build that cannot serve it properly. Checked before
:: anything is stopped: a refusal leaves the running server alone.
if not "%V_MIN_BUILD%"=="0" (
    call :check_build
    if errorlevel 1 ( pause & exit /b 1 )
)

:: ---- MTP requires a build with draft-mtp support (b9180+) ----
:: MTP is the family's draft model whatever its kind: V_SPEC_TYPE is
:: how llama.cpp runs it (draft-dflash2 for Muse Glimmer's drafter)
:: and V_DRAFT_NAME what to call it.
set USE_MTP=0
if defined MTP (
    "%BINARY%" --help 2>&1 | findstr /C:"%V_SPEC_TYPE%" >nul
    if not errorlevel 1 (
        set USE_MTP=1
    ) else if "%V_SPEC_TYPE%"=="draft-mtp" (
        echo  [WARN] this llama.cpp build predates MTP support ^(merged b9180^).
        echo         Run: kiln update  for the ~1.5-2x speedup.
    ) else (
        echo  [WARN] this llama.cpp build has no %V_SPEC_TYPE%, so the
        echo         %V_DRAFT_NAME% drafter stays off. Run: kiln update
    )
)

:: ---- sampled drafts, where the build has the flag (b11368+) ----
:: Qwen3.8 27B on CUDA: probabilistic drafts at n-max 4. Without the
:: flag, the family's plain n-max: the deeper one only pays with
:: sampled drafts.
set "SPEC_N=%V_SPEC_N%"
set "SPEC_MODE="
if "%USE_MTP%"=="1" if defined V_SPEC_SAMPLING if defined V_SPEC_SAMPLING_N (
    "%BINARY%" --help 2>&1 | findstr /C:"--spec-draft-sampling" >nul
    if not errorlevel 1 (
        set "SPEC_N=%V_SPEC_SAMPLING_N%"
        set "SPEC_MODE=%V_SPEC_SAMPLING%"
    )
)

:: ---- vision ----
set USE_VISION=0
if defined MMPROJ set USE_VISION=1

:: ---- size to the machine actually present ----
:: Context and thread count used to be hardcoded for an RTX 5090 +
:: 9900X3D. Both are now derived from the GPU and CPU actually
:: found, so this runs unmodified on a 12, 16 or 24 GB card.
::
:: hardware.py is the preferred path: it knows the per-family KV
:: arithmetic (a 9B distill caches half as much per token as the
:: 27B, so reusing one constant would misjudge it by 2x) and it can
:: say whether this machine would have picked something else.
:: Without Python, llama.cpp sizes the window itself (--fit on) and
:: picks its own thread count, as on macOS and Linux.
set "PROBE_MTP="
set "PROBE_MMPROJ="
if "%USE_MTP%"=="1"    set "PROBE_MTP=%MTP%"
if "%USE_VISION%"=="1" set "PROBE_MMPROJ=%MMPROJ%"

set PROBED=0
set VRAM_MIB=0
set CORES=0
set CTX=0
set TIER_LABEL=
set REC_SAME=1
set REC_FAMILY=
set REC_QUANT=
set REC_CTX=0
:: Slots (kiln slots N) and the RAM the waiting conversations may
:: use: the slots block after :sized.
set "SLOTS=1"
set "SLOTS_SET=1"
set "SLOTS_SUGGESTED=1"
set "SESSION_CTX=0"
set "CACHE_RAM="
:: The window an agent needs, in tokens; :optimize says when it gets less.
set "MIN_CTX=0"

call "%~dp0lib_python.bat"
set "HW_KEYS="
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --size-model "%MODEL%" --mtp "%PROBE_MTP%" --mmproj "%PROBE_MMPROJ%"`) do (set "%%A=%%B"& set "HW_KEYS=1")
:: No Python, or hardware.py printed nothing (it failed): llama.cpp
:: sizes the window, where probe_hardware.ps1 used to step in.
if not defined HW_KEYS goto :sized

if "%CORES%"=="0" set CORES=8

if "%PROBED%"=="0" (
    echo  [WARN] could not read GPU memory ^(is nvidia-smi on PATH?^).
    echo         Falling back to %CTX_FALLBACK% context, which assumes a 32 GB card.
    set "CTX=%CTX_FALLBACK%"
)

:: CTX=0 with a successful probe means the fixed costs alone exceed
:: VRAM -- no context window would fit, so starting is pointless.
if "%CTX%"=="0" (
    echo.
    echo  ERROR: these weights do not leave room for any context on a
    echo         %VRAM_MIB% MiB GPU.
    echo.
    if defined REC_QUANT (
        set /a REC_KCTX=!REC_CTX!/1024
        echo    What fits this card:  %REC_FAMILY%  %REC_QUANT%
        echo    at !REC_KCTX!K context. Get it with:
        echo.
        echo        kiln get %REC_FAMILY%
        echo.
        echo    and take the default quant it offers.
    ) else (
        if "%USE_MTP%"=="1" if "%V_SPEC_TYPE%"=="draft-mtp" echo    - the MTP head costs ~3 GB; delete %MTP% to trade
        if "%USE_MTP%"=="1" if not "%V_SPEC_TYPE%"=="draft-mtp" echo    - the %V_DRAFT_NAME% drafter takes VRAM too; delete %MTP% to trade
        if "%USE_MTP%"=="1" echo      speed for context, or
        echo    - use a smaller quant. See the quant tables in docs\models.md.
    )
    echo.
    pause & exit /b 1
)

if %CTX% LSS 16384 (
    echo.
    echo  [WARN] only %CTX% tokens of context fit alongside these weights
    echo         in %VRAM_MIB% MiB. A smaller quant would give you a much
    echo         larger window -- see the quant tables in docs\models.md.
    echo.
)
:sized

call :slot_args

:: ---- tunnel authentication ----
:: The quick-tunnel URL is public. Cursor makes you enter an API
:: key anyway, so requiring one costs nothing and stops strangers
:: who guess the URL from spending your GPU. lib_api_key.bat
:: generates one on first run, locks the file down to this user,
:: and hands back API_KEY.
call "%~dp0lib_api_key.bat"
if errorlevel 1 (
    pause & exit /b 1
)

echo ============================================================
echo  %V_LABEL%
echo ------------------------------------------------------------
echo   weights : %MODEL%
if "%CTX%"=="0" (echo   context : sized by llama.cpp ^(--fit on^)) else (echo   context : %CTX%  ^(sized to %VRAM_MIB% MiB VRAM^))
if %SLOTS% GTR 1 (
    set /a SESSION_K=SESSION_CTX/1024
    if "%SESSION_CTX%"=="0" (echo   slots   : %SLOTS%  ^(one window shared^)) else (echo   slots   : %SLOTS%  ^(one window shared; a client is told !SESSION_K!K^))
)
:: Fewer than were wanted: say why.
if %SLOTS_SET% GTR %SLOTS% (
    if "%PROBED%"=="0" (echo   slots   : %SLOTS% of the %SLOTS_SET% wanted  ^(kiln could not size this window^)) else (echo   slots   : %SLOTS% of the %SLOTS_SET% wanted  ^(this window has room for %SLOTS%^))
)
if defined TIER_LABEL echo   hardware: %TIER_LABEL%
if not "%CORES%"=="0" echo   threads : %CORES%  ^(physical cores^)
:: The draft model's own name, padded to the column: MTP, or DFlash.
set "DRAFT_COL=%V_DRAFT_NAME%        "
set "DRAFT_COL=%DRAFT_COL:~0,8%"
:: Why it is off. A build that cannot run it has been named above.
set "DRAFT_OFF="
if not defined MTP set "DRAFT_OFF=  (no %V_DRAFT_NAME% file in models\)"
if "%NO_MTP%"=="1" set "DRAFT_OFF=  (--no-mtp)"
if not defined V_MTP_FILES set "DRAFT_OFF=  (this model has none)"
if "%USE_MTP%"=="1"    (echo   %DRAFT_COL%: enabled  ^(%MTP%^)) else (echo   %DRAFT_COL%: disabled!DRAFT_OFF!)
if defined V_MTP_FILES if not defined MTP if not "%NO_MTP%"=="1" echo             kiln get %V_ID% downloads it where the GPU has room
if defined SPEC_MODE   echo   drafts  : %SPEC_MODE%, n-max %SPEC_N%
if defined V_EFFORT    echo   effort  : %V_EFFORT%  ^(a request can ask for another^)
if "%USE_VISION%"=="1" (echo   vision  : enabled) else (echo   vision  : disabled)
echo   alias   : %ALIAS%
echo ============================================================

:: What is on disk always wins -- re-picking the weights behind the
:: user's back would be worse than running the wrong ones knowingly.
:: But if this machine would have chosen differently, say so once,
:: with the command that would change it.
if "%REC_SAME%"=="0" if defined REC_QUANT (
    set /a REC_KCTX=!REC_CTX!/1024
    echo.
    echo  [note] for this GPU kiln would pick %REC_FAMILY% %REC_QUANT%
    echo         at !REC_KCTX!K context. To switch:  kiln get %REC_FAMILY%
)
:: KILN_SLOTS. More conversations than the window has room for make
:: llama.cpp stop one and read it again later.
if %SLOTS% GTR %SLOTS_SUGGESTED% if not "%CTX%"=="0" (
    set /a CTX_K=CTX/1024
    echo.
    echo  [note] kiln suggests %SLOTS_SUGGESTED% for a !CTX_K!K window.
)
if "%V_UNCENSORED%"=="1" (
    echo.
    echo  This build has had its refusal behaviour ablated. It answers
    echo  requests the stock model declines and has had no safety
    echo  evaluation. Keep the tunnel's API key to yourself.
)
echo.

:: ---- stop anything already running ----
if defined KILN_SWITCH_LOAD (
    %PY_EXE% "%~dp0..\..\kiln\__main__.py" switch --handoff
    if errorlevel 1 exit /b 3
)
echo Stopping any existing instances...
:: Only the server on this port. Other llama-server.exe processes are
:: not ours. See kiln_server.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_server.ps1" -Port %PORT% -Stop >nul 2>&1
:: Only the tunnel to this port; other cloudflared.exe processes are
:: not ours. See kiln_tunnel.ps1.
if not defined KILN_SWITCH_LOAD set "KILN_SWITCH_KEEP="
if defined KILN_NO_TUNNEL set "KILN_SWITCH_KEEP="
if not defined KILN_SWITCH_KEEP powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_tunnel.ps1" -Port %PORT% -Stop >nul 2>&1
:: Both scripts wait for what they stopped to exit, so the logs can be
:: deleted and the port taken straight away, with no sleep to guess at.

del "%LOG%"    >nul 2>&1
if not defined KILN_SWITCH_KEEP del "%CF_LOG%" >nul 2>&1

:: Measure after the previous server has released its VRAM. With
:: --fit on or no Python, leave sizing entirely to llama.cpp.
set "OPT_KEY="
set "OPT_LIMIT="
set "OPT_RETRIES=0"
if defined PY_EXE if not "%CTX%"=="0" if not defined KILN_NO_OPTIMIZE call :optimize plan

:: ------------------------------------------------------------
::  Flag rationale
:: ------------------------------------------------------------
::  -ngl 99            all 64 layers on GPU
::  -c %CTX%           sized per quant so weights+KV fit in 32 GB
::                     (--fit on without Python: llama.cpp sizes it)
::  -fa auto           Flash Attention where the backend supports it.
::                     'auto' not 'on': gated attention with a 256
::                     head-dim falls back cleanly instead of erroring.
::  -ctk/-ctv q8_0     halves KV vs f16 at negligible quality cost.
::                     NOT q4_0: the 48 recurrent layers accumulate
::                     error along the sequence, so cheap KV precision
::                     hurts more on this architecture than on a
::                     standard transformer.
::  -np 1              ONE server slot, unless `kiln slots N` says
::                     more. With the default (-1 = auto) llama.cpp
::                     opens four, and plain --parallel N splits the
::                     KV cache: each request gets ctx/N. Single-user
::                     Cursor use wants the whole window in one slot.
::  -np N --kv-unified with `kiln slots N`: the slots share the one
::                     window, so a conversation that runs alone
::                     still has all of it.
::  --slot-prompt-similarity 0.5
::                     with more than one slot. A request takes over
::                     a slot that already holds half of its prompt,
::                     and the one idle longest otherwise. llama.cpp's
::                     own is a tenth, which the system prompt a
::                     subagent shares with the conversation that
::                     started it can meet, and the subagent then
::                     takes that conversation's slot.
::  --cache-ram        system RAM for the conversations that are
::                     waiting. llama.cpp's own 8 GiB does not hold a
::                     long conversation and its subagents, and the
::                     one it throws out is read again from its first
::                     token. hardware.py sizes it from system RAM
::                     (cache_ram_mib); without one, llama.cpp's own.
::  -b 4096 -ub 1024   larger prefill batches; the 5090 has bandwidth
::                     and VRAM headroom to spare at these sizes.
::                     A family can pin its own ubatch (Inkling 2 Mini:
::                     256 off NVIDIA), since hardware.py sized its context for it.
::  -t %CORES%         physical cores only, detected at launch (left
::                     to llama.cpp without Python). With
::                     everything on GPU the CPU just feeds batches, so
::                     counting SMT siblings only adds contention.
::  --jinja            proper tool-call parsing for agentic use.
::  --reasoning-format deepseek
::                     puts chain-of-thought in message.reasoning_content
::                     so thinking tokens do not land in code output.
::  --spec-draft-n-max per family: 3 for Qwen3.8, the llama.cpp
::                     default and what the released head was trained
::                     for; 4 for Gemma 4, the setting unsloth
::                     measured; 2 for Qwen4 on NVIDIA, unsloth's
::                     setting for a 5090 and the faster one here.
::  --spec-draft-sampling probabilistic, with n-max 4
::                     Qwen3.8 27B on NVIDIA, where the build has the
::                     flag: sampled drafts made depth 4 pay. Off
::                     NVIDIA and on older builds, plain n-max 3.
::  sampling           each family's published values.
::  --reasoning        set where the template does not think by
::                     default (Gemma 4); Qwen's already does.
::  --reasoning-effort the template's default thinking level, where
::                     kiln picks one (Inkling 2 Mini: medium).
:: ------------------------------------------------------------

:launch
set ARGS=--model "%MODEL%"
set ARGS=%ARGS% --n-gpu-layers 99
if "%CTX%"=="0" set ARGS=%ARGS% --fit on
if not "%CTX%"=="0" set ARGS=%ARGS% --ctx-size %CTX%
set ARGS=%ARGS% --flash-attn auto
set ARGS=%ARGS% --cache-type-k q8_0
set ARGS=%ARGS% --cache-type-v q8_0
set ARGS=%ARGS% %SLOT_ARGS%
set ARGS=%ARGS% --batch-size 4096
set "UBATCH=1024"
if defined V_UBATCH set "UBATCH=%V_UBATCH%"
set ARGS=%ARGS% --ubatch-size %UBATCH%
if not "%CORES%"=="0" set ARGS=%ARGS% --threads %CORES%
set ARGS=%ARGS% --jinja
set ARGS=%ARGS% --reasoning-format deepseek
if not defined V_SAMPLING set "V_SAMPLING=--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0"
set ARGS=%ARGS% %V_SAMPLING%
if defined V_REASONING set ARGS=%ARGS% --reasoning %V_REASONING%
if defined V_EFFORT set ARGS=%ARGS% --reasoning-effort %V_EFFORT%
set ARGS=%ARGS% --port %PORT% --host 0.0.0.0
set ARGS=%ARGS% --alias "%ALIAS%"
set ARGS=%ARGS% --api-key-file "api_key.txt"

if "%USE_MTP%"=="1" (
    set ARGS=!ARGS! --spec-type %V_SPEC_TYPE%
    set ARGS=!ARGS! --spec-draft-model "%MTP%"
    set ARGS=!ARGS! --spec-draft-ngl 99
    set ARGS=!ARGS! --spec-draft-n-max %SPEC_N%
)
if "%USE_MTP%"=="1" if defined SPEC_MODE set ARGS=%ARGS% --spec-draft-sampling %SPEC_MODE%
if "%USE_VISION%"=="1" (
    set ARGS=!ARGS! --mmproj "%MMPROJ%"
)

set ARGS=%ARGS% --log-file "%LOG%"

echo Starting llama-server...
if defined KILN_SWITCH_LOAD (
    start /B "" "%BINARY%" %ARGS% <nul >nul 2>&1
) else (
    start /B "" "%BINARY%" %ARGS%
)

:: ---- wait for readiness, but give up rather than spin forever ----
echo Waiting for model to load (usually under a minute)...
echo.
:: One tick a second, so the server is seen as ready within a second of
:: saying so. TRIES counts those seconds: the limit below is in seconds.
set /a TRIES=0
:wait_loop
call :sleep 1
set /a TRIES+=1
set /a ELAPSED=TRIES
:: Match "listening on http", not "server is listening". b10901 logs
:: "llama_server: listening on http://0.0.0.0:8080" while older builds
:: logged "main: server is listening on http://...". The substring below
:: is common to both; the old one silently stopped matching and every
:: start ran the full 6-minute timeout against an already-ready server.
findstr /C:"listening on http" "%LOG%" >nul 2>&1
if not errorlevel 1 goto ready

:: Detect failure by checking the process is still alive rather than
:: grepping the log for "error" -- llama.cpp emits plenty of benign
:: lines containing that word, and a false positive would abort a
:: perfectly good startup.
:: Only the server on this port counts, so another llama-server.exe
:: running elsewhere cannot hide this one dying. See kiln_server.ps1.
:: The check is a PowerShell, about 0.4 s, so it runs every 5th tick:
:: a server that died is still reported within 5 seconds.
set /a CHECK=TRIES %% 5
if not "%CHECK%"=="0" goto wait_limit
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_server.ps1" -Port %PORT% >nul 2>&1
if errorlevel 1 (
    echo.
    call :clearline
    if defined OPT_LIMIT (
        call :optimize retry
        if defined OPT_CTX goto launch
    )
    echo  ERROR: llama-server exited during startup. Last lines of %LOG%:
    echo ------------------------------------------------------------
    set "KILN_PS_FILE=%CD%\%LOG%"
    powershell -NoProfile -Command "if (Test-Path -LiteralPath $env:KILN_PS_FILE) { Get-Content -LiteralPath $env:KILN_PS_FILE -Tail 30 } else { 'no log written' }"
    echo ------------------------------------------------------------
    echo.
    echo  Common causes:
    echo    - out of VRAM: lower --ctx-size or use a smaller quant
    echo    - MTP head mismatched with the weights: delete the
    echo      --spec-type block to test without speculative decoding
    if not defined KILN_SWITCH_LOAD call :hooks stop
    pause & exit /b 1
)
:wait_limit
if %TRIES% GEQ 360 (
    echo.
    call :clearline
    echo  ERROR: timed out after 6 minutes. Check %LOG%.
    if not defined KILN_SWITCH_LOAD call :hooks stop
    pause & exit /b 1
)
call :progress
goto wait_loop

:ready
call :clearline
if defined OPT_KEY %PY_EXE% "%~dp0..\..\kiln\__main__.py" optimize --remember "%OPT_KEY%" "%MODEL%" %OPT_BUILD% %OPT_LIMIT% %CTX% %SLOTS%
echo  %C_OK%Server ready.%C_0%
:: kiln switch verifies the alias and quant before running the hooks.
if defined KILN_SWITCH_LOAD exit /b 0

:: ---- report what actually got allocated ----
echo.
echo  VRAM in use:
:: Options quoted whole: for/f re-parses the backquoted line and
:: would otherwise split them at their commas.
for /f "usebackq delims=" %%M in (`nvidia-smi "--query-gpu=memory.used,memory.total" "--format=csv,noheader"`) do echo    %%M
echo.

:: The ready hooks before the tunnel: OpenCode and pi start on this
:: model, where kiln has set them up.
set "KILN_STARTED_MODEL=%MODEL%"
set "KILN_STARTED_NO_MTP=%NO_MTP%"
call :hooks ready

:: ---- tunnel ----
:: Why the last start got no tunnel, for kiln tui and kiln status; this
:: start may get one.
del /q ".kiln\tunnel-error" >nul 2>&1
:: The tunnel and the Cursor note below, unless turned off (kiln disable
:: tunnel, kiln disable cursor). Without Python both are on.
set "FEATURE_TUNNEL=1"
set "FEATURE_CURSOR=1"
call "%~dp0lib_python.bat"
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" features --kv`) do (
    if "%%A"=="FEATURE_TUNNEL" set "FEATURE_TUNNEL=%%B"
    if "%%A"=="FEATURE_CURSOR" set "FEATURE_CURSOR=%%B"
)
:: KILN_NO_TUNNEL=1 skips the tunnel: no public URL, though the LAN
:: can still reach the port. The benchmark in kiln tui sets it, so
:: measuring a setup never puts a server on the internet. So does
:: turning the tunnel off.
if defined KILN_NO_TUNNEL (
    echo  Tunnel skipped ^(KILN_NO_TUNNEL^) -- no public URL.
    echo  Base URL: http://localhost:%PORT%/v1   ^(model: %ALIAS%^)
    echo  API key : !API_KEY!
    call :hooks stop
    pause & exit /b 0
)
if "%FEATURE_TUNNEL%"=="0" (
    echo  Tunnel skipped ^(the tunnel is turned off: kiln enable tunnel^) -- no public URL.
    echo  Base URL: http://localhost:%PORT%/v1   ^(model: %ALIAS%^)
    echo  API key : !API_KEY!
    call :hooks stop
    pause & exit /b 0
)
if not exist "%CF_EXE%" (
    echo  cloudflared not found -- serving locally only.
    echo  Base URL: http://localhost:%PORT%/v1   ^(model: %ALIAS%^)
    echo  API key : !API_KEY!
    call :hooks stop
    pause & exit /b 0
)

:: The tunnel leads to localhost. A WSL or Docker container that publishes
:: this port is there in place of llama-server, with no key of kiln's in
:: front, so first ask who answers. 3 is another program; a Python that
:: could not ask stops no tunnel. -B: no __pycache__ in the checkout.
if not defined PY_EXE goto open_tunnel
%PY_EXE% -B -c "import sys; from kiln.core import server as s; u = 'http://127.0.0.1:%PORT%/v1'; i = s.probe(u, s.read_key()) or {}; sys.exit(0 if i.get('alias') == '%ALIAS%' or not s.occupied(u) else 3)" 2>nul
if errorlevel 3 goto tunnel_shadowed
:open_tunnel
echo Starting Cloudflare tunnel...
:: Paths go in through the environment: a ' in the folder name would
:: end the PowerShell string. They are made absolute first, because a
:: relative path resolves against the wrong folder when the checkout's
:: path holds [ ] (PowerShell falls back to its own system folder).
set "KILN_PS_EXE=%CF_EXE%"
set "KILN_PS_OUT=%CD%\cloudflared.log"
set "KILN_PS_ERR=%CD%\%CF_LOG%"
powershell -NoProfile -Command ^
    "Start-Process -FilePath $env:KILN_PS_EXE -ArgumentList 'tunnel','--url','http://localhost:%PORT%' -RedirectStandardOutput $env:KILN_PS_OUT -RedirectStandardError $env:KILN_PS_ERR -WindowStyle Hidden"

echo Waiting for tunnel URL...
set /a TTRIES=0
:tunnel_loop
call :sleep 3
set /a TTRIES+=1
:: Not api.trycloudflare.com: cloudflared names that when it could not
:: reach it to ask for a tunnel.
findstr "https://.*trycloudflare\.com" "%CF_LOG%" 2>nul | findstr /v /c:"https://api.trycloudflare.com" >nul
if not errorlevel 1 goto got_tunnel
:: Cloudflare answers a burst of quick-tunnel requests with HTTP 429, and
:: cloudflared gives up at once: no point waiting out the two minutes.
findstr /c:"status 429" /c:"Tunnelstore request failed" "%CF_LOG%" >nul 2>&1
if not errorlevel 1 goto tunnel_refused
findstr /c:"failed to request quick Tunnel" "%CF_LOG%" >nul 2>&1
if not errorlevel 1 goto tunnel_unreachable
if %TTRIES% GEQ 40 (
    if not exist .kiln mkdir .kiln
    > ".kiln\tunnel-error" echo cloudflared gave no URL in two minutes. See %CF_LOG%.
    echo  WARNING: tunnel did not come up. Local URL still works:
    echo    http://localhost:%PORT%/v1
    rem Not left to come up later, with nobody told its address.
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0kiln_tunnel.ps1" -Port %PORT% -Stop >nul 2>&1
    call :hooks stop
    pause & exit /b 0
)
goto tunnel_loop

:tunnel_shadowed
if not exist .kiln mkdir .kiln
> ".kiln\tunnel-error" echo Another program on this PC answers on port %PORT%, where the tunnel leads. Move it to another port, then run kiln start again.
echo.
echo  WARNING: no tunnel. Another program on this PC, often a WSL or Docker
echo  container, answers on 127.0.0.1:%PORT%, and a tunnel would put that
echo  program on the internet in place of the model. Move it to another
echo  port, then run kiln start again.
call :hooks stop
pause & exit /b 0

:tunnel_refused
if not exist .kiln mkdir .kiln
> ".kiln\tunnel-error" echo Cloudflare refused a new quick tunnel (HTTP 429, too many requests). It is on Cloudflare's side and usually passes within a few minutes.
echo.
echo  WARNING: no tunnel. Cloudflare refused a new quick tunnel ^(HTTP 429,
echo  too many requests^). That is on Cloudflare's side and usually passes
echo  within a few minutes. Tools on this machine ^(OpenCode, pi^) reach the
echo  model at http://localhost:%PORT%/v1. Cursor needs the tunnel: run
echo  kiln start again in a few minutes to try for one.
call :hooks stop
pause & exit /b 0

:tunnel_unreachable
if not exist .kiln mkdir .kiln
> ".kiln\tunnel-error" echo cloudflared could not reach Cloudflare to ask for a tunnel. Check this machine's internet connection.
echo.
echo  WARNING: no tunnel. cloudflared could not reach Cloudflare to ask for
echo  one. Check this machine's internet connection. Tools on this machine
echo  ^(OpenCode, pi^) reach the model at http://localhost:%PORT%/v1. Cursor
echo  needs the tunnel: run kiln start again to try for one.
call :hooks stop
pause & exit /b 0

:got_tunnel
set "KILN_PS_FILE=%CD%\%CF_LOG%"
:: The first address: cloudflared names its own before it takes a request.
:: Later it logs the URL of each request that fails, and whoever sent that
:: chose what the URL says.
set "TUNNEL_URL="
for /f "usebackq delims=" %%U in (`powershell -NoProfile -Command ^
    "(Select-String -LiteralPath $env:KILN_PS_FILE -Pattern 'https://[-a-z0-9.]+\.trycloudflare\.com').Matches.Value | Where-Object { $_ -notlike 'https://api.*' }"`) do if not defined TUNNEL_URL set "TUNNEL_URL=%%U"
:: The ready hooks after the tunnel: Cursor follows it, once kiln cursor
:: has been run here.
if defined TUNNEL_URL call :hooks ready "%TUNNEL_URL%/v1"

echo.
echo ============================================================
echo.
echo   Cursor Base URL:
echo.
echo     !TUNNEL_URL!/v1
echo.
echo   API key (paste into Cursor's OpenAI API Key field):
echo.
:: !API_KEY!, not %API_KEY%: a key of your own may hold an &, which cmd
:: would run.
echo     !API_KEY!
echo.
:: Cursor follows only while the cursor feature is on.
set "CURSOR_FOLLOWS="
if exist ".kiln\cursor.json" if not "%FEATURE_CURSOR%"=="0" set "CURSOR_FOLLOWS=1"
if defined CURSOR_FOLLOWS (
    rem Cursor follows: kiln wrote this URL into it just above, so a
    rem lazy reader must not be told to paste it.
    echo   kiln points Cursor at this URL on every start, so there is
    echo   nothing to paste but the key, and that only once.
) else if "%FEATURE_CURSOR%"=="0" (
    echo   Settings ^> Models ^> Base URL   ^(model name: %ALIAS%^)
    echo.
    echo   NOTE: the URL changes on every restart.
) else (
    echo   Settings ^> Models ^> Base URL   ^(model name: %ALIAS%^)
    echo.
    echo   NOTE: the URL changes on every restart. kiln cursor sets
    echo   Cursor up once and keeps it on each new tunnel.
)
echo.
echo   The URL is public. Requests without the API key are rejected.
echo.
echo ============================================================
echo.
pause >nul
exit /b 0

:: ------------------------------------------------------------
:: :pick <quant-suffix>
:: First match wins, so registry order is preference order.
:pick
if defined MODEL exit /b 0
if defined QUANT if /i not "!QUANT!"=="%~1" exit /b 0
set "CAND=models\%V_PREFIX%-%~1%V_SPLIT%.gguf"
if not exist "%CAND%" exit /b 0
call :has_bytes "%CAND%" && set "MODEL=%CAND%"
if defined MODEL exit /b 0
if not defined EMPTY set "EMPTY=%CAND%"
echo  [WARN] skipping %CAND%: it is empty ^(0 bytes^)
exit /b 0

:: :has_bytes <file>  errorlevel 0 when it is there and not empty. cmd
:: gives a symlink's own size, 0, so one counts as not empty.
:has_bytes
if not exist "%~1" exit /b 1
if not "%~z1"=="0" exit /b 0
set "ATTR=%~a1"
if not "%ATTR:l=%"=="%ATTR%" exit /b 0
exit /b 1

:: ------------------------------------------------------------
:: :autopick_variant
:: With no argument, run whichever family is actually on disk,
:: best first. The 27B builds outrank the distills, and the stock
:: 27B outranks the abliterated one, so a machine holding several
:: starts the one you would have picked by hand.
:autopick_variant
:: hardware.py knows every family's order; the checks below are the
:: no-Python fallback.
set "WANT="
call "%~dp0lib_python.bat"
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --pick-on-disk 2^>nul`) do if "%%A"=="VARIANT" set "WANT=%%B"
if defined WANT exit /b 0
set "WANT=base"
if exist "models\Qwen3.8-27B-*.gguf" exit /b 0
set "WANT=ablit"
if exist "models\Huihui-Qwen3.8-27B-abliterated-*.gguf" exit /b 0
set "WANT=9b"
if exist "models\Qwen3.8-9B-*.gguf" exit /b 0
set "WANT=4b"
if exist "models\Qwen3.8-4B-*.gguf" exit /b 0
:: Nothing at all: fall back to base so the error message that
:: follows names a real variant to go and download.
set "WANT=base"
exit /b 0

:: ------------------------------------------------------------
:: :optimize plan|retry   A retry is only for a server that exited
:: before readiness with an allocation error in this attempt's log.
:optimize
set "OPT_CTX="
if "%1"=="plan" set OPT_ARGS=--plan "%MODEL%" "%PROBE_MTP%" "%PROBE_MMPROJ%" %CTX% %SLOTS%
if "%1"=="retry" set OPT_ARGS=--retry "%LOG%" %CTX% %SLOTS% %OPT_RETRIES%
for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" optimize %OPT_ARGS%`) do (
    for %%K in (OPT_KEY OPT_LIMIT OPT_BUILD OPT_CTX OPT_SLOTS OPT_SESSION OPT_SUGGESTED) do if "%%A"=="%%K" set "%%K=%%B"
)
if not defined OPT_CTX exit /b 0
if %OPT_CTX% GEQ %CTX% exit /b 0
if "%1"=="retry" (
    set /a OPT_RETRIES+=1
    del "%LOG%" >nul 2>&1
    echo  Out of memory. Retrying with %OPT_CTX% tokens and %OPT_SLOTS% slot^(s^).
) else if %OPT_CTX% LSS %OPT_LIMIT% (
    echo  Using a previously working window of %OPT_CTX% tokens and %OPT_SLOTS% slot^(s^).
) else (
    echo  VRAM in use. Adjusting to %OPT_CTX% tokens and %OPT_SLOTS% slot^(s^).
)
:: An agent's first prompt may not fit in less.
if %OPT_CTX% LSS %MIN_CTX% if "%USE_MTP%"=="1" echo  That is a small window for an agent. Close other GPU apps, or try kiln start --no-mtp.
if %OPT_CTX% LSS %MIN_CTX% if not "%USE_MTP%"=="1" echo  That is a small window for an agent. Close other GPU apps.
set "CTX=%OPT_CTX%"
set "SESSION_CTX=%OPT_SESSION%"
set "SLOTS_SUGGESTED=%OPT_SUGGESTED%"
if "%SLOTS%"=="%OPT_SLOTS%" exit /b 0
set "SLOTS=%OPT_SLOTS%"
call :slot_args
exit /b 0

:slot_args
:: ---- slots, and the RAM the waiting conversations may use ----
:: One slot unless `kiln slots N` says more. With more, --kv-unified
:: has them share the one window --ctx-size opened, where plain
:: --parallel N would cut it into N parts. A build without the flag
:: starts with one slot and says so. The flags are with the flag
:: rationale below; what was measured is in docs\NOTES.md ("Slots and
:: the RAM cache").
::
:: SLOTS is what this start opens: as many as are wanted (SLOTS_SET:
:: kiln slots, or two while the judge is on) and the window has room
:: for (SLOTS_SUGGESTED), which kiln\core\hardware.py works out
:: (slots_open). KILN_SLOTS=N opens N whatever the window.
set "SLOT_ARGS=--parallel 1"
if %SLOTS% GTR 1 (
    "%BINARY%" --help 2>&1 | findstr /C:"--kv-unified" >nul
    if not errorlevel 1 (
        set "SLOT_ARGS=--parallel %SLOTS% --kv-unified --slot-prompt-similarity 0.5"
    ) else (
        echo  [WARN] this llama.cpp cannot share one window between slots
        echo         ^(no --kv-unified^), so the server starts with one.
        echo         Run: kiln update
        set "SLOTS=1"
        set "SLOTS_SET=1"
    )
)
if defined CACHE_RAM (
    "%BINARY%" --help 2>&1 | findstr /C:"--cache-ram" >nul
    if not errorlevel 1 set "SLOT_ARGS=!SLOT_ARGS! --cache-ram %CACHE_RAM%"
)
:: ---- end slot arguments ----
exit /b 0

:: ------------------------------------------------------------
:: :check_build -- errorlevel 1 when llama.cpp is older than the
:: family needs. A build it cannot read gets a warning, not a
:: refusal: the server will say so itself if it really is too old.
:check_build
set "BUILD=0"
call "%~dp0lib_python.bat"
if defined PY_EXE for /f "usebackq tokens=1,* delims==" %%A in (`%PY_EXE% "%~dp0..\..\kiln\__main__.py" hardware --build "%BINARY%" 2^>nul`) do set "%%A=%%B"
if "%BUILD%"=="0" (
    echo  [WARN] could not read the llama.cpp build. %V_LABEL% needs
    echo         b%V_MIN_BUILD% or newer.
    exit /b 0
)
if %BUILD% LSS %V_MIN_BUILD% (
    echo.
    echo  ERROR: %V_LABEL% needs llama.cpp b%V_MIN_BUILD% or newer.
    echo         This is b%BUILD%. Run: kiln update
    echo.
    exit /b 1
)
exit /b 0

:: ------------------------------------------------------------
:: :hooks ready|stop [URL]  The hooks of every feature that is on
:: (kiln\core\features.py), in their declared order:
::   ready      the server answers: OpenCode and pi start on this model,
::              where kiln has set them up (KILN_NO_CLIENTS=1 skips them)
::   ready URL  the tunnel is up: Cursor follows it, once kiln cursor
::              has been run in this checkout
::   stop       no public URL: Cursor's own settings back
:: Never fatal: the server is up whatever the clients make of it.
:hooks
call "%~dp0lib_python.bat"
if defined PY_EXE %PY_EXE% "%~dp0..\..\kiln\__main__.py" hooks %*
exit /b 0

:: ------------------------------------------------------------
:: Progress readout, so the load wait is not a silent one.
:: Redraws a single line in place where the
:: terminal does ANSI, and degrades to a row of dots where it
:: does not, so nothing here depends on escape codes working.
:: A dot every 5th tick, so a long wait is not a screenful of them.
::
:: The stage comes from markers llama.cpp writes in a fixed
:: order, tested last-wins: the furthest marker present is the
:: current phase. Cheaper and steadier than parsing the tail of a
:: file another process is appending to.
::
:: At the default verbosity current builds write few of them:
:: "loading model", "loading draft model" for the MTP head, a
:: load_hparams warning as a Qwen vision projector loads (other
:: projectors print none, so that stage is skipped), and n_slots
:: once the model is in. Older builds also wrote the loader's own
:: lines, which keep their stages in between. Not "srv    load_model:":
:: the server prints that first of all, so it matched from the start.
:progress
if not defined ESC (
    set /a DOT=TRIES %% 5
    if !DOT!==0 <nul set /p "=."
    exit /b 0
)
set "STAGE=starting up"
findstr /C:"load_model: loading model" "%LOG%" >nul 2>&1 && set "STAGE=loading the model"
findstr /C:"llama_model_loader:" "%LOG%" >nul 2>&1 && set "STAGE=reading model metadata"
findstr /C:"load_tensors:"       "%LOG%" >nul 2>&1 && set "STAGE=loading tensors onto the GPU"
findstr /C:"llama_context:"      "%LOG%" >nul 2>&1 && set "STAGE=allocating the KV cache"
findstr /C:"loading draft model" "%LOG%" >nul 2>&1 && set "STAGE=loading the MTP draft head"
:: A draft model that is no MTP head (Muse Glimmer's DFlash drafter).
if defined V_DRAFT_NAME if not "%V_DRAFT_NAME%"=="MTP" findstr /C:"loading draft model" "%LOG%" >nul 2>&1 && set "STAGE=loading the %V_DRAFT_NAME% drafter"
findstr /C:"load_hparams:"       "%LOG%" >nul 2>&1 && set "STAGE=loading the vision projector"
findstr /C:"n_slots"             "%LOG%" >nul 2>&1 && set "STAGE=starting the server"

set /a SP=TRIES %% 4
if !SP!==0 set "CH=|"
if !SP!==1 set "CH=/"
if !SP!==2 set "CH=-"
if !SP!==3 set "CH=\"

<nul set /p "=%C_CLR%%C_HOME%  %C_AC%!CH!%C_0%  !STAGE!  %C_MU%!ELAPSED!s elapsed%C_0%"
exit /b 0

:clearline
if defined ESC <nul set /p "=%C_CLR%%C_HOME%"
if not defined ESC echo.
exit /b 0

:: ------------------------------------------------------------
:: :sleep <seconds>
:: timeout /t refuses to run at all when stdin is redirected --
:: "ERROR: Input redirection is not supported, exiting the process
:: immediately" -- which is exactly the case when this script is
:: driven from another script, from CI, or through a pipe. It then
:: returns instantly and the wait loop spins. ping has no console
:: requirement, so it covers that case.
:sleep
timeout /t %~1 /nobreak >nul 2>nul && exit /b 0
set /a PN=%~1+1
ping -n !PN! 127.0.0.1 >nul 2>nul
exit /b 0
