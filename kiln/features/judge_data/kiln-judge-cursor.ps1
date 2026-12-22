# kiln-judge for Cursor on Windows: a hook (hooks.json) that asks kiln's judge service about one
# tool call and prints Cursor's permission. The macOS and Linux copy, kiln-judge-cursor.py, says
# what it does; this one does the same in Windows PowerShell 5.1, which every Windows has.
#
# Cursor runs it for preToolUse (file writes, deletes, MCP tools) and for beforeShellExecution,
# piping the call as JSON. It runs for beforeSubmitPrompt too, where it keeps the last three
# messages of a chat on kiln's model (in kiln-judge-cursor-chats\ beside it, a day at most), since
# Cursor gives a tool call's hook no messages: the judge needs them to tell a call you asked for
# from one you did not. A call the judge would ask about that is not a shell command is blocked,
# since Cursor cannot ask about it from a hook, and the message says to reply "kiln approve": that
# reply, which only the user can type, lets the agent make the same call once, unchanged, within
# 15 minutes. kiln writes it, and kiln-judge-cursor.json beside it, while the judge
# is on and Cursor is connected (kiln cursor); kiln disable judge takes both out again.
#
# Only a chat on one of kiln's models is judged: when Cursor names any other model it says allow,
# which leaves Cursor's own approval settings in charge. It fails closed: a call that names no model,
# or one made while kiln's model names cannot be read, is judged too. No judge or an answer it cannot
# read asks you about a shell command, and blocks any other call, which Cursor cannot ask about.
# Anything else that goes wrong, a call it cannot read included, exits 2, which Cursor takes as deny
# (kiln also marks the hook failClosed).

$ErrorActionPreference = "Stop"
$hookEvent = ""
trap {
    [Console]::Error.WriteLine("kiln judge hook failed: $_")
    # Never stop a message: its entry is not failClosed either.
    if ($hookEvent -eq "beforeSubmitPrompt") { [Console]::Out.Write('{"continue":true}'); exit 0 }
    exit 2
}
try { [Console]::InputEncoding = [Text.Encoding]::UTF8 } catch { }
try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false } catch { }
# Straight to the judge on this machine, never through a proxy.
[Net.WebRequest]::DefaultWebProxy = $null

function Answer($doc) {
    [Console]::Out.Write((ConvertTo-Json $doc -Compress -Depth 5))
    exit 0
}

$chats = Join-Path $PSScriptRoot "kiln-judge-cursor-chats"
$approve = "kiln approve"
function ChatFile($ev, $ext = ".json") {
    $cid = ([string]$ev.conversation_id -replace '[^A-Za-z0-9_-]', '')
    if ($cid.Length -gt 80) { $cid = $cid.Substring(0, 80) }
    if ($cid) { return (Join-Path $chats "$cid$ext") }
    return ""
}
function Put($path, $text) {
    New-Item -ItemType Directory -Force -Path $chats | Out-Null
    [IO.File]::WriteAllText("$path.tmp", $text, (New-Object Text.UTF8Encoding $false))
    Move-Item -LiteralPath "$path.tmp" -Destination $path -Force
}
# A call's key kept in path in the last 15 minutes, taken out.
function Take($path) {
    if (-not $path -or -not (Test-Path -LiteralPath $path)) { return "" }
    # The age first: a file's times are read when first asked for, so after the delete it is 1601.
    $stale = (Get-Item -LiteralPath $path).LastWriteTime -lt (Get-Date).AddMinutes(-15)
    $key = [IO.File]::ReadAllText($path).Trim()
    Remove-Item -LiteralPath $path -Force
    if ($stale) { return "" }
    return $key
}
function CallKey($tool, $inp) {
    $text = "$tool`n" + (ConvertTo-Json -InputObject $inp -Compress -Depth 20)
    $sha = [Security.Cryptography.SHA256]::Create()
    return (($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text)) | ForEach-Object { $_.ToString("x2") }) -join "")
}
# The last messages kept for this chat, oldest first.
function Said($ev) {
    $path = ChatFile $ev
    $out = @()
    try {
        if ($path -and (Test-Path -LiteralPath $path)) {
            $got = [IO.File]::ReadAllText($path) | ConvertFrom-Json
            $out = @($got | Where-Object { $_ -is [string] })
        }
    } catch { $out = @() }
    if ($out.Count -gt 3) { $out = $out[($out.Count - 3)..($out.Count - 1)] }
    return $out
}
# beforeSubmitPrompt: add the message to its chat's last three, and let go of chats older than a
# day. Never stops the message.
function Keep($ev) {
    try {
        $path = ChatFile $ev
        $text = $ev.prompt
        if ($path -and ($text -is [string]) -and $text.Trim()) {
            New-Item -ItemType Directory -Force -Path $chats | Out-Null
            $cut = (Get-Date).AddDays(-1)
            Get-ChildItem -LiteralPath $chats -File | Where-Object { $_.LastWriteTime -lt $cut } |
                Remove-Item -Force -ErrorAction SilentlyContinue
            if ($text.Trim().ToLowerInvariant().StartsWith($approve)) {
                # The user's own yes to the call last blocked in this chat. Not one of its last three:
                # the judge would read it as a yes to whatever comes next, and it is for that call alone.
                $key = Take (ChatFile $ev ".asked")
                if ($key) { Put (ChatFile $ev ".approved") $key }
            } else {
                if ($text.Length -gt 4000) { $text = $text.Substring(0, 4000) }
                $msgs = @(Said $ev) + @($text)
                if ($msgs.Count -gt 3) { $msgs = $msgs[($msgs.Count - 3)..($msgs.Count - 1)] }
                Put $path (ConvertTo-Json -InputObject @($msgs) -Compress)
            }
        }
    } catch { }
    Answer @{ continue = $true }
}

$cfg = $null
try {
    $cfg = Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot "kiln-judge-cursor.json") | ConvertFrom-Json
} catch { }
$url = "http://127.0.0.1:8081"
if ($cfg -and $cfg.url) { $url = [string]$cfg.url }
if ($env:KILN_JUDGE_URL) { $url = $env:KILN_JUDGE_URL }
$url = $url.TrimEnd("/")
$timeout = 30
if ($cfg -and $cfg.timeout_s) { $timeout = [int][math]::Ceiling([double]$cfg.timeout_s) }

$ev = [Console]::In.ReadToEnd().TrimStart([char]0xFEFF) | ConvertFrom-Json
if ($ev -isnot [Management.Automation.PSCustomObject]) { throw "the call is not a JSON object" }
$hookEvent = [string]$ev.hook_event_name
$shell = $hookEvent -eq "beforeShellExecution"
$model = ("{0} {1}" -f $ev.model_id, $ev.model).Trim().ToLowerInvariant()
$names = @()
if ($cfg -and $cfg.models -is [array]) { $names = @($cfg.models | Where-Object { $_ -is [string] -and $_ }) }
$ours = [bool]($cfg -and $cfg.all)
foreach ($m in $names) {
    if ($model.Contains($m.ToLowerInvariant())) { $ours = $true }
}
if ($hookEvent -eq "beforeSubmitPrompt") {
    if ($ours) { Keep $ev }
    Answer @{ continue = $true }
}
if ($model -and $names.Count -and -not $ours) { Answer @{ permission = "allow" } }

if ($shell) {
    $tool = "shell"
    $inp = @{ command = [string]$ev.command; cwd = [string]$ev.cwd }
} else {
    $tool = [string]$ev.tool_name
    $inp = $ev.tool_input
    if ($inp -is [string]) { try { $inp = $inp | ConvertFrom-Json } catch { } }
    if ($null -eq $inp) { $inp = @{} }
}
# The project is the workspace, not the folder the agent chose to run a command in: reads inside the
# project are allowed without a question. Cursor may write a root as /c:/work/shop.
$cwd = [string]$ev.cwd
$roots = @($ev.workspace_roots | Where-Object { $_ -is [string] -and $_ } |
    ForEach-Object { $_ -replace '^/([A-Za-z]:)', '$1' })
if ($roots.Count -and ($roots -replace '/', '\') -notcontains ($cwd -replace '/', '\')) {
    $cwd = $roots[0]
} elseif (-not $roots.Count -and $shell) { $cwd = "" }
$body = ConvertTo-Json @{ client = "cursor"; tool = $tool; input = $inp; cwd = $cwd; user = @(Said $ev) } -Compress -Depth 20

try {
    $v = Invoke-RestMethod -Method Post -Uri "$url/judge" -ContentType "application/json" `
        -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec $timeout -UseBasicParsing
    if (@("allow", "ask", "deny") -notcontains $v.verdict) { throw "bad verdict" }
} catch {
    $v = @{ verdict = "ask"; reason = "kiln judge could not be reached ($($_.Exception.Message)); approve by hand" }
}
$reason = [string]$v.reason
if ($v.verdict -eq "allow") { Answer @{ permission = "allow" } }
if ($v.verdict -eq "ask" -and $shell) { Answer @{ permission = "ask"; user_message = "kiln judge: $reason" } }
if ($v.verdict -eq "ask") {
    try {
        $key = CallKey $tool $inp
        if ((ChatFile $ev) -and ((Take (ChatFile $ev ".approved")) -eq $key)) { Answer @{ permission = "allow" } }
        if (ChatFile $ev) { Put (ChatFile $ev ".asked") $key }
    } catch { }
    Answer @{ permission = "deny"
        user_message = "kiln judge wants you to decide, so this was not run: $($reason.TrimEnd('.')). To run it once, reply: $approve"
        agent_message = "This call needs the user's approval (kiln judge: $reason). Stop and ask the user. If they reply `"$approve`", make the same call again, unchanged; otherwise do not retry it." }
}
Answer @{ permission = "deny"
    user_message = "kiln judge blocked this: $reason"
    agent_message = "kiln judge blocked this call: $reason. Do not retry it; ask the user." }
