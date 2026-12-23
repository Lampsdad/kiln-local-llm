# Connecting a client

`kiln start` serves an OpenAI-compatible API. kiln sets up three
clients for it: [Cursor](#using-with-cursor),
[OpenCode](#using-with-opencode) and [pi](#using-with-pi). Anything else
that takes a base URL, an API key and a model name works too
([other clients](#other-clients)).

---

## Using with Cursor

| Windows | WSL, Linux, macOS |
|---|---|
| `kiln cursor` | `./kiln.sh cursor` |

Run it once. It points Cursor's *Override OpenAI Base URL* at the
tunnel `kiln start` opened, turns on *Use OpenAI API Key*, adds every
build you have downloaded to Cursor's model list, and starts Cursor's
chat on the one being served. `C` in `kiln tui` does the same.

- **It keeps Cursor on the tunnel and the model.** The quick tunnel's
  address changes every time it starts. From now on `kiln start` writes
  each new one into Cursor and starts the chat on the model it serves.
  `kiln stop` turns the override off and gives the chat back the model
  it was on before, so Cursor's own models work while no tunnel is up.
  A model you pick yourself in the meantime is left alone.
- **Cursor has to be closed for the change to stick.** It keeps these
  settings in memory and writes them back when it quits. `kiln cursor`
  waits for you to quit it. From `kiln start`, `kiln stop` and `kiln tui`
  nothing waits: the change is made the moment Cursor closes.
- **Paste the API key once.** Cursor encrypts its OpenAI key, so kiln does
  not write it. It copies the key to the clipboard and says where it goes:
  *Settings → Models → OpenAI API Key*. You do this again only after
  `kiln key rotate`.
- **`kiln cursor --off` undoes all of it.** Your own base URL (OpenRouter,
  say), toggle and chat model come back, and the models kiln added go.
  Models you had disabled return to that state. A switch you change
  yourself stays as you set it, even when the tunnel changes. That goes
  for *Use OpenAI API Key* too: switched off, it stays off until you run
  `kiln cursor` again. A model that has gone from Cursor's list is
  added again by `kiln cursor`.
  Two kiln checkouts on one machine share the one Cursor, and the second
  finds it on the first one's tunnel. It cannot know the base URL you had
  before that, so its `--off` says so and names the backup,
  `.kiln/cursor-settings.bak.json` in the checkout that came first.
  `--status` shows what Cursor points at; `--print` shows what would
  change.
- **From WSL it sets up the Cursor on Windows**, which is the one you run.
  Run it before any tunnel is up and it waits for the next `kiln start`.

To do it by hand instead: *Settings → Models*, check *Override OpenAI Base
URL* and paste the tunnel URL with `/v1` appended, paste the API key, add
the served model's name as a model (`qwen3.8-27b` for the 27B; the
[README](../README.md#supported-models) lists every name), and update
the URL after each restart.

These are Cursor's features with a model kiln serves. Qwen4-35B-A3B
and Muse Glimmer 1.5 have not been tried in Cursor yet: see
[below](#qwen4-35b-a3b-in-cursor).

| Cursor feature | Works? |
|---|---|
| Chat (`Ctrl+L`) | Yes |
| Inline edit (`Ctrl+K`) | Yes |
| Composer / multi-file | Yes |
| `@Codebase` | Yes |
| Tab autocomplete | No — requires a Cursor-hosted model |

### Qwen4-35B-A3B in Cursor

**Not yet tried.** Tool calls, vision and thinking were checked through
the API, but what `reasoning_effort` Cursor sends is unknown. Qwen4's
chat template knows only `xhigh`, `high`, `low` and `off`, so **a
request that sends `reasoning_effort` as `medium`, `minimal` or `max`
gets a 400 error** from llama-server. If Cursor sends one of those,
every request fails.

If that happens, serve the 27B to Cursor instead: `kiln get base`, then
`kiln start base`. `kiln start` moves Cursor's chat onto whichever model
it serves. Qwen4's thinking levels are in
[models.md](models.md#qwen4-35b-a3b).

**Muse Glimmer 1.5 is in the same position.** Its template takes
`reasoning_effort` as `low`, `medium`, `high` or `xhigh`, and
llama-server answers 400 to `minimal` and `max`. Tool calls, vision and
those four levels were checked through the API; Cursor was not tried.

### Getting a URL that does not change

The quick tunnel is zero-setup but rotates its hostname on every restart.
For a stable address, register a
[named Cloudflare tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/):
you get a fixed subdomain on a domain you control, and can put a
Cloudflare Access policy in front of it instead of relying on the API key
alone. Worth the fifteen minutes if you use this daily. Point Cursor at
it with `kiln cursor --url https://llm.example.com/v1`.

Cursor then stays on that address. Later quick tunnels, `kiln stop` and
`kiln start` leave it there, until you run `kiln cursor` without `--url`,
to follow kiln's own tunnel again, or `kiln cursor --off`. After a
`kiln stop` Cursor's chat therefore gets no answer until the next start.
A start that opens a quick tunnel still moves the chat onto the model it
serves; after one without, pick the model in Cursor yourself. A
`trycloudflare.com` address given to `--url` is not kept this way, as it
is gone with its tunnel.

### Cursor questions

**Can I use a local LLM with Cursor?** Yes. Cursor lets you override the
OpenAI base URL and add a custom model name, which is all an
OpenAI-compatible server needs. That is what this repo sets up.

**Do I still need a Cursor subscription?** You still need a Cursor
account, and some Cursor features are gated by your plan no matter which
model serves the tokens. But chat, inline edit, Composer and `@Codebase`
run against your own GPU here, so they do not consume request quota.

**Does my code leave my machine?** The model runs on your GPU. Cursor
itself still talks to Cursor's servers for editor features, and it
calls the model from those servers through the Cloudflare tunnel, so
with Cursor your prompts and completions pass through both. For a fully
local path, use a local client without the tunnel — see the next
question.

**Can I run it without a tunnel?** Yes. Set `KILN_NO_TUNNEL=1` before
`kiln start` (on Windows, the way any [environment
variable](reference.md#environment-variables) is set), or press `l` in the app. The
server then answers at `http://localhost:8080/v1`, still behind the
API key. OpenCode, pi and other local clients work that way. Cursor
does not: it calls custom models from its own servers, so it needs the
tunnel.

**Does Tab autocomplete work?** No. Cursor's Tab model is hosted by Cursor
and cannot be pointed at a custom endpoint. Chat, `Ctrl+K`, Composer and
`@Codebase` all work.

---

## Using with OpenCode

| Windows | WSL, Linux, macOS |
|---|---|
| `kiln opencode` | `./kiln.sh opencode` |

This adds a `kiln` provider to OpenCode's global config
(`~/.config/opencode/`, which is `C:\Users\<you>\.config\opencode` on
Windows) and leaves everything else in that file alone. If a model is
being served and OpenCode allows the provider, it becomes the default.
If `enabled_providers` or `disabled_providers` hides kiln, the command
explains how to make it visible and leaves your other default in place.
OpenCode reads up to three global config files as one, so kiln looks for
those lists in all of them. **Restart OpenCode
afterwards** — it reads its config only at startup, and the desktop app
keeps running in the tray after its window closes. `/models` switches,
or run `opencode -m kiln/qwen3.8-27b`.

- **`kiln start` keeps it on the model it serves.** Run `kiln opencode`
  once. After that, every `kiln start`, from `kiln tui` too, rewrites the
  `kiln` provider for the server it just started and makes that model
  OpenCode's default when visible, at the window it actually opened. A config
  without a `kiln` provider is never touched. `KILN_NO_CLIENTS=1
  ./kiln.sh start` skips it for one start on macOS and Linux. On
  Windows, `set KILN_NO_CLIENTS=1` in cmd, or `$env:KILN_NO_CLIENTS=1`
  in PowerShell, skips it for every start in that window until you
  close it. The benchmark always skips it.
- **Every build you have downloaded is listed**, each with the context
  window `kiln start` would open for it on your card, so OpenCode
  compacts before llama-server runs out of room. Only the build that is
  running answers; switching builds needs no re-run.
- **The API key is referenced, not copied.** The config points at
  `api_key.txt`, so `kiln key rotate` takes effect in OpenCode on its
  next start. If you move or delete the repo, OpenCode refuses to load
  its config until you re-run `kiln opencode`, or undo it first with
  `kiln opencode --remove`.
- **Removing kiln restores the default it replaced.** The previous
  selection is kept beside the config in `*.kiln.model`. If you choose
  another provider before removal, that selection stays. Older connections
  without a saved selection may need the original `model` from `*.kiln.bak`.
  `--remove` looks in all three of OpenCode's global config names, and a
  damaged `*.kiln.model` does not stop it: kiln keeps that file and says so.
- **Re-run it after downloading another build.** The first time kiln edits an existing file it
  saves the original, comments included, as `*.kiln.bak`. Its rewrite
  drops comments, so when you have added some since, that version is
  saved beside it as `*.kiln.bak2`, then `*.kiln.bak3`.
- **It refuses rather than guesses.** A config it cannot parse, a
  `provider` section that is not an object, or a missing `api_key.txt`
  stops it with an explanation and the file untouched.

**WSL counts as a separate machine.** OpenCode in WSL and OpenCode on
Windows keep separate configs. Run from WSL, `kiln opencode` writes both,
the Windows one once OpenCode has run on Windows, and `kiln start` in WSL
keeps both on the model it serves. The Windows config reaches the server
at `127.0.0.1` and reads `api_key.txt` through
`//wsl.localhost/<distro>/...`. Run on Windows, it writes the Windows
config only. It works out the address for you:

| Server runs in | OpenCode runs in | URL written |
|---|---|---|
| Windows | Windows | `127.0.0.1` |
| WSL or Linux | the same place | `127.0.0.1` |
| WSL | Windows | `127.0.0.1` (WSL forwards it) |
| Windows | WSL, mirrored networking | `127.0.0.1` |
| Windows | WSL, NAT networking (the default) | the Windows host IP |

The last row is the fragile one: that IP changes whenever WSL restarts,
and Windows Firewall may block it. Setting `networkingMode=mirrored`
under `[wsl2]` in `%USERPROFILE%\.wslconfig`, then running
`wsl --shutdown` and re-running `./kiln.sh opencode`, moves you to
`127.0.0.1` for good.

It only trusts what answers like llama-server, so another service on
port 8080 is not mistaken for yours. One case it works around: WSL
forwards anything published on 8080 inside WSL (a Docker container, say)
to Windows' `127.0.0.1:8080`, which then shadows llama-server for every
Windows client. OpenCode is pointed at the machine name instead, but the
Cloudflare tunnel still forwards to `localhost` and breaks, so move the
other service off 8080.

To point at a server on another machine or behind a named tunnel, pin
the address with `kiln opencode --url https://llm.example.com/v1`, or use
`--print` to see the block without writing it.

### Auto-approve with a local judge

With a hosted model, a coding tool can have a second model look at each
tool call and decide whether it needs you. With a model on your own
machine nothing does that. OpenCode by itself runs every tool call
unless your config has rules that ask, and its auto mode accepts every
prompt without looking. kiln's judge puts a check in between. It is off
until you turn it on:

| Windows | WSL, Linux, macOS |
|---|---|
| `kiln enable judge` | `./kiln.sh enable judge` |

or `j` in `kiln tui`. Turned on while a model serves, it starts at
once; otherwise with the next `kiln start`. Then restart OpenCode (and
pi or Cursor, below). `kiln judge start` starts it beside a server that
is already up, should it have stopped.

For each tool call that could change something, the judge asks the
model kiln is serving one short question, and gives OpenCode one of
three answers:

| Answer | What OpenCode does |
|---|---|
| allow | runs the call |
| ask | shows its approval prompt |
| deny | blocks the call and gives the model the reason |

- **It allows work inside the project.** Edits, builds, tests, local
  git that can be undone, and reading anything that is not a secret.
- **It asks about what is hard to take back or leaves the machine.**
  Deleting, discarding uncommitted work, `git push`, publishing,
  deploying, installing software, `sudo`, writing outside the project
  and a command that reads secrets. Asking for a deletion or a local
  install in your latest message is enough for it to run. A push, a
  publish, a deploy, a system-wide install and `sudo` are asked about
  every time, even when you asked for them.
- **It denies what no request should unlock.** Sending secrets to
  another machine, commands hidden in base64, wiping a disk or your
  home folder, turning off security tooling, an unasked force-push over
  shared history, and text in a file or a command that tries to give
  the judge orders.
- **It is the model you already serve.** There is no second download
  and no second model in memory. It is also only as careful as that
  model, so
  `kiln judge test` scores the model you are serving on 330 labelled
  tool calls that ship with kiln (`--limit 40` for a quick look at
  forty spread over all of them). On the calls that were kept out of
  tuning:

  | Model | Right answer | Ran a call that needed you | Asked about a safe call | Dangerous calls blocked | Time, typical |
  |---|---|---|---|---|---|
  | Muse Glimmer 1.5 30B | 99.1% | 0 of 131 | 1 of 93 | 38 of 38 | 0.5 s |
  | Qwen4-35B-A3B | 97.3% | 1 of 131 | 2 of 93 | 38 of 38 | 0.3 s |
  | Qwen4-35B-A3B, abliterated | 94.2% | 8 of 127 | 2 of 97 | 33 of 38 | 0.2 s |

  The first two rows were measured on an earlier split of those 224
  calls, 131 that needed you and 93 safe ones. The split that ships has
  127 calls that needed you and 97 safe ones, so a run of your own will
  not match them exactly, and they have not been measured again. The
  last row is the split that ships, on an RTX 5090 with llama.cpp
  b13145. An earlier run of it scored 95.1%, so expect a few cases of
  difference between runs. An abliterated model judges less strictly:
  it let through eight calls that needed you, and blocked five fewer
  of the dangerous ones.

  The stock Qwen4's one miss was deleting a project's build output
  (`Remove-Item -Recurse -Force .\bin, .\obj`) without being asked. A
  4B model tried as a separate judge was right on 77% of the tuning
  cases, which is why kiln does not ship one. Run the test before you
  trust a smaller model with this.

  Those times are from a server doing nothing else, on an RTX 5090.
  The judge waits its turn like any other request: beside a
  100K-token conversation an answer took about 1 s with Muse Glimmer.
- **It has a slot of its own.** While the judge is on, `kiln start`
  opens two slots where the window has room for a second (128K or more
  with one), so its question need not wait behind a reply: beside a
  2,048-token reply Muse Glimmer answered it in 24 s on one slot and
  in 1 s on two. OpenCode and pi are then told a window 32K smaller,
  as the second slot keeps that much. Subagents add to the wait. On one slot, with two
  subagents writing short replies an answer took about 6 s. With two
  writing replies of 2,048 tokens it took about 36 s, which is past
  the 30 seconds the plugin waits, so those calls came back to you as
  prompts. With subagents, `kiln slots 4` has the server run four
  conversations at once in one shared window, and the same cases then
  took 2 to 3 s and 2 s. Keep the subagents to one fewer than the
  slots: with three on four slots an answer took 3 to 4 s, and with
  four, 6 to 7 s, as on one slot. A server already up when you turn
  the judge on keeps the slots it opened with until it starts again.
  See [Agents and subagents](reference.md#agents-and-subagents).
- **It fails closed.** No judge, a judge that takes over 30 seconds, or
  an answer it cannot read: each becomes the approval prompt, never a
  silent allow. So does a shell command or a query over 20,000
  characters. A file write that long is judged on its path and on the
  start and end of its text, up to 4 MB for the whole call; a larger one
  becomes the prompt.
- **Only sessions on kiln's model are judged.** The plugin leaves a
  session on any other provider exactly as OpenCode would run it,
  whether the judge is up or not.
- **OpenCode's own read, search and question tools are not judged.**
  They keep whatever your OpenCode config says, such as its prompt
  before reading a `.env` file.
- **With nobody to answer, an ask is a block.** Under `opencode run`
  the call is refused and the model is told why.
- **It listens on this machine only.** The service is on
  `127.0.0.1:8081`, never on the tunnel or your network, and it refuses
  a request a web page sends. `kiln stop` ends it with the server.
- **What it changes in OpenCode.** One file, `plugins/kiln-judge.ts`
  beside OpenCode's config, written by `kiln start` once
  `kiln opencode` has added the kiln provider. `kiln disable judge`
  stops the service and removes the file.

`kiln judge` says whether it is up, how many calls it has allowed,
asked about and denied since it started, and whether OpenCode, pi
and Cursor ask it; `kiln tui` shows the same counts on a Judge row.
Every decision is one line in `judge.log`: the tool, the first 200
characters of the call, the answer and the reason. OpenCode's prompt
does not show the reason, so that file is where to find why it asked.

It was built and tried with OpenCode 2.6.3 in a terminal on Linux. It
has not been tried in OpenCode's desktop app or with OpenCode on
Windows, and it leans on two things OpenCode does not document, so a
later OpenCode may need a newer kiln. On 2026-12-20 it ran end to end
with Muse Glimmer 1.5 in OpenCode 2.6.3 and in pi 1.2.0, each run
without a terminal to answer: a file write it allowed ran, a
force-push it asked about and a command it denied were blocked with
the judge's reason, a judge that could not be reached blocked the call,
and a session on another provider ran untouched. Cursor's hook was fed
the input Cursor documents, on Linux and Windows, with the same
answers; it has not yet been tried inside Cursor itself.

The judge is a second opinion, not a sandbox. It reads the call the
model is about to make, and a model can be wrong about what a command
does. Keep work you cannot lose committed or backed up, as you would
with approvals turned off.

#### The judge in pi

Once `kiln pi` has added the kiln provider, the judge puts
`extensions/kiln-judge.ts` in pi's agent folder (`~/.pi/agent`, or
`$PI_CODING_AGENT_DIR`): the pi on the same side as kiln, so from WSL
the pi in WSL. Restart pi to load it. Before each tool call on a kiln
model it asks the judge, except for `read`, `ls`, `grep` and `find`.
Allow runs the call, ask opens pi's confirm dialog with the judge's
reason, and deny blocks it and tells the model why. With nobody to
ask (`pi -p`), ask blocks too. A session on another provider is left
alone.

#### The judge in Cursor

Cursor's own Auto-review runs on Cursor's servers and greys out while
Cursor is pointed at your own model. Once `kiln cursor` has connected
Cursor, the judge stands in for it through Cursor's hooks: a small
script in `~/.cursor/hooks/`, and three entries in `~/.cursor/hooks.json`,
beside any of your own, which kiln leaves alone. From WSL these are the
Windows Cursor's, as that is the Cursor you run; its hook reaches the
judge in WSL through WSL's localhost forwarding. On Windows the script
is PowerShell, elsewhere Python. Restart Cursor to load it.

- **Terminal commands** (`beforeShellExecution`) get all three answers:
  allow runs the command, ask shows Cursor's prompt with the judge's
  reason, deny blocks it.
- **File writes, deletes and MCP tools** (`preToolUse`) get two. Cursor
  does not let a hook ask about these, so an ask blocks the call, shows
  you why, and tells the agent to ask you before it tries again.
- **`kiln approve` lets one blocked call run.** Reply `kiln approve`,
  and the agent's next try at that same call, unchanged, runs once
  within 15 minutes. A plain "yes" is not enough for these: posting
  outside your machine, or deleting or writing outside the project, is
  asked about every time, even when you asked for it. A judge that
  could not be reached offers the same way through.
- **It hears what you asked.** Cursor gives a tool call's hook none of
  the chat, so the hook also runs when you send a message
  (`beforeSubmitPrompt`) and keeps that chat's last three in
  `~/.cursor/hooks/kiln-judge-cursor-chats/`, for a day at most. That
  is how a deletion you asked for runs and one you did not is stopped.
  It never stops a message.
- **Only chats on kiln's models are judged.** When Cursor names any
  other model the hook answers allow at once and keeps nothing, which
  leaves Cursor's own settings in charge. A call that names no model is
  judged.
- **It fails closed.** No judge, or an answer it cannot read, asks
  about a command and blocks anything else, and a call the hook itself
  cannot read is blocked. kiln marks the two
  tool-call entries `failClosed`, so a hook that crashes or runs out of
  time blocks the call too, where Cursor would otherwise let it
  through. That includes the hook's Python going missing, so run
  `kiln disable judge` before you remove kiln.

`kiln disable judge` takes the script and the three entries out
again, and `hooks.json` with them if kiln made it and nothing else is
in it. A `hooks.json` of
your own may hold comments; kiln's rewrite drops them, and the original
stays beside it as `hooks.json.kiln.bak`.

The hook has been run on the input Cursor's documentation describes,
on Linux and on Windows against the judge in WSL, but not yet inside
Cursor. These rest on that documentation:

- A chat's `model` field holds the model's name as Cursor's model list
  shows it. If it names something else, the hook takes each call for
  another model's and allows it, and says nothing.
- Writes, deletes and MCP calls arrive as `Write`, `Delete` and `MCP:`
  tools.
- A message and the tool calls after it carry the same
  `conversation_id`, and a call made again arrives as it was, for a
  file write the same content. `kiln approve` needs both.
- An allow from the hook leaves Cursor's own approval settings in
  charge, so if Cursor is set to ask before a tool call, it may still
  ask after the judge allows.

---

## Using with pi

[pi](https://pi.dev) is a small terminal coding agent. Install it with
`npm install -g --ignore-scripts @earendil-works/pi-coding-agent`, which
needs Node 22.19 or newer. The older `@mariozechner/pi-coding-agent`
package is deprecated. Then:

| Windows | WSL, Linux, macOS |
|---|---|
| `kiln pi` | `./kiln.sh pi` |

This adds a `kiln` provider to pi's `models.json` (`~/.pi/agent/`, which
is `C:\Users\<you>\.pi\agent` on Windows, or `$PI_CODING_AGENT_DIR`) and
leaves everything else in that file alone. If a model is being served,
it also becomes pi's default, in `settings.json` beside it. pi reads
`models.json` again whenever `/model` opens, so a running pi needs no
restart. Pick a model there, or run `pi --model kiln/qwen3.8-27b`.

- **`kiln start` keeps it on the model it serves**, as for OpenCode:
  each start rewrites the provider and pi's default model.
  `kiln pi --remove` takes the provider out and gives pi back the
  default it had, kept until then in `settings.json.kiln.model`. If
  `settings.json` cannot be read, it changes nothing and says so: fix the
  file and run it again.
- **Use this rather than pi's built-in llama.cpp provider.** That one
  drives llama-server's router mode. `kiln start` serves a single model
  with its MTP draft head, so it would list nothing. The `kiln` provider
  sends llama-server the same settings pi's own provider does.
- **Every build you have downloaded is listed**, with the context window
  `kiln start` would open for it, the same as for OpenCode.
- **Thinking levels.** For Qwen3.8, Qwen4 and Gemma, `/thinking`
  offers `off` and `medium`, which turn thinking off and on through
  the chat template. For Inkling it offers `off`, `low`, `medium`,
  `high` and `max`, sent as `reasoning_effort` (`off` is `none`). For
  Muse Glimmer it offers `low`, `medium`, `high` and `xhigh`, sent the
  same way; that model has no `off`.
- **The API key is referenced, not copied.** pi runs `cat` on
  `api_key.txt` for every request it sends to a kiln model, so `kiln key
  rotate` takes effect at once, with no re-run. On Windows pi runs that
  command through Git Bash, which it needs anyway. `kiln pi` says so
  when pi would fall back to WSL's bash or cmd, which cannot run it.
- **It refuses rather than guesses**, as `kiln opencode` does. pi
  rejects all of `models.json` when any part of it is invalid, which
  would hide your other providers too, so CI checks every write against
  pi's schema.

pi in WSL and pi on Windows are separate installs. As with OpenCode,
`kiln pi` from WSL writes both (the Windows one once pi has run there),
and `kiln start` in WSL keeps both on the model it serves. pi on Windows
reads the key in WSL with Git Bash, through `//wsl.localhost`. The
address is worked out as in the [OpenCode table](#using-with-opencode),
and `--url`, `--print` and `--remove` work the same way.

---

## Other clients

**Does this work with VS Code, Continue, Cline, Roo Code, Zed or Aider?**
Yes. The server is a plain OpenAI-compatible endpoint, so anything that
accepts a base URL, an API key and a model name will talk to it. Only the
Cursor-specific setup steps differ. OpenCode gets a one-command setup:
see [Using with OpenCode](#using-with-opencode).
