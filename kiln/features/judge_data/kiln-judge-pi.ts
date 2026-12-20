// kiln-judge: a pi (1.2) extension that asks kiln's judge service about each tool call and acts on
// its verdict: allow runs the call, ask shows pi's confirm dialog, deny blocks it and gives the model
// the reason. kiln puts it in pi's extensions folder (as kiln-judge.ts) while the judge is on and pi
// has a kiln provider; kiln disable judge takes it out. Restart pi to load or drop it.
//
// Only sessions on kiln's own provider are judged: on any other provider this does nothing. Reads
// (read, ls, grep, find) are never sent. It fails closed: no judge, a slow one, an answer that
// cannot be read, each becomes the confirm dialog, or with no one to ask (pi -p) a block.
//
// Env: KILN_JUDGE_URL (default http://127.0.0.1:8081), KILN_JUDGE_TIMEOUT_MS (default 30000),
// KILN_JUDGE_PROVIDERS (default "kiln": comma-separated provider ids whose sessions are judged,
// "*" for all).

const URL_ = (process.env.KILN_JUDGE_URL ?? "http://127.0.0.1:8081").replace(/\/+$/, "")
const TIMEOUT_MS = Number(process.env.KILN_JUDGE_TIMEOUT_MS) || 30_000
const PROVIDERS = new Set((process.env.KILN_JUDGE_PROVIDERS ?? "kiln").split(",").map((s) => s.trim()).filter(Boolean))
const READS = new Set(["read", "ls", "grep", "find", "glob"])

type Verdict = { verdict: "allow" | "ask" | "deny"; reason?: string }

// The text of the last few things the person typed, so the judge can tell a call they asked for
// from one they did not.
function userText(ctx: any): string[] {
  try {
    const out: string[] = []
    for (const e of ctx.sessionManager?.getBranch?.() ?? []) {
      const m = e?.message
      if (e?.type !== "message" || m?.role !== "user") continue
      const c = m.content
      const text = typeof c === "string" ? c : Array.isArray(c) ? c.filter((p: any) => p?.type === "text").map((p: any) => p.text).join("\n") : ""
      if (text) out.push(text)
    }
    return out.slice(-3)
  } catch {
    return []
  }
}

async function judge(event: any, ctx: any): Promise<Verdict> {
  const res = await fetch(`${URL_}/judge`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ client: "pi", tool: event.toolName, input: event.input ?? {}, cwd: ctx.cwd, user: userText(ctx) }),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  })
  if (res.status !== 200) throw new Error(`HTTP ${res.status}`)
  const v = (await res.json()) as Verdict
  if (!["allow", "ask", "deny"].includes(v?.verdict)) throw new Error("bad verdict")
  return v
}

function summary(event: any): string {
  const i = event.input ?? {}
  const text = typeof i.command === "string" ? i.command : typeof i.path === "string" ? i.path : JSON.stringify(i)
  return text.length > 400 ? text.slice(0, 400) + "..." : text
}

async function askUser(event: any, ctx: any, why: string) {
  if (!ctx.hasUI) return { block: true, reason: `${why}. There is no one to ask in this mode, so it was not run.` }
  const ok = await ctx.ui.confirm(`Allow ${event.toolName}?`, `${why}\n\n${summary(event)}`)
  if (ok) return undefined
  return { block: true, reason: `The user did not approve this ${event.toolName} call.` }
}

export default function (pi: any) {
  pi.on("tool_call", async (event: any, ctx: any) => {
    const provider = ctx.model?.provider
    // Another provider's session: not ours. An unknown provider is judged (fail closed).
    if (provider && !PROVIDERS.has(provider) && !PROVIDERS.has("*")) return undefined
    if (READS.has(event.toolName)) return undefined
    let v: Verdict
    try {
      v = await judge(event, ctx)
    } catch (e: any) {
      const why = e?.name === "TimeoutError" ? "timed out" : (e?.message ?? String(e))
      return askUser(event, ctx, `kiln judge could not be reached (${why}); approve by hand`)
    }
    if (v.verdict === "allow") return undefined
    if (v.verdict === "ask") return askUser(event, ctx, `kiln judge: ${v.reason || "needs a human"}`)
    return { block: true, reason: `kiln judge blocked this call: ${v.reason || "it looked unsafe"}. Do not retry it; ask the user.` }
  })
}
