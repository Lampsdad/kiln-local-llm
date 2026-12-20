// kiln-judge: an OpenCode (v2.6.3) server plugin that asks kiln's judge service about each tool
// call and turns its verdict into OpenCode's permission effect: allow runs the call, ask prompts
// the user, deny blocks it and gives the model the reason.
//
// Install: copy this file into <config>/opencode/plugins/ (or <repo>/.opencode/plugins/).
// No imports from @opencode/plugin: Plugin.define() is the identity function, so a plain
// default-exported { id, setup } object is what the loader checks for.
//
// Env (read by the OpenCode server process): KILN_JUDGE_URL (default http://127.0.0.1:8081),
// KILN_JUDGE_TIMEOUT_MS (default 30000), KILN_JUDGE_LIFT_ASK=1 (let a judge allow clear a config ask),
// KILN_JUDGE_PROVIDERS (default "kiln": comma-separated provider ids whose sessions are judged, "*" for all).

// Actions that only read. They are never sent to the judge and keep whatever effect the config
// gave them (for example the default "ask" on .env reads). external_directory is the boundary
// check OpenCode runs before a read/edit/shell outside the project; the edit or shell call that
// follows is judged on its own.
const SKIP = new Set(["read", "glob", "grep", "question", "skill", "external_directory"])

const URL_ = (process.env.KILN_JUDGE_URL ?? "http://127.0.0.1:8081").replace(/\/+$/, "")
// Long on purpose: the judge shares kiln's server with the agents it judges, and OpenCode puts no
// limit of its own on this hook. Waiting for a busy server costs less than stopping for a person.
const TIMEOUT_MS = Number(process.env.KILN_JUDGE_TIMEOUT_MS) || 30_000
// Only sessions running on kiln's own provider are judged. A session on any other provider (a cloud
// model, another local server) keeps OpenCode's own behaviour, so installing this file changes
// nothing for it, whether or not the judge is running.
const PROVIDERS = new Set((process.env.KILN_JUDGE_PROVIDERS ?? "kiln").split(",").map((s) => s.trim()).filter(Boolean))

type Verdict = { verdict: "allow" | "ask" | "deny"; reason?: string }

export default {
  id: "kiln.judge",
  async setup(ctx: any) {
    // Up to 3 latest user messages, the tool call's own arguments and the session directory, read
    // from the session. The evaluate event itself carries only action + resources (+ metadata for
    // some tools), so the arguments come from the running tool part whose id is event.source.id.
    async function context(event: any) {
      const [messages, session] = await Promise.all([
        ctx.session.context({ sessionID: event.sessionID }).catch(() => []),
        ctx.session.get({ sessionID: event.sessionID }).catch(() => undefined),
      ])
      // In a subagent session the only "user" message is the parent model's task prompt, so take the
      // human's messages from the root session (child sessions carry parentID). Subagent results come
      // back to the parent as type "synthetic", not "user".
      let root = session
      for (let i = 0; root?.parentID && i < 8; i++) root = await ctx.session.get({ sessionID: root.parentID }).catch(() => undefined)
      const rootMessages = root && root.id !== event.sessionID ? await ctx.session.context({ sessionID: root.id }).catch(() => []) : root ? messages : []
      const user = rootMessages.filter((m: any) => m.type === "user" && typeof m.text === "string").map((m: any) => m.text).slice(-3)
      let input: unknown, provider: string | undefined
      for (const m of messages) for (const part of m.content ?? []) {
        if (part.type !== "tool" || part.id !== event.source?.id) continue
        // The provider of the assistant message that made this call (a session can switch models).
        provider = m.model?.providerID ?? provider
        // A call made from Code Mode JavaScript (fetch, an MCP tool) points at the outer `execute`
        // part; its own arguments are in metadata (MCP: metadata.input, fetch: metadata.url/method).
        if (!(part.name === "execute" && event.action !== "execute")) input = part.state?.input
      }
      provider ??= [...messages].reverse().find((m: any) => m.model?.providerID)?.model.providerID ?? session?.model?.providerID
      return {
        provider,
        user,
        input: input ?? event.metadata?.input ?? event.metadata ?? event.resources.join("\n"),
        cwd: session?.location?.directory ?? ctx.location.directory,
      }
    }

    async function judge(event: any, c: Awaited<ReturnType<typeof context>>): Promise<Verdict> {
      const res = await fetch(`${URL_}/judge`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ client: "opencode", tool: event.action, input: c.input, resources: event.resources, cwd: c.cwd, user: c.user, agent: event.agent }),
        signal: AbortSignal.timeout(TIMEOUT_MS),
      })
      if (res.status !== 200) throw new Error(`HTTP ${res.status}`)
      const v = (await res.json()) as Verdict
      if (!["allow", "ask", "deny"].includes(v?.verdict)) throw new Error("bad verdict")
      return v
    }

    // Ask the user ourselves. Setting event.effect = "ask" is not enough: `opencode run --auto`, the
    // TUI's --auto and its session.permissions "autoaccept" approve every pending request except one
    // whose metadata.required is true. So raise the request with that flag, wait for the answer, and
    // turn it into allow or deny. The nested evaluate re-enters the hook below (kilnJudge marker).
    async function askUser(event: any, message: string) {
      let waiting = true
      void withdrawIfAbandoned(event, () => waiting)
      try {
        await ctx.permission.assert({
          sessionID: event.sessionID, agent: event.agent, source: event.source, action: event.action, resources: event.resources,
          metadata: { ...event.metadata, required: true, kilnJudge: true, kilnReason: message },
        })
        event.effect = "allow"
      } catch (e) {
        // Rejected, or nobody can answer (opencode run, automations). The model sees this message.
        event.effect = "deny"
        event.message = `${message}. Not approved by the user${(e as Error)?.message ? `: ${(e as Error).message}` : ""}`
      } finally {
        waiting = false
      }
    }

    // If the session is interrupted while our prompt waits, OpenCode ends the tool call but leaves a
    // request it did not raise itself pending. Withdraw it once the call is no longer running.
    async function withdrawIfAbandoned(event: any, waiting: () => boolean) {
      while (waiting() && event.source) {
        await new Promise((r) => setTimeout(r, 1000))
        const messages = await ctx.session.context({ sessionID: event.sessionID }).catch(() => [])
        const part = messages.flatMap((m: any) => m.content ?? []).find((p: any) => p.type === "tool" && p.id === event.source.id)
        if (!waiting() || !part || part.state?.status === "running") continue
        for (const r of await ctx.permission.list({ sessionID: event.sessionID }).catch(() => []))
          if (r.metadata?.kilnJudge && r.source?.id === event.source.id)
            await ctx.permission.reply({ sessionID: event.sessionID, requestID: r.id, decision: "reject" }).catch(() => {})
        return
      }
    }

    await ctx.permission.hook("evaluate", async (event: any) => {
      if (event.metadata?.kilnJudge) {
        event.effect = "ask"
        event.message = String(event.metadata.kilnReason)
        return
      }
      // A config deny returns before hooks run; this guard only covers an earlier plugin's deny.
      if (event.effect === "deny" || SKIP.has(event.action)) return
      const c = await context(event)
      // Another provider's session: not ours. An unknown provider is judged (fail closed).
      if (c.provider && !PROVIDERS.has(c.provider) && !PROVIDERS.has("*")) return
      let v: Verdict
      try {
        v = await judge(event, c)
      } catch (e) {
        // Fail closed to a prompt, never to allow. (A throw here would fail the tool call instead.)
        const why = (e as Error)?.name === "TimeoutError" ? `no answer in ${TIMEOUT_MS} ms` : (e as Error)?.message
        return askUser(event, `kiln judge could not be reached (${why}); approve by hand`)
      }
      if (v.verdict === "allow") {
        // With OpenCode's default allow-all rules the effect is already "allow". An "ask" here came
        // from the user's own config rule; keep it unless KILN_JUDGE_LIFT_ASK=1 (OpenCode honours
        // a hook's ask -> allow, so the judge can then skip those prompts too).
        if (process.env.KILN_JUDGE_LIFT_ASK === "1") event.effect = "allow"
        return
      }
      if (v.verdict === "ask") return askUser(event, `kiln judge: ${v.reason || "needs a human"}`)
      event.effect = "deny"
      event.message = `kiln judge: ${v.reason || "denied"}`
    })
  },
}
