# Using ellmer + Pi + Qwen3.6-35B-A3B on the T4

Companion to `README.md` in this directory (which covers driving Pi from R
via `pi_run()`) and to the M4/Metal walkthrough worked out interactively
with gpt-oss-20b. This writeup adapts that same two-track exercise — (a)
agentic code generation, (b) chat-style data analysis — to the T4 host,
where the backend model is Qwen3.6-35B-A3B (Unsloth dynamic GGUF,
UD-Q4_K_XL, ~22 GB) served by `llama-server` via `t4-coder.sh`, with Pi
already installed and pointed at it.

Two different R-facing clients end up talking to the *same* model server:

- **Pi**, invoked from R with `pi_run()` (`system2("pi", ...)`) — an
  agentic coding harness: it reads/writes files, runs tools, keeps a
  session. Good for "build/modify a package," "summarize this file,"
  anything that benefits from file-system tool calls.
- **ellmer** (+ `btw`) — a plain R chat client against the same
  OpenAI-compatible endpoint, no external process, no file-tool sandboxing
  of its own. Good for conversational data analysis inside an existing
  RStudio session/environment, with `btw` supplying tools that inspect
  **your live R session** (objects, data frames, installed packages)
  rather than the filesystem.

They don't go through each other. `t4-coder.sh` only starts/stops the one
`llama-server` process both clients share.

## 0. Prerequisites (already true per your setup)

- `t4-coder start` has been run in the T4 RStudio/terminal session and
  `t4-coder status` reports `Running` with a healthy `{"status":"ok"}`.
- Pi is installed and `~/.pi/agent/models.json` has a `llama-cpp` provider
  entry pointed at `t4-coder`'s port (default 8181), with model id
  `qwen3.6-35b-a3b` (confirm the exact id — `pi_run()` in `README.md`
  hardcodes `--provider llama-cpp --model qwen3.6-35b-a3b`, so whatever
  alias the server was started with must match this exactly).

Verify, don't assume:

```bash
cat ~/.pi/agent/models.json
t4-coder status
```

## 1. Apply the maxTokens / reasoning fix to Pi's config

On the M4/gpt-oss-20b setup, a real session hit response truncation
because the `llama-cpp` model entry in `models.json` had no `maxTokens`
field (unlike a pre-existing `ollama` entry that had `"maxTokens": 60960`).
Apply the same fix here, matching whatever `id` is actually in the file:

```json
"llama-cpp": {
  "baseUrl": "http://127.0.0.1:8181/v1",
  "api": "openai-completions",
  "apiKey": "none",
  "models": [
    {
      "id": "qwen3.6-35b-a3b",
      "reasoning": true,
      "maxTokens": 60960
    }
  ]
}
```

This only raises the *client-side* per-response cap Pi requests. It does
not touch the server's `--ctx-size` (that's `t4-coder.sh`'s/`config.env`'s
concern — see "Tuning notes" below if you hit truncation anyway).

## 2a. Track A: agentic code generation via Pi

Use the `pi_run()` helper already in `README.md` of this directory:

```r
pi_run <- function(prompt, dir = ".", tools = NULL) {
  args <- c("--print", "--no-session",
            "--provider", "llama-cpp", "--model", "qwen3.6-35b-a3b")
  if (!is.null(tools)) args <- c(args, "--tools", paste(tools, collapse = ","))
  old <- setwd(dir); on.exit(setwd(old))
  system2("pi", c(args, shQuote(prompt)), stdout = TRUE)
}
```

Example — build a small package end to end:

```r
pi_run("Create an R package skeleton called 'robustscale' in '~/agent-test/robustscale'
with a single exported function robust_scale() that centers by median and scales by MAD,
ignoring NA, plus a NAMESPACE, DESCRIPTION, and one roxygen-documented man page.")
```

Follow-up turns against the same files (read-only tools, no session needed
since each `pi_run()` call is `--no-session`/stateless — pass `dir` so Pi's
cwd matches):

```r
pi_run("Summarize what robust_scale() does and list edge cases it misses",
       dir = "~/agent-test/robustscale/R", tools = c("read", "grep", "find", "ls"))
```

If you need actual back-and-forth (multi-turn, not one-shot `--print`),
drop `--no-session` and either use Pi's TUI directly in the T4 terminal, or
add `--continue`/`-c` to a second `system2()` call to resume the most
recent session.

## 2b. Track B: ellmer + btw for data analysis

This is the direct-to-`llama-server` path, no Pi involved:

```r
library(ellmer)
library(btw)

chat <- chat_openai(
  base_url = "http://127.0.0.1:8181/v1",   # must match t4-coder's actual port
  model    = "qwen3.6-35b-a3b",            # must match the server's --alias
  api_key  = "none",
  params   = params(max_tokens = 8192)     # ellmer's own output cap — separate from Pi's maxTokens
)
```

Sanity check before relying on it:

```r
chat$chat("Reply with only the word OK")
```

Register `btw`'s tool set so the model can inspect your live session
(objects, data, installed packages) rather than just chatting blind:

```r
btw::btw_tools(chat)
```

Example data-analysis turn, assuming you already have a data frame loaded
(e.g. `df` from a prior step in the same RStudio session):

```r
chat$chat("What objects are in my current R session? Summarize the structure
of `df`, flag any columns with unexpected types or high missingness, and
suggest one or two exploratory plots.")
```

Because `btw` tools expose your actual session state, the model's answer
is grounded in what you really have loaded — not guesses from the prompt
text alone. This is the main difference from Track A: Pi's tools touch the
filesystem; `btw`'s tools touch the R session.

## 3. Troubleshooting notes (learned the hard way on M4, applicable here)

- **Verify you hit the backend you think you did.** `pi --mode json ...`
  traces include `"provider"` and `"responseModel"`/`"model"` fields —
  check these match `llama-cpp`/`qwen3.6-35b-a3b`, not some other provider
  entry (e.g. a leftover `ollama` config) or a server that's no longer
  running. `curl` the health endpoint directly if in doubt:
  `curl -s http://127.0.0.1:8181/health`.
- **Two different "context" knobs exist — don't confuse them.**
  Server-side `--ctx-size` (total context window, set via `t4-coder.sh`/
  `~/llm/config.env`, costs GPU memory) vs. client-side `maxTokens` in
  `models.json` (caps a single Pi response, no server memory cost).
  Truncation during a long session can come from either; check both
  before assuming one fix is enough. ellmer's `params(max_tokens = ...)`
  is a third, independent cap — specific to ellmer's requests only.
- **GPU memory margin / `N_CPU_MOE` tuning.** `t4-coder status` reports
  live GPU MiB usage and token-rate timing. If there's a few GB of
  headroom at your current context size, a lower `N_CPU_MOE` value
  (moves more MoE layers onto GPU) can raise throughput — but increases
  memory pressure, so validate with a real long-context session before
  committing it to `~/llm/config.env`.
- **Restarting the server loses the in-flight turn, not the whole
  session.** If you need to bump `--ctx-size` mid-work, stop/start
  `t4-coder`, then resume the Pi session (`--continue`) and re-ask only
  the last, truncated request.
