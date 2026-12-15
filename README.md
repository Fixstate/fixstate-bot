# fixstate-bot

FixState agent/bot system: tool calling and the agent runtime on top of
a FixState model. Adapted from the `hlg-core-rs` sources
(`src/bin/agent.rs`, `src/agent_runtime.rs`, `src/agent_tools.rs`,
`src/tokenizer.rs`) into a standalone crate — the model core
(train/gpu/backward) is **not** included here.

## Layout

- `src/agent_runtime.rs` — worker thread: generation loop, token-level
  tool-call detection, permission-gated tool execution, timers/routines.
- `src/agent_tools.rs` — sandboxed tools: `!note`, `!calc`, `!time_now`,
  `!remind`, `!timer`, `!search_files`, `!list_dir`, `!read_file`,
  `!open`, `!notes`, `!reminders`; bot profiles/routines (`bots.json`).
- `src/tokenizer.rs` — BPE tokenizer re-exported from `fixstate_infer`
  (HF `tokenizers` JSON format; implementation single-sourced there).
- `src/infer.rs` — the inference boundary (see below).
- `src/main.rs` — headless CLI binary `fixstate-bot` (the GPUI window
  from the original `bin/agent.rs` is not ported; CPU-only, no GPU).

## Inference dependency

Model inference comes from the sibling **`fixstate-infer`** crate (lib
`fixstate_infer`, CPU-only `.hlgbin` loading), depended on by path
(`path = "../fixstate-infer"`). The runtime talks to a local
[`InferEngine`](src/infer.rs) trait capturing exactly the calls the
original code made on `HLGLM` (`vocab`/`d_model` + an incremental
`forward` returning last-position logits and carried state);
`FixstateInferEngine` adapts `fixstate_infer::lm::HLGLM`
(`load_hlgbin_path` + `forward`) to it, and `agent_runtime::load_lm`
returns that adapter. The BPE tokenizer likewise comes from
`fixstate_infer::tokenizer` (re-exported as
`fixstate_bot::tokenizer::BpeTokenizer`). `StubInferEngine` remains as
a labelled stand-in for tests/fallbacks and returns a clear
"not wired" error; tool-only prompts such as `!calc 12*3` still work
without a model generation step.

**TODO(publish):** switch the path dependency in `Cargo.toml` to a git
dependency on `github.com/Fixstate/fixstate-infer` once both repos are
pushed (per `PLAN.md`'s dependency strategy). Building locally
therefore expects `fixstate-infer` checked out next to this repo
(`../fixstate-infer`).

## Build & run

```powershell
$env:CARGO_BUILD_JOBS="2"
cargo build --release
.\target\release\fixstate-bot.exe --help
.\target\release\fixstate-bot.exe --headless --auto-approve --prompt "!calc 12*34"
```

`--model <path|latest>`, `--tokenizer <path>`, `--app-dir <path>`,
`--temp <f>`, `--topk <n>`, `--prompt "..."`, `--propose`,
`--auto-approve`/`--auto-deny` mirror the original agent CLI. With no
`--prompt`, input lines are read from stdin. Checkpoint/tokenizer
defaults can be overridden with `FIXSTATE_CKPT_DIR` /
`FIXSTATE_TOKENIZER`.

## Deferred

- Switch the `fixstate-infer` path dependency to a git dependency once
  both repos are pushed (see above).
- GPUI desktop UI from the original `bin/agent.rs` (intentionally
  dropped; headless CLI only).
