//! fixstate-bot: agent/bot runtime that runs on FixState models.
//!
//! Contains the agent runtime (generation loop, token-level tool-call
//! detection, permission-gated execution) and the sandboxed local tools
//! (notes, reminders, timers, calc, file search/read), adapted from the
//! `hlg-core-rs` sources (`agent_runtime.rs`, `agent_tools.rs`,
//! `tokenizer.rs`, and the headless half of `bin/agent.rs`).
//!
//! Model inference is *not* vendored here: [`agent_runtime`] talks to the
//! [`infer::InferEngine`] trait only, backed in production by
//! [`infer::FixstateInferEngine`] over the sibling `fixstate-infer` crate
//! (path dependency, CPU-only `.hlgbin` loading; switch to a git
//! dependency once both repos are pushed — see `src/infer.rs`).
//! [`infer::StubInferEngine`] remains as a labelled stand-in for
//! tests/fallbacks. Everything is CPU-only; no GPU backend is required
//! or used.

pub mod agent_runtime;
pub mod agent_tools;
pub mod infer;
pub mod tokenizer;
