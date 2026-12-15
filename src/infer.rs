//! Inference boundary between the agent runtime and a FixState model.
//!
//! The agent code originally called `hlg_core_rs::lm::HLGLM` directly:
//!
//! - `lm.vocab` / `lm.d_model` (reported in the `Ready` event),
//! - `lm.forward(ids, 1, ids.len(), state.as_deref())`, keeping only the
//!   last-position logits `logits[(ids.len() - 1) * vocab..]` and carrying
//!   the returned per-block states into the next call.
//!
//! [`InferEngine`] captures exactly those calls, with the model state
//! made opaque ([`InferState`]) at the trait boundary.
//!
//! Wiring: [`FixstateInferEngine`] adapts the sibling `fixstate-infer`
//! crate (lib `fixstate_infer`, CPU-only, `.hlgbin` loading via
//! `HLGLM::load_hlgbin_path`, which also subsumes the weight-name remap
//! the original `agent_runtime::load_lm` open-coded) to this trait;
//! `agent_runtime::load_lm` returns it. [`StubInferEngine`] remains as a
//! clearly-labelled stand-in for tests/fallbacks: every forward through
//! it fails with [`NOT_WIRED_MESSAGE`] instead of panicking.
//!
//! TODO(publish): `Cargo.toml` depends on `fixstate-infer` by path
//! (`../fixstate-infer`) for local development; switch it to a git
//! dependency on github.com/Fixstate/fixstate-infer once both repos are
//! pushed (see `PLAN.md`).

use std::path::{Path, PathBuf};

use fixstate_infer::lm::HLGLM;
use fixstate_infer::model::CoupledDeltaState;

/// Opaque per-session model state carried between incremental forward
/// calls (the `Vec<CoupledDeltaState>` in the original `HLGLM` API).
///
/// `None` blocks means "fresh session" (no state yet); the fixed-size
/// state itself is independent of sequence length.
#[derive(Clone, Debug, Default)]
pub struct InferState {
    blocks: Option<Vec<CoupledDeltaState>>,
}

impl InferState {
    /// Fresh-session state (next forward starts from scratch).
    pub fn fresh() -> Self {
        Self { blocks: None }
    }

    /// Wrap the per-block states returned by an `HLGLM::forward` call.
    pub fn from_blocks(blocks: Vec<CoupledDeltaState>) -> Self {
        Self { blocks: Some(blocks) }
    }

    /// Per-block states to pass back into `HLGLM::forward`, if any.
    pub fn blocks(&self) -> Option<&[CoupledDeltaState]> {
        self.blocks.as_deref()
    }
}

/// Output of one incremental forward pass over a token-id slice.
#[derive(Clone, Debug)]
pub struct InferOutput {
    /// Logits for the *last* position only (`len() == vocab`), ready for
    /// [`crate::agent_runtime::sample`].
    pub logits: Vec<f32>,
    /// Model state to thread into the next forward call.
    pub state: InferState,
}

/// Error returned by [`StubInferEngine`]: loud and specific, never a
/// panic or silently wrong output.
pub const NOT_WIRED_MESSAGE: &str = "inference engine not wired: StubInferEngine has no fixstate-infer model behind it (production generation goes through FixstateInferEngine); model generation is unavailable through the stub";

/// The minimal model surface the agent runtime needs. CPU-only: no GPU
/// dispatch is part of this contract.
pub trait InferEngine: Send {
    /// Vocabulary size of the loaded model (0 for the stub).
    fn vocab(&self) -> usize;
    /// Model width of the loaded model (0 for the stub).
    fn d_model(&self) -> usize;
    /// Whether this engine can actually run a forward pass. The worker
    /// loop reports [`NOT_WIRED_MESSAGE`] and stops when this is `false`.
    fn is_wired(&self) -> bool {
        true
    }
    /// Feed `ids` (batch = 1) starting from `state` (`None` = fresh
    /// session) and return last-position logits plus the new state.
    fn forward(
        &mut self,
        ids: &[usize],
        state: Option<&InferState>,
    ) -> Result<InferOutput, String>;
}

/// Production engine: a thin adapter over `fixstate_infer::lm::HLGLM`.
pub struct FixstateInferEngine {
    lm: HLGLM,
}

impl FixstateInferEngine {
    /// Load a `.hlgbin` checkpoint via `fixstate-infer` (this includes
    /// the TrainLM -> HLGLM weight-name normalization).
    pub fn load(ckpt: &Path) -> Result<Self, String> {
        Ok(Self {
            lm: HLGLM::load_hlgbin_path(ckpt)?,
        })
    }

    /// The underlying `fixstate_infer` model.
    pub fn lm(&self) -> &HLGLM {
        &self.lm
    }
}

impl InferEngine for FixstateInferEngine {
    fn vocab(&self) -> usize {
        self.lm.vocab
    }

    fn d_model(&self) -> usize {
        self.lm.d_model
    }

    fn forward(
        &mut self,
        ids: &[usize],
        state: Option<&InferState>,
    ) -> Result<InferOutput, String> {
        if ids.is_empty() {
            return Err("cannot run forward on an empty token sequence".into());
        }
        let v = self.lm.vocab;
        let (logits, st) = self
            .lm
            .forward(ids, 1, ids.len(), state.and_then(|s| s.blocks()));
        Ok(InferOutput {
            logits: logits[(ids.len() - 1) * v..].to_vec(),
            state: InferState::from_blocks(st),
        })
    }
}

/// Stub engine (tests/fallbacks only). Loading "succeeds" (any
/// checkpoint path is accepted and remembered), but every forward call
/// fails with [`NOT_WIRED_MESSAGE`]. Tool-only commands (e.g. `!calc`)
/// do not need a forward pass and still work through a `Worker` holding
/// this engine, which the runtime tests exercise.
#[derive(Clone, Debug)]
pub struct StubInferEngine {
    ckpt: PathBuf,
}

/// Alias spelling out why the stub exists.
pub type UnwiredInferEngine = StubInferEngine;

impl StubInferEngine {
    pub fn new(ckpt: impl Into<PathBuf>) -> Self {
        Self { ckpt: ckpt.into() }
    }

    /// Checkpoint path this stub was asked to load.
    pub fn ckpt(&self) -> &Path {
        &self.ckpt
    }
}

impl InferEngine for StubInferEngine {
    fn vocab(&self) -> usize {
        0
    }

    fn d_model(&self) -> usize {
        0
    }

    fn is_wired(&self) -> bool {
        false
    }

    fn forward(
        &mut self,
        _ids: &[usize],
        _state: Option<&InferState>,
    ) -> Result<InferOutput, String> {
        Err(NOT_WIRED_MESSAGE.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_reports_not_wired() {
        let mut eng = StubInferEngine::new("some/model.hlgbin");
        assert!(!eng.is_wired());
        assert_eq!(eng.vocab(), 0);
        assert_eq!(eng.d_model(), 0);
        let err = eng.forward(&[1, 2, 3], None).unwrap_err();
        assert!(err.contains("not wired"), "err={err}");
        assert!(err.contains("fixstate-infer"), "err={err}");
        assert_eq!(eng.ckpt(), std::path::Path::new("some/model.hlgbin"));
    }

    #[test]
    fn infer_state_roundtrip() {
        assert!(InferState::fresh().blocks().is_none());
        let st = InferState::from_blocks(vec![CoupledDeltaState {
            recurrent: vec![1.0, 2.0],
            conv: vec![3.0],
        }]);
        let blocks = st.blocks().unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].recurrent, vec![1.0, 2.0]);
        assert_eq!(blocks[0].conv, vec![3.0]);
    }
}
