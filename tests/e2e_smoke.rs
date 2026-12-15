//! End-to-end smoke test: write a tiny TrainLM-named `.hlgbin`
//! checkpoint to a temp file (via `fixstate_infer::binfmt`, mirroring
//! `fixstate-infer`'s own `tests/smoke.rs`), then load it through the
//! bot runtime's real model path (`agent_runtime::load_lm` ->
//! `FixstateInferEngine`) and run inference steps.
//!
//! Asserts: load + forward succeed (no stub / not-wired error), the
//! engine reports the tiny model's vocab/d_model, last-position logits
//! have `len() == vocab` and are finite, a greedy next token (and one
//! further state-carrying step) lands in vocab range, and a fresh
//! engine loaded from the same file reproduces the exact same logits.

use std::path::PathBuf;

use fixstate_bot::agent_runtime::load_lm;
use fixstate_infer::binfmt::{self, QuantTensor};

const VOCAB: usize = 32;
const D_MODEL: usize = 16;
const N_HEADS: usize = 2;
const HEAD_DIM: usize = D_MODEL / N_HEADS;
const N_LAYERS: usize = 1;
const CONV_KERNEL: usize = 4;
const CHUNK_SIZE: usize = 4;

fn filler(seed: usize, n: usize, scale: f32) -> Vec<f32> {
    // Deterministic xorshift-ish filler in [-scale, scale]
    // (same generator as fixstate-infer's tests/smoke.rs).
    let mut s = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x1234_5678);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 11) as f32) / ((1u64 << 53) as f32); // [0,1)
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

fn push(
    tensors: &mut Vec<(String, Vec<usize>, QuantTensor)>,
    name: &str,
    shape: Vec<usize>,
    data: Vec<f32>,
) {
    tensors.push((name.to_string(), shape, QuantTensor::F32(data)));
}

/// Minimal TrainLM-named tensor set for a 1-layer model: `emb.weight`,
/// `blocks.0.*`, `norm.weight`, `head.weight`, `head.bias` (the naming
/// scheme `HLGLM::load_hlgbin_path` normalizes on load).
fn tiny_trainlm_tensors() -> Vec<(String, Vec<usize>, QuantTensor)> {
    let mut tensors = Vec::new();
    push(
        &mut tensors,
        "emb.weight",
        vec![VOCAB, D_MODEL],
        filler(1, VOCAB * D_MODEL, 0.1),
    );
    for i in 0..N_LAYERS {
        let p = format!("blocks.{i}");
        let s = 1000 + i * 100;
        push(
            &mut tensors,
            &format!("{p}.norm1.weight"),
            vec![D_MODEL],
            ones(D_MODEL),
        );
        push(
            &mut tensors,
            &format!("{p}.mixer.qkv.weight"),
            vec![3 * D_MODEL, D_MODEL],
            filler(s + 1, 3 * D_MODEL * D_MODEL, 0.1),
        );
        push(
            &mut tensors,
            &format!("{p}.mixer.conv.conv.weight"),
            vec![3 * D_MODEL, 1, CONV_KERNEL],
            filler(s + 2, 3 * D_MODEL * CONV_KERNEL, 0.1),
        );
        push(
            &mut tensors,
            &format!("{p}.mixer.conv.conv.bias"),
            vec![3 * D_MODEL],
            filler(s + 3, 3 * D_MODEL, 0.01),
        );
        push(
            &mut tensors,
            &format!("{p}.mixer.gate.weight"),
            vec![2 * N_HEADS, D_MODEL],
            filler(s + 4, 2 * N_HEADS * D_MODEL, 0.1),
        );
        push(
            &mut tensors,
            &format!("{p}.mixer.gate.bias"),
            vec![2 * N_HEADS],
            filler(s + 5, 2 * N_HEADS, 0.01),
        );
        push(
            &mut tensors,
            &format!("{p}.mixer.o_norm.weight"),
            vec![HEAD_DIM],
            ones(HEAD_DIM),
        );
        push(
            &mut tensors,
            &format!("{p}.mixer.out.weight"),
            vec![D_MODEL, D_MODEL],
            filler(s + 6, D_MODEL * D_MODEL, 0.1),
        );
        push(
            &mut tensors,
            &format!("{p}.norm2.weight"),
            vec![D_MODEL],
            ones(D_MODEL),
        );
        push(
            &mut tensors,
            &format!("{p}.ffn.fc1.weight"),
            vec![2 * D_MODEL, D_MODEL],
            filler(s + 7, 2 * D_MODEL * D_MODEL, 0.1),
        );
        push(
            &mut tensors,
            &format!("{p}.ffn.fc1.bias"),
            vec![2 * D_MODEL],
            filler(s + 8, 2 * D_MODEL, 0.01),
        );
        push(
            &mut tensors,
            &format!("{p}.ffn.fc2.weight"),
            vec![D_MODEL, 2 * D_MODEL],
            filler(s + 9, D_MODEL * 2 * D_MODEL, 0.1),
        );
        push(
            &mut tensors,
            &format!("{p}.ffn.fc2.bias"),
            vec![D_MODEL],
            filler(s + 10, D_MODEL, 0.01),
        );
    }
    push(&mut tensors, "norm.weight", vec![D_MODEL], ones(D_MODEL));
    push(
        &mut tensors,
        "head.weight",
        vec![VOCAB, D_MODEL],
        filler(77, VOCAB * D_MODEL, 0.1),
    );
    push(
        &mut tensors,
        "head.bias",
        vec![VOCAB],
        filler(78, VOCAB, 0.01),
    );
    tensors
}

/// Temp checkpoint file removed on drop (including on assert failure).
struct TempCheckpoint(PathBuf);

impl Drop for TempCheckpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best
}

#[test]
fn e2e_tiny_checkpoint_loads_and_generates_deterministically() {
    let tensors = tiny_trainlm_tensors();
    let meta = serde_json::json!({
        "config": {
            "d_model": D_MODEL, "n_heads": N_HEADS, "n_layers": N_LAYERS,
            "conv_kernel": CONV_KERNEL, "ffn_mult": 2, "vocab": VOCAB,
            "chunk_size": CHUNK_SIZE
        }
    });
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "fixstate-bot-e2e-smoke-{}-{nanos}.hlgbin",
        std::process::id()
    ));
    let _guard = TempCheckpoint(path.clone());
    let path_s = path.to_string_lossy().into_owned();
    let written = binfmt::write_binary(&path_s, &tensors, &meta).expect("write tiny hlgbin");
    assert!(written > 0, "checkpoint file must be non-empty");
    assert!(path.exists(), "checkpoint file must exist after write");

    // Load through the bot runtime's model path (agent_runtime::load_lm,
    // which returns the FixstateInferEngine adapter over fixstate-infer).
    let mut engine = load_lm(&path).expect("load_lm must load the tiny checkpoint");
    assert!(
        engine.is_wired(),
        "loaded engine must be wired (not the StubInferEngine not-wired path)"
    );
    assert_eq!(engine.vocab(), VOCAB);
    assert_eq!(engine.d_model(), D_MODEL);

    // One inference step over a prompt (all ids in vocab range).
    let prompt: [usize; 3] = [3, 17, 5];
    let out1 = engine
        .forward(&prompt, None)
        .expect("forward over prompt must succeed (no not-wired error)");
    assert_eq!(
        out1.logits.len(),
        VOCAB,
        "last-position logits must be one row"
    );
    assert!(
        out1.logits.iter().all(|v| v.is_finite()),
        "logits must be finite: {:?}",
        out1.logits
    );
    let next1 = argmax(&out1.logits);
    assert!(
        next1 < VOCAB,
        "greedy next token {next1} out of vocab range"
    );

    // One generated-token step, threading the carried state through.
    let out2 = engine
        .forward(&[next1], Some(&out1.state))
        .expect("state-carrying forward of generated token must succeed");
    assert_eq!(out2.logits.len(), VOCAB);
    assert!(out2.logits.iter().all(|v| v.is_finite()));
    let next2 = argmax(&out2.logits);
    assert!(
        next2 < VOCAB,
        "second greedy token {next2} out of vocab range"
    );

    // Deterministic repeat: a fresh engine + fresh session over the same
    // file/prompt must reproduce the exact same logits and tokens,
    // including the state-carrying step.
    let mut engine2 = load_lm(&path).expect("reload tiny checkpoint");
    let repeat1 = engine2
        .forward(&prompt, None)
        .expect("repeat forward must succeed");
    assert_eq!(
        repeat1.logits, out1.logits,
        "prompt logits must be deterministic"
    );
    assert_eq!(argmax(&repeat1.logits), next1);
    let repeat2 = engine2
        .forward(&[next1], Some(&repeat1.state))
        .expect("repeat state-carrying forward must succeed");
    assert_eq!(
        repeat2.logits, out2.logits,
        "state-carrying logits must be deterministic"
    );
    assert_eq!(argmax(&repeat2.logits), next2);
}
