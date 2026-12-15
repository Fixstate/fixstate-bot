//! Agent runtime: model-owning worker thread logic (generation loop,
//! token-level tool-call detection, permission-gated execution).
//!
//! Adapted from `hlg-core-rs`'s `agent_runtime.rs`. The original talked
//! to `crate::lm::HLGLM` / `crate::model::CoupledDeltaState` directly;
//! here the model sits behind [`crate::infer::InferEngine`], backed by
//! [`crate::infer::FixstateInferEngine`] over the sibling
//! `fixstate-infer` crate (CPU-only), so this crate needs no
//! train/gpu/backward code of its own. [`crate::infer::StubInferEngine`]
//! remains available for tests/fallbacks and reports a clear
//! "not wired" error (see `src/infer.rs`).

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, SystemTime};

use crate::agent_tools::{Tools, SYSTEM_PROMPT, now_local_str};
use crate::infer::{FixstateInferEngine, InferEngine, InferState};
use crate::tokenizer::BpeTokenizer;

// ---------------------------------------------------------------- rng
pub struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

pub fn sample(logits: &[f32], temp: f32, topk: usize, rng: &mut Rng) -> usize {
    if logits.is_empty() {
        return 0;
    }
    if temp <= 0.0 {
        let mut best = 0;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = i;
            }
        }
        return best;
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|l| ((l - mx) / temp).exp()).collect();
    if topk > 0 && topk < probs.len() {
        let k = topk;
        let mut idx: Vec<usize> = (0..probs.len()).collect();
        idx.select_nth_unstable_by(k - 1, |&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        let keep: std::collections::HashSet<usize> = idx[..k].iter().copied().collect();
        for (i, p) in probs.iter_mut().enumerate() {
            if !keep.contains(&i) {
                *p = 0.0;
            }
        }
    }
    let sum: f32 = probs.iter().sum();
    let mut r = rng.uniform() * sum;
    for (i, p) in probs.iter().enumerate() {
        r -= *p;
        if r <= 0.0 {
            return i;
        }
    }
    probs.len() - 1
}

// ---------------------------------------------------------------- model
/// Load `ckpt` (.hlgbin) as an inference engine.
///
/// The original built an `HLGLM` here via `binfmt::load_binary_file` +
/// a weight-name remap (state-dict names -> `seq.blocks.*`). That model
/// core now lives in the sibling `fixstate-infer` crate, whose
/// `HLGLM::load_hlgbin_path` performs the same normalization; see
/// [`FixstateInferEngine`](crate::infer::FixstateInferEngine). A missing
/// checkpoint errors here, matching the original load-failure behaviour.
pub fn load_lm(ckpt: &Path) -> Result<Box<dyn InferEngine>, String> {
    if !ckpt.exists() {
        return Err(format!("model file not found: {}", ckpt.display()));
    }
    Ok(Box::new(FixstateInferEngine::load(ckpt)?))
}

pub fn latest_ckpt() -> Option<PathBuf> {
    // Historical default dir, overridable so the crate is usable anywhere:
    // $FIXSTATE_CKPT_DIR, then $HLG_CKPT_DIR (name kept from the original
    // hlg tooling), then the original G: drive location.
    let dir = std::env::var_os("FIXSTATE_CKPT_DIR")
        .or_else(|| std::env::var_os("HLG_CKPT_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"G:\hlg_data\rust_gpu_run7"));
    let dir = dir.as_path();
    let mut best: Option<(SystemTime, PathBuf)> = None;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            if n.starts_with("ckpt_final_") && n.ends_with(".hlgbin") {
                if let Ok(m) = e.metadata().and_then(|m| m.modified()) {
                    // Skip a checkpoint still being written (training
                    // saves every ~9 min; load would read a partial file).
                    if m.elapsed().map(|d| d.as_secs() < 30).unwrap_or(false) {
                        continue;
                    }
                    if best.as_ref().map(|(t, _)| m > *t).unwrap_or(true) {
                        best = Some((m, e.path()));
                    }
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

// ---------------------------------------------------------------- worker
pub enum Cmd {
    User(String, f32, usize),
    Approve(u64, bool),
    SetPersona(String),
    ProposeRoutines,
    Shutdown,
}

pub enum Event {
    Ready(String),
    Token(String),
    ToolAsk(u64, String),
    ToolResult(u64, String, String, bool),
    TimerFired(String),
    RoutineFired(String, String),
    RoutinesProposed(Vec<(String, String)>),
    AssistantDone(String),
    Error(String),
}

pub struct Worker {
    lm: Box<dyn InferEngine>,
    tok: BpeTokenizer,
    tools: Tools,
    rng: Rng,
    state: Option<InferState>,
    started: bool,
    next_id: u64,
    inbox: Receiver<Cmd>,
    auto_approve: Option<bool>,
    interactive_stdin: bool,
    persona: String,
}


impl Worker {
    pub fn new(
        lm: Box<dyn InferEngine>,
        tok: BpeTokenizer,
        tools: Tools,
        inbox: Receiver<Cmd>,
        auto_approve: Option<bool>,
        interactive_stdin: bool,
    ) -> Self {
        Self {
            lm,
            tok,
            tools,
            rng: Rng(12345),
            state: None,
            started: false,
            next_id: 1,
            inbox,
            auto_approve,
            interactive_stdin,
            persona: String::new(),
        }
    }

    pub fn reset_session(&mut self) {
        self.state = None;
        self.started = false;
    }

    pub fn set_persona(&mut self, persona: String) {
        self.persona = persona;
        // fresh session state so the new persona conditions the next turn
        self.state = None;
        self.started = false;
    }

    fn system_text(&self) -> String {
        if self.persona.is_empty() {
            SYSTEM_PROMPT.to_string()
        } else {
            format!("{SYSTEM_PROMPT} {}", self.persona)
        }
    }

    /// Ask the model to propose its own daily routines; parse HH:MM lines.
    pub fn propose_routines(&mut self, tx: &Sender<Event>) {
        let lead = format!(
            "{}\nUser: Suggest 5 daily routines for yourself. Reply with lines in the format HH:MM | task, one per line, nothing else.\nAssistant:",
            self.system_text()
        );
        let mut logits = match self.feed_text(&lead) {
            Ok(l) => l,
            Err(e) => {
                let _ = tx.send(Event::Error(e));
                return;
            }
        };
        let mut text = String::new();
        for _ in 0..220 {
            let id = sample(&logits, 0.8, 40, &mut self.rng);
            text.push_str(&self.tok.decode_concat(&[id]));
            if text.contains("User:") {
                break;
            }
            match self.feed_ids(&[id]) {
                Ok(l) => logits = l,
                Err(e) => {
                    self.state = None;
                    self.started = false;
                    let _ = tx.send(Event::Error(e));
                    return;
                }
            }
        }
        // reset session state so proposal tokens don't pollute the chat
        self.state = None;
        self.started = false;
        let routines = crate::agent_tools::parse_routine_suggestions(&text);
        let _ = tx.send(Event::RoutinesProposed(routines));
    }

    fn feed_ids(&mut self, ids: &[usize]) -> Result<Vec<f32>, String> {
        if ids.is_empty() {
            return Err("cannot feed an empty token sequence to the model".into());
        }
        // The engine returns last-position logits directly (the original
        // sliced `logits[(ids.len() - 1) * vocab..]` out of HLGLM::forward).
        let out = self.lm.forward(ids, self.state.as_ref())?;
        self.state = Some(out.state);
        self.started = true;
        Ok(out.logits)
    }

    fn feed_text(&mut self, text: &str) -> Result<Vec<f32>, String> {
        let ids = self.tok.encode(text);
        self.feed_ids(&ids)
    }

    fn ask_approve(&mut self, id: u64, line: &str) -> bool {
        if let Some(a) = self.auto_approve {
            return a;
        }
        if self.interactive_stdin {
            eprint!("  [tool #{id}] {line} — allow? (y/n) ");
            use std::io::Write;
            let _ = std::io::stderr().flush();
            let mut s = String::new();
            if std::io::stdin().read_line(&mut s).is_ok() {
                let t = s.trim().to_lowercase();
                return t == "y" || t == "yes" || t == "evet";
            }
            return false;
        }
        match self.inbox.recv() {
            Ok(Cmd::Approve(rid, ok)) if rid == id => ok,
            _ => false,
        }
    }

    pub fn run_turn(&mut self, user_text: &str, temp: f32, topk: usize, tx: &Sender<Event>) -> String {
        let trimmed = user_text.trim();
        if trimmed.starts_with('!') {
            let res = self.tools.execute(trimmed);
            let _ = tx.send(Event::ToolResult(0, trimmed.to_string(), res.clone(), true));
            let _ = tx.send(Event::AssistantDone(res.clone()));
            return res;
        }
        if let Some(rest) = trimmed.strip_prefix("not al:") {
            let line = format!("!note {}", rest.trim());
            let res = self.tools.execute(&line);
            let _ = tx.send(Event::ToolResult(0, line, res.clone(), true));
            let _ = tx.send(Event::AssistantDone(res.clone()));
            return res;
        }
        if let Some(rest) = trimmed.strip_prefix("hesapla:") {
            let line = format!("!calc {}", rest.trim());
            let res = self.tools.execute(&line);
            let _ = tx.send(Event::ToolResult(0, line, res.clone(), true));
            let _ = tx.send(Event::AssistantDone(res.clone()));
            return res;
        }

        let lead = if self.started {
            format!("\nUser: {user_text}\nAssistant:")
        } else {
            format!("{}\nUser: {user_text}\nAssistant:", self.system_text())
        };
        let mut logits = match self.feed_text(&lead) {
            Ok(l) => l,
            Err(e) => {
                let _ = tx.send(Event::Error(e));
                return String::new();
            }
        };
        let mut reply_text = String::new();
        let mut seg_pieces: Vec<String> = Vec::new();
        let mut tool_rounds = 0;

        for _step in 0..260 {
            let id = sample(&logits, temp, topk, &mut self.rng);
            let piece = self.tok.decode(&[id]);
            let _ = tx.send(Event::Token(piece.clone()));
            reply_text.push_str(&piece);
            seg_pieces.push(self.tok.decode_concat(&[id]));
            let concat: String = seg_pieces.concat();
            if concat.contains("User:") || concat.contains("You are HLG") {
                break;
            }
            if let Some((_, call, terminated)) =
                crate::agent_tools::find_tool_call(&seg_pieces)
            {
                if !terminated {
                    match self.feed_ids(&[id]) {
                        // Advance the model state with this token; the
                        // returned logits are overwritten by the RESULT
                        // feed below on every path out of this branch.
                        Ok(_) => {}
                        Err(e) => {
                            let _ = tx.send(Event::Error(e));
                            break;
                        }
                    }
                }
                if tool_rounds >= 4 {
                    match self.feed_text("RESULT: tool limit reached Assistant:") {
                        Ok(l) => logits = l,
                        Err(e) => {
                            let _ = tx.send(Event::Error(e));
                            break;
                        }
                    }
                    seg_pieces.clear();
                    tool_rounds += 1;
                    continue;
                }
                tool_rounds += 1;
                let tid = self.next_id;
                self.next_id += 1;
                let _ = tx.send(Event::ToolAsk(tid, call.clone()));
                if self.ask_approve(tid, &call) {
                    let res = self.tools.execute(&call);
                    let _ = self.tools.append_line_pub(
                        "events.log",
                        &format!("{} TOOL {call} => {res}", now_local_str(self.tools.tz_offset)),
                    );
                    let _ = tx.send(Event::ToolResult(tid, call, res.clone(), true));
                    match self.feed_text(&format!("RESULT: {res} Assistant:")) {
                        Ok(l) => logits = l,
                        Err(e) => {
                            let _ = tx.send(Event::Error(e));
                            break;
                        }
                    }
                } else {
                    let _ = self.tools.append_line_pub(
                        "events.log",
                        &format!("{} TOOL-DENIED {call}", now_local_str(self.tools.tz_offset)),
                    );
                    let _ = tx.send(Event::ToolResult(tid, call, "denied by user".into(), false));
                    match self.feed_text("RESULT: denied by user Assistant:") {
                        Ok(l) => logits = l,
                        Err(e) => {
                            let _ = tx.send(Event::Error(e));
                            break;
                        }
                    }
                }
                seg_pieces.clear();
                continue;
            }
            match self.feed_ids(&[id]) {
                Ok(l) => logits = l,
                Err(e) => {
                    let _ = tx.send(Event::Error(e));
                    break;
                }
            }
        }
        let cut = reply_text
            .find("User :")
            .or_else(|| reply_text.find("User:"))
            .unwrap_or(reply_text.len());
        let final_text = reply_text[..cut].trim().to_string();
        let _ = tx.send(Event::AssistantDone(final_text.clone()));
        final_text
    }
}

pub fn worker_loop(
    ckpt: PathBuf,
    tok_path: PathBuf,
    tools: Tools,
    inbox: Receiver<Cmd>,
    tx: Sender<Event>,
    auto_approve: Option<bool>,
    interactive_stdin: bool,
) {
    let lm = match std::panic::catch_unwind(|| load_lm(&ckpt)) {
        Ok(Ok(m)) => m,
        Ok(Err(e)) => {
            let _ = tx.send(Event::Error(format!("model load failed: {e}")));
            return;
        }
        Err(_) => {
            let _ = tx.send(Event::Error(format!("model load failed: {}", ckpt.display())));
            return;
        }
    };
    if !lm.is_wired() {
        let _ = tx.send(Event::Error(format!(
            "{} (model: {})",
            crate::infer::NOT_WIRED_MESSAGE,
            ckpt.display()
        )));
        return;
    }
    let tok = match BpeTokenizer::from_file(tok_path.to_str().unwrap_or("")) {
        Ok(t) => t,
        Err(e) => {
            let _ = tx.send(Event::Error(format!("tokenizer load failed: {e}")));
            return;
        }
    };
    let _ = tx.send(Event::Ready(format!(
        "{} (d={}, vocab={})",
        ckpt.file_name().unwrap_or_default().to_string_lossy(),
        lm.d_model(),
        lm.vocab()
    )));
    {
        let tools2 = tools.clone();
        let tx2 = tx.clone();
        std::thread::spawn(move || {
            let mut fired_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
            loop {
                for f in tools2.poll_due() {
                    let _ = tx2.send(Event::TimerFired(f.clone()));
                    let _ = tools2.append_line_pub(
                        "events.log",
                        &format!("{} FIRED {f}", now_local_str(tools2.tz_offset)),
                    );
                }
                // per-bot routines from bots.json
                let now = now_local_str(tools2.tz_offset);
                if now.len() >= 16 {
                    let (today, hm) = (&now[..10], &now[11..16]);
                    let state = crate::agent_tools::BotsState::load(&tools2.dir);
                    for bot in &state.bots {
                        for r in &bot.routines {
                            if !r.enabled || r.time != hm {
                                continue;
                            }
                            let key = format!("{}|{}", r.id, today);
                            if fired_keys.insert(key) {
                                let _ = tx2.send(Event::RoutineFired(bot.name.clone(), r.text.clone()));
                                let _ = tools2.append_line_pub(
                                    "events.log",
                                    &format!(
                                        "{} ROUTINE {} | {}",
                                        now_local_str(tools2.tz_offset),
                                        bot.name,
                                        r.text
                                    ),
                                );
                            }
                        }
                    }
                }
                std::thread::sleep(Duration::from_secs(20));
            }
        });
    }
    let mut w = Worker::new(lm, tok, tools, inbox, auto_approve, interactive_stdin);
    while let Ok(cmd) = w.inbox.recv() {
        match cmd {
            Cmd::User(text, temp, topk) => {
                w.run_turn(&text, temp, topk, &tx);
            }
            Cmd::SetPersona(p) => w.set_persona(p),
            Cmd::ProposeRoutines => w.propose_routines(&tx),
            Cmd::Shutdown => break,
            Cmd::Approve(_, _) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::StubInferEngine;

    fn test_worker(tag: &str) -> (Worker, Sender<Event>, Receiver<Event>, PathBuf) {
        let base = std::env::temp_dir()
            .join(format!("fixstate-bot-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let home = base.join("home");
        let dir = base.join("data");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        let tools = Tools {
            dir,
            home,
            tz_offset: 0,
        };
        let tok = BpeTokenizer::from_json_str(
            r#"{"model":{"vocab":{"<unk>":0},"merges":[],"unk_token":"<unk>"}}"#,
        )
        .unwrap();
        let (_cmd_tx, cmd_rx) = std::sync::mpsc::channel::<Cmd>();
        let (ev_tx, ev_rx) = std::sync::mpsc::channel::<Event>();
        let worker = Worker::new(
            Box::new(StubInferEngine::new("unused.hlgbin")),
            tok,
            tools,
            cmd_rx,
            Some(true),
            false,
        );
        (worker, ev_tx, ev_rx, base)
    }

    fn drain(rx: &Receiver<Event>) -> Vec<Event> {
        let mut out = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            out.push(ev);
        }
        out
    }

    #[test]
    fn sample_greedy_and_empty() {
        let mut rng = Rng(1);
        assert_eq!(sample(&[1.0, 5.0, 2.0], 0.0, 0, &mut rng), 1);
        assert_eq!(sample(&[], 0.8, 0, &mut rng), 0);
    }

    #[test]
    fn load_lm_missing_file_errors() {
        let missing = std::env::temp_dir().join("fixstate-bot-no-such-model.hlgbin");
        let err = match load_lm(&missing) {
            Ok(_) => panic!("missing checkpoint must not load"),
            Err(e) => e,
        };
        assert!(err.contains("not found"), "err={err}");
    }

    #[test]
    fn tool_shortcut_needs_no_model() {
        let (mut w, ev_tx, ev_rx, base) = test_worker("shortcut");
        let out = w.run_turn("!calc 12*34", 0.0, 40, &ev_tx);
        assert!(out.contains("408"), "out={out}");
        let events = drain(&ev_rx);
        assert!(
            events.iter().any(|e| matches!(e, Event::AssistantDone(_))),
            "expected AssistantDone"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn generation_reports_not_wired() {
        let (mut w, ev_tx, ev_rx, base) = test_worker("notwired");
        let out = w.run_turn("merhaba", 0.0, 40, &ev_tx);
        assert_eq!(out, "");
        let events = drain(&ev_rx);
        let saw_not_wired = events.iter().any(|e| match e {
            Event::Error(msg) => msg.contains("not wired"),
            _ => false,
        });
        assert!(saw_not_wired, "expected a not-wired Error event");
        let _ = std::fs::remove_dir_all(&base);
    }
}


