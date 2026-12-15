//! fixstate-bot — headless FixState agent CLI.
//!
//! Adapted from the headless mode of `hlg-core-rs`'s `src/bin/agent.rs`.
//! The GPUI desktop window from that binary is intentionally not ported:
//! this crate builds and runs anywhere (no GPU, no GUI toolkit), CPU-only.
//! One worker thread owns the model, tool calls require approval, and
//! tool results feed back into the conversation.
//!
//! Tools (one per line, starting with '!'):
//!   !note <text>                      append a note
//!   !remind <YYYY-MM-DD HH:MM> <text> schedule a reminder
//!   !timer <minutes> [label]          fire a timer notification
//!   !calc <expr>                      arithmetic evaluation
//!   !time_now                         current local time
//!   !search_files <pattern>           find files under home folders
//!   !list_dir <path>                  list a directory
//!   !read_file <path>                 read a text file (home-sandboxed)
//!   !open <path-or-url>               open with the OS default app
//!
//! Inference runs through the sibling `fixstate-infer` crate
//! (CPU-only `.hlgbin` loading, see `src/infer.rs`); no GPU is required.
//! Tool-only prompts (`!calc ...`, `!note ...`, ...) also run without a
//! model generation step.

use std::path::{Path, PathBuf};
use std::time::Duration;

use fixstate_bot::agent_runtime::{latest_ckpt, worker_loop, Cmd, Event};
use fixstate_bot::agent_tools::{local_offset_secs, Tools};

const USAGE: &str = "\
fixstate-bot — FixState agent (headless, CPU-only)

Usage:
  fixstate-bot --headless [--model <path|latest>] [--tokenizer <path>]
               [--app-dir <path>] [--temp <f>] [--topk <n>]
               [--prompt \"...\"] [--propose]
               [--auto-approve | --auto-deny]
  fixstate-bot --help

Options:
  --model <path|latest>  .hlgbin checkpoint (default: latest in the
                         checkpoint dir, overridable via FIXSTATE_CKPT_DIR)
  --tokenizer <path>     BPE tokenizer JSON (default: $FIXSTATE_TOKENIZER
                         or the historical G:\\hlg_data path)
  --app-dir <path>       data dir for notes/reminders/bots.json
                         (default: %LOCALAPPDATA%\\hlg-agent)
  --prompt \"...\"         run a single prompt, then exit
  --propose              ask the model to propose daily routines, then exit
  --auto-approve         approve every tool call without asking
  --auto-deny            deny every tool call without asking
  --temp <f>             sampling temperature (default 0.8)
  --topk <n>             top-k sampling (default 40)
  --headless             accepted for compatibility; this build is
                         headless-only (no GUI, no GPU required)
  -h, --help             show this help and exit

With no --prompt/--propose, prompts are read from stdin, one per line.
Lines starting with '!' run tools directly (e.g. !calc 12*3).

Note: generation runs on the fixstate-infer engine (CPU-only, .hlgbin
loading) via src/infer.rs; if the checkpoint is missing the worker
reports a clear load error instead of panicking.";

// ---------------------------------------------------------------- args
struct Args {
    ckpt: PathBuf,
    tok: PathBuf,
    app_dir: PathBuf,
    prompt: Option<String>,
    propose: bool,
    auto_approve: Option<bool>,
    temp: f32,
    topk: usize,
}

fn parse_args() -> Args {
    let a: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        a.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let ckpt = match get("--model") {
        Some(p) if p == "latest" => latest_ckpt().unwrap_or_else(|| PathBuf::from(p)),
        Some(p) => PathBuf::from(p),
        None => latest_ckpt()
            .unwrap_or_else(|| PathBuf::from(r"G:\hlg_data\rust_gpu_run7\ckpt_final.hlgbin")),
    };
    let tok = get("--tokenizer")
        .map(PathBuf::from)
        .or_else(|| std::env::var("FIXSTATE_TOKENIZER").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(r"G:\hlg_data\tokenizer_32768_dolma.json"));
    let app_dir = get("--app-dir").map(PathBuf::from).unwrap_or_else(|| {
        std::env::var("LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("hlg-agent"))
            .unwrap_or_else(|_| PathBuf::from("hlg-agent-data"))
    });
    Args {
        ckpt,
        tok,
        app_dir,
        prompt: get("--prompt"),
        propose: a.iter().any(|s| s == "--propose"),
        auto_approve: if a.iter().any(|s| s == "--auto-approve") {
            Some(true)
        } else if a.iter().any(|s| s == "--auto-deny") {
            Some(false)
        } else {
            None
        },
        temp: get("--temp").and_then(|s| s.parse().ok()).unwrap_or(0.8),
        topk: get("--topk").and_then(|s| s.parse().ok()).unwrap_or(40),
    }
}

fn make_tools(app_dir: &Path) -> Tools {
    let home = std::env::var("USERPROFILE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    Tools {
        dir: app_dir.to_path_buf(),
        home,
        tz_offset: local_offset_secs(),
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if argv.iter().any(|s| s == "--help" || s == "-h") {
        println!("{USAGE}");
        return;
    }
    if argv.len() < 2 {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }

    let args = parse_args();
    let _ = std::fs::create_dir_all(&args.app_dir);

    // Headless mode (the GPUI mode of the original binary is not ported).
    let (ev_tx, ev_rx) = std::sync::mpsc::channel::<Event>();
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<Cmd>();
    let _printer = {
        let ev_rx = ev_rx;
        std::thread::spawn(move || {
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    Event::Ready(s) => eprintln!("[ready] {s}"),
                    Event::Token(p) => {
                        print!("{p}");
                        use std::io::Write;
                        let _ = std::io::stdout().flush();
                    }
                    Event::ToolAsk(id, line) => eprintln!("\n[tool-ask #{id}] {line}"),
                    Event::ToolResult(id, line, res, ok) => eprintln!(
                        "[tool-result #{id} {}] {line} => {res}",
                        if ok { "ok" } else { "denied" }
                    ),
                    Event::TimerFired(t) => eprintln!("\n[timer] {t}"),
                    Event::RoutineFired(b, t) => eprintln!("\n[routine] {b}: {t}"),
                    Event::RoutinesProposed(list) => {
                        eprintln!("\n[routines-proposed {}]", list.len());
                        for (t, x) in &list {
                            eprintln!("  {t} | {x}");
                        }
                    }
                    Event::AssistantDone(_) => eprintln!(),
                    Event::Error(e) => eprintln!("[error] {e}"),
                }
            }
        })
    };
    let tools = make_tools(&args.app_dir);
    let tx = ev_tx.clone();
    let handle = std::thread::spawn(move || {
        worker_loop(
            args.ckpt.clone(),
            args.tok.clone(),
            tools,
            cmd_rx,
            tx,
            args.auto_approve,
            args.auto_approve.is_none(),
        );
    });
    match &args.prompt {
        Some(p) => {
            let _ = cmd_tx.send(Cmd::User(p.clone(), args.temp, args.topk));
        }
        None if args.propose => {
            let _ = cmd_tx.send(Cmd::ProposeRoutines);
        }
        None => {
            // interactive stdin REPL (approval prompts also read stdin)
            use std::io::BufRead;
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                match line {
                    Ok(l) => {
                        if cmd_tx.send(Cmd::User(l, args.temp, args.topk)).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }
    }
    let _ = cmd_tx.send(Cmd::Shutdown);
    drop(cmd_tx);
    let _ = handle.join();
    // printer exits when ev_tx clones drop (worker clones + poller thread
    // may linger; give it a moment then detach by process exit)
    std::thread::sleep(Duration::from_millis(300));
}
