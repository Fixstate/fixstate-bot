//! Agent tools: sandboxed local routines (notes, reminders, timers,
//! calc, file search/read) used by the HLG Agent harness.

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------- time
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn local_offset_secs() -> i64 {
    // NOTE: Now/UtcNow UnixTimeSeconds differ by ~0 (same instant); the
    // UTC offset is DateTimeOffset::Now.Offset. Getting this wrong made
    // every wall-clock time (time_now, routines) show UTC instead of local.
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "([int][DateTimeOffset]::Now.Offset.TotalSeconds)",
        ])
        .output();
    match out {
        Ok(o) => String::from_utf8_lossy(&o.stdout).trim().parse::<i64>().unwrap_or(0),
        Err(_) => 0,
    }
}

pub fn now_local_str(offset: i64) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
        + offset;
    let days = secs.div_euclid(86400);
    let tod = secs.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}", tod / 3600, (tod % 3600) / 60)
}

// ---------------------------------------------------------------- calc
struct CalcParser {
    chars: Vec<char>,
    pos: usize,
}
impl CalcParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn expr(&mut self) -> Result<f64, String> {
        let mut v = self.term()?;
        loop {
            match self.peek() {
                Some('+') => {
                    self.pos += 1;
                    v += self.term()?;
                }
                Some('-') => {
                    self.pos += 1;
                    v -= self.term()?;
                }
                _ => return Ok(v),
            }
        }
    }
    fn term(&mut self) -> Result<f64, String> {
        let mut v = self.factor()?;
        loop {
            match self.peek() {
                Some('*') => {
                    self.pos += 1;
                    v *= self.factor()?;
                }
                Some('/') => {
                    self.pos += 1;
                    let d = self.factor()?;
                    if d == 0.0 {
                        return Err("division by zero".into());
                    }
                    v /= d;
                }
                _ => return Ok(v),
            }
        }
    }
    fn factor(&mut self) -> Result<f64, String> {
        while self.peek() == Some(' ') {
            self.pos += 1;
        }
        match self.peek() {
            Some('-') => {
                self.pos += 1;
                Ok(-self.factor()?)
            }
            Some('(') => {
                self.pos += 1;
                let v = self.expr()?;
                if self.peek() != Some(')') {
                    return Err("expected )".into());
                }
                self.pos += 1;
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => {
                let start = self.pos;
                while matches!(self.peek(), Some(c) if c.is_ascii_digit() || c == '.') {
                    self.pos += 1;
                }
                let s: String = self.chars[start..self.pos].iter().collect();
                s.parse::<f64>().map_err(|_| format!("bad number {s}"))
            }
            other => Err(format!("unexpected {other:?}")),
        }
    }
}

// ---------------------------------------------------------------- bots
#[derive(Clone, Debug, PartialEq)]
pub struct Routine {
    pub id: u64,
    pub time: String,
    pub text: String,
    pub enabled: bool,
}

#[derive(Clone, Debug)]
pub struct BotProfile {
    pub id: u64,
    pub name: String,
    pub persona: String,
    pub temp: f32,
    pub topk: usize,
    pub routines: Vec<Routine>,
}

#[derive(Clone, Debug)]
pub struct BotsState {
    pub bots: Vec<BotProfile>,
    pub active: u64,
    pub next_id: u64,
    pub next_routine_id: u64,
}

pub const BOT_PRESETS: [(&str, &str); 4] = [
    ("Genel Asistan", ""),
    (
        "Yazılımcı",
        "You are a senior software engineer assistant. Prefer concrete code and short explanations.",
    ),
    (
        "Öğretmen",
        "You are a patient tutor. Explain step by step in simple language.",
    ),
    (
        "Günlük Planlayıcı",
        "You are a daily planner. Be concise and checklist-oriented.",
    ),
];

impl BotsState {
    pub fn defaults() -> Self {
        let mut bots = Vec::new();
        for (i, (name, persona)) in BOT_PRESETS.iter().enumerate() {
            bots.push(BotProfile {
                id: (i + 1) as u64,
                name: name.to_string(),
                persona: persona.to_string(),
                temp: 0.8,
                topk: 40,
                routines: Vec::new(),
            });
        }
        Self {
            bots,
            active: 1,
            next_id: 5,
            next_routine_id: 1,
        }
    }

    pub fn load(dir: &Path) -> Self {
        let path = dir.join("bots.json");
        if let Ok(s) = std::fs::read_to_string(&path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
                if let Some(st) = Self::from_json(&v) {
                    return st;
                }
            }
        }
        Self::defaults()
    }

    pub fn save(&self, dir: &Path) {
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join("bots.json"), self.to_json().to_string());
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "active": self.active,
            "next_id": self.next_id,
            "next_routine_id": self.next_routine_id,
            "bots": self.bots.iter().map(|b| serde_json::json!({
                "id": b.id,
                "name": b.name,
                "persona": b.persona,
                "temp": b.temp,
                "topk": b.topk,
                "routines": b.routines.iter().map(|r| serde_json::json!({
                    "id": r.id, "time": r.time, "text": r.text, "enabled": r.enabled
                })).collect::<Vec<_>>()
            })).collect::<Vec<_>>()
        })
    }

    pub fn from_json(v: &serde_json::Value) -> Option<Self> {
        let arr = v.get("bots")?.as_array()?;
        let mut bots = Vec::new();
        for b in arr {
            let routines = b
                .get("routines")
                .and_then(|r| r.as_array())
                .map(|rs| {
                    rs.iter()
                        .filter_map(|r| {
                            Some(Routine {
                                id: r.get("id")?.as_u64()?,
                                time: r.get("time")?.as_str()?.to_string(),
                                text: r.get("text")?.as_str()?.to_string(),
                                enabled: r.get("enabled").and_then(|e| e.as_bool()).unwrap_or(true),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            bots.push(BotProfile {
                id: b.get("id")?.as_u64()?,
                name: b.get("name")?.as_str()?.to_string(),
                persona: b.get("persona").and_then(|p| p.as_str()).unwrap_or("").to_string(),
                temp: b.get("temp").and_then(|t| t.as_f64()).unwrap_or(0.8) as f32,
                topk: b.get("topk").and_then(|t| t.as_u64()).unwrap_or(40) as usize,
                routines,
            });
        }
        if bots.is_empty() {
            return None;
        }
        Some(Self {
            active: v.get("active").and_then(|a| a.as_u64()).unwrap_or(bots[0].id),
            next_id: v.get("next_id").and_then(|n| n.as_u64()).unwrap_or(5),
            next_routine_id: v.get("next_routine_id").and_then(|n| n.as_u64()).unwrap_or(1),
            bots,
        })
    }

    pub fn active_bot(&self) -> Option<&BotProfile> {
        self.bots.iter().find(|b| b.id == self.active)
    }

    pub fn active_bot_mut(&mut self) -> Option<&mut BotProfile> {
        let id = self.active;
        self.bots.iter_mut().find(|b| b.id == id)
    }

    pub fn add_bot(&mut self) -> BotProfile {
        let preset = BOT_PRESETS[(self.next_id as usize - 1) % BOT_PRESETS.len()];
        let bot = BotProfile {
            id: self.next_id,
            name: preset.0.to_string(),
            persona: preset.1.to_string(),
            temp: 0.8,
            topk: 40,
            routines: Vec::new(),
        };
        self.next_id += 1;
        self.bots.push(bot.clone());
        self.active = bot.id;
        bot
    }

    pub fn add_routine(&mut self, bot_id: u64, time: &str, text: &str) -> Option<Routine> {
        let r = Routine {
            id: self.next_routine_id,
            time: time.trim().to_string(),
            text: text.trim().to_string(),
            enabled: true,
        };
        self.next_routine_id += 1;
        let bot = self.bots.iter_mut().find(|b| b.id == bot_id)?;
        bot.routines.push(r.clone());
        Some(r)
    }

    pub fn update_routine(&mut self, bot_id: u64, rid: u64, time: &str, text: &str) -> bool {
        if let Some(bot) = self.bots.iter_mut().find(|b| b.id == bot_id) {
            if let Some(r) = bot.routines.iter_mut().find(|r| r.id == rid) {
                r.time = time.trim().to_string();
                r.text = text.trim().to_string();
                return true;
            }
        }
        false
    }

    pub fn remove_routine(&mut self, bot_id: u64, rid: u64) -> bool {
        if let Some(bot) = self.bots.iter_mut().find(|b| b.id == bot_id) {
            let before = bot.routines.len();
            bot.routines.retain(|r| r.id != rid);
            return bot.routines.len() != before;
        }
        false
    }
}

/// Parse "HH:MM | text" routine suggestions from model output.
/// Generation drops whitespace/newlines (whitespace BPE), so the
/// text usually arrives glued like "08:00|task a11:00|task b":
/// scan for every valid HH:MM (not preceded by a digit) anywhere
/// in the text and take the segment up to the next time as the task.
pub fn parse_routine_suggestions(text: &str) -> Vec<(String, String)> {
    let b = text.as_bytes();
    let mut cands: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i + 5 <= b.len() {
        if b[i].is_ascii_digit()
            && b[i + 1].is_ascii_digit()
            && b[i + 2] == b':'
            && b[i + 3].is_ascii_digit()
            && b[i + 4].is_ascii_digit()
        {
            let prev_ok = i == 0 || !b[i - 1].is_ascii_digit();
            let hh: u32 = text[i..i + 2].parse().unwrap_or(99);
            let mm: u32 = text[i + 3..i + 5].parse().unwrap_or(99);
            if prev_ok && hh <= 23 && mm <= 59 {
                cands.push(i);
                i += 5;
                continue;
            }
        }
        i += 1;
    }
    let mut out = Vec::new();
    for (k, &pos) in cands.iter().enumerate() {
        let end = if k + 1 < cands.len() { cands[k + 1] } else { text.len() };
        let mut seg = &text[pos + 5..end];
        if let Some(u) = seg.find("User:") {
            seg = &seg[..u];
        }
        if let Some(u) = seg.find("Assistant:") {
            seg = &seg[..u];
        }
        let seg = seg
            .trim()
            .trim_start_matches([' ', '|', '-', ':', '•', '*'])
            .trim()
            .trim_end_matches(['-', '|', ':', '•', '*'])
            .trim();
        if !seg.is_empty() {
            out.push((text[pos..pos + 5].to_string(), seg.to_string()));
        }
    }
    out
}

pub const SYSTEM_PROMPT: &str = "You are HLG Assistant, a helpful local AI assistant. Answer briefly and helpfully. To use a tool, output a line starting with ! such as: !note buy milk, !calc 12*3, !time_now, !remind 2026-12-20 09:00 call mom, !timer 10 tea, !search_files report. After a tool result line starting with RESULT: you may continue your answer.";

pub const TOOL_NAMES: [&str; 11] = [
    "note", "calc", "time_now", "remind", "timer", "search_files", "list_dir", "read_file",
    "open", "notes", "reminders",
];

/// Scan generated token pieces (whitespace-dropped token space) for a
/// tool call: a piece starting with '!' at the start of the segment or
/// right after a ':'/'.'-ending piece, followed by a known tool name,
/// terminated by a RESULT marker (or 40-token fallback).
/// Returns (start_piece_idx, call_text, terminated_by_result).
pub fn find_tool_call(pieces: &[String]) -> Option<(usize, String, bool)> {
    for (i, piece) in pieces.iter().enumerate() {
        if !piece.starts_with('!') {
            continue;
        }
        let prev_ok = i == 0 || pieces[i - 1].ends_with(':') || pieces[i - 1].ends_with('.');
        if !prev_ok {
            continue;
        }
        let cand: String = pieces[i..].concat();
        let rest = cand.strip_prefix('!')?;
        // Longest tool-name prefix match (whitespace-dropped token
        // space glues args to the tool name, e.g. "!notebuymilk").
        let matched = TOOL_NAMES
            .iter()
            .filter(|t| rest.starts_with(**t))
            .max_by_key(|t| t.len())
            .is_some();
        if !matched {
            continue;
        }
        if let Some(pos) = cand.find("RESULT") {
            return Some((i, cand[..pos].trim().to_string(), true));
        }
        if pieces.len() - i >= 40 {
            return Some((i, cand.trim().to_string(), false));
        }
        // candidate pending more tokens for terminator; caller keeps generating
        return None;
    }
    None
}

pub fn calc(expr: &str) -> Result<f64, String> {
    let mut p = CalcParser {
        chars: expr.chars().collect(),
        pos: 0,
    };
    let v = p.expr()?;
    while p.peek() == Some(' ') {
        p.pos += 1;
    }
    if p.pos != p.chars.len() {
        return Err("trailing characters".into());
    }
    Ok(v)
}

// ---------------------------------------------------------------- tools
#[derive(Clone)]
pub struct Tools {
    pub dir: PathBuf,
    pub home: PathBuf,
    pub tz_offset: i64,
}

impl Tools {
    pub fn append_line_pub(&self, file: &str, line: &str) -> std::io::Result<()> {
        self.append_line(file, line)
    }

    fn append_line(&self, file: &str, line: &str) -> std::io::Result<()> {
        use std::io::Write;
        std::fs::create_dir_all(&self.dir)?;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join(file))?;
        writeln!(f, "{line}")
    }

    fn sandbox(&self, p: &Path) -> Option<PathBuf> {
        let abs = if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.home.join(p)
        };
        let canon = abs.canonicalize().ok()?;
        let home_canon = self.home.canonicalize().ok()?;
        if canon.starts_with(&home_canon) {
            Some(canon)
        } else {
            None
        }
    }

    pub fn execute(&self, line: &str) -> String {
        let line = line.trim().trim_start_matches('!');
        // Split longest known tool-name prefix (args may be glued to the
        // tool name in whitespace-dropped token space, e.g. "!calc12*34").
        let (cmd, arg_owned): (&str, String) = match TOOL_NAMES
            .iter()
            .filter(|t| line.starts_with(**t))
            .max_by_key(|t| t.len())
        {
            Some(t) => (t, line[t.len()..].trim().to_string()),
            None => {
                let mut parts = line.splitn(2, ' ');
                (parts.next().unwrap_or(""), parts.next().unwrap_or("").trim().to_string())
            }
        };
        let arg = arg_owned.as_str();
        match cmd {
            "note" => match self.append_line(
                "notes.txt",
                &format!("{} | {}", now_local_str(self.tz_offset), arg),
            ) {
                Ok(_) => format!("note saved: {arg}"),
                Err(e) => format!("error saving note: {e}"),
            },
            "remind" => {
                // Accept spaced ("2026-12-20 09:00 text") and glued
                // ("2026-12-2009:00text") forms.
                let parsed: Option<(String, String)> = if arg.len() > 16
                    && arg.as_bytes().get(4) == Some(&b'-')
                    && arg.as_bytes().get(10) == Some(&b' ')
                {
                    Some((arg[..16].to_string(), arg[17..].trim().to_string()))
                } else if arg.len() > 15
                    && arg.as_bytes().get(4) == Some(&b'-')
                    && arg.as_bytes().get(7) == Some(&b'-')
                    && arg.as_bytes().get(12) == Some(&b':')
                    && arg[..4].chars().all(|c| c.is_ascii_digit())
                {
                    Some((
                        format!("{} {}", &arg[..10], &arg[10..15]),
                        arg[15..].trim().to_string(),
                    ))
                } else {
                    None
                };
                match parsed {
                    Some((when, text)) => {
                        match self.append_line("reminders.txt", &format!("{when}|{text}")) {
                            Ok(_) => format!("reminder set for {when}: {text}"),
                            Err(e) => format!("error: {e}"),
                        }
                    }
                    None => "usage: !remind YYYY-MM-DD HH:MM <text>".into(),
                }
            }
            "timer" => {
                // Accept "!timer 10 tea" and glued "!timer10tea".
                let digit_end = arg.find(|c: char| !c.is_ascii_digit()).unwrap_or(arg.len());
                let (mins_s, label) = if digit_end == 0 {
                    match arg.split_once(' ') {
                        Some((m, l)) => (m, l),
                        None => (arg, "timer"),
                    }
                } else if digit_end < arg.len() {
                    // split at digit boundary; label is the rest (skip one space)
                    (&arg[..digit_end], arg[digit_end..].trim_start())
                } else {
                    (arg, "timer")
                };
                match mins_s.parse::<u64>() {
                    Ok(mins) if mins <= 24 * 60 => {
                        let when = now_local_str(self.tz_offset + (mins as i64) * 60);
                        let _ = self.append_line("timers.txt", &format!("{when}|{label}"));
                        format!("timer set for {mins} minutes ({label})")
                    }
                    _ => "usage: !timer <minutes 0-1440> [label]".into(),
                }
            }
            "calc" => match calc(arg) {
                Ok(v) => format!("{arg} = {v}"),
                Err(e) => format!("calc error: {e}"),
            },
            "time_now" => now_local_str(self.tz_offset),
            "reminders" => self.list_file("reminders.txt"),
            "notes" => self.list_file("notes.txt"),
            "search_files" => self.search_files(arg),
            "list_dir" => self.list_dir(arg),
            "read_file" => self.read_file(arg),
            "open" => self.open(arg),
            _ => format!("unknown tool: !{cmd}"),
        }
    }

    fn list_file(&self, file: &str) -> String {
        match std::fs::read_to_string(self.dir.join(file)) {
            Ok(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => format!("({file} is empty)"),
        }
    }

    fn search_files(&self, pat: &str) -> String {
        if pat.is_empty() {
            return "usage: !search_files <pattern>".into();
        }
        let needle = pat.to_lowercase();
        let mut hits: Vec<String> = Vec::new();
        for sub in ["Desktop", "Documents", "Downloads", "Pictures"] {
            let root = self.home.join(sub);
            if root.is_dir() {
                self.walk(&root, &needle, 0, &mut hits);
            }
            if hits.len() >= 20 {
                break;
            }
        }
        if hits.is_empty() {
            format!("no files matching '{pat}'")
        } else {
            hits.join("\n")
        }
    }

    fn walk(&self, dir: &Path, needle: &str, depth: u32, hits: &mut Vec<String>) {
        if depth > 3 || hits.len() >= 20 {
            return;
        }
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        for ent in entries.flatten() {
            let name = ent.file_name().to_string_lossy().to_string();
            if name.to_lowercase().contains(needle) {
                hits.push(ent.path().display().to_string());
                if hits.len() >= 20 {
                    return;
                }
            }
            let skip = matches!(
                name.as_str(),
                "target" | "node_modules" | ".git" | "AppData" | ".cargo" | ".rustup"
            );
            if !skip && ent.path().is_dir() {
                self.walk(&ent.path(), needle, depth + 1, hits);
            }
        }
    }

    fn list_dir(&self, arg: &str) -> String {
        let path = if arg.is_empty() {
            self.home.clone()
        } else {
            PathBuf::from(arg)
        };
        match self.sandbox(&path) {
            Some(p) => match std::fs::read_dir(&p) {
                Ok(rd) => {
                    let mut names: Vec<String> = rd
                        .flatten()
                        .map(|e| {
                            let n = e.file_name().to_string_lossy().to_string();
                            if e.path().is_dir() {
                                format!("{n}/")
                            } else {
                                n
                            }
                        })
                        .collect();
                    names.sort();
                    if names.is_empty() {
                        "(empty directory)".into()
                    } else {
                        names.join("\n")
                    }
                }
                Err(e) => format!("cannot list: {e}"),
            },
            None => "path outside home directory (sandboxed)".into(),
        }
    }

    fn read_file(&self, arg: &str) -> String {
        match self.sandbox(Path::new(arg)) {
            Some(p) => {
                let mut s = String::new();
                match std::fs::File::open(&p) {
                    Ok(f) => {
                        let _ = f.take(8192).read_to_string(&mut s);
                        if s.is_empty() {
                            "(empty or unreadable)".into()
                        } else {
                            s
                        }
                    }
                    Err(e) => format!("cannot read: {e}"),
                }
            }
            None => "path outside home directory (sandboxed)".into(),
        }
    }

    fn open(&self, arg: &str) -> String {
        if arg.is_empty() {
            return "usage: !open <path-or-url>".into();
        }
        match std::process::Command::new("cmd").args(["/C", "start", "", arg]).spawn() {
            Ok(_) => format!("opened {arg}"),
            Err(e) => format!("open failed: {e}"),
        }
    }

    pub fn poll_due(&self) -> Vec<String> {
        let now = now_local_str(self.tz_offset);
        let now_min = &now[..16.min(now.len())];
        let mut fired = Vec::new();
        for file in ["reminders.txt", "timers.txt"] {
            let path = self.dir.join(file);
            if let Ok(content) = std::fs::read_to_string(&path) {
                let mut keep: Vec<String> = Vec::new();
                let mut changed = false;
                for line in content.lines() {
                    if let Some((when, text)) = line.split_once('|') {
                        if when.trim() <= now_min {
                            fired.push(text.trim().to_string());
                            changed = true;
                            continue;
                        }
                    }
                    keep.push(line.to_string());
                }
                if changed {
                    let _ = std::fs::write(&path, keep.join("\n"));
                }
            }
        }
        fired
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tools(tag: &str) -> (Tools, PathBuf) {
        let base = std::env::temp_dir().join(format!("hlg-agent-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let home = base.join("home");
        let dir = base.join("data");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        (
            Tools {
                dir,
                home: home.clone(),
                tz_offset: 0,
            },
            base,
        )
    }

    #[test]
    fn calc_evaluates() {
        assert_eq!(calc("12*34+5").unwrap(), 413.0);
        assert_eq!(calc("(2+3)*4").unwrap(), 20.0);
        assert_eq!(calc("-7/2").unwrap(), -3.5);
        assert!(calc("1/0").is_err());
        assert!(calc("2+").is_err());
        assert!(calc("abc").is_err());
    }

    #[test]
    fn note_and_remind_roundtrip() {
        let (tools, base) = test_tools("note");
        let r = tools.execute("!note yarin sut al");
        assert!(r.contains("note saved"), "{r}");
        let notes = std::fs::read_to_string(tools.dir.join("notes.txt")).unwrap();
        assert!(notes.contains("yarin sut al"), "{notes}");
        let r2 = tools.execute("!remind 2020-01-01 09:00 gecmis is");
        assert!(r2.contains("reminder set"), "{r2}");
        // past reminder must fire on poll
        let fired = tools.poll_due();
        assert!(fired.iter().any(|f| f.contains("gecmis is")), "fired={fired:?}");
        // and is removed afterwards
        let fired2 = tools.poll_due();
        assert!(fired2.is_empty(), "fired2={fired2:?}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn search_and_read_and_list() {
        let (tools, base) = test_tools("search");
        let docs = tools.home.join("Documents");
        std::fs::create_dir_all(&docs).unwrap();
        std::fs::write(docs.join("rapor2026.txt"), "merhaba dunya").unwrap();
        let found = tools.execute("!search_files rapor2026");
        assert!(found.contains("rapor2026.txt"), "found={found}");
        let read = tools.execute("!read_file Documents/rapor2026.txt");
        assert!(read.contains("merhaba dunya"), "read={read}");
        let list = tools.execute("!list_dir Documents");
        assert!(list.contains("rapor2026.txt"), "list={list}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sandbox_blocks_outside_home() {
        let (tools, base) = test_tools("sandbox");
        let r = tools.execute("!read_file ../secret.txt");
        assert!(r.contains("sandboxed"), "r={r}");
        let r2 = tools.execute("!list_dir ..");
        assert!(r2.contains("sandboxed"), "r2={r2}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn find_tool_call_detects() {
        let pieces: Vec<String> = ["!", "calc", "12", "*", "34", "RESULT", ":", "408"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (start, call, terminated) = find_tool_call(&pieces).expect("should detect");
        assert_eq!(start, 0);
        assert_eq!(call, "!calc12*34");
        assert!(terminated);
        // mid-line after colon
        let pieces2: Vec<String> = ["Assistant", ":", "!", "note", "buy", "milk", "RESULT"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (start2, call2, _) = find_tool_call(&pieces2).expect("detect2");
        assert_eq!(start2, 2);
        assert_eq!(call2, "!notebuymilk");
        // no tool
        assert!(find_tool_call(&["Hello".into(), "world".into()]).is_none());
        // unknown bang word is not a tool
        assert!(find_tool_call(&["!".into(), "zebra".into(), "RESULT".into()]).is_none());
    }

    #[test]
    fn glued_args_parse() {
        let (tools, base) = test_tools("glued");
        let r = tools.execute("!remind2026-12-2009:00callmom");
        assert!(r.contains("reminder set for 2026-12-20 09:00: callmom"), "{r}");
        let r2 = tools.execute("!timer10tea");
        assert!(r2.contains("timer set for 10 minutes (tea)"), "{r2}");
        let r3 = tools.execute("!calc12*34");
        assert!(r3.contains("408"), "{r3}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn local_offset_is_real() {
        let off = local_offset_secs();
        // real zone offsets are whole 15-minute steps within +-14h;
        // the old epoch-diff bug always returned ~0
        assert!(off.abs() <= 14 * 3600, "offset {off}");
        assert_eq!(off % 900, 0, "offset {off} not a 15-min step");
        let s = now_local_str(off);
        assert_eq!(s.len(), 16, "{s}");
        assert_eq!(&s[4..5], "-", "{s}");
    }

    #[test]
    fn bots_persist_and_routines() {
        let (tools, base) = test_tools("bots");
        let dir = tools.dir.clone();
        let st = BotsState::defaults();
        assert_eq!(st.bots.len(), 4);
        st.save(&dir);
        let loaded = BotsState::load(&dir);
        assert_eq!(loaded.bots.len(), 4);
        assert_eq!(loaded.active_bot().unwrap().name, "Genel Asistan");
        let mut st = loaded;
        let r = st.add_routine(1, "09:00", "günaydın mesajı").unwrap();
        assert!(st.update_routine(1, r.id, "09:30", "günaydın+plan"));
        st.save(&dir);
        let loaded2 = BotsState::load(&dir);
        let bot = loaded2.bots.iter().find(|b| b.id == 1).unwrap();
        assert_eq!(bot.routines.len(), 1);
        assert_eq!(bot.routines[0].time, "09:30");
        let mut st = loaded2;
        assert!(st.remove_routine(1, r.id));
        assert!(st.active_bot_mut().unwrap().routines.is_empty());
        let nb = st.add_bot();
        assert_eq!(nb.id, st.active);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn parse_suggestions_glued() {
        // whitespace-BPE generation glues routines together
        let txt = "08:00|Hava durumunu kontrol et11:00|Mesajları kontrol et13:00|Öğle molası için zamanlayıcı kur18:00|Günün özetini çıkar19:30|Aileyi araUser:";
        let v = parse_routine_suggestions(txt);
        assert_eq!(v.len(), 5, "{v:?}");
        assert_eq!(v[0], ("08:00".into(), "Hava durumunu kontrol et".into()));
        assert_eq!(v[1].0, "11:00");
        assert_eq!(v[4], ("19:30".into(), "Aileyi ara".into()));
        // digit-prefixed times (dates collapsed) are not candidates
        let txt2 = "tarih 2026-12-1417:21 ve 25:00 geçersiz 09:30|geçerli iş";
        let v2 = parse_routine_suggestions(txt2);
        assert_eq!(v2.len(), 1, "{v2:?}");
        assert_eq!(v2[0].0, "09:30");
    }

    #[test]
    fn parse_suggestions_filters() {
        let txt = "09:00 | Günaydın de\n- 18:30: Akşam özeti ver\njunk line\n25:00 | geçersiz\n12:05 - spor yap\nshort";
        let v = parse_routine_suggestions(txt);
        assert_eq!(v.len(), 3, "{v:?}");
        assert_eq!(v[0], ("09:00".into(), "Günaydın de".into()));
        assert_eq!(v[1].0, "18:30");
        assert_eq!(v[2].0, "12:05");
    }

    #[test]
    fn timer_and_time_now() {
        let (tools, base) = test_tools("timer");
        let t = tools.execute("!time_now");
        assert!(t.len() >= 16 && t.as_bytes().get(4) == Some(&b'-'), "t={t}");
        let r = tools.execute("!timer 0 hemen");
        assert!(r.contains("timer set"), "{r}");
        let fired = tools.poll_due();
        assert!(fired.iter().any(|f| f.contains("hemen")), "fired={fired:?}");
        let _ = std::fs::remove_dir_all(&base);
    }
}

