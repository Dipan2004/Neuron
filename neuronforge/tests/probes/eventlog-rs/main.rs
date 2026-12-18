//! ADR-0004 recovery in Rust. A probe for ADR-0009, not product code.
//! It shows the fixtures are language-neutral and gives the benchmark a native side.
//!   eventlog-probe check <fixtures/event-stream>
//!   eventlog-probe scan <events.jsonl>
use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::ExitCode;

// shortcut: duplicate keys are caught in the envelope but not inside payload, add a strict visitor in neurond
#[derive(Deserialize)]
struct Envelope {
    seq: u64,
    attempt: u64,
    #[allow(dead_code)]
    payload: IgnoredAny,
}

fn recover(mut input: impl BufRead) -> std::io::Result<Value> {
    let (mut valid_len, mut last_seq, mut last_attempt) = (0u64, 0u64, 0u64);
    let mut line = Vec::new();
    let corrupt = |error: &str, last_seq: u64| Ok(json!({"status": "corrupt", "error": error, "last_seq": last_seq}));
    loop {
        line.clear();
        let n = input.read_until(b'\n', &mut line)? as u64;
        if line.last() != Some(&b'\n') {
            let status = if n == 0 { "clean" } else { "repaired" };
            return Ok(json!({"status": status, "last_seq": last_seq, "truncated_bytes": n, "valid_len": valid_len}));
        }
        let event = std::str::from_utf8(&line).ok().and_then(|s| serde_json::from_str::<Envelope>(s).ok());
        let Some(e) = event else { return corrupt("mid_file_invalid_line", last_seq) };
        if e.seq <= last_seq {
            return corrupt("seq_regression", last_seq);
        }
        if e.seq != last_seq + 1 {
            return corrupt("seq_gap", last_seq);
        }
        if e.attempt < last_attempt {
            return corrupt("attempt_regression", last_seq);
        }
        (last_seq, last_attempt) = (e.seq, e.attempt);
        valid_len += n;
    }
}

fn scan(path: &Path) -> Value {
    recover(BufReader::with_capacity(1 << 20, File::open(path).expect("open"))).expect("read")
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["scan", path] => {
            println!("{}", scan(Path::new(path)));
            ExitCode::SUCCESS
        }
        ["check", dir] => {
            let dir = Path::new(dir);
            let expect: Value = serde_json::from_slice(&std::fs::read(dir.join("expectations.json")).unwrap()).unwrap();
            let mut failed = 0;
            for (name, want) in expect.as_object().unwrap() {
                let mut want = want.as_object().unwrap().clone();
                want.remove("note");
                if let Some(r) = want.remove("valid_len_is_size_of") {
                    let len = std::fs::metadata(dir.join(r.as_str().unwrap())).unwrap().len();
                    want.insert("valid_len".into(), len.into());
                }
                let got = scan(&dir.join(name));
                let ok = want.iter().all(|(k, v)| &got[k] == v);
                println!("{} {name}", if ok { "ok  " } else { "FAIL" });
                failed += !ok as u32;
            }
            if failed == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        _ => {
            eprintln!("usage: eventlog-probe check <dir> | scan <file>");
            ExitCode::from(2)
        }
    }
}