//! ADR-0004 recovery in Rust. A probe for ADR-0009, not product code.
//! It shows the fixtures are language-neutral and gives the benchmark a native side.
//!   eventlog-probe check <fixtures/event-stream>
//!   eventlog-probe scan <envelope|value|strict> <events.jsonl>
//! envelope skips payload contents, value builds every object, strict also rejects duplicate keys at any depth.
use serde::de::{Deserializer, Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::ExitCode;

#[derive(Deserialize)]
struct Envelope {
    seq: u64,
    attempt: u64,
    #[allow(dead_code)]
    payload: IgnoredAny,
}

/// A fully built Value whose objects may not repeat a key.
struct Strict(Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Strict;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("JSON without duplicate keys")
            }
            fn visit_unit<E>(self) -> Result<Strict, E> {
                Ok(Strict(Value::Null))
            }
            fn visit_bool<E>(self, v: bool) -> Result<Strict, E> {
                Ok(Strict(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Strict, E> {
                Ok(Strict(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Strict, E> {
                Ok(Strict(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Strict, E> {
                Ok(Strict(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> Result<Strict, E> {
                Ok(Strict(v.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Strict, A::Error> {
                let mut out = Vec::new();
                while let Some(Strict(v)) = a.next_element()? {
                    out.push(v);
                }
                Ok(Strict(Value::Array(out)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Strict, A::Error> {
                let mut out = Map::new();
                while let Some((k, Strict(v))) = a.next_entry::<String, Strict>()? {
                    if out.insert(k, v).is_some() {
                        return Err(A::Error::custom("duplicate key"));
                    }
                }
                Ok(Strict(Value::Object(out)))
            }
        }
        d.deserialize_any(V)
    }
}

type Parse = fn(&str) -> Option<(u64, u64)>;

fn ids(v: &Value) -> Option<(u64, u64)> {
    Some((v.get("seq")?.as_u64()?, v.get("attempt")?.as_u64()?))
}
fn envelope(s: &str) -> Option<(u64, u64)> {
    serde_json::from_str::<Envelope>(s).ok().map(|e| (e.seq, e.attempt))
}
fn value(s: &str) -> Option<(u64, u64)> {
    ids(&serde_json::from_str(s).ok()?)
}
fn strict(s: &str) -> Option<(u64, u64)> {
    ids(&serde_json::from_str::<Strict>(s).ok()?.0)
}

fn recover(mut input: impl BufRead, parse: Parse) -> std::io::Result<Value> {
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
        let Some((seq, attempt)) = std::str::from_utf8(&line).ok().and_then(parse) else {
            return corrupt("mid_file_invalid_line", last_seq);
        };
        if seq <= last_seq {
            return corrupt("seq_regression", last_seq);
        }
        if seq != last_seq + 1 {
            return corrupt("seq_gap", last_seq);
        }
        if attempt < last_attempt {
            return corrupt("attempt_regression", last_seq);
        }
        (last_seq, last_attempt) = (seq, attempt);
        valid_len += n;
    }
}

fn scan(path: &Path, parse: Parse) -> Value {
    recover(BufReader::with_capacity(1 << 20, File::open(path).expect("open")), parse).expect("read")
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["scan", mode @ ("envelope" | "value" | "strict"), path] => {
            let parse = match mode {
                "envelope" => envelope,
                "value" => value,
                _ => strict as Parse,
            };
            println!("{}", scan(Path::new(path), parse));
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
                let got = scan(&dir.join(name), strict);
                let ok = want.iter().all(|(k, v)| &got[k] == v);
                println!("{} {name}", if ok { "ok  " } else { "FAIL" });
                failed += !ok as u32;
            }
            if failed == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        _ => {
            eprintln!("usage: eventlog-probe check <dir> | scan <envelope|value|strict> <file>");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_accepts_what_value_accepts_and_rejects_duplicates_at_depth() {
        let line = r#"{"seq":1,"attempt":2,"payload":{"a":[1,-2,3.5,null,true,"x\n"],"b":{}}}"#;
        assert_eq!(serde_json::from_str::<Strict>(line).unwrap().0, serde_json::from_str::<Value>(line).unwrap());
        assert_eq!((envelope(line), value(line), strict(line)), (Some((1, 2)), Some((1, 2)), Some((1, 2))));
        let nested = r#"{"seq":1,"attempt":1,"payload":{"a":1,"a":2}}"#;
        assert!(value(nested).is_some() && strict(nested).is_none());
    }

    #[test]
    fn strict_rejects_non_finite_and_non_integer_ids() {
        for bad in [r#"{"seq":1.0,"attempt":1}"#, r#"{"seq":true,"attempt":1}"#, r#"{"seq":1,"attempt":1,"x":1e999}"#, r#"{"seq":1,"attempt":1,"x":NaN}"#] {
            assert!(strict(bad).is_none(), "{bad}");
        }
    }
}
