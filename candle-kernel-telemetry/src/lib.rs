//! Opt-in, bounded process-local counters. No GPU operation or per-event I/O.
//! Read CANDLE_CUDA_KERNEL_TELEMETRY=1 before first use; snapshot after quiescing caller threads.
//! Counters record host evidence, not GPU completion or graph replay.
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};
pub const MAX_ROWS: usize = 4096;
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Event {
    Resolved,
    FunctionHit,
    FunctionMiss,
    ModuleLoaded,
    PlanHit,
    PlanMiss,
    PlanEvicted,
    PrepareError,
    Submitted,
    AdapterOk,
    AdapterError,
    FallbackSelected,
    Rejected,
}
const EVENTS: [&str; 13] = [
    "resolved",
    "function_hit",
    "function_miss",
    "module_loaded",
    "plan_hit",
    "plan_miss",
    "plan_evicted",
    "prepare_error",
    "submitted",
    "adapter_ok",
    "adapter_error",
    "fallback_selected",
    "rejected",
];
#[derive(Debug)]
struct Key {
    abi: String,
    operation: String,
    entry: String,
    sha256: String,
    target_cc: u32,
}
// Keep snapshot ordering, but compare borrowed values while finding an existing
// row. Only a new row may allocate strings for its key.
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct KeyRef<'a> {
    abi: &'a str,
    operation: &'a str,
    entry: &'a str,
    sha256: &'a str,
    target_cc: u32,
}
impl KeyRef<'_> {
    fn owned(self) -> Key {
        Key {
            abi: self.abi.to_owned(),
            operation: self.operation.to_owned(),
            entry: self.entry.to_owned(),
            sha256: self.sha256.to_owned(),
            target_cc: self.target_cc,
        }
    }
}
impl PartialEq for Key {
    fn eq(&self, rhs: &Self) -> bool {
        self.key_ref() == rhs.key_ref()
    }
}
impl Eq for Key {}
impl Ord for Key {
    fn cmp(&self, rhs: &Self) -> std::cmp::Ordering {
        self.key_ref().cmp(&rhs.key_ref())
    }
}
impl PartialOrd for Key {
    fn partial_cmp(&self, rhs: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(rhs))
    }
}
trait KeyIdentity {
    fn key_ref(&self) -> KeyRef<'_>;
}
impl KeyIdentity for Key {
    fn key_ref(&self) -> KeyRef<'_> {
        KeyRef {
            abi: &self.abi,
            operation: &self.operation,
            entry: &self.entry,
            sha256: &self.sha256,
            target_cc: self.target_cc,
        }
    }
}
impl KeyIdentity for KeyRef<'_> {
    fn key_ref(&self) -> KeyRef<'_> {
        *self
    }
}
impl PartialEq for dyn KeyIdentity + '_ {
    fn eq(&self, rhs: &Self) -> bool {
        self.key_ref() == rhs.key_ref()
    }
}
impl Eq for dyn KeyIdentity + '_ {}
impl Ord for dyn KeyIdentity + '_ {
    fn cmp(&self, rhs: &Self) -> std::cmp::Ordering {
        self.key_ref().cmp(&rhs.key_ref())
    }
}
impl PartialOrd for dyn KeyIdentity + '_ {
    fn partial_cmp(&self, rhs: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(rhs))
    }
}
impl<'a> std::borrow::Borrow<dyn KeyIdentity + 'a> for Key {
    fn borrow(&self) -> &(dyn KeyIdentity + 'a) {
        self
    }
}
type Counters = [AtomicU64; EVENTS.len()];
#[derive(Default)]
pub struct Recorder {
    rows: Mutex<BTreeMap<Key, Arc<Counters>>>,
    dropped: AtomicU64,
}
#[derive(Clone, Default)]
pub struct Handle(Option<Arc<Counters>>);
impl Handle {
    /// Record a successful host submission, leaving the result unchanged.
    #[inline]
    pub fn submission_result<T, E>(&self, result: Result<T, E>) -> Result<T, E> {
        result.inspect(|_| self.record(Event::Submitted))
    }

    #[inline]
    pub fn record(&self, event: Event) {
        if let Some(c) = &self.0 {
            c[event as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
}
impl Recorder {
    pub fn handle(
        &self,
        abi: &str,
        operation: &str,
        entry: &str,
        sha256: &str,
        target_cc: u32,
    ) -> Handle {
        let key = KeyRef {
            abi,
            operation,
            entry,
            sha256,
            target_cc,
        };
        let Ok(mut rows) = self.rows.lock() else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return Handle::default();
        };
        if let Some(c) = rows.get(&key as &dyn KeyIdentity) {
            return Handle(Some(c.clone()));
        }
        if rows.len() >= MAX_ROWS {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return Handle::default();
        }
        let c = Arc::new(std::array::from_fn(|_| AtomicU64::new(0)));
        rows.insert(key.owned(), c.clone());
        Handle(Some(c))
    }
    pub fn snapshot_json(&self) -> String {
        fn q(s: &str) -> String {
            let mut out = String::from("\"");
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
            out
        }
        let Ok(rows) = self.rows.lock() else {
            return "{\"schema\":\"DKR-RUNTIME-EVIDENCE-V1\",\"error\":\"poisoned\"}".into();
        };
        let mut out = format!(
            "{{\"schema\":\"DKR-RUNTIME-EVIDENCE-V1\",\"pid\":{},\"dropped_rows\":{},\"rows\":[",
            std::process::id(),
            self.dropped.load(Ordering::Relaxed)
        );
        for (i, (k, c)) in rows.iter().enumerate() {
            if i > 0 {
                out.push(',')
            }
            out.push_str(&format!(
                "{{\"abi\":{},\"operation\":{},\"entry\":{},\"sha256\":{},\"target_cc\":{}",
                q(&k.abi),
                q(&k.operation),
                q(&k.entry),
                q(&k.sha256),
                k.target_cc
            ));
            for (j, name) in EVENTS.iter().enumerate() {
                out.push_str(&format!(",\"{}\":{}", name, c[j].load(Ordering::Relaxed)))
            }
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}
static GLOBAL: OnceLock<Option<Recorder>> = OnceLock::new();
fn configured() -> Option<&'static Recorder> {
    GLOBAL
        .get_or_init(|| {
            (std::env::var_os("CANDLE_CUDA_KERNEL_TELEMETRY").as_deref()
                == Some(std::ffi::OsStr::new("1")))
            .then(Recorder::default)
        })
        .as_ref()
}
#[inline]
pub fn handle(abi: &str, operation: &str, entry: &str, sha256: &str, target_cc: u32) -> Handle {
    configured().map_or_else(Handle::default, |r| {
        r.handle(abi, operation, entry, sha256, target_cc)
    })
}
pub fn snapshot_json() -> Option<String> {
    configured().map(Recorder::snapshot_json)
}
/// Emits one cumulative snapshot at explicit scope exit, including on unwinding.
/// For nextest each test has its own process; no signal/atexit dependency.
pub struct EvidenceGuard;
impl Drop for EvidenceGuard {
    fn drop(&mut self) {
        if let Some(s) = snapshot_json() {
            eprintln!("CANDLE_CUDA_KERNEL_EVIDENCE {s}")
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separates_resolution_submission_and_fallback() {
        let r = Recorder::default();
        let a = r.handle("native", "op", "entry", "digest", 61);
        a.record(Event::Resolved);
        a.record(Event::FunctionMiss);
        a.record(Event::ModuleLoaded);
        a.record(Event::Submitted);
        r.handle("native", "op", "entry", "digest", 61)
            .record(Event::Submitted);
        r.handle("native", "op", "fallback", "", 0)
            .record(Event::FallbackSelected);
        let s = r.snapshot_json();
        assert!(s.contains("\"submitted\":2"));
        assert!(s.contains("\"resolved\":1"));
        assert!(s.contains("\"fallback_selected\":1"));
        assert!(s.contains("\"adapter_ok\":0"));
    }

    #[test]
    fn borrowed_lookup_preserves_full_identity_and_snapshot_order() {
        let r = Recorder::default();
        for (abi, op, entry, sha, cc) in [
            ("z", "op", "entry", "sha", 80),
            ("a", "op", "entry", "sha", 80),
            ("a", "b", "entry", "sha", 80),
            ("a", "op", "x", "sha", 80),
            ("a", "op", "entry", "other", 80),
            ("a", "op", "entry", "sha", 61),
        ] {
            r.handle(abi, op, entry, sha, cc).record(Event::Resolved);
        }
        let entry = String::from("entry");
        r.handle("a", "op", &entry, "sha", 80)
            .record(Event::Submitted);
        let rows = r.rows.lock().unwrap();
        assert_eq!(rows.len(), 6);
        for (k, counters) in &*rows {
            let expected = u64::from(
                k.abi == "a"
                    && k.operation == "op"
                    && k.entry == "entry"
                    && k.sha256 == "sha"
                    && k.target_cc == 80,
            );
            assert_eq!(
                counters[Event::Submitted as usize].load(Ordering::Relaxed),
                expected
            );
        }
        drop(rows);
        let s = r.snapshot_json();
        assert!(s.find("\"target_cc\":61").unwrap() < s.rfind("\"target_cc\":80").unwrap());
        assert!(s.find("\"abi\":\"a\"").unwrap() < s.find("\"abi\":\"z\"").unwrap());
    }
    #[test]
    fn concurrent_handles_and_bound() {
        let r = Recorder::default();
        let a = r.handle("typed", "op", "symbol", "hash", 61);
        std::thread::scope(|s| {
            for _ in 0..4 {
                let a = a.clone();
                s.spawn(move || {
                    for _ in 0..100 {
                        a.record(Event::AdapterOk)
                    }
                });
            }
        });
        assert!(r.snapshot_json().contains("\"adapter_ok\":400"));
        for i in 0..MAX_ROWS {
            r.handle("a", &i.to_string(), "", "", 61);
        }
        assert!(r.snapshot_json().contains("\"dropped_rows\":1"));
    }
}
