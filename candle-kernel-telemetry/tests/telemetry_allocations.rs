use candle_kernel_telemetry::{Event, Recorder};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| {
            if let Some(n) = count.get() {
                count.set(Some(n + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn existing_telemetry_rows_allocate_only_on_insertion() {
    let recorder = Recorder::default();
    let record = || {
        recorder
            .handle(
                "native",
                "mmvq_gguf",
                "dequantize_mul_mat_vec_q4_k",
                "digest",
                61,
            )
            .record(Event::Submitted);
    };
    // Test both phases so a broken counter cannot produce a false pass.
    ALLOCATIONS.set(Some(0));
    record();
    let cold = ALLOCATIONS.replace(Some(0)).unwrap();
    for _ in 0..1024 {
        record();
    }
    let warm = ALLOCATIONS.replace(None).unwrap();
    assert!(cold > 0);
    assert_eq!(warm, 0);
    assert!(recorder.snapshot_json().contains("\"submitted\":1025"));
}

#[test]
fn failed_launch_does_not_count_as_submitted() {
    let recorder = Recorder::default();
    let handle = recorder.handle("cuda", "example", "test", "", 0);
    assert_eq!(
        handle.submission_result::<(), _>(Err("failed")),
        Err("failed")
    );
    assert_eq!(handle.submission_result::<_, &str>(Ok(42)), Ok(42));
    assert_eq!(
        handle.submission_result::<(), _>(Err("retry")),
        Err("retry")
    );
    assert!(recorder.snapshot_json().contains("\"submitted\":1"));
}
