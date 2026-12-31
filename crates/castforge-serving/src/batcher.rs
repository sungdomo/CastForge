//! Bounded dynamic batching coordinator for coalescing concurrent inference requests along axis 0.

use crate::http_server::InferenceBackend;
use crate::protocol::ModelMetadataResponse;
use crate::{ServingError, ServingResult};
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

/// Validated runtime configuration for the dynamic batching coordinator.
#[derive(Debug, Clone)]
pub(crate) struct BatchCoordinatorConfig {
    pub max_batch_size: usize,
    pub max_batch_delay: Duration,
    /// Sorted, deduplicated preferred batch sizes in `1..=max_batch_size`.
    pub preferred_batch_sizes: Vec<usize>,
    /// Maximum number of pending requests accepted before returning `503 Service Unavailable`.
    pub max_queue_size: usize,
}

/// Errors returned when submitting a request to the dynamic batching coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchSubmitError {
    /// The coordinator's bounded queue is at capacity.
    QueueFull,
    /// The coordinator is shutting down and can no longer accept or complete the request.
    ShuttingDown,
}

/// Successful batched execution outcome delivered to an individual caller.
#[derive(Debug)]
pub(crate) struct BatchSuccess {
    pub outputs: Vec<Vec<u8>>,
    pub batch_wait: Duration,
    /// `1` for the single leader item in a coalesced batch, `0` for followers so aggregate
    /// `execution_count` increments by exactly `1` per `infer_batch` invocation.
    pub execution_count_delta: u64,
}

type BatchReply = Result<BatchSuccess, String>;

struct PendingBatchItem {
    inputs: Vec<Vec<u8>>,
    batch_size: usize,
    enqueued_at: Instant,
    reply_tx: mpsc::SyncSender<BatchReply>,
}

struct BatchQueueState {
    queue: VecDeque<PendingBatchItem>,
    draining: bool,
    closed: bool,
    active_submitters: usize,
}

/// Shared coordinator queue state synchronized via a mutex and condition variable.
pub(crate) struct BatchCoordinatorShared {
    config: BatchCoordinatorConfig,
    per_sample_output_bytes: Vec<usize>,
    state: Mutex<BatchQueueState>,
    cv: Condvar,
}

impl BatchCoordinatorShared {
    /// Validates `metadata` against `config` and constructs shared coordinator state.
    pub(crate) fn new(
        config: BatchCoordinatorConfig,
        metadata: &ModelMetadataResponse,
    ) -> ServingResult<Arc<Self>> {
        if metadata.outputs.is_empty() {
            return Err(ServingError::invalid_arg(
                "dynamic batching requires at least 1 output tensor in model metadata",
            ));
        }
        for spec in &metadata.inputs {
            let _ = spec.validate_dynamic_batch_spec(config.max_batch_size)?;
        }
        let mut per_sample_output_bytes = Vec::with_capacity(metadata.outputs.len());
        for spec in &metadata.outputs {
            let (_, per_sample_bytes) = spec.validate_dynamic_batch_spec(config.max_batch_size)?;
            per_sample_output_bytes.push(per_sample_bytes);
        }
        Ok(Arc::new(Self {
            config,
            per_sample_output_bytes,
            state: Mutex::new(BatchQueueState {
                queue: VecDeque::new(),
                draining: false,
                closed: false,
                active_submitters: 0,
            }),
            cv: Condvar::new(),
        }))
    }

    /// Creates a new [`BatchSubmitter`] handle, incrementing the active submitter count.
    pub(crate) fn new_submitter(self: &Arc<Self>) -> BatchSubmitter {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active_submitters = guard.active_submitters.saturating_add(1);
        drop(guard);
        BatchSubmitter {
            shared: Arc::clone(self),
        }
    }

    /// Signals the coordinator to skip waiting on `max_batch_delay` and flush pending batches
    /// immediately during graceful shutdown.
    pub(crate) fn begin_drain(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.draining = true;
        self.cv.notify_one();
    }
}

/// Worker-held handle for submitting validated requests to the dynamic batching coordinator.
///
/// Dropping all [`BatchSubmitter`] handles signals the coordinator that no further requests can
/// arrive, allowing it to exit once all queued items have been flushed.
pub(crate) struct BatchSubmitter {
    shared: Arc<BatchCoordinatorShared>,
}

impl BatchSubmitter {
    /// Returns the configured maximum combined batch size.
    pub(crate) fn max_batch_size(&self) -> usize {
        self.shared.config.max_batch_size
    }

    /// Enqueues a validated request and blocks until the coordinator returns its sliced output
    /// tensors or an error.
    pub(crate) fn submit(
        &self,
        inputs: Vec<Vec<u8>>,
        batch_size: usize,
    ) -> Result<BatchReply, BatchSubmitError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel::<BatchReply>(1);
        {
            let mut guard = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.closed {
                return Err(BatchSubmitError::ShuttingDown);
            }
            if guard.queue.len() >= self.shared.config.max_queue_size {
                return Err(BatchSubmitError::QueueFull);
            }
            guard.queue.push_back(PendingBatchItem {
                inputs,
                batch_size,
                enqueued_at: Instant::now(),
                reply_tx,
            });
            self.shared.cv.notify_one();
        }
        reply_rx.recv().map_err(|_| BatchSubmitError::ShuttingDown)
    }
}

impl Drop for BatchSubmitter {
    fn drop(&mut self) {
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active_submitters = guard.active_submitters.saturating_sub(1);
        if guard.active_submitters == 0 {
            self.shared.cv.notify_one();
        }
    }
}

struct CoordinatorCloseGuard<'a> {
    shared: &'a BatchCoordinatorShared,
}

impl Drop for CoordinatorCloseGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.closed = true;
        while let Some(item) = guard.queue.pop_front() {
            let _ = item
                .reply_tx
                .send(Err("dynamic batch coordinator shutting down".to_string()));
        }
    }
}

/// Runs the dynamic batching coordinator loop until all submitters have dropped and the queue is
/// drained.
pub(crate) fn run_batch_coordinator(
    shared: &BatchCoordinatorShared,
    backend: &dyn InferenceBackend,
) {
    let _close_guard = CoordinatorCloseGuard { shared };
    let max_batch_size = shared.config.max_batch_size;
    let max_batch_delay = shared.config.max_batch_delay;
    let preferred = &shared.config.preferred_batch_sizes;
    let metadata = backend.metadata();
    let num_inputs = metadata.inputs.len();
    let num_outputs = metadata.outputs.len();

    loop {
        let batch = {
            let mut guard = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if guard.queue.is_empty() {
                    if guard.active_submitters == 0 {
                        return;
                    }
                    guard = shared
                        .cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    continue;
                }

                let (prefix_len, runnable_batch_size) =
                    compute_runnable_prefix(&guard.queue, max_batch_size);
                let oldest_enqueued = guard.queue[0].enqueued_at;
                let elapsed = oldest_enqueued.elapsed();

                let should_dispatch = guard.draining
                    || max_batch_delay.is_zero()
                    || runnable_batch_size >= max_batch_size
                    || prefix_len < guard.queue.len()
                    || preferred.binary_search(&runnable_batch_size).is_ok()
                    || elapsed >= max_batch_delay;

                if should_dispatch {
                    let mut items = Vec::with_capacity(prefix_len);
                    for _ in 0..prefix_len {
                        if let Some(item) = guard.queue.pop_front() {
                            items.push(item);
                        }
                    }
                    break items;
                }

                let remaining = max_batch_delay.saturating_sub(elapsed);
                let (next_guard, _) = shared
                    .cv
                    .wait_timeout(guard, remaining)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard = next_guard;
            }
        };

        if batch.is_empty() {
            continue;
        }

        execute_and_deliver_batch(
            batch,
            backend,
            num_inputs,
            num_outputs,
            &shared.per_sample_output_bytes,
            metadata,
        );
    }
}

fn compute_runnable_prefix(
    queue: &VecDeque<PendingBatchItem>,
    max_batch_size: usize,
) -> (usize, usize) {
    let mut prefix_len = 0usize;
    let mut total_batch = 0usize;
    for item in queue {
        let next_total = total_batch.saturating_add(item.batch_size);
        if prefix_len > 0 && next_total > max_batch_size {
            break;
        }
        total_batch = next_total;
        prefix_len += 1;
        if total_batch >= max_batch_size {
            break;
        }
    }
    (prefix_len, total_batch)
}

fn send_batch_error(batch: Vec<PendingBatchItem>, msg: &str) {
    for item in batch {
        let _ = item.reply_tx.send(Err(msg.to_string()));
    }
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn execute_and_deliver_batch(
    mut batch: Vec<PendingBatchItem>,
    backend: &dyn InferenceBackend,
    num_inputs: usize,
    num_outputs: usize,
    per_sample_output_bytes: &[usize],
    metadata: &ModelMetadataResponse,
) {
    let dispatch_time = Instant::now();
    let mut total_batch_size = 0usize;
    for item in &batch {
        let Some(next) = total_batch_size.checked_add(item.batch_size) else {
            send_batch_error(batch, "combined batch size overflow");
            return;
        };
        total_batch_size = next;
    }

    let combined_result = if batch.len() == 1 {
        catch_unwind(AssertUnwindSafe(|| {
            backend.infer_batch(&batch[0].inputs, total_batch_size)
        }))
    } else {
        let mut combined_inputs = Vec::with_capacity(num_inputs);
        for input_idx in 0..num_inputs {
            let mut total_bytes = 0usize;
            for item in &batch {
                let Some(next) = total_bytes.checked_add(item.inputs[input_idx].len()) else {
                    send_batch_error(batch, "combined input buffer byte length overflow");
                    return;
                };
                total_bytes = next;
            }
            let mut buf = Vec::with_capacity(total_bytes);
            for item in &batch {
                buf.extend_from_slice(&item.inputs[input_idx]);
            }
            combined_inputs.push(buf);
        }
        catch_unwind(AssertUnwindSafe(|| {
            backend.infer_batch(&combined_inputs, total_batch_size)
        }))
    };

    let combined_outputs = match combined_result {
        Ok(Ok(outputs)) => outputs,
        Ok(Err(err)) => {
            let msg = format!("inference execution failed: {err}");
            send_batch_error(batch, &msg);
            return;
        }
        Err(payload) => {
            let msg = format!(
                "inference execution panicked: {}",
                panic_payload_message(payload)
            );
            send_batch_error(batch, &msg);
            return;
        }
    };

    if combined_outputs.len() != num_outputs {
        let msg = format!(
            "backend returned {} output(s), expected {num_outputs}",
            combined_outputs.len()
        );
        send_batch_error(batch, &msg);
        return;
    }

    for (out_idx, raw_bytes) in combined_outputs.iter().enumerate() {
        let Some(expected_bytes) = per_sample_output_bytes[out_idx].checked_mul(total_batch_size)
        else {
            let msg = format!(
                "output `{}` byte length overflow for batch size {total_batch_size}",
                metadata.outputs[out_idx].name
            );
            send_batch_error(batch, &msg);
            return;
        };
        if raw_bytes.len() != expected_bytes {
            let msg = format!(
                "output `{}` byte length mismatch: expected {expected_bytes} byte(s), got {}",
                metadata.outputs[out_idx].name,
                raw_bytes.len()
            );
            send_batch_error(batch, &msg);
            return;
        }
    }

    if batch.len() == 1 {
        if let Some(item) = batch.pop() {
            let batch_wait = dispatch_time.saturating_duration_since(item.enqueued_at);
            let _ = item.reply_tx.send(Ok(BatchSuccess {
                outputs: combined_outputs,
                batch_wait,
                execution_count_delta: 1,
            }));
        }
        return;
    }

    let mut sample_offset = 0usize;
    for (item_idx, item) in batch.into_iter().enumerate() {
        let Some(next_offset) = sample_offset.checked_add(item.batch_size) else {
            let _ = item
                .reply_tx
                .send(Err("batch sample offset overflow".to_string()));
            return;
        };
        let mut item_outputs = Vec::with_capacity(num_outputs);
        for (out_idx, combined) in combined_outputs.iter().enumerate() {
            let stride = per_sample_output_bytes[out_idx];
            let (Some(start), Some(end)) = (
                sample_offset.checked_mul(stride),
                next_offset.checked_mul(stride),
            ) else {
                let _ = item
                    .reply_tx
                    .send(Err("batch output slice offset overflow".to_string()));
                return;
            };
            let Some(slice) = combined.get(start..end) else {
                let _ = item
                    .reply_tx
                    .send(Err("batch output slice out of bounds".to_string()));
                return;
            };
            item_outputs.push(slice.to_vec());
        }
        let batch_wait = dispatch_time.saturating_duration_since(item.enqueued_at);
        let execution_count_delta = u64::from(item_idx == 0);
        sample_offset = next_offset;
        let _ = item.reply_tx.send(Ok(BatchSuccess {
            outputs: item_outputs,
            batch_wait,
            execution_count_delta,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{CASTFORGE_PLATFORM, KSERVE_DATATYPE_FP32, TensorMetadata};
    use std::thread;

    struct PanicBackend {
        metadata: ModelMetadataResponse,
    }

    impl InferenceBackend for PanicBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.metadata
        }

        fn infer(&self, _inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            panic!("boom inside backend");
        }
    }

    #[test]
    fn test_batch_coordinator_recovers_from_backend_panic() {
        let metadata = ModelMetadataResponse {
            name: "panic_model".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: KSERVE_DATATYPE_FP32.to_string(),
                shape: vec![-1, 2],
            }],
            outputs: vec![TensorMetadata {
                name: "y".to_string(),
                datatype: KSERVE_DATATYPE_FP32.to_string(),
                shape: vec![-1, 2],
            }],
        };
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 4,
            max_batch_delay: Duration::ZERO,
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 4,
        };
        let shared = BatchCoordinatorShared::new(cfg, &metadata).expect("shared");
        let submitter = shared.new_submitter();
        let backend = Arc::new(PanicBackend { metadata });
        let shared_thread = Arc::clone(&shared);
        let handle = thread::spawn(move || {
            run_batch_coordinator(&shared_thread, backend.as_ref());
        });

        let err1 = submitter
            .submit(vec![vec![0u8; 8]], 1)
            .expect("not shutting down")
            .expect_err("panic should return Err");
        assert!(err1.contains("panicked"), "unexpected error: {err1}");
        assert!(
            err1.contains("boom inside backend"),
            "unexpected error: {err1}"
        );

        // Coordinator stays alive for subsequent requests.
        let err2 = submitter
            .submit(vec![vec![0u8; 8]], 1)
            .expect("coordinator still alive")
            .expect_err("panic should return Err");
        assert!(err2.contains("panicked"), "unexpected error: {err2}");

        drop(submitter);
        handle.join().expect("clean coordinator exit");

        // Post-close submitter sees ShuttingDown cleanly without deadlocking.
        let late = shared.new_submitter();
        assert_eq!(
            late.submit(vec![vec![0u8; 8]], 1).err(),
            Some(BatchSubmitError::ShuttingDown)
        );
    }
}
