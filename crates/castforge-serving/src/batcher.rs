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

/// Owned or shared-slice output tensor byte buffer passed without intermediate copies from
/// backend or dynamic batcher execution to vectored HTTP response writes.
#[derive(Debug, Clone)]
pub(crate) enum OutputBuffer {
    Owned(Vec<u8>),
    SharedSlice {
        data: Arc<Vec<u8>>,
        start: usize,
        end: usize,
    },
}

impl OutputBuffer {
    /// Constructs a shared slice over `data[start..end]`, returning `None` if bounds are invalid.
    pub(crate) fn from_shared_range(data: Arc<Vec<u8>>, start: usize, end: usize) -> Option<Self> {
        (start <= end && end <= data.len()).then_some(Self::SharedSlice { data, start, end })
    }

    /// Borrows the underlying byte slice.
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(buf) => buf.as_slice(),
            Self::SharedSlice { data, start, end } => data.get(*start..*end).unwrap_or(&[]),
        }
    }

    /// Returns the byte length of this output buffer.
    pub(crate) fn len(&self) -> usize {
        self.as_slice().len()
    }
}

impl From<Vec<u8>> for OutputBuffer {
    fn from(buf: Vec<u8>) -> Self {
        Self::Owned(buf)
    }
}

impl PartialEq for OutputBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for OutputBuffer {}

impl PartialEq<Vec<u8>> for OutputBuffer {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// Successful batched execution outcome delivered to an individual caller.
#[derive(Debug)]
pub(crate) struct BatchSuccess {
    pub outputs: Vec<OutputBuffer>,
    pub batch_wait: Duration,
    pub compute_infer: Duration,
    /// `1` for the single leader item in a coalesced batch, `0` for followers so aggregate
    /// `execution_count` increments by exactly `1` per `infer_batch` invocation.
    pub execution_count_delta: u64,
}

/// Failed batched execution outcome delivered to an individual caller.
#[derive(Debug)]
pub(crate) struct BatchFailure {
    pub message: String,
    pub batch_wait: Duration,
    pub compute_infer: Duration,
    /// `true` when the item was drained because the coordinator closed during shutdown.
    pub shutting_down: bool,
}

pub(crate) type BatchReply = Result<BatchSuccess, BatchFailure>;

/// Completed item handed from the batch coordinator to the response delivery worker.
#[derive(Debug)]
pub(crate) struct CompletedBatchItem<C> {
    pub context: C,
    pub reply: BatchReply,
}

/// Work unit handed from the batch coordinator to the bounded execution worker pool.
pub(crate) struct BatchExecutionWork<C>(BatchExecutionWorkKind<C>);

enum BatchExecutionWorkKind<C> {
    Single(PendingBatchItem<C>),
    NativeBatch(Vec<PendingBatchItem<C>>),
}

struct PendingBatchItem<C> {
    inputs: Vec<Vec<u8>>,
    batch_size: usize,
    enqueued_at: Instant,
    context: C,
}

struct BatchQueueState<C> {
    queue: VecDeque<PendingBatchItem<C>>,
    draining: bool,
    closed: bool,
    active_submitters: usize,
}

/// Shared coordinator queue state synchronized via a mutex and condition variable.
pub(crate) struct BatchCoordinatorShared<C> {
    config: BatchCoordinatorConfig,
    per_sample_output_bytes: Vec<usize>,
    state: Mutex<BatchQueueState<C>>,
    cv: Condvar,
}

impl<C> BatchCoordinatorShared<C> {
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

    /// Returns the configured bounded queue capacity.
    pub(crate) fn max_queue_size(&self) -> usize {
        self.config.max_queue_size
    }

    /// Returns the configured maximum combined batch size.
    pub(crate) fn max_batch_size(&self) -> usize {
        self.config.max_batch_size
    }

    /// Creates a new [`BatchSubmitter`] handle, incrementing the active submitter count.
    pub(crate) fn new_submitter(self: &Arc<Self>) -> BatchSubmitter<C> {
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
pub(crate) struct BatchSubmitter<C> {
    shared: Arc<BatchCoordinatorShared<C>>,
}

impl<C> BatchSubmitter<C> {
    /// Returns the validated dynamic batching configuration.
    pub(crate) fn config(&self) -> &BatchCoordinatorConfig {
        &self.shared.config
    }

    /// Returns the configured maximum combined batch size.
    pub(crate) fn max_batch_size(&self) -> usize {
        self.shared.config.max_batch_size
    }

    /// Enqueues a validated request without blocking the calling worker thread.
    ///
    /// On [`BatchSubmitError::QueueFull`] or [`BatchSubmitError::ShuttingDown`], ownership of
    /// `context` is returned to the caller so it can immediately write a `503` response.
    pub(crate) fn try_submit(
        &self,
        inputs: Vec<Vec<u8>>,
        batch_size: usize,
        context: C,
    ) -> Result<(), (BatchSubmitError, C)> {
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.closed {
            return Err((BatchSubmitError::ShuttingDown, context));
        }
        if guard.queue.len() >= self.shared.config.max_queue_size {
            return Err((BatchSubmitError::QueueFull, context));
        }
        guard.queue.push_back(PendingBatchItem {
            inputs,
            batch_size,
            enqueued_at: Instant::now(),
            context,
        });
        self.shared.cv.notify_one();
        Ok(())
    }
}

impl<C> Drop for BatchSubmitter<C> {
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

struct CoordinatorCloseGuard<'a, C> {
    shared: &'a BatchCoordinatorShared<C>,
    exec_tx: Option<mpsc::SyncSender<BatchExecutionWork<C>>>,
    reply_tx: &'a mpsc::SyncSender<CompletedBatchItem<C>>,
}

impl<C> Drop for CoordinatorCloseGuard<'_, C> {
    fn drop(&mut self) {
        // Close the execution channel first so execution workers finish in-flight items and exit.
        let _ = self.exec_tx.take();
        let remaining: Vec<PendingBatchItem<C>> = {
            let mut guard = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.closed = true;
            guard.queue.drain(..).collect()
        };
        let closed_at = Instant::now();
        for item in remaining {
            let batch_wait = closed_at.saturating_duration_since(item.enqueued_at);
            let _ = self.reply_tx.send(CompletedBatchItem {
                context: item.context,
                reply: Err(BatchFailure {
                    message: "server is shutting down; retry later".to_string(),
                    batch_wait,
                    compute_infer: Duration::ZERO,
                    shutting_down: true,
                }),
            });
        }
    }
}

fn fail_disconnected_item<C>(
    item: PendingBatchItem<C>,
    closed_at: Instant,
    reply_tx: &mpsc::SyncSender<CompletedBatchItem<C>>,
) {
    let batch_wait = closed_at.saturating_duration_since(item.enqueued_at);
    let _ = reply_tx.send(CompletedBatchItem {
        context: item.context,
        reply: Err(BatchFailure {
            message: "server is shutting down; retry later".to_string(),
            batch_wait,
            compute_infer: Duration::ZERO,
            shutting_down: true,
        }),
    });
}

fn fail_disconnected_work<C>(
    work: BatchExecutionWork<C>,
    reply_tx: &mpsc::SyncSender<CompletedBatchItem<C>>,
) {
    let closed_at = Instant::now();
    match work.0 {
        BatchExecutionWorkKind::Single(item) => {
            fail_disconnected_item(item, closed_at, reply_tx);
        }
        BatchExecutionWorkKind::NativeBatch(batch) => {
            for item in batch {
                fail_disconnected_item(item, closed_at, reply_tx);
            }
        }
    }
}

/// Runs the dynamic batching coordinator loop until all submitters have dropped and the queue is
/// drained, dispatching ready work units to the bounded execution worker pool.
pub(crate) fn run_batch_coordinator<C>(
    shared: &BatchCoordinatorShared<C>,
    supports_native_batching: bool,
    exec_tx: mpsc::SyncSender<BatchExecutionWork<C>>,
    reply_tx: mpsc::SyncSender<CompletedBatchItem<C>>,
) {
    let close_guard = CoordinatorCloseGuard {
        shared,
        exec_tx: Some(exec_tx),
        reply_tx: &reply_tx,
    };
    let max_batch_size = shared.config.max_batch_size;
    let max_batch_delay = shared.config.max_batch_delay;
    let preferred = &shared.config.preferred_batch_sizes;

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

                let should_dispatch = !supports_native_batching
                    || guard.draining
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

        let Some(exec_tx) = close_guard.exec_tx.as_ref() else {
            return;
        };
        if batch.len() > 1 && supports_native_batching {
            if let Err(mpsc::SendError(work)) = exec_tx.send(BatchExecutionWork(
                BatchExecutionWorkKind::NativeBatch(batch),
            )) {
                fail_disconnected_work(work, &reply_tx);
                return;
            }
        } else {
            let mut iter = batch.into_iter();
            while let Some(item) = iter.next() {
                if let Err(mpsc::SendError(work)) =
                    exec_tx.send(BatchExecutionWork(BatchExecutionWorkKind::Single(item)))
                {
                    fail_disconnected_work(work, &reply_tx);
                    let closed_at = Instant::now();
                    for rest in iter {
                        fail_disconnected_item(rest, closed_at, &reply_tx);
                    }
                    return;
                }
            }
        }
    }
}

/// Runs a batch execution worker thread, consuming work units from `exec_rx` until the coordinator
/// closes the channel.
pub(crate) fn run_batch_executor<C>(
    shared: &BatchCoordinatorShared<C>,
    backend: &dyn InferenceBackend,
    exec_rx: &Mutex<mpsc::Receiver<BatchExecutionWork<C>>>,
    reply_tx: mpsc::SyncSender<CompletedBatchItem<C>>,
) {
    let metadata = backend.metadata();
    let num_inputs = metadata.inputs.len();
    let num_outputs = metadata.outputs.len();
    loop {
        let work = {
            let guard = exec_rx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match guard.recv() {
                Ok(work) => work,
                Err(_) => break,
            }
        };
        match work.0 {
            BatchExecutionWorkKind::Single(item) => {
                execute_single_item(
                    item,
                    backend,
                    num_outputs,
                    &shared.per_sample_output_bytes,
                    metadata,
                    Instant::now(),
                    &reply_tx,
                );
            }
            BatchExecutionWorkKind::NativeBatch(batch) => {
                execute_and_deliver_batch(
                    batch,
                    backend,
                    num_inputs,
                    num_outputs,
                    &shared.per_sample_output_bytes,
                    metadata,
                    &reply_tx,
                );
            }
        }
    }
}

fn compute_runnable_prefix<C>(
    queue: &VecDeque<PendingBatchItem<C>>,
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

fn send_batch_error<C>(
    batch: Vec<PendingBatchItem<C>>,
    msg: &str,
    dispatch_time: Instant,
    compute_infer: Duration,
    reply_tx: &mpsc::SyncSender<CompletedBatchItem<C>>,
) {
    for item in batch {
        let batch_wait = dispatch_time.saturating_duration_since(item.enqueued_at);
        let _ = reply_tx.send(CompletedBatchItem {
            context: item.context,
            reply: Err(BatchFailure {
                message: msg.to_string(),
                batch_wait,
                compute_infer,
                shutting_down: false,
            }),
        });
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn validate_batch_outputs(
    outputs: &[Vec<u8>],
    batch_size: usize,
    num_outputs: usize,
    per_sample_output_bytes: &[usize],
    metadata: &ModelMetadataResponse,
) -> Result<(), String> {
    if outputs.len() != num_outputs {
        return Err(format!(
            "backend returned {} output(s), expected {num_outputs}",
            outputs.len()
        ));
    }
    for (out_idx, raw_bytes) in outputs.iter().enumerate() {
        let Some(expected_bytes) = per_sample_output_bytes[out_idx].checked_mul(batch_size) else {
            return Err(format!(
                "output `{}` byte length overflow for batch size {batch_size}",
                metadata.outputs[out_idx].name
            ));
        };
        if raw_bytes.len() != expected_bytes {
            return Err(format!(
                "output `{}` byte length mismatch: expected {expected_bytes} byte(s), got {}",
                metadata.outputs[out_idx].name,
                raw_bytes.len()
            ));
        }
    }
    Ok(())
}

fn execute_single_item<C>(
    item: PendingBatchItem<C>,
    backend: &dyn InferenceBackend,
    num_outputs: usize,
    per_sample_output_bytes: &[usize],
    metadata: &ModelMetadataResponse,
    dispatch_time: Instant,
    reply_tx: &mpsc::SyncSender<CompletedBatchItem<C>>,
) {
    let batch_wait = dispatch_time.saturating_duration_since(item.enqueued_at);
    let infer_start = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| {
        backend.infer_batch(&item.inputs, item.batch_size)
    }));
    let compute_infer = infer_start.elapsed();
    let reply = match result {
        Ok(Ok(outputs)) => match validate_batch_outputs(
            &outputs,
            item.batch_size,
            num_outputs,
            per_sample_output_bytes,
            metadata,
        ) {
            Ok(()) => Ok(BatchSuccess {
                outputs: outputs.into_iter().map(OutputBuffer::Owned).collect(),
                batch_wait,
                compute_infer,
                execution_count_delta: 1,
            }),
            Err(message) => Err(BatchFailure {
                message,
                batch_wait,
                compute_infer,
                shutting_down: false,
            }),
        },
        Ok(Err(err)) => Err(BatchFailure {
            message: format!("inference execution failed: {err}"),
            batch_wait,
            compute_infer,
            shutting_down: false,
        }),
        Err(payload) => Err(BatchFailure {
            message: format!(
                "inference execution panicked: {}",
                panic_payload_message(payload.as_ref())
            ),
            batch_wait,
            compute_infer,
            shutting_down: false,
        }),
    };
    let _ = reply_tx.send(CompletedBatchItem {
        context: item.context,
        reply,
    });
}

fn execute_and_deliver_batch<C>(
    batch: Vec<PendingBatchItem<C>>,
    backend: &dyn InferenceBackend,
    num_inputs: usize,
    num_outputs: usize,
    per_sample_output_bytes: &[usize],
    metadata: &ModelMetadataResponse,
    reply_tx: &mpsc::SyncSender<CompletedBatchItem<C>>,
) {
    let dispatch_time = Instant::now();

    if batch.len() == 1 || !backend.supports_native_batching() {
        for item in batch {
            execute_single_item(
                item,
                backend,
                num_outputs,
                per_sample_output_bytes,
                metadata,
                Instant::now(),
                reply_tx,
            );
        }
        return;
    }

    let mut total_batch_size = 0usize;
    for item in &batch {
        let Some(next) = total_batch_size.checked_add(item.batch_size) else {
            send_batch_error(
                batch,
                "combined batch size overflow",
                dispatch_time,
                Duration::ZERO,
                reply_tx,
            );
            return;
        };
        total_batch_size = next;
    }

    let mut combined_inputs = Vec::with_capacity(num_inputs);
    for input_idx in 0..num_inputs {
        let mut total_bytes = 0usize;
        for item in &batch {
            let Some(next) = total_bytes.checked_add(item.inputs[input_idx].len()) else {
                send_batch_error(
                    batch,
                    "combined input buffer byte length overflow",
                    dispatch_time,
                    Duration::ZERO,
                    reply_tx,
                );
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

    let infer_start = Instant::now();
    let combined_result = catch_unwind(AssertUnwindSafe(|| {
        backend.infer_batch(&combined_inputs, total_batch_size)
    }));
    let compute_infer = infer_start.elapsed();

    let Ok(Ok(combined_outputs)) = combined_result else {
        // Isolate per-item errors and panics so valid callers in the coalesced batch still
        // succeed while only failing items return HTTP 500.
        for item in batch {
            execute_single_item(
                item,
                backend,
                num_outputs,
                per_sample_output_bytes,
                metadata,
                Instant::now(),
                reply_tx,
            );
        }
        return;
    };

    if let Err(msg) = validate_batch_outputs(
        &combined_outputs,
        total_batch_size,
        num_outputs,
        per_sample_output_bytes,
        metadata,
    ) {
        send_batch_error(batch, &msg, dispatch_time, compute_infer, reply_tx);
        return;
    }

    let shared_outputs: Vec<Arc<Vec<u8>>> = combined_outputs.into_iter().map(Arc::new).collect();

    let mut sample_offset = 0usize;
    for (item_idx, item) in batch.into_iter().enumerate() {
        let batch_wait = dispatch_time.saturating_duration_since(item.enqueued_at);
        let Some(next_offset) = sample_offset.checked_add(item.batch_size) else {
            let _ = reply_tx.send(CompletedBatchItem {
                context: item.context,
                reply: Err(BatchFailure {
                    message: "batch sample offset overflow".to_string(),
                    batch_wait,
                    compute_infer,
                    shutting_down: false,
                }),
            });
            continue;
        };
        let mut item_outputs = Vec::with_capacity(num_outputs);
        let mut slice_error: Option<&'static str> = None;
        for (out_idx, combined) in shared_outputs.iter().enumerate() {
            let stride = per_sample_output_bytes[out_idx];
            let (Some(start), Some(end)) = (
                sample_offset.checked_mul(stride),
                next_offset.checked_mul(stride),
            ) else {
                slice_error = Some("batch output slice offset overflow");
                break;
            };
            let Some(buf) = OutputBuffer::from_shared_range(Arc::clone(combined), start, end)
            else {
                slice_error = Some("batch output slice out of bounds");
                break;
            };
            item_outputs.push(buf);
        }
        sample_offset = next_offset;
        let reply = match slice_error {
            Some(msg) => Err(BatchFailure {
                message: msg.to_string(),
                batch_wait,
                compute_infer,
                shutting_down: false,
            }),
            None => Ok(BatchSuccess {
                outputs: item_outputs,
                batch_wait,
                compute_infer,
                execution_count_delta: u64::from(item_idx == 0),
            }),
        };
        let _ = reply_tx.send(CompletedBatchItem {
            context: item.context,
            reply,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{CASTFORGE_PLATFORM, KSERVE_DATATYPE_FP32, TensorMetadata};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    fn test_metadata(name: &str) -> ModelMetadataResponse {
        ModelMetadataResponse {
            name: name.to_string(),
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
        }
    }

    fn encode_f32_pair(a: f32, b: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
        out
    }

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

    struct SelectiveNativeBatchBackend {
        metadata: ModelMetadataResponse,
        panic_on_poison: bool,
    }

    impl InferenceBackend for SelectiveNativeBatchBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.metadata
        }

        fn supports_native_batching(&self) -> bool {
            true
        }

        fn infer_batch(
            &self,
            inputs: &[Vec<u8>],
            _batch_size: usize,
        ) -> Result<Vec<Vec<u8>>, String> {
            let mut out = Vec::with_capacity(inputs[0].len());
            for &chunk in inputs[0].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if v < 0.0 {
                    if self.panic_on_poison {
                        panic!("poison input panicked");
                    }
                    return Err("poison input rejected".to_string());
                }
                out.extend_from_slice(&(v * 2.0).to_le_bytes());
            }
            Ok(vec![out])
        }
    }

    struct SelectiveSequentialBackend {
        metadata: ModelMetadataResponse,
        calls: AtomicUsize,
    }

    impl InferenceBackend for SelectiveSequentialBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.metadata
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            let mut out = Vec::with_capacity(inputs[0].len());
            for &chunk in inputs[0].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if v < 0.0 {
                    return Err("sequential poison rejected".to_string());
                }
                out.extend_from_slice(&(v + 5.0).to_le_bytes());
            }
            Ok(vec![out])
        }
    }

    fn spawn_test_pipeline<C: Send + 'static>(
        shared: Arc<BatchCoordinatorShared<C>>,
        backend: Arc<dyn InferenceBackend>,
        exec_workers: usize,
        reply_tx: mpsc::SyncSender<CompletedBatchItem<C>>,
    ) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let supports_native = backend.supports_native_batching();
            let (exec_tx, exec_rx) = mpsc::sync_channel::<BatchExecutionWork<C>>(0);
            let shared_exec_rx = Arc::new(Mutex::new(exec_rx));
            thread::scope(|scope| {
                for _ in 0..exec_workers {
                    let w_shared = Arc::clone(&shared);
                    let w_backend = Arc::clone(&backend);
                    let w_rx = Arc::clone(&shared_exec_rx);
                    let w_reply_tx = reply_tx.clone();
                    scope.spawn(move || {
                        run_batch_executor(&w_shared, w_backend.as_ref(), &w_rx, w_reply_tx);
                    });
                }
                let c_shared = Arc::clone(&shared);
                scope.spawn(move || {
                    run_batch_coordinator(&c_shared, supports_native, exec_tx, reply_tx);
                });
            });
        })
    }

    #[test]
    fn test_batch_coordinator_recovers_from_backend_panic() {
        let metadata = test_metadata("panic_model");
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 4,
            max_batch_delay: Duration::ZERO,
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 4,
        };
        let shared = BatchCoordinatorShared::<u32>::new(cfg, &metadata).expect("shared");
        let submitter = shared.new_submitter();
        let backend: Arc<dyn InferenceBackend> = Arc::new(PanicBackend { metadata });
        let (reply_tx, reply_rx) = mpsc::sync_channel(4);
        let handle = spawn_test_pipeline(Arc::clone(&shared), backend, 2, reply_tx);

        submitter
            .try_submit(vec![vec![0u8; 8]], 1, 1)
            .expect("submit 1");
        let done1 = reply_rx.recv().expect("reply 1");
        assert_eq!(done1.context, 1);
        let err1 = done1.reply.expect_err("panic should return Err");
        assert!(!err1.shutting_down);
        assert!(err1.message.contains("panicked"), "unexpected: {err1:?}");
        assert!(
            err1.message.contains("boom inside backend"),
            "unexpected: {err1:?}"
        );

        // Coordinator stays alive for subsequent requests.
        submitter
            .try_submit(vec![vec![0u8; 8]], 1, 2)
            .expect("submit 2");
        let done2 = reply_rx.recv().expect("reply 2");
        assert_eq!(done2.context, 2);
        let err2 = done2.reply.expect_err("panic should return Err");
        assert!(err2.message.contains("panicked"), "unexpected: {err2:?}");

        drop(submitter);
        handle.join().expect("clean coordinator exit");

        // Post-close submitter sees ShuttingDown cleanly without deadlocking.
        let late = shared.new_submitter();
        let err = late
            .try_submit(vec![vec![0u8; 8]], 1, 3)
            .expect_err("closed coordinator must reject");
        assert_eq!(err, (BatchSubmitError::ShuttingDown, 3));
    }

    #[test]
    fn test_native_batch_isolates_error_and_panic_items() {
        for panic_on_poison in [false, true] {
            let metadata = test_metadata("selective_native");
            let cfg = BatchCoordinatorConfig {
                max_batch_size: 2,
                max_batch_delay: Duration::from_millis(200),
                preferred_batch_sizes: Vec::new(),
                max_queue_size: 4,
            };
            let shared = BatchCoordinatorShared::<&'static str>::new(cfg, &metadata).expect("cfg");
            let submitter = shared.new_submitter();
            let backend: Arc<dyn InferenceBackend> = Arc::new(SelectiveNativeBatchBackend {
                metadata,
                panic_on_poison,
            });
            let (reply_tx, reply_rx) = mpsc::sync_channel(4);
            let handle = spawn_test_pipeline(Arc::clone(&shared), backend, 2, reply_tx);

            submitter
                .try_submit(vec![encode_f32_pair(2.0, 3.0)], 1, "valid")
                .expect("submit valid");
            submitter
                .try_submit(vec![encode_f32_pair(-1.0, 4.0)], 1, "poison")
                .expect("submit poison");

            let r1 = reply_rx.recv().expect("reply 1");
            let r2 = reply_rx.recv().expect("reply 2");
            let mut results = [r1, r2];
            results.sort_by_key(|r| r.context);

            let poison = &results[0];
            assert_eq!(poison.context, "poison");
            let failure = poison.reply.as_ref().expect_err("poison must fail");
            assert!(!failure.shutting_down);
            if panic_on_poison {
                assert!(failure.message.contains("poison input panicked"));
            } else {
                assert!(failure.message.contains("poison input rejected"));
            }

            let valid = &results[1];
            assert_eq!(valid.context, "valid");
            let ok = valid.reply.as_ref().expect("valid item must succeed");
            assert_eq!(ok.outputs, vec![encode_f32_pair(4.0, 6.0)]);
            assert_eq!(ok.execution_count_delta, 1);

            drop(submitter);
            handle.join().expect("clean exit");
        }
    }

    #[test]
    fn test_sequential_backend_preserves_valid_items_without_rerun() {
        let metadata = test_metadata("selective_seq");
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 2,
            max_batch_delay: Duration::from_millis(200),
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 4,
        };
        let shared = BatchCoordinatorShared::<&'static str>::new(cfg, &metadata).expect("cfg");
        let submitter = shared.new_submitter();
        let backend = Arc::new(SelectiveSequentialBackend {
            metadata,
            calls: AtomicUsize::new(0),
        });
        let (reply_tx, reply_rx) = mpsc::sync_channel(4);
        let handle = spawn_test_pipeline(
            Arc::clone(&shared),
            Arc::clone(&backend) as Arc<dyn InferenceBackend>,
            2,
            reply_tx,
        );

        submitter
            .try_submit(vec![encode_f32_pair(1.0, 2.0)], 1, "valid")
            .expect("submit valid");
        submitter
            .try_submit(vec![encode_f32_pair(-5.0, 2.0)], 1, "poison")
            .expect("submit poison");

        let r1 = reply_rx.recv().expect("reply 1");
        let r2 = reply_rx.recv().expect("reply 2");
        let mut results = [r1, r2];
        results.sort_by_key(|r| r.context);
        let [poison, valid] = results;

        assert_eq!(valid.context, "valid");
        let ok = valid.reply.expect("valid must succeed");
        assert_eq!(ok.outputs, vec![encode_f32_pair(6.0, 7.0)]);

        assert_eq!(poison.context, "poison");
        let err = poison.reply.expect_err("poison must fail");
        assert!(err.message.contains("sequential poison rejected"));

        // Each item was executed exactly once; valid item was never discarded or re-run.
        assert_eq!(backend.calls.load(Ordering::Acquire), 2);

        drop(submitter);
        handle.join().expect("clean exit");
    }

    #[test]
    fn test_batch_failure_records_batch_wait_duration() {
        let metadata = test_metadata("wait_fail");
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 4,
            max_batch_delay: Duration::from_millis(60),
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 4,
        };
        let shared = BatchCoordinatorShared::<u32>::new(cfg, &metadata).expect("cfg");
        let submitter = shared.new_submitter();
        let backend: Arc<dyn InferenceBackend> = Arc::new(SelectiveNativeBatchBackend {
            metadata,
            panic_on_poison: false,
        });
        let (reply_tx, reply_rx) = mpsc::sync_channel(4);
        let handle = spawn_test_pipeline(Arc::clone(&shared), backend, 2, reply_tx);

        submitter
            .try_submit(vec![encode_f32_pair(-1.0, 1.0)], 1, 1)
            .expect("submit");
        let done = reply_rx.recv().expect("reply");
        let err = done.reply.expect_err("must fail");
        assert!(
            err.batch_wait >= Duration::from_millis(40),
            "expected batch_wait >= 40ms, got {:?}",
            err.batch_wait
        );

        drop(submitter);
        handle.join().expect("clean exit");
    }

    #[test]
    fn test_compute_infer_excludes_response_channel_delay() {
        let metadata = test_metadata("compute_infer_timing");
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 2,
            max_batch_delay: Duration::from_millis(5),
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 4,
        };
        let shared = BatchCoordinatorShared::<u32>::new(cfg, &metadata).expect("cfg");
        let submitter = shared.new_submitter();
        let backend: Arc<dyn InferenceBackend> = Arc::new(SelectiveSequentialBackend {
            metadata,
            calls: AtomicUsize::new(0),
        });
        let (reply_tx, reply_rx) = mpsc::sync_channel(4);
        let handle = spawn_test_pipeline(Arc::clone(&shared), backend, 2, reply_tx);

        submitter
            .try_submit(vec![encode_f32_pair(1.0, 2.0)], 1, 1)
            .expect("submit");
        // Simulate a slow response writer stalling before dequeuing the completed item.
        thread::sleep(Duration::from_millis(80));
        let done = reply_rx.recv().expect("reply");
        let ok = done.reply.expect("must succeed");
        assert!(
            ok.compute_infer < Duration::from_millis(50),
            "compute_infer must measure backend execution only, got {:?}",
            ok.compute_infer
        );

        drop(submitter);
        handle.join().expect("clean exit");
    }

    #[test]
    fn test_coalesced_batch_delivers_shared_arc_slices_without_copying() {
        let shared_buf = Arc::new(vec![1u8, 2, 3, 4]);
        assert!(OutputBuffer::from_shared_range(Arc::clone(&shared_buf), 2, 1).is_none());
        assert!(OutputBuffer::from_shared_range(Arc::clone(&shared_buf), 0, 5).is_none());
        let empty = OutputBuffer::from_shared_range(Arc::clone(&shared_buf), 2, 2)
            .expect("empty in-bounds range");
        assert_eq!(empty.as_slice(), &[] as &[u8]);
        assert_eq!(empty.len(), 0);

        let metadata = ModelMetadataResponse {
            name: "shared_slice_model".to_string(),
            versions: vec!["1".to_string()],
            platform: CASTFORGE_PLATFORM.to_string(),
            inputs: vec![TensorMetadata {
                name: "x".to_string(),
                datatype: KSERVE_DATATYPE_FP32.to_string(),
                shape: vec![-1, 2],
            }],
            outputs: vec![
                TensorMetadata {
                    name: "y_double".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: vec![-1, 2],
                },
                TensorMetadata {
                    name: "y_neg".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: vec![-1, 2],
                },
            ],
        };

        struct MultiOutNativeBackend {
            metadata: ModelMetadataResponse,
        }

        impl InferenceBackend for MultiOutNativeBackend {
            fn metadata(&self) -> &ModelMetadataResponse {
                &self.metadata
            }

            fn supports_native_batching(&self) -> bool {
                true
            }

            fn infer_batch(
                &self,
                inputs: &[Vec<u8>],
                _batch_size: usize,
            ) -> Result<Vec<Vec<u8>>, String> {
                let mut doubled = Vec::with_capacity(inputs[0].len());
                let mut negated = Vec::with_capacity(inputs[0].len());
                for &chunk in inputs[0].as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(chunk);
                    doubled.extend_from_slice(&(v * 2.0).to_le_bytes());
                    negated.extend_from_slice(&(-v).to_le_bytes());
                }
                Ok(vec![doubled, negated])
            }
        }

        let cfg = BatchCoordinatorConfig {
            max_batch_size: 4,
            max_batch_delay: Duration::from_millis(200),
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 8,
        };
        let shared = BatchCoordinatorShared::<usize>::new(cfg, &metadata).expect("shared");
        let submitter = shared.new_submitter();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MultiOutNativeBackend { metadata });
        let (reply_tx, reply_rx) = mpsc::sync_channel(8);
        let handle = spawn_test_pipeline(Arc::clone(&shared), backend, 2, reply_tx);

        let mut item1_in = encode_f32_pair(3.0, 4.0);
        item1_in.extend_from_slice(&encode_f32_pair(5.0, 6.0));
        submitter
            .try_submit(vec![encode_f32_pair(1.0, 2.0)], 1, 0)
            .expect("submit 0");
        submitter
            .try_submit(vec![item1_in], 2, 1)
            .expect("submit 1");
        submitter
            .try_submit(vec![encode_f32_pair(7.0, 8.0)], 1, 2)
            .expect("submit 2");

        let mut done = [
            reply_rx.recv().expect("r0"),
            reply_rx.recv().expect("r1"),
            reply_rx.recv().expect("r2"),
        ];
        done.sort_by_key(|d| d.context);

        let ok0 = done[0].reply.as_ref().expect("item 0 ok");
        let ok1 = done[1].reply.as_ref().expect("item 1 ok");
        let ok2 = done[2].reply.as_ref().expect("item 2 ok");

        for out_idx in 0..2 {
            let (arc0, s0, e0) = match &ok0.outputs[out_idx] {
                OutputBuffer::SharedSlice { data, start, end } => (data, *start, *end),
                OutputBuffer::Owned(_) => panic!("expected SharedSlice for item 0"),
            };
            let (arc1, s1, e1) = match &ok1.outputs[out_idx] {
                OutputBuffer::SharedSlice { data, start, end } => (data, *start, *end),
                OutputBuffer::Owned(_) => panic!("expected SharedSlice for item 1"),
            };
            let (arc2, s2, e2) = match &ok2.outputs[out_idx] {
                OutputBuffer::SharedSlice { data, start, end } => (data, *start, *end),
                OutputBuffer::Owned(_) => panic!("expected SharedSlice for item 2"),
            };
            assert!(Arc::ptr_eq(arc0, arc1));
            assert!(Arc::ptr_eq(arc0, arc2));
            assert_eq!((s0, e0), (0, 8));
            assert_eq!((s1, e1), (8, 24));
            assert_eq!((s2, e2), (24, 32));
        }

        assert_eq!(ok0.outputs[0].as_slice(), encode_f32_pair(2.0, 4.0));
        assert_eq!(ok0.outputs[1].as_slice(), encode_f32_pair(-1.0, -2.0));
        let mut expected_1_double = encode_f32_pair(6.0, 8.0);
        expected_1_double.extend_from_slice(&encode_f32_pair(10.0, 12.0));
        assert_eq!(ok1.outputs[0].as_slice(), expected_1_double);
        assert_eq!(ok2.outputs[0].as_slice(), encode_f32_pair(14.0, 16.0));
        assert_eq!(ok2.outputs[1].as_slice(), encode_f32_pair(-7.0, -8.0));

        drop(submitter);
        handle.join().expect("clean exit");
    }

    struct BarrierConcurrencyBackend {
        metadata: ModelMetadataResponse,
        native_batch: bool,
        barrier: Arc<std::sync::Barrier>,
        active: AtomicUsize,
        peak_active: AtomicUsize,
    }

    impl BarrierConcurrencyBackend {
        fn record_concurrency(&self) {
            let cur = self.active.fetch_add(1, Ordering::AcqRel) + 1;
            self.peak_active.fetch_max(cur, Ordering::AcqRel);
            self.barrier.wait();
            self.active.fetch_sub(1, Ordering::AcqRel);
        }
    }

    impl InferenceBackend for BarrierConcurrencyBackend {
        fn metadata(&self) -> &ModelMetadataResponse {
            &self.metadata
        }

        fn supports_native_batching(&self) -> bool {
            self.native_batch
        }

        fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
            self.record_concurrency();
            Ok(inputs.to_vec())
        }

        fn infer_batch(
            &self,
            inputs: &[Vec<u8>],
            _batch_size: usize,
        ) -> Result<Vec<Vec<u8>>, String> {
            if !self.native_batch {
                return self.infer(inputs);
            }
            self.record_concurrency();
            Ok(inputs.to_vec())
        }
    }

    #[test]
    fn test_non_native_backend_fans_out_concurrently_across_workers() {
        let metadata = test_metadata("fanout_conc");
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 4,
            max_batch_delay: Duration::from_millis(50),
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 8,
        };
        let shared = BatchCoordinatorShared::<u32>::new(cfg, &metadata).expect("cfg");
        let submitter = shared.new_submitter();
        let backend = Arc::new(BarrierConcurrencyBackend {
            metadata,
            native_batch: false,
            barrier: Arc::new(std::sync::Barrier::new(2)),
            active: AtomicUsize::new(0),
            peak_active: AtomicUsize::new(0),
        });
        let (reply_tx, reply_rx) = mpsc::sync_channel(8);
        let handle = spawn_test_pipeline(
            Arc::clone(&shared),
            Arc::clone(&backend) as Arc<dyn InferenceBackend>,
            2,
            reply_tx,
        );

        submitter
            .try_submit(vec![encode_f32_pair(1.0, 2.0)], 1, 1)
            .expect("submit 1");
        submitter
            .try_submit(vec![encode_f32_pair(3.0, 4.0)], 1, 2)
            .expect("submit 2");

        let r1 = reply_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("reply 1");
        let r2 = reply_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("reply 2");
        assert!(r1.reply.is_ok());
        assert!(r2.reply.is_ok());
        assert!(backend.peak_active.load(Ordering::Acquire) >= 2);

        drop(submitter);
        handle.join().expect("clean exit");
    }

    #[test]
    fn test_native_batch_executes_concurrently_across_workers() {
        let metadata = test_metadata("native_conc");
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 2,
            max_batch_delay: Duration::from_millis(200),
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 8,
        };
        let shared = BatchCoordinatorShared::<u32>::new(cfg, &metadata).expect("cfg");
        let submitter = shared.new_submitter();
        let backend = Arc::new(BarrierConcurrencyBackend {
            metadata,
            native_batch: true,
            barrier: Arc::new(std::sync::Barrier::new(2)),
            active: AtomicUsize::new(0),
            peak_active: AtomicUsize::new(0),
        });
        let (reply_tx, reply_rx) = mpsc::sync_channel(8);
        let handle = spawn_test_pipeline(
            Arc::clone(&shared),
            Arc::clone(&backend) as Arc<dyn InferenceBackend>,
            2,
            reply_tx,
        );

        for id in 0..4u32 {
            submitter
                .try_submit(vec![encode_f32_pair(id as f32, 1.0)], 1, id)
                .expect("submit");
        }

        let mut exec_deltas = 0u64;
        for _ in 0..4 {
            let done = reply_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("reply");
            let ok = done.reply.expect("must succeed");
            exec_deltas += ok.execution_count_delta;
        }
        assert_eq!(exec_deltas, 2);
        assert!(backend.peak_active.load(Ordering::Acquire) >= 2);

        drop(submitter);
        handle.join().expect("clean exit");
    }

    #[test]
    fn test_coordinator_close_guard_handles_disconnected_exec_channel() {
        let metadata = test_metadata("disconnect_model");
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 2,
            max_batch_delay: Duration::ZERO,
            preferred_batch_sizes: Vec::new(),
            max_queue_size: 4,
        };
        let shared = BatchCoordinatorShared::<u32>::new(cfg, &metadata).expect("cfg");
        let submitter = shared.new_submitter();
        let (exec_tx, exec_rx) = mpsc::sync_channel::<BatchExecutionWork<u32>>(0);
        drop(exec_rx);
        let (reply_tx, reply_rx) = mpsc::sync_channel(4);

        submitter
            .try_submit(vec![encode_f32_pair(1.0, 2.0)], 1, 10)
            .expect("submit 10");
        submitter
            .try_submit(vec![encode_f32_pair(3.0, 4.0)], 1, 20)
            .expect("submit 20");
        submitter
            .try_submit(vec![encode_f32_pair(5.0, 6.0)], 1, 30)
            .expect("submit 30");

        run_batch_coordinator(&shared, false, exec_tx, reply_tx);

        let mut seen = Vec::new();
        while let Ok(done) = reply_rx.try_recv() {
            let err = done.reply.expect_err("must fail with shutting_down");
            assert!(err.shutting_down);
            seen.push(done.context);
        }
        seen.sort_unstable();
        assert_eq!(seen, vec![10, 20, 30]);
    }

    #[test]
    fn test_non_native_backend_dispatches_immediately_without_coalescing_delay() {
        let metadata = test_metadata("non_native_immediate");
        let cfg = BatchCoordinatorConfig {
            max_batch_size: 4,
            max_batch_delay: Duration::from_millis(200),
            preferred_batch_sizes: vec![2, 4],
            max_queue_size: 8,
        };
        let shared = BatchCoordinatorShared::<u32>::new(cfg, &metadata).expect("cfg");
        let submitter = shared.new_submitter();
        let backend = Arc::new(SelectiveSequentialBackend {
            metadata,
            calls: AtomicUsize::new(0),
        });
        let (reply_tx, reply_rx) = mpsc::sync_channel(4);
        let handle = spawn_test_pipeline(
            Arc::clone(&shared),
            Arc::clone(&backend) as Arc<dyn InferenceBackend>,
            2,
            reply_tx,
        );

        let started = Instant::now();
        submitter
            .try_submit(vec![encode_f32_pair(1.0, 2.0)], 1, 99)
            .expect("submit");

        let done = reply_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("reply");
        let elapsed = started.elapsed();
        assert_eq!(done.context, 99);
        let ok = done.reply.expect("must succeed");
        assert_eq!(ok.outputs[0], encode_f32_pair(6.0, 7.0));
        assert_eq!(ok.execution_count_delta, 1);
        assert_eq!(backend.calls.load(Ordering::Acquire), 1);
        assert!(
            elapsed < Duration::from_millis(100),
            "non-native backend should dispatch immediately without waiting 200ms, took {elapsed:?}"
        );
        assert!(
            ok.batch_wait < Duration::from_millis(100),
            "non-native backend batch_wait should be near zero, got {:?}",
            ok.batch_wait
        );

        drop(submitter);
        handle.join().expect("clean exit");
    }
}
