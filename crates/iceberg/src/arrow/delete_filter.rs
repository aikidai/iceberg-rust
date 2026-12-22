// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use tokio::sync::Notify;
use tokio::sync::futures::OwnedNotified;

use crate::arrow::caching_delete_file_loader::EqDeleteSet;
use crate::delete_vector::DeleteVector;
use crate::scan::{FileScanTask, FileScanTaskDeleteFile};
use crate::spec::DataContentType;
use crate::{Error, ErrorKind, Result};

#[derive(Debug)]
enum EqDelState {
    Loading(Arc<Notify>),
    Loaded(Arc<EqDeleteSet>),
    /// The next task that needs the file loads it again.
    Failed(Box<Error>),
}

/// State tracking for positional delete files.
/// Unlike equality deletes, positional deletes must be fully loaded before
/// the ArrowReader proceeds because retrieval is synchronous and non-blocking.
#[derive(Debug)]
enum PosDelState {
    /// The file is currently being loaded by a task.
    /// Other tasks wait on the attempt for it to finish or fail.
    Loading(Arc<PosDelAttempt>),
    /// The file has been fully loaded and merged into the delete vector map.
    Loaded,
}

#[derive(Debug, Default)]
struct DeleteFileFilterState {
    delete_vectors: HashMap<String, Arc<Mutex<DeleteVector>>>,
    equality_deletes: HashMap<String, EqDelState>,
    positional_deletes: HashMap<String, PosDelState>,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteFilter {
    state: Arc<RwLock<DeleteFileFilterState>>,
}

/// One attempt to load a positional delete file, shared with the tasks waiting on it.
#[derive(Debug, Default)]
pub(crate) struct PosDelAttempt {
    notify: Arc<Notify>,
    /// Set when the load fails, so the tasks waiting on it get the error instead of
    /// each opening the file again.
    failure: OnceLock<Error>,
}

/// A wait on another task's positional delete load, from [`PosDelLoadAction::WaitFor`].
pub(crate) struct PosDelWait {
    notified: OwnedNotified,
    attempt: Arc<PosDelAttempt>,
}

impl PosDelWait {
    /// Waits for the load to end. Returns its error if it failed. `Ok` means it finished
    /// or was dropped without an error, so the caller must call
    /// [`DeleteFilter::try_start_pos_del_load`] again rather than assume the file is loaded.
    pub(crate) async fn wait(self) -> Result<()> {
        self.notified.await;
        match self.attempt.failure.get() {
            Some(error) => Err(error.duplicate()),
            None => Ok(()),
        }
    }
}

/// Action to take when trying to start loading a positional delete file
pub(crate) enum PosDelLoadAction {
    /// The file is not loaded, the caller should load it and call
    /// [`PosDelLoadGuard::finish`] once its delete vectors are merged.
    Load(PosDelLoadGuard),
    /// The file is already loaded, nothing to do.
    AlreadyLoaded,
    /// The file is currently being loaded by another task.
    /// The caller *must* await [`PosDelWait::wait`] to ensure data availability before
    /// returning, as subsequent access (get_delete_vector) is synchronous. The
    /// wait is created under the state lock so it cannot miss the loader's
    /// `notify_waiters()` (which stores no permit).
    WaitFor(PosDelWait),
}

/// Ownership of an in-progress positional delete load, returned by
/// [`DeleteFilter::try_start_pos_del_load`].
///
/// [`finish`](Self::finish) marks the file loaded. [`fail`](Self::fail) hands the error to
/// the tasks waiting on this attempt. Dropping the guard without finishing removes the
/// `Loading` marker and wakes the waiters, so a later attempt can load the file instead of
/// waiting forever.
pub(crate) struct PosDelLoadGuard {
    filter: DeleteFilter,
    file_path: String,
    attempt: Arc<PosDelAttempt>,
    finished: bool,
}

impl PosDelLoadGuard {
    /// Marks the file as loaded and wakes any waiters.
    pub(crate) fn finish(mut self) {
        self.finished = true;
        self.filter.finish_pos_del_load(&self.file_path);
    }

    /// Ends the load with `error`, which the tasks waiting on it return. Later calls to
    /// [`DeleteFilter::try_start_pos_del_load`] start a new attempt.
    pub(crate) fn fail(self, error: &Error) {
        let _ = self.attempt.failure.set(error.duplicate());
    }
}

impl Drop for PosDelLoadGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.filter.abandon_pos_del_load(&self.file_path);
        }
    }
}

/// Ownership of an in-progress equality delete load, returned by
/// [`DeleteFilter::try_start_eq_del_load`].
///
/// Dropping it without calling [`finish`](Self::finish) or [`fail`](Self::fail) fails the load,
/// so the tasks waiting for it never wait forever.
pub(crate) struct EqDelLoadGuard {
    filter: DeleteFilter,
    file_path: String,
    ended: bool,
}

impl EqDelLoadGuard {
    /// Stores the loaded set and wakes any waiters.
    pub(crate) fn finish(mut self, set: Arc<EqDeleteSet>) {
        self.end(EqDelState::Loaded(set));
    }

    /// Ends the load with `error`, which the tasks waiting on it return.
    pub(crate) fn fail(mut self, error: &Error) {
        self.end(EqDelState::Failed(Box::new(error.duplicate())));
    }

    fn end(&mut self, new_state: EqDelState) {
        self.ended = true;
        // This also runs while unwinding from a panic, where a second panic would abort.
        let mut state = self
            .filter
            .state
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let old_state = state
            .equality_deletes
            .insert(self.file_path.clone(), new_state);
        drop(state);
        debug_assert!(matches!(old_state, Some(EqDelState::Loading(_))));
        if let Some(EqDelState::Loading(notify)) = old_state {
            notify.notify_waiters();
        }
    }
}

impl Drop for EqDelLoadGuard {
    fn drop(&mut self) {
        if !self.ended {
            let message = format!(
                "Loading equality delete file '{}' stopped before it was complete",
                self.file_path
            );
            let error = Error::new(ErrorKind::Unexpected, message);
            self.end(EqDelState::Failed(Box::new(error)));
        }
    }
}

impl DeleteFilter {
    pub(crate) fn new() -> Self {
        Self {
            state: Arc::new(RwLock::new(DeleteFileFilterState::default())),
        }
    }

    /// Retrieve a delete vector for the data file associated with a given file scan task
    pub(crate) fn get_delete_vector(
        &self,
        file_scan_task: &FileScanTask,
    ) -> Option<Arc<Mutex<DeleteVector>>> {
        self.get_delete_vector_for_path(file_scan_task.data_file_path())
    }

    /// Retrieve a delete vector for a data file
    pub(crate) fn get_delete_vector_for_path(
        &self,
        data_file_path: &str,
    ) -> Option<Arc<Mutex<DeleteVector>>> {
        self.state
            .read()
            .ok()
            .and_then(|st| st.delete_vectors.get(data_file_path).cloned())
    }

    /// Marks an equality delete file as "loading". Returns `None` if it is loaded already, or if
    /// another task is loading it.
    pub(crate) fn try_start_eq_del_load(&self, file_path: &str) -> Option<EqDelLoadGuard> {
        let mut state = self.state.write().unwrap();
        if let Some(EqDelState::Loading(_) | EqDelState::Loaded(_)) =
            state.equality_deletes.get(file_path)
        {
            return None;
        }
        let loading = EqDelState::Loading(Arc::new(Notify::new()));
        state
            .equality_deletes
            .insert(file_path.to_string(), loading);
        Some(EqDelLoadGuard {
            filter: self.clone(),
            file_path: file_path.to_string(),
            ended: false,
        })
    }

    /// Attempts to mark a positional delete file as "loading".
    ///
    /// Returns an action dictating whether the caller should load the file,
    /// wait for another task to load it, or do nothing.
    pub(crate) fn try_start_pos_del_load(&self, file_path: &str) -> PosDelLoadAction {
        let mut state = self.state.write().unwrap();

        if let Some(state) = state.positional_deletes.get(file_path) {
            match state {
                PosDelState::Loaded => return PosDelLoadAction::AlreadyLoaded,
                PosDelState::Loading(attempt) => {
                    return PosDelLoadAction::WaitFor(PosDelWait {
                        notified: attempt.notify.clone().notified_owned(),
                        attempt: attempt.clone(),
                    });
                }
            }
        }

        let attempt = Arc::new(PosDelAttempt::default());
        state
            .positional_deletes
            .insert(file_path.to_string(), PosDelState::Loading(attempt.clone()));

        PosDelLoadAction::Load(PosDelLoadGuard {
            filter: self.clone(),
            file_path: file_path.to_string(),
            attempt,
            finished: false,
        })
    }

    /// Marks a positional delete file as successfully loaded and notifies any waiting tasks.
    fn finish_pos_del_load(&self, file_path: &str) {
        let notify = {
            let mut state = self.state.write().unwrap();
            if let Some(PosDelState::Loading(attempt)) = state
                .positional_deletes
                .insert(file_path.to_string(), PosDelState::Loaded)
            {
                Some(attempt)
            } else {
                None
            }
        };

        if let Some(attempt) = notify {
            attempt.notify.notify_waiters();
        }
    }

    /// Removes the `Loading` marker of a positional delete file whose load failed or was
    /// dropped, and wakes the tasks waiting on it.
    fn abandon_pos_del_load(&self, file_path: &str) {
        // This runs from `Drop`, possibly while unwinding from a panic that poisoned the
        // lock; a second panic here would abort.
        let removed = self
            .state
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .positional_deletes
            .remove(file_path);
        debug_assert!(matches!(removed, Some(PosDelState::Loading(_))));
        if let Some(PosDelState::Loading(attempt)) = removed {
            attempt.notify.notify_waiters();
        }
    }

    /// Retrieve the equality delete set for a given eq delete file path
    ///
    /// Waits for a load in progress, and returns its error if it fails.
    pub(crate) async fn get_equality_delete_set_for_delete_file_path(
        &self,
        file_path: &str,
    ) -> Result<Option<Arc<EqDeleteSet>>> {
        loop {
            // Created under the read lock, so `notify_waiters()`, which stores no permit, cannot
            // run between reading the state and waiting.
            let notified = match self.state.read().unwrap().equality_deletes.get(file_path) {
                None => return Ok(None),
                Some(EqDelState::Loading(notify)) => notify.clone().notified_owned(),
                Some(EqDelState::Loaded(set)) => return Ok(Some(set.clone())),
                Some(EqDelState::Failed(error)) => return Err(error.duplicate()),
            };
            notified.await;
        }
    }

    /// Builds the equality-delete sets applicable to the given task, one per distinct
    /// equality-column layout.
    pub(crate) async fn build_equality_delete_sets(
        &self,
        file_scan_task: &FileScanTask,
    ) -> Result<Vec<Arc<EqDeleteSet>>> {
        let mut groups: HashMap<Vec<i32>, Vec<Arc<EqDeleteSet>>> = HashMap::new();
        for delete in file_scan_task.deletes() {
            if !is_equality_delete(delete) {
                continue;
            }

            let Some(set) = self
                .get_equality_delete_set_for_delete_file_path(delete.file_path())
                .await?
            else {
                return Err(Error::new(
                    ErrorKind::Unexpected,
                    format!(
                        "Missing equality delete set for delete file '{}'",
                        delete.file_path()
                    ),
                ));
            };
            let set = set.convert_to_schema(file_scan_task.schema())?;

            let layout = set.fields.iter().map(|(_, id, _)| *id).collect();
            groups.entry(layout).or_default().push(set);
        }

        let mut result = Vec::with_capacity(groups.len());
        for mut sets in groups.into_values() {
            if sets.len() == 1 {
                result.push(sets.pop().unwrap());
            } else {
                let base = sets
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, set)| set.keys.len())
                    .map(|(idx, _)| idx)
                    .expect("group is non-empty");
                let mut combined = (*sets.swap_remove(base)).clone();
                for other in &sets {
                    combined.union(other)?;
                }
                result.push(Arc::new(combined));
            }
        }
        Ok(result)
    }

    pub(crate) fn upsert_delete_vector(
        &mut self,
        data_file_path: String,
        delete_vector: DeleteVector,
    ) {
        let mut state = self.state.write().unwrap();

        let Some(entry) = state.delete_vectors.get_mut(&data_file_path) else {
            state
                .delete_vectors
                .insert(data_file_path, Arc::new(Mutex::new(delete_vector)));
            return;
        };

        *entry.lock().unwrap() |= delete_vector;
    }
}

pub(crate) fn is_equality_delete(f: &FileScanTaskDeleteFile) -> bool {
    matches!(f.file_type(), DataContentType::EqualityDeletes)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::fs::File;
    use std::path::Path;
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::Schema as ArrowSchema;
    use parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;
    use tempfile::TempDir;

    use super::*;
    use crate::arrow::caching_delete_file_loader::{
        CachingDeleteFileLoader, EqDeleteKey, EqDeleteKeySet, EqDeleteSet,
    };
    use crate::io::FileIO;
    use crate::runtime::Runtime;
    use crate::spec::{DataFileFormat, Datum, NestedField, PrimitiveType, Schema, Type};

    type ArrowSchemaRef = Arc<ArrowSchema>;

    const FIELD_ID_POSITIONAL_DELETE_FILE_PATH: u64 = 2147483546;
    const FIELD_ID_POSITIONAL_DELETE_POS: u64 = 2147483545;

    // Regression test for the positional-delete lost-wakeup hang.
    //
    // Drives the real API through the losing interleaving: the loader fires
    // `notify_waiters()` (via `finish_pos_del_load`) *before* the waiter awaits the notifier
    // handed back by `WaitFor`. `notify_waiters()` stores no permit, so this only completes if
    // the waiter's `Notified` was created before the signal. Because `WaitFor` now carries an
    // `OwnedNotified` created under the lock in `try_start_pos_del_load`, it is; on the old
    // `WaitFor(Arc<Notify>)` contract the waiter created its `Notified` too late and hung.
    #[tokio::test]
    async fn test_wait_for_completes_when_load_finishes_before_await() {
        let filter = DeleteFilter::new();
        let path = "s3://bucket/pos-delete.parquet";

        let PosDelLoadAction::Load(guard) = filter.try_start_pos_del_load(path) else {
            panic!("expected Load for a new file");
        };

        let PosDelLoadAction::WaitFor(wait) = filter.try_start_pos_del_load(path) else {
            panic!("expected WaitFor for an in-progress load");
        };

        // Loader completes and signals before the waiter awaits.
        guard.finish();

        let waited = tokio::time::timeout(std::time::Duration::from_secs(5), wait.wait()).await;
        assert!(
            matches!(waited, Ok(Ok(()))),
            "WaitFor future must resolve after finish_pos_del_load"
        );
    }

    #[tokio::test]
    async fn test_cancelled_pos_del_load_wakes_waiters_and_can_be_retried() {
        let filter = DeleteFilter::new();
        let path = "s3://bucket/pos-delete.parquet";

        let PosDelLoadAction::Load(guard) = filter.try_start_pos_del_load(path) else {
            panic!("expected Load for a new file");
        };
        let PosDelLoadAction::WaitFor(wait) = filter.try_start_pos_del_load(path) else {
            panic!("expected WaitFor for an in-progress load");
        };

        // The load is cancelled: its guard is dropped without `finish` or `fail`.
        drop(guard);

        let waited = tokio::time::timeout(std::time::Duration::from_secs(5), wait.wait()).await;
        assert!(
            matches!(waited, Ok(Ok(()))),
            "WaitFor future must resolve when the load is dropped"
        );

        // The file is not loaded, so the next caller is told to load it.
        assert!(matches!(
            filter.try_start_pos_del_load(path),
            PosDelLoadAction::Load(_)
        ));
    }

    #[tokio::test]
    async fn test_failed_pos_del_load_returns_its_error_to_waiters() {
        let filter = DeleteFilter::new();
        let path = "s3://bucket/pos-delete.parquet";

        let PosDelLoadAction::Load(guard) = filter.try_start_pos_del_load(path) else {
            panic!("expected Load for a new file");
        };
        let waits: Vec<_> = (0..2)
            .map(|_| match filter.try_start_pos_del_load(path) {
                PosDelLoadAction::WaitFor(wait) => wait,
                _ => panic!("expected WaitFor for an in-progress load"),
            })
            .collect();

        guard.fail(
            &Error::new(ErrorKind::DataInvalid, "bad file")
                .with_source(std::io::Error::other("403 Forbidden")),
        );

        for wait in waits {
            let err = tokio::time::timeout(std::time::Duration::from_secs(5), wait.wait())
                .await
                .expect("WaitFor future must resolve when the load fails")
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::DataInvalid);
            assert!(err.to_string().contains("bad file"), "{err}");
            assert!(err.to_string().contains("403 Forbidden"), "{err}");
        }

        // Only the waiters of that attempt get the error; a later call loads again.
        assert!(matches!(
            filter.try_start_pos_del_load(path),
            PosDelLoadAction::Load(_)
        ));
    }

    #[tokio::test]
    async fn test_eq_del_waiters_get_the_set_or_the_error() {
        let filter = DeleteFilter::new();
        let path = "s3://bucket/eq-delete.parquet";
        let set = Arc::new(EqDeleteSet {
            keys: EqDeleteKeySet::from_iter([EqDeleteKey(vec![Some(Datum::long(1))])]),
            fields: vec![("id".to_string(), 1, Type::Primitive(PrimitiveType::Long))],
        });
        let missing = Error::new(ErrorKind::DataInvalid, "no such file");
        type End = fn(EqDelLoadGuard, Arc<EqDeleteSet>, &Error);
        let ends: [(End, &str); 3] = [
            (|load, _, _| drop(load), "stopped before"),
            (|load, _, missing| load.fail(missing), "no such file"),
            (|load, set, _| load.finish(set), ""),
        ];
        // A failed load can be started again.
        for (end, message) in ends {
            let load = filter.try_start_eq_del_load(path).unwrap();
            assert!(filter.try_start_eq_del_load(path).is_none());
            let mut waiter = Box::pin(filter.get_equality_delete_set_for_delete_file_path(path));
            assert!(futures::poll!(&mut waiter).is_pending());
            end(load, set.clone(), &missing);
            let waited = tokio::time::timeout(std::time::Duration::from_secs(5), waiter).await;
            match waited.expect("the waiter was not woken") {
                Ok(loaded) => assert_eq!((loaded, message), (Some(set.clone()), "")),
                Err(err) => assert!(!message.is_empty() && err.message().contains(message)),
            }
        }
        assert!(filter.try_start_eq_del_load(path).is_none());
    }

    #[tokio::test]
    async fn test_delete_file_filter_load_deletes() {
        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path();
        let file_io = FileIO::new_with_fs();

        let delete_file_loader =
            CachingDeleteFileLoader::new(file_io.clone(), 10, Runtime::current());

        let file_scan_tasks = setup(table_location);

        let delete_filter = delete_file_loader
            .load_deletes(
                file_scan_tasks[0].deletes(),
                file_scan_tasks[0].schema_ref(),
            )
            .await
            .unwrap()
            .unwrap();

        let result = delete_filter
            .get_delete_vector(&file_scan_tasks[0])
            .unwrap();
        assert_eq!(result.lock().unwrap().len(), 12); // pos dels from pos del file 1 and 2

        let delete_filter = delete_file_loader
            .load_deletes(
                file_scan_tasks[1].deletes(),
                file_scan_tasks[1].schema_ref(),
            )
            .await
            .unwrap()
            .unwrap();

        let result = delete_filter
            .get_delete_vector(&file_scan_tasks[1])
            .unwrap();
        assert_eq!(result.lock().unwrap().len(), 8); // no pos dels for file 3
    }

    pub(crate) fn setup(table_location: &Path) -> Vec<FileScanTask> {
        let data_file_schema = Arc::new(Schema::builder().build().unwrap());
        let positional_delete_schema = create_pos_del_schema();

        let file_path_values = [
            vec![format!("{}/1.parquet", table_location.to_str().unwrap()); 8],
            vec![format!("{}/1.parquet", table_location.to_str().unwrap()); 8],
            vec![format!("{}/2.parquet", table_location.to_str().unwrap()); 8],
        ];
        let pos_values = [
            vec![0i64, 1, 3, 5, 6, 8, 1022, 1023],
            vec![0i64, 1, 3, 5, 20, 21, 22, 23],
            vec![0i64, 1, 3, 5, 6, 8, 1022, 1023],
        ];

        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();

        for n in 1..=3 {
            let file_path_vals = file_path_values.get(n - 1).unwrap();
            let file_path_col = Arc::new(StringArray::from_iter_values(file_path_vals));

            let pos_vals = pos_values.get(n - 1).unwrap();
            let pos_col = Arc::new(Int64Array::from_iter_values(pos_vals.clone()));

            let positional_deletes_to_write =
                RecordBatch::try_new(positional_delete_schema.clone(), vec![
                    file_path_col.clone(),
                    pos_col.clone(),
                ])
                .unwrap();

            let file = File::create(format!(
                "{}/pos-del-{}.parquet",
                table_location.to_str().unwrap(),
                n
            ))
            .unwrap();
            let mut writer = ArrowWriter::try_new(
                file,
                positional_deletes_to_write.schema(),
                Some(props.clone()),
            )
            .unwrap();

            writer
                .write(&positional_deletes_to_write)
                .expect("Writing batch");

            // writer must be closed to write footer
            writer.close().unwrap();
        }

        let pos_del_1 = FileScanTaskDeleteFile::builder()
            .with_file_path(format!(
                "{}/pos-del-1.parquet",
                table_location.to_str().unwrap()
            ))
            .with_file_size_in_bytes(
                std::fs::metadata(format!(
                    "{}/pos-del-1.parquet",
                    table_location.to_str().unwrap()
                ))
                .unwrap()
                .len(),
            )
            .with_file_type(DataContentType::PositionDeletes)
            .with_file_format(DataFileFormat::Parquet)
            .with_partition_spec_id(0)
            .build()
            .unwrap();

        let pos_del_2 = FileScanTaskDeleteFile::builder()
            .with_file_path(format!(
                "{}/pos-del-2.parquet",
                table_location.to_str().unwrap()
            ))
            .with_file_size_in_bytes(
                std::fs::metadata(format!(
                    "{}/pos-del-2.parquet",
                    table_location.to_str().unwrap()
                ))
                .unwrap()
                .len(),
            )
            .with_file_type(DataContentType::PositionDeletes)
            .with_file_format(DataFileFormat::Parquet)
            .with_partition_spec_id(0)
            .build()
            .unwrap();

        let pos_del_3 = FileScanTaskDeleteFile::builder()
            .with_file_path(format!(
                "{}/pos-del-3.parquet",
                table_location.to_str().unwrap()
            ))
            .with_file_size_in_bytes(
                std::fs::metadata(format!(
                    "{}/pos-del-3.parquet",
                    table_location.to_str().unwrap()
                ))
                .unwrap()
                .len(),
            )
            .with_file_type(DataContentType::PositionDeletes)
            .with_file_format(DataFileFormat::Parquet)
            .with_partition_spec_id(0)
            .build()
            .unwrap();

        let file_scan_tasks = vec![
            FileScanTask::builder()
                .with_file_size_in_bytes(0)
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{}/1.parquet", table_location.to_str().unwrap()))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(data_file_schema.clone())
                .with_project_field_ids(vec![])
                .with_deletes(vec![pos_del_1, pos_del_2.clone()])
                .with_case_sensitive(false)
                .build()
                .unwrap(),
            FileScanTask::builder()
                .with_file_size_in_bytes(0)
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{}/2.parquet", table_location.to_str().unwrap()))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(data_file_schema.clone())
                .with_project_field_ids(vec![])
                .with_deletes(vec![pos_del_3])
                .with_case_sensitive(false)
                .build()
                .unwrap(),
        ];

        file_scan_tasks
    }

    pub(crate) fn create_pos_del_schema() -> ArrowSchemaRef {
        let fields = vec![
            arrow_schema::Field::new("file_path", arrow_schema::DataType::Utf8, false)
                .with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_string(),
                    FIELD_ID_POSITIONAL_DELETE_FILE_PATH.to_string(),
                )])),
            arrow_schema::Field::new("pos", arrow_schema::DataType::Int64, false).with_metadata(
                HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_string(),
                    FIELD_ID_POSITIONAL_DELETE_POS.to_string(),
                )]),
            ),
        ];
        Arc::new(arrow_schema::Schema::new(fields))
    }

    fn eq_delete_file(path: &str) -> FileScanTaskDeleteFile {
        FileScanTaskDeleteFile::builder()
            .with_file_path(path.to_string())
            .with_file_size_in_bytes(1)
            .with_file_type(DataContentType::EqualityDeletes)
            .with_file_format(DataFileFormat::Parquet)
            .with_partition_spec_id(0)
            .build()
            .unwrap()
    }

    fn task_with_eq_deletes(paths: &[&str]) -> FileScanTask {
        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(2, "id2", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );
        FileScanTask::builder()
            .with_file_size_in_bytes(0)
            .with_start(0)
            .with_length(0)
            .with_data_file_path("data.parquet".to_string())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema)
            .with_project_field_ids(vec![])
            .with_deletes(paths.iter().map(|p| eq_delete_file(p)).collect())
            .with_case_sensitive(false)
            .build()
            .unwrap()
    }

    fn insert_set(filter: &DeleteFilter, path: &str, set: EqDeleteSet) {
        let load = filter.try_start_eq_del_load(path).unwrap();
        load.finish(Arc::new(set));
    }

    // Delete files that key on different equality columns must not be merged.
    #[tokio::test]
    async fn test_build_equality_delete_sets_mixed_ids_not_merged() {
        let task = task_with_eq_deletes(&["eq-a.parquet", "eq-b.parquet"]);
        let filter = DeleteFilter::new();

        insert_set(&filter, "eq-a.parquet", EqDeleteSet {
            keys: EqDeleteKeySet::from_iter([EqDeleteKey(vec![Some(Datum::long(1))])]),
            fields: vec![("id".to_string(), 1, Type::Primitive(PrimitiveType::Long))],
        });
        insert_set(&filter, "eq-b.parquet", EqDeleteSet {
            keys: EqDeleteKeySet::from_iter([EqDeleteKey(vec![Some(Datum::long(2))])]),
            fields: vec![("id2".to_string(), 2, Type::Primitive(PrimitiveType::Long))],
        });

        let sets = filter.build_equality_delete_sets(&task).await.unwrap();
        assert_eq!(sets.len(), 2);
    }

    // `union` must refuse a mismatch itself rather than trusting the caller to have grouped.
    #[test]
    fn test_union_rejects_mismatched_layout() {
        let mut a = EqDeleteSet {
            keys: EqDeleteKeySet::from_iter([EqDeleteKey(vec![Some(Datum::long(1))])]),
            fields: vec![("id".to_string(), 1, Type::Primitive(PrimitiveType::Long))],
        };
        let b = EqDeleteSet {
            keys: EqDeleteKeySet::from_iter([EqDeleteKey(vec![Some(Datum::int(2))])]),
            fields: vec![("id".to_string(), 1, Type::Primitive(PrimitiveType::Int))],
        };
        assert!(!a.layout_matches(&b));
        let err = a.union(&b).expect_err("differing types must be rejected");
        assert!(err.to_string().contains("different layouts"), "{err}");
        assert_eq!(
            a.keys.len(),
            1,
            "a rejected union must not mutate the target"
        );
    }

    // Delete files sharing an equality-column layout are unioned into a single set.
    #[tokio::test]
    async fn test_build_equality_delete_sets_same_layout_unioned() {
        let task = task_with_eq_deletes(&["eq-a.parquet", "eq-b.parquet"]);
        let filter = DeleteFilter::new();

        let fields = vec![("id".to_string(), 1, Type::Primitive(PrimitiveType::Long))];
        insert_set(&filter, "eq-a.parquet", EqDeleteSet {
            keys: EqDeleteKeySet::from_iter([EqDeleteKey(vec![Some(Datum::long(1))])]),
            fields: fields.clone(),
        });
        insert_set(&filter, "eq-b.parquet", EqDeleteSet {
            keys: EqDeleteKeySet::from_iter([EqDeleteKey(vec![Some(Datum::long(2))])]),
            fields,
        });

        let sets = filter.build_equality_delete_sets(&task).await.unwrap();
        assert_eq!(sets.len(), 1);
        assert_eq!(
            sets[0].keys,
            EqDeleteKeySet::from_iter([
                EqDeleteKey(vec![Some(Datum::long(1))]),
                EqDeleteKey(vec![Some(Datum::long(2))]),
            ])
        );
    }
}
