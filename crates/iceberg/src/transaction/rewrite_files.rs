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

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use uuid::Uuid;

use crate::error::{Result, invalid_data};
use crate::spec::{DataContentType, DataFile, Operation};
use crate::table::Table;
use crate::transaction::action::CommitStatus;
use crate::transaction::snapshot::conflicts::PlannedSnapshot;
use crate::transaction::snapshot::merging::{MergingIntent, MergingSnapshotProducer};
use crate::transaction::snapshot::{validate_files_not_live, validate_required_snapshot};
use crate::transaction::{ActionCommit, TransactionAction};
use crate::{Error, ErrorKind};

/// Replaces data files with others that hold the same rows, for example to compact small files.
///
/// Create the transaction from the table whose current snapshot the rows were read from. The
/// added files get the sequence number of that snapshot, so equality deletes that are committed
/// after it still apply to their rows.
///
/// In format version 3, write the added files with
/// [`schema_with_row_lineage`](crate::metadata_columns::schema_with_row_lineage) and the scanned
/// `_row_id` and `_last_updated_sequence_number`, as the rows get new row IDs otherwise.
///
/// In that version, rewriting a file that an append or overwrite of the same transaction added fails
/// with [`ErrorKind::FeatureUnsupported`].
///
/// The commit fails with [`crate::CommitErrorKind::Conflict`], without retrying, if rows of a
/// removed file were deleted, or the file itself was removed, after that snapshot.
///
/// Two rewrites in the first transaction after an upgrade to format version 3 also conflict: the
/// first one gives the table's rows their row IDs, which the files of the second one lack. Commit
/// them one after the other, or use one action for both.
#[derive(Clone)]
pub struct RewriteFilesAction {
    commit_uuid: Option<Uuid>,
    snapshot_properties: HashMap<String, String>,
    added_data_files: Vec<DataFile>,
    deleted_data_files: Vec<DataFile>,
    planned: PlannedSnapshot,
    required_snapshot: Option<Option<i64>>,
}

impl RewriteFilesAction {
    pub(crate) fn new(planned: PlannedSnapshot) -> Self {
        Self {
            commit_uuid: None,
            snapshot_properties: HashMap::new(),
            added_data_files: vec![],
            deleted_data_files: vec![],
            planned,
            required_snapshot: None,
        }
    }

    /// Add the data files that hold the rewritten rows.
    pub fn add_data_files(mut self, data_files: impl IntoIterator<Item = DataFile>) -> Self {
        self.added_data_files.extend(data_files);
        self
    }

    /// Remove the data files that the rows were read from. They may have any partition spec.
    pub fn delete_data_files(mut self, data_files: impl IntoIterator<Item = DataFile>) -> Self {
        self.deleted_data_files.extend(data_files);
        self
    }

    /// Require `snapshot_id` to still be the table's current snapshot, `None` for no snapshot.
    ///
    /// # Errors
    ///
    /// The commit fails with [`crate::CommitErrorKind::StaleSnapshot`], without retrying, if
    /// another snapshot is current.
    pub fn require_snapshot(mut self, snapshot_id: Option<i64>) -> Self {
        self.required_snapshot = Some(snapshot_id);
        self
    }

    /// Set commit UUID for the snapshot.
    pub fn set_commit_uuid(mut self, commit_uuid: Uuid) -> Self {
        self.commit_uuid = Some(commit_uuid);
        self
    }

    /// Set snapshot summary properties.
    pub fn set_snapshot_properties(mut self, snapshot_properties: HashMap<String, String>) -> Self {
        self.snapshot_properties = snapshot_properties;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.deleted_data_files.is_empty() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "No data files to rewrite found",
            ));
        }
        let mut added = HashSet::new();
        let mut deleted = HashSet::new();
        for (files, paths) in [
            (&self.added_data_files, &mut added),
            (&self.deleted_data_files, &mut deleted),
        ] {
            for file in files {
                if file.content_type() != DataContentType::Data {
                    return Err(invalid_data!(
                        "Only data files can be rewritten, got {:?} for {}",
                        file.content_type(),
                        file.file_path()
                    ));
                }
                if !paths.insert(file.file_path()) {
                    return Err(invalid_data!(
                        "Data file {} is given twice",
                        file.file_path()
                    ));
                }
            }
        }
        if let Some(path) = added.intersection(&deleted).next() {
            return Err(invalid_data!("Cannot both add and remove data file {path}"));
        }
        let rows = |files: &[DataFile]| files.iter().map(|file| file.record_count()).sum::<u64>();
        let (added, deleted) = (rows(&self.added_data_files), rows(&self.deleted_data_files));
        if added > deleted {
            return Err(invalid_data!(
                "A rewrite must keep the same rows, but it adds {added} and removes {deleted}"
            ));
        }
        Ok(())
    }
}

#[async_trait]
impl TransactionAction for RewriteFilesAction {
    type State = MergingSnapshotProducer;

    fn new_state(&self) -> MergingSnapshotProducer {
        MergingSnapshotProducer::new(
            MergingIntent::builder()
                .commit_uuid(self.commit_uuid.unwrap_or_else(Uuid::now_v7))
                .operation(Operation::Replace)
                .snapshot_properties(self.snapshot_properties.clone())
                .added_data_files(self.added_data_files.clone())
                .removed_data_files(self.deleted_data_files.clone())
                .fail_missing_delete_paths(true)
                .planned_snapshot(self.planned)
                .keep_sequence_number(true)
                .build(),
        )
    }

    async fn commit(
        &self,
        state: &mut MergingSnapshotProducer,
        table: &Table,
    ) -> Result<ActionCommit> {
        self.validate()?;
        validate_required_snapshot(table, self.required_snapshot)?;
        validate_files_not_live(table, &self.added_data_files).await?;
        state.apply(table).await
    }

    async fn cleanup(self, _state: MergingSnapshotProducer, _table: &Table, _status: CommitStatus) {
        // TODO(#3417): remove the producer's uncommitted artifacts once terminal
        // cleanup is wired up.
    }
}
