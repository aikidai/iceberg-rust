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
use crate::writer::base_writer::deletion_vector_writer::DeletionVectors;
use crate::{Error, ErrorKind};

/// Adds data files and deletion vectors in one snapshot.
///
/// Position and equality delete files are not accepted, since nothing here checks that they still
/// apply to the rows they were written for.
///
/// The commit fails with [`crate::CommitErrorKind::Conflict`], without retrying, if a concurrent
/// commit removed a data file that a deletion vector refers to, or deleted other rows of it.
#[derive(Clone)]
pub struct RowDeltaAction {
    commit_uuid: Option<Uuid>,
    snapshot_properties: HashMap<String, String>,
    added_data_files: Vec<DataFile>,
    added_delete_files: Vec<DataFile>,
    removed_delete_files: Vec<DataFile>,
    planned: PlannedSnapshot,
    vectors_planned: Vec<PlannedSnapshot>,
    required_snapshot: Option<Option<i64>>,
}

impl RowDeltaAction {
    pub(crate) fn new(planned: PlannedSnapshot) -> Self {
        Self {
            commit_uuid: None,
            snapshot_properties: HashMap::new(),
            added_data_files: vec![],
            added_delete_files: vec![],
            removed_delete_files: vec![],
            planned,
            vectors_planned: vec![],
            required_snapshot: None,
        }
    }

    /// Add data files, for new and updated rows.
    pub fn add_data_files(mut self, data_files: impl IntoIterator<Item = DataFile>) -> Self {
        self.added_data_files.extend(data_files);
        self
    }

    /// Add deletion vectors, and remove the delete files that they replace.
    pub fn add_deletion_vectors(mut self, deletion_vectors: DeletionVectors) -> Self {
        self.vectors_planned.push(deletion_vectors.planned);
        self.added_delete_files
            .extend(deletion_vectors.delete_files);
        self.removed_delete_files
            .extend(deletion_vectors.replaced_delete_files);
        self
    }

    /// Adds delete files of any kind without the checks that a writer needs.
    #[cfg(test)]
    pub(crate) fn add_unchecked_delete_files(
        mut self,
        delete_files: impl IntoIterator<Item = DataFile>,
    ) -> Self {
        self.added_delete_files.extend(delete_files);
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
        if self.added_data_files.is_empty() && self.added_delete_files.is_empty() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "No added data files or delete files found",
            ));
        }
        if let Some(file) = self
            .added_data_files
            .iter()
            .find(|file| file.content_type() != DataContentType::Data)
            .or_else(|| {
                self.added_delete_files
                    .iter()
                    .find(|file| file.content_type() == DataContentType::Data)
            })
        {
            return Err(invalid_data!(
                "File {} has content type {:?}, which does not match how it was added",
                file.file_path(),
                file.content_type()
            ));
        }
        let mut paths = HashSet::new();
        if let Some(file) = self
            .added_data_files
            .iter()
            .find(|file| !paths.insert(file.file_path()))
        {
            return Err(invalid_data!(
                "Cannot add data file {} twice",
                file.file_path()
            ));
        }
        if self.vectors_planned.windows(2).any(|w| w[0] != w[1]) {
            return Err(invalid_data!(
                "All deletion vectors of a commit must be written for the same snapshot"
            ));
        }
        Ok(())
    }

    /// The older of the snapshots that the transaction and the deletion vectors were planned
    /// against. Rows may have been read from either.
    fn planned_snapshot(&self) -> PlannedSnapshot {
        self.vectors_planned
            .iter()
            .copied()
            .fold(self.planned, PlannedSnapshot::older)
    }
}

#[async_trait]
impl TransactionAction for RowDeltaAction {
    type State = MergingSnapshotProducer;

    fn new_state(&self) -> MergingSnapshotProducer {
        let operation = match (
            self.added_data_files.is_empty(),
            self.added_delete_files.is_empty(),
        ) {
            (_, true) => Operation::Append,
            (true, false) => Operation::Delete,
            (false, false) => Operation::Overwrite,
        };
        MergingSnapshotProducer::new(
            MergingIntent::builder()
                .commit_uuid(self.commit_uuid.unwrap_or_else(Uuid::now_v7))
                .operation(operation)
                .snapshot_properties(self.snapshot_properties.clone())
                .added_data_files(self.added_data_files.clone())
                .added_delete_files(self.added_delete_files.clone())
                .removed_delete_files(self.removed_delete_files.clone())
                .fail_missing_delete_paths(true)
                .planned_snapshot(self.planned_snapshot())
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
        if !self.vectors_planned.is_empty() {
            for planned in self.vectors_planned.iter().chain([&self.planned]) {
                planned.require_ancestor(table.metadata())?;
            }
        }
        validate_files_not_live(table, &self.added_data_files).await?;
        state.apply(table).await
    }

    async fn cleanup(self, _state: MergingSnapshotProducer, _table: &Table, _status: CommitStatus) {
        // TODO(#3417): remove the producer's uncommitted artifacts once terminal
        // cleanup is wired up.
    }
}
