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
//! Checks that no concurrent commit invalidates what an action was planned on.

use std::collections::{HashMap, HashSet};

use futures::{TryStreamExt, pin_mut};

use super::live_files::{LiveFiles, live_entries, same_partition, single_data_file};
use super::manifest_filter::RemovedFileIdentity;
use super::{current_manifests, snapshot_manifests};
use crate::error::{Result, invalid_data};
use crate::spec::{
    DataContentType, DataFile, DataFileFormat, FormatVersion, ManifestContentType, ManifestEntry,
    TableMetadata,
};
use crate::table::Table;
use crate::{CommitErrorKind, Error, ErrorKind};

/// The snapshot an action was planned against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PlannedSnapshot {
    id: Option<i64>,
    sequence_number: i64,
}

impl PlannedSnapshot {
    pub(crate) fn current(table: &Table) -> Self {
        table
            .metadata()
            .current_snapshot()
            .map_or_else(Self::default, |snapshot| Self {
                id: Some(snapshot.snapshot_id()),
                sequence_number: snapshot.sequence_number(),
            })
    }

    pub(crate) fn sequence_number(&self) -> i64 {
        self.sequence_number
    }

    pub(crate) fn older(self, other: Self) -> Self {
        if other.sequence_number < self.sequence_number {
            other
        } else {
            self
        }
    }

    pub(crate) fn is_current(&self, metadata: &TableMetadata) -> bool {
        self.id == metadata.current_snapshot_id()
    }

    /// Fails unless the table's history since this snapshot is known.
    pub(crate) fn require_ancestor(&self, metadata: &TableMetadata) -> Result<()> {
        let mut ancestor = metadata.current_snapshot().cloned();
        while let Some(snapshot) = &ancestor {
            if self.id == Some(snapshot.snapshot_id()) {
                return Ok(());
            }
            ancestor = snapshot
                .parent_snapshot_id()
                .and_then(|id| metadata.snapshot_by_id(id))
                .cloned();
        }
        match self.id {
            None => Ok(()),
            Some(id) => Err(conflict(format!(
                "Snapshot {id}, which this commit was planned against, is no longer in the \
                 history of the current snapshot"
            ))),
        }
    }
}

pub(crate) fn conflict(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Commit(CommitErrorKind::Conflict), message)
}

/// Fails unless each of `files`, which are in the current snapshot, was in `planned` already or
/// was added by an earlier action of the same transaction. Returns the newest data sequence
/// number of the latter.
///
/// Rows of another newer file may already differ from what the commit was planned on. With
/// `moves_rows`, the commit writes rows of `files` to other files.
pub(crate) async fn validate_planned_files(
    table: &Table,
    planned: PlannedSnapshot,
    files: &[DataFile],
    moves_rows: bool,
) -> Result<Option<i64>> {
    let metadata = table.metadata();
    if files.is_empty() || planned.is_current(metadata) {
        return Ok(None);
    }
    planned.require_ancestor(metadata)?;
    let mut newer: HashSet<&str> = files.iter().map(|file| file.file_path()).collect();
    let file_count = newer.len();
    if let Some(snapshot) = planned.id.and_then(|id| metadata.snapshot_by_id(id)) {
        let manifests = snapshot_manifests(table, snapshot)
            .await?
            .into_iter()
            .filter(|manifest| manifest.content == ManifestContentType::Data);
        let paths = newer.clone();
        let entries = live_entries(table, manifests, |entry| paths.contains(entry.file_path()));
        pin_mut!(entries);
        while let Some(entry) = entries.try_next().await? {
            newer.remove(entry.file_path());
        }
    }
    let has_row_ids = |id: Option<i64>| {
        id.and_then(|id| metadata.snapshot_by_id(id))
            .is_some_and(|snapshot| snapshot.first_row_id().is_some())
    };
    if moves_rows
        && newer.len() < file_count
        && !has_row_ids(planned.id)
        && has_row_ids(metadata.current_snapshot_id())
    {
        return Err(conflict(
            "The table's rows got their row IDs after the snapshot this commit was planned \
             against, so the rewritten rows would lose them",
        ));
    }
    let mut newest_staged = None;
    if !newer.is_empty() {
        let manifests = current_manifests(table)
            .await?
            .into_iter()
            .filter(|manifest| {
                manifest.content == ManifestContentType::Data
                    && table.is_staged(manifest.added_snapshot_id)
            });
        let paths = newer.clone();
        let entries = live_entries(table, manifests, |entry| {
            paths.contains(entry.file_path())
                && entry.snapshot_id().is_some_and(|id| table.is_staged(id))
        });
        pin_mut!(entries);
        while let Some(entry) = entries.try_next().await? {
            newer.remove(entry.file_path());
            newest_staged = newest_staged.max(entry.sequence_number());
        }
    }
    match newer.into_iter().min() {
        None => Ok(newest_staged),
        Some(path) => Err(conflict(format!(
            "Data file {path} was added after the snapshot this commit was planned against"
        ))),
    }
}

/// What becomes of the rows of the data files that a commit removes or deletes rows from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MovedRows {
    /// No row is written to another file.
    None,
    /// Rows are written with the sequence number of the commit, so that no equality delete
    /// committed before it applies to them.
    NewSequenceNumber,
    /// Rows are written with the sequence number of the planned snapshot, so that the equality
    /// deletes committed after it still apply to them.
    PlannedSequenceNumber {
        /// Some of the rows are in files with this data sequence number, which is newer.
        newest: Option<i64>,
    },
}

/// Fails if deletes for `changed` data files were committed after `planned`.
///
/// `added` are the data files that the commit writes the rows of `changed` to.
pub(crate) async fn validate_no_new_deletes(
    table: &Table,
    planned: PlannedSnapshot,
    changed: &[DataFile],
    added: &[DataFile],
    moved_rows: MovedRows,
) -> Result<()> {
    let metadata = table.metadata();
    if changed.is_empty()
        || planned.is_current(metadata)
        || metadata.format_version() == FormatVersion::V1
    {
        return Ok(());
    }
    planned.require_ancestor(metadata)?;

    let paths: HashSet<&str> = changed.iter().map(|file| file.file_path()).collect();
    let manifests = current_manifests(table)
        .await?
        .into_iter()
        .filter(|manifest| {
            manifest.content == ManifestContentType::Deletes
                && manifest.sequence_number > planned.sequence_number
        });
    let new_deletes = live_entries(table, manifests, |entry| {
        entry
            .file_sequence_number
            .is_none_or(|added_at| added_at > planned.sequence_number)
    });
    pin_mut!(new_deletes);
    while let Some(entry) = new_deletes.try_next().await? {
        let delete = entry.data_file();
        let conflicts = match (delete.content_type(), single_data_file(delete)) {
            (DataContentType::EqualityDeletes, _) => {
                equality_delete_conflicts(metadata, &entry, changed, added, moved_rows)
            }
            (_, Some(path)) => paths.contains(path.as_str()),
            (_, None) => changed.iter().any(|file| same_partition(file, delete)),
        };
        if conflicts {
            return Err(conflict(format!(
                "Rows of a data file this commit changes were deleted after it was planned, by {}",
                delete.file_path()
            )));
        }
    }
    Ok(())
}

fn equality_delete_conflicts(
    metadata: &TableMetadata,
    delete: &ManifestEntry,
    changed: &[DataFile],
    added: &[DataFile],
    moved_rows: MovedRows,
) -> bool {
    let sequence_number = delete.sequence_number();
    let delete = delete.data_file();
    let is_global = metadata
        .partition_spec_by_id(delete.partition_spec_id)
        .is_none_or(|spec| spec.is_unpartitioned());
    let applies_to = |files: &[DataFile]| files.iter().any(|file| same_partition(file, delete));
    match moved_rows {
        MovedRows::None => false,
        MovedRows::NewSequenceNumber => is_global || applies_to(changed),
        // A partitioned delete only applies to files of its own spec, so moving rows into or
        // out of that spec changes whether it applies to them.
        MovedRows::PlannedSequenceNumber { newest } => {
            let is_older_than_rows = newest.is_some() && sequence_number <= newest;
            let changes_spec = || {
                changed
                    .iter()
                    .chain(added)
                    .any(|file| file.partition_spec_id != delete.partition_spec_id)
            };
            (is_older_than_rows && (is_global || applies_to(added)))
                || (!is_global && (applies_to(changed) || applies_to(added)) && changes_spec())
        }
    }
}

/// Checks the deletion vectors in `added_deletes` against the files of the current snapshot, and
/// returns the data files that they delete rows from.
///
/// Fails if another delete file than those in `removed_deletes` already deletes rows of the same
/// data file, since readers would ignore it or find two deletion vectors.
pub(crate) async fn validate_deletion_vectors(
    table: &Table,
    planned: Option<PlannedSnapshot>,
    added_deletes: &[DataFile],
    removed_deletes: &[DataFile],
    added_data_files: &[DataFile],
) -> Result<Vec<DataFile>> {
    let mut vectors = HashMap::new();
    for file in added_deletes {
        if file.file_format() != DataFileFormat::Puffin {
            continue;
        }
        let path = file.referenced_data_file().ok_or_else(|| {
            invalid_data!(
                "Deletion vector {} does not reference a data file",
                file.file_path()
            )
        })?;
        if file.content_type() != DataContentType::PositionDeletes
            || file.content_offset().is_none()
            || file.content_size_in_bytes().is_none()
        {
            return Err(invalid_data!(
                "Deletion vector {} for {path} must be a position delete with a content offset \
                 and size",
                file.file_path()
            ));
        }
        if vectors.insert(path.clone(), file).is_some() {
            return Err(invalid_data!(
                "Cannot add more than one deletion vector for data file {path}"
            ));
        }
    }
    if vectors.is_empty() {
        return Ok(vec![]);
    }

    let changed_since_planned = planned.is_some_and(|p| !p.is_current(table.metadata()));
    let stale = |message: String| {
        if changed_since_planned {
            conflict(message)
        } else {
            invalid_data!("{message}")
        }
    };
    let removed: HashSet<RemovedFileIdentity> = removed_deletes
        .iter()
        .map(RemovedFileIdentity::try_of)
        .collect::<Result<_>>()?;
    let paths = vectors.keys().map(String::as_str).collect();
    let live = LiveFiles::load(table, &paths).await?;

    let mut data_files = Vec::with_capacity(vectors.len());
    for (path, vector) in &vectors {
        let data_file = match live.get(path) {
            Some(data_file) => {
                for delete in live.exclusive_deletes(path)? {
                    if !removed.contains(&RemovedFileIdentity::try_of(&delete)?) {
                        return Err(stale(format!(
                            "Data file {path} already has deletes in {}, which this commit does \
                             not replace",
                            delete.file_path()
                        )));
                    }
                }
                data_file
            }
            None => added_data_files
                .iter()
                .find(|file| file.file_path() == path)
                .ok_or_else(|| {
                    stale(format!(
                        "Cannot delete rows of data file {path}, which is not in the table"
                    ))
                })?,
        };
        if !same_partition(data_file, vector) {
            return Err(invalid_data!(
                "The deletion vector for {path} must have the partition of its data file"
            ));
        }
        if vector.record_count() > data_file.record_count() {
            return Err(invalid_data!(
                "The deletion vector for {path} deletes {} rows, but the file has {}",
                vector.record_count(),
                data_file.record_count()
            ));
        }
        data_files.push(data_file.clone());
    }
    Ok(data_files)
}
