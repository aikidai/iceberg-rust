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

//! Finds out whether a commit that the catalog reported as failed was applied after all.
//!
//! A catalog client that resends a request after losing the response can report a conflict with
//! its own commit.

use crate::error::Result;
use crate::spec::{Snapshot, SnapshotRef, TableMetadata};
use crate::table::Table;
use crate::transaction::Transaction;
use crate::{Catalog, CommitErrorKind, Error, ErrorKind, TableUpdate};

const NOT_IN_HISTORY: &str = "the table's history does not rule it out";
pub(super) const REPLACED: &str = "the table was replaced";

/// One attempt to commit `updates` to `base`.
pub(super) struct Attempt {
    pub(super) base: Table,
    pub(super) updates: Vec<TableUpdate>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Applied,
    /// The commit was not applied so far, but the table would still accept it.
    Pending,
    /// The commit was not applied, and the table changed in a way that rules it out.
    Superseded,
    /// The commit may have been applied, also if it was undone since.
    Unknown,
}

impl Attempt {
    /// Returns the committed table if the attempt was applied although `update_table` failed
    /// with `error`, or the error to report otherwise. Also returns the attempt if the catalog
    /// could still apply it.
    pub(super) async fn resolve(
        self,
        catalog: &dyn Catalog,
        error: Error,
    ) -> (Result<Table>, Option<Self>) {
        let state_unknown = ErrorKind::Commit(CommitErrorKind::StateUnknown);
        let kind = error.kind();
        if !matches!(kind, ErrorKind::Commit(_)) && !error.retryable() {
            return (Err(error), None);
        }
        let unknown = |error: Error, reason: &str| {
            if kind == state_unknown {
                return error;
            }
            self.unknown(reason).with_source(error)
        };
        let current = match catalog.load_table(self.base.identifier()).await {
            Ok(current) => current,
            Err(reload) => {
                let reason = format!("the table could not be reloaded: {reload}");
                return (Err(unknown(error, &reason)), None);
            }
        };
        if current.metadata().uuid() != self.base.metadata().uuid() {
            return (Err(unknown(error, REPLACED)), None);
        }
        // Without a unique sequence number, the commit could still be applied later.
        let is_final = self.added_snapshots().next().is_some_and(has_unique_number);
        match self.outcome(&current).await {
            Outcome::Applied => (self.committed_table(current).await, None),
            Outcome::Pending => (Err(error), Some(self)),
            Outcome::Superseded if kind == state_unknown => {
                let conflict = Error::new(
                    ErrorKind::Commit(CommitErrorKind::Conflict),
                    "Another commit was applied instead",
                );
                let conflict = conflict.with_retryable(true).with_source(error);
                (Err(conflict), (!is_final).then_some(self))
            }
            Outcome::Superseded => (Err(error), (!is_final).then_some(self)),
            Outcome::Unknown => (Err(unknown(error, NOT_IN_HISTORY)), None),
        }
    }

    /// Returns the committed table if `current` shows that the attempt was applied after its
    /// failure was reported.
    pub(super) async fn find_in(&self, current: &Table) -> Result<Option<Table>> {
        match self.outcome(current).await {
            Outcome::Applied => self.committed_table(current.clone()).await.map(Some),
            Outcome::Pending | Outcome::Superseded => Ok(None),
            Outcome::Unknown => Err(self.unknown(NOT_IN_HISTORY)),
        }
    }

    pub(super) fn unknown_after_reload(&self, error: Error) -> Error {
        self.unknown("the table could not be reloaded")
            .with_source(error)
    }

    pub(super) fn unknown(&self, reason: &str) -> Error {
        Error::new(
            ErrorKind::Commit(CommitErrorKind::StateUnknown),
            format!("The commit failed, but may have been applied: {reason}"),
        )
        .with_context("table", self.base.identifier().to_string())
    }

    fn added_snapshots(&self) -> impl DoubleEndedIterator<Item = &Snapshot> {
        self.updates.iter().filter_map(|update| match update {
            TableUpdate::AddSnapshot { snapshot } => Some(snapshot),
            _ => None,
        })
    }

    async fn outcome(&self, current: &Table) -> Outcome {
        let base = self.base.metadata_location();
        if base.is_some() && base == current.metadata_location() {
            return Outcome::Pending;
        }
        let metadata = current.metadata();
        let Some(added) = self.added_snapshots().next() else {
            let is_in_effect = |state: &TableMetadata| is_in_effect(state, &self.updates);
            if is_in_effect(metadata) {
                return Outcome::Applied;
            }
            return match self.any_state_since_base(current, is_in_effect).await {
                Some(true) => Outcome::Applied,
                Some(false) => Outcome::Superseded,
                None => Outcome::Unknown,
            };
        };

        let has_ours = |state: &TableMetadata| state.snapshot_by_id(added.snapshot_id()).is_some();
        if has_ours(metadata) {
            return Outcome::Applied;
        }
        let ours = added.sequence_number();
        if metadata.last_sequence_number() < ours {
            return Outcome::Pending;
        }
        let has_our_number =
            |other: &SnapshotRef| other.sequence_number() == ours && has_unique_number(other);
        if has_unique_number(added) && metadata.snapshots().any(has_our_number) {
            return Outcome::Superseded;
        }
        if self.any_state_since_base(current, has_ours).await != Some(false) {
            return Outcome::Unknown;
        }
        let base_id = self.base.metadata().current_snapshot_id();
        if ours == 0 && metadata.current_snapshot_id() == base_id {
            Outcome::Pending
        } else {
            Outcome::Superseded
        }
    }

    /// Whether `test` holds for any earlier metadata of `current` that is newer than the base.
    /// `None` if one of them cannot be read or the metadata log does not reach back to the base.
    async fn any_state_since_base(
        &self,
        current: &Table,
        test: impl Fn(&TableMetadata) -> bool,
    ) -> Option<bool> {
        let base = self.base.metadata_location()?;
        let log = current.metadata().metadata_log();
        let index = log.iter().rposition(|entry| entry.metadata_file == base)?;
        for entry in &log[index + 1..] {
            let state = TableMetadata::read_from(current.file_io(), &entry.metadata_file).await;
            if test(&state.ok()?) {
                return Some(true);
            }
        }
        Some(false)
    }

    /// The table as of this commit if it added a snapshot, so that callers cannot take the
    /// snapshot of a later writer for their own. Otherwise `current`.
    async fn committed_table(&self, current: Table) -> Result<Table> {
        let Some(ours) = self
            .added_snapshots()
            .next_back()
            .map(Snapshot::snapshot_id)
        else {
            return Ok(current);
        };
        if current.metadata().current_snapshot_id() == Some(ours) {
            return Ok(current);
        }
        for log in current.metadata().metadata_log().iter().rev() {
            let location = &log.metadata_file;
            let Ok(metadata) = TableMetadata::read_from(current.file_io(), location).await else {
                break;
            };
            if metadata.current_snapshot_id() == Some(ours) {
                return current
                    .clone()
                    .into_builder()
                    .metadata_location(location)
                    .metadata(metadata)
                    .build();
            }
            if metadata.snapshot_by_id(ours).is_none() {
                break;
            }
        }
        Transaction::update_table_metadata(self.base.clone(), &self.updates)
            .map(Table::without_metadata_location)
    }
}

/// Whether no other snapshot of the table can have the same sequence number. Format version 1 has
/// none, and tables accept a snapshot without a parent under a number that is already used.
fn has_unique_number(snapshot: &Snapshot) -> bool {
    snapshot.sequence_number() > 0 && snapshot.parent_snapshot_id().is_some()
}

fn is_in_effect(metadata: &TableMetadata, updates: &[TableUpdate]) -> bool {
    let Ok(mut updated) = Transaction::updated_metadata(metadata, updates) else {
        return false;
    };
    updated.last_updated_ms = metadata.last_updated_ms;
    updated.metadata_log = metadata.metadata_log.clone();
    &updated == metadata
}
