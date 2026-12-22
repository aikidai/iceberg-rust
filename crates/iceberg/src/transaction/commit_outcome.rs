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
use crate::spec::{Snapshot, TableMetadata};
use crate::table::Table;
use crate::transaction::Transaction;
use crate::{Catalog, CommitErrorKind, Error, ErrorKind, TableUpdate};

const NOT_IN_HISTORY: &str = "the table's history does not show it";

/// One attempt to commit `updates` to `base`.
pub(super) struct Attempt {
    pub(super) base: Table,
    pub(super) updates: Vec<TableUpdate>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Applied,
    /// The table does not show the commit, but would still accept it.
    Pending,
    /// The table changed in a way that rules the commit out.
    Superseded,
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
        let unknown = |error: Error, reason: String| {
            if kind == state_unknown {
                return error;
            }
            self.unknown(reason).with_source(error)
        };
        let current = match catalog.load_table(self.base.identifier()).await {
            Ok(current) => current,
            Err(reload) => {
                let reason = format!("the table could not be reloaded: {reload}");
                return (Err(unknown(error, reason)), None);
            }
        };
        if current.metadata().uuid() != self.base.metadata().uuid() {
            let reason = "the table was replaced".to_string();
            return (Err(unknown(error, reason)), None);
        }
        match self.outcome(&current) {
            Outcome::Applied => (self.committed_table(current).await, None),
            Outcome::Pending => (Err(error), Some(self)),
            Outcome::Superseded if kind == state_unknown => {
                let conflict = Error::new(
                    ErrorKind::Commit(CommitErrorKind::Conflict),
                    "Another commit was applied instead",
                );
                let conflict = conflict.with_retryable(true).with_source(error);
                (Err(conflict), None)
            }
            Outcome::Superseded => (Err(error), None),
            Outcome::Unknown => (Err(unknown(error, NOT_IN_HISTORY.to_string())), None),
        }
    }

    /// Returns the committed table if `current` shows that the attempt was applied after its
    /// failure was reported.
    pub(super) async fn find_in(&self, current: &Table) -> Result<Option<Table>> {
        match self.outcome(current) {
            Outcome::Applied => self.committed_table(current.clone()).await.map(Some),
            Outcome::Pending | Outcome::Superseded => Ok(None),
            Outcome::Unknown => Err(self.unknown(NOT_IN_HISTORY.to_string())),
        }
    }

    fn unknown(&self, reason: String) -> Error {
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

    fn outcome(&self, current: &Table) -> Outcome {
        let base = &self.base;
        if base.metadata_location().is_some()
            && base.metadata_location() == current.metadata_location()
        {
            return Outcome::Pending;
        }
        if let Some(first) = self.added_snapshots().next() {
            return snapshot_outcome(base.metadata(), current.metadata(), first);
        }
        // Without a snapshot, only the resulting state shows. If it is not there, applying the
        // updates again is right whether or not they were applied and then changed by someone
        // else.
        if is_in_effect(current, &self.updates) {
            Outcome::Applied
        } else {
            Outcome::Superseded
        }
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

fn snapshot_outcome(base: &TableMetadata, current: &TableMetadata, added: &Snapshot) -> Outcome {
    if current.snapshot_by_id(added.snapshot_id()).is_some() {
        return Outcome::Applied;
    }
    if current.current_snapshot_id() == base.current_snapshot_id()
        || current.last_sequence_number() < added.sequence_number()
    {
        return Outcome::Pending;
    }
    // Only one commit can have taken the sequence number or, in format version 1, be the next
    // one on the main branch.
    let lost_to_another = if added.sequence_number() > 0 {
        current
            .snapshots()
            .any(|other| other.sequence_number() == added.sequence_number())
    } else {
        std::iter::successors(current.current_snapshot(), |snapshot| {
            snapshot
                .parent_snapshot_id()
                .and_then(|id| current.snapshot_by_id(id))
        })
        .any(|other| {
            other.parent_snapshot_id() == added.parent_snapshot_id()
                && base.snapshot_by_id(other.snapshot_id()).is_none()
        })
    };
    if lost_to_another {
        Outcome::Superseded
    } else {
        Outcome::Unknown
    }
}

fn is_in_effect(current: &Table, updates: &[TableUpdate]) -> bool {
    let Ok(updated) = Transaction::update_table_metadata(current.clone(), updates) else {
        return false;
    };
    let mut updated = updated.metadata().clone();
    updated.last_updated_ms = current.metadata().last_updated_ms;
    updated.metadata_log = current.metadata().metadata_log.clone();
    &updated == current.metadata()
}
