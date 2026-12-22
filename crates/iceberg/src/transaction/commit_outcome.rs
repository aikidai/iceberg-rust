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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Applied,
    NotApplied,
    Unknown,
}

/// Returns the table if the commit of `updates` to `base` was applied although `update_table`
/// failed with `error`, or the error to report otherwise.
pub(super) async fn resolve_failed_commit(
    catalog: &dyn Catalog,
    base: &Table,
    updates: &[TableUpdate],
    error: Error,
) -> Result<Table> {
    let kind = error.kind();
    if !matches!(kind, ErrorKind::Commit(_)) && !error.retryable() {
        return Err(error);
    }
    let unknown = |error: Error, reason: String| {
        if error.kind() == ErrorKind::Commit(CommitErrorKind::StateUnknown) {
            return error;
        }
        Error::new(
            ErrorKind::Commit(CommitErrorKind::StateUnknown),
            format!("The commit failed, but may have been applied: {reason}"),
        )
        .with_context("table", base.identifier().to_string())
        .with_source(error)
    };
    let current = match catalog.load_table(base.identifier()).await {
        Ok(current) => current,
        Err(reload) => {
            let reason = format!("the table could not be reloaded: {reload}");
            return Err(unknown(error, reason));
        }
    };
    if current.metadata().uuid() != base.metadata().uuid() {
        return Err(unknown(error, "the table was replaced".to_string()));
    }
    match outcome(base, &current, updates) {
        Outcome::Applied => Ok(current),
        Outcome::NotApplied => Err(error),
        Outcome::Unknown => {
            let reason = "the table's history does not show it".to_string();
            Err(unknown(error, reason))
        }
    }
}

fn outcome(base: &Table, current: &Table, updates: &[TableUpdate]) -> Outcome {
    let snapshots: Vec<&Snapshot> = updates
        .iter()
        .filter_map(|update| match update {
            TableUpdate::AddSnapshot { snapshot } => Some(snapshot),
            _ => None,
        })
        .collect();
    let metadata = current.metadata();
    if let Some(first) = snapshots.first() {
        return snapshot_outcome(base.metadata(), metadata, first);
    }
    if base.metadata_location().is_some() && base.metadata_location() == current.metadata_location()
    {
        return Outcome::NotApplied;
    }
    // Without a snapshot, only the resulting state shows. If it is not there, applying the
    // updates again is right whether or not they were applied and then changed by someone else.
    if is_in_effect(current, updates) {
        Outcome::Applied
    } else {
        Outcome::NotApplied
    }
}

fn snapshot_outcome(base: &TableMetadata, current: &TableMetadata, added: &Snapshot) -> Outcome {
    if current.snapshot_by_id(added.snapshot_id()).is_some() {
        return Outcome::Applied;
    }
    if current.current_snapshot_id() == base.current_snapshot_id()
        || current.last_sequence_number() < added.sequence_number()
    {
        return Outcome::NotApplied;
    }
    // Only one commit can have taken the sequence number or, in format version 1, the parent.
    let lost_to_another = current.snapshots().any(|other| {
        if added.sequence_number() > 0 {
            other.sequence_number() == added.sequence_number()
        } else {
            other.parent_snapshot_id() == added.parent_snapshot_id()
        }
    });
    if lost_to_another {
        Outcome::NotApplied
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
