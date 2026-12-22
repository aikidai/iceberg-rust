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

//! Expires snapshots and lists the files that no remaining snapshot needs.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};

use super::snapshot::live_files::live_entries;
use crate::Catalog;
use crate::error::{Result, lock_error};
use crate::spec::{ManifestFile, SnapshotRef, TableMetadata};
use crate::table::Table;
use crate::transaction::{
    ActionCommit, ApplyTransactionAction, ExpireSnapshotsAction, StatelessAction, Transaction,
};
use crate::util::available_parallelism;

/// The result of [`ExpireSnapshotsAction::commit_and_list_files`].
#[derive(Debug)]
pub struct ExpiredSnapshots {
    table: Table,
    unreferenced_files: Result<Vec<String>>,
}

impl ExpiredSnapshots {
    /// The table without the expired snapshots.
    pub fn table(&self) -> &Table {
        &self.table
    }

    /// The locations of the data, delete, manifest, manifest list and statistics files that only
    /// expired snapshots used, in ascending order.
    ///
    /// It is an error if they could not be read again after the commit. The snapshots are expired
    /// nevertheless.
    pub fn into_unreferenced_files(self) -> Result<Vec<String>> {
        self.unreferenced_files
    }
}

impl ExpireSnapshotsAction {
    /// Commits this action and lists the files that are safe to delete afterwards.
    ///
    /// # Errors
    ///
    /// Fails before the commit if a file that is needed to tell which files are still used cannot
    /// be read. If the commit fails or its outcome is unknown, no files are listed.
    pub async fn commit_and_list_files(
        self,
        table: &Table,
        catalog: &dyn Catalog,
    ) -> Result<ExpiredSnapshots> {
        let base = Arc::new(Mutex::new(None));
        let action = CheckedExpiry {
            action: self,
            base: base.clone(),
        };
        let committed = action
            .apply(Transaction::new(table))?
            .commit(catalog)
            .await?;
        let base = base.lock().map_err(lock_error)?.take();
        let unreferenced_files = match base {
            Some(base) => unreferenced_files(&base, &committed).await,
            None => Ok(vec![]),
        };
        Ok(ExpiredSnapshots {
            table: committed,
            unreferenced_files,
        })
    }
}

/// Expires snapshots only if the files of each attempt's table can be listed.
#[derive(Clone)]
struct CheckedExpiry {
    action: ExpireSnapshotsAction,
    /// The table that the last attempt was planned on.
    base: Arc<Mutex<Option<Table>>>,
}

#[async_trait]
impl StatelessAction for CheckedExpiry {
    async fn commit(&self, table: &Table) -> Result<ActionCommit> {
        let mut commit = StatelessAction::commit(&self.action, table).await?;
        let updates = commit.take_updates();
        let expected = Transaction::update_table_metadata(table.clone(), &updates)?;
        unreferenced_files(table, &expected).await?;
        *self.base.lock().map_err(lock_error)? = Some(table.clone());
        Ok(ActionCommit::new(updates, commit.take_requirements()))
    }
}

/// The files that some snapshot of `before` used, but no snapshot of `after`.
async fn unreferenced_files(before: &Table, after: &Table) -> Result<Vec<String>> {
    let (old, new) = (before.metadata(), after.metadata());
    let expired: Vec<_> = old
        .snapshots()
        .filter(|snapshot| new.snapshot_by_id(snapshot.snapshot_id()).is_none())
        .cloned()
        .collect();
    if expired.is_empty() {
        return Ok(vec![]);
    }

    let mut expired_manifests = manifests(before, expired.clone()).await?;
    let kept_manifests = manifests(after, new.snapshots().cloned().collect()).await?;
    expired_manifests.retain(|path, _| !kept_manifests.contains_key(path));

    let mut files: HashSet<String> =
        live_entries(before, expired_manifests.values().cloned(), |_| true)
            .map_ok(|entry| entry.file_path().to_string())
            .try_collect()
            .await?;
    if !files.is_empty() {
        let mut kept = std::pin::pin!(live_entries(after, kept_manifests.into_values(), |_| true));
        while let Some(entry) = kept.try_next().await? {
            files.remove(entry.file_path());
        }
    }

    files.extend(expired_manifests.into_keys());
    let kept_lists: HashSet<&str> = new.snapshots().map(|s| s.manifest_list()).collect();
    files.extend(
        expired
            .iter()
            .map(|snapshot| snapshot.manifest_list())
            .filter(|path| !path.is_empty() && !kept_lists.contains(path))
            .map(str::to_string),
    );
    let kept_statistics: HashSet<&str> = statistics_files(new).collect();
    files.extend(
        statistics_files(old)
            .filter(|path| !kept_statistics.contains(path))
            .map(str::to_string),
    );

    let mut files: Vec<String> = files.into_iter().collect();
    files.sort_unstable();
    Ok(files)
}

fn statistics_files(metadata: &TableMetadata) -> impl Iterator<Item = &str> {
    metadata
        .statistics_iter()
        .map(|file| file.statistics_path.as_str())
        .chain(
            metadata
                .partition_statistics_iter()
                .map(|file| file.statistics_path.as_str()),
        )
}

async fn manifests(
    table: &Table,
    snapshots: Vec<SnapshotRef>,
) -> Result<HashMap<String, ManifestFile>> {
    let lists: Vec<_> = futures::stream::iter(snapshots)
        .map(|snapshot| async move { table.manifest_list_reader(&snapshot).load().await })
        .buffer_unordered(available_parallelism().get())
        .try_collect()
        .await?;
    Ok(lists
        .iter()
        .flat_map(|list| list.entries())
        .map(|manifest| (manifest.manifest_path.clone(), manifest.clone()))
        .collect())
}
