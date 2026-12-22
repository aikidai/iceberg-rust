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

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::catalog::MockCatalog;
use crate::memory::MemoryCatalog;
use crate::spec::{FormatVersion, Transform};
use crate::table::Table;
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::{ApplyTransactionAction, Transaction};
use crate::writer::base_writer::deletion_vector_writer::DeletionVectorWriter;
use crate::{Catalog, CommitErrorKind, Error, ErrorKind};

/// What happens after the catalog applied the first update and before it reports a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Then {
    Nothing,
    AnotherCommit,
    SnapshotIsExpired,
    CatalogIsUnreachable,
}

fn lose_response(
    t: &LocalTable,
    then: Then,
    kind: CommitErrorKind,
) -> (MockCatalog, Arc<AtomicU32>) {
    let updates = Arc::new(AtomicU32::new(0));
    let mut catalog = MockCatalog::new();
    let (inner, count) = (t.catalog.clone(), updates.clone());
    catalog.expect_load_table().returning_st(move |ident| {
        let (inner, ident) = (inner.clone(), ident.clone());
        let updated = count.load(Ordering::SeqCst) > 0;
        Box::pin(async move {
            if updated && then == Then::CatalogIsUnreachable {
                return Err(Error::new(ErrorKind::Unexpected, "catalog is unreachable"));
            }
            inner.load_table(&ident).await
        })
    });
    let (inner, count) = (t.catalog.clone(), updates.clone());
    catalog.expect_update_table().returning_st(move |commit| {
        let inner = inner.clone();
        let first = count.fetch_add(1, Ordering::SeqCst) == 0;
        Box::pin(async move {
            let ident = commit.identifier().clone();
            let result = inner.update_table(commit).await?;
            if !first {
                return Ok(result);
            }
            let table = inner.load_table(&ident).await?;
            match then {
                Then::Nothing | Then::CatalogIsUnreachable => {}
                Then::AnotherCommit => {
                    empty_commit(&inner, &table).await;
                }
                Then::SnapshotIsExpired => {
                    let lost = table.metadata().current_snapshot_id().unwrap();
                    let table = empty_commit(&inner, &table).await;
                    let tx = Transaction::new(&table);
                    let tx = tx
                        .expire_snapshots()
                        .expire_snapshot_ids([lost])
                        .apply(tx)?;
                    tx.commit(inner.as_ref()).await?;
                }
            }
            Err(Error::new(ErrorKind::Commit(kind), "commit failed")
                .with_retryable(kind == CommitErrorKind::Conflict))
        })
    });
    (catalog, updates)
}

async fn empty_commit(catalog: &MemoryCatalog, table: &Table) -> Table {
    let tx = Transaction::new(table);
    let tx = tx
        .fast_append()
        .set_snapshot_properties([("by".to_string(), "someone else".to_string())].into())
        .apply(tx)
        .unwrap();
    tx.commit(catalog).await.unwrap()
}

#[derive(Clone, Copy, Debug)]
enum Change {
    Append,
    Overwrite,
    RowDelta,
    Rewrite,
    Upgrade,
    Properties,
    PartitionSpec,
    Expiry,
}

impl Change {
    const WITH_SNAPSHOT: [Change; 4] = [
        Change::Append,
        Change::Overwrite,
        Change::RowDelta,
        Change::Rewrite,
    ];
    const WITHOUT_SNAPSHOT: [Change; 4] = [
        Change::Upgrade,
        Change::Properties,
        Change::PartitionSpec,
        Change::Expiry,
    ];

    /// A table with ids 1 and 2, a transaction, and the ids after its commit.
    async fn prepare(self) -> (LocalTable, Transaction, Vec<i32>) {
        let format_version = match self {
            Change::Upgrade => FormatVersion::V2,
            _ => FormatVersion::V3,
        };
        let mut t = LocalTable::new(format_version).await;
        if matches!(self, Change::Expiry) {
            t.table = empty_commit(&t.catalog, &t.table).await;
        }
        let old = t.append(&[(1, "a"), (2, "b")]).await;
        let schema = t.table.metadata().current_schema().clone();
        let new = t.write(schema, None, vec![t.batch(&[(3, "c")])]).await;
        let planned = t.table.metadata().current_snapshot_id();
        let tx = Transaction::new(&t.table);
        let (tx, ids) = match self {
            Change::Append => {
                let action = tx.fast_append().add_data_files(new);
                (action.require_snapshot(planned).apply(tx), vec![1, 2, 3])
            }
            Change::Overwrite => {
                let action = tx.overwrite().add_data_files(new).delete_data_files([old]);
                (action.require_snapshot(planned).apply(tx), vec![3])
            }
            Change::RowDelta => {
                let mut writer = DeletionVectorWriter::new(&t.table);
                writer.delete(old.file_path(), [0]);
                let action = tx
                    .row_delta()
                    .add_data_files(new)
                    .add_deletion_vectors(writer.close().await.unwrap());
                (action.require_snapshot(planned).apply(tx), vec![2, 3])
            }
            Change::Rewrite => {
                let schema = t.table.metadata().current_schema().clone();
                let new = t
                    .write(schema, None, vec![t.batch(&[(1, "a"), (2, "b")])])
                    .await;
                let action = tx
                    .rewrite_files()
                    .add_data_files(new)
                    .delete_data_files([old]);
                (action.require_snapshot(planned).apply(tx), vec![1, 2])
            }
            Change::PartitionSpec => {
                let action = tx.update_partition_spec();
                let action = action.add_field("bucket", "id", Transform::Bucket(4));
                (action.require_snapshot(planned).apply(tx), vec![1, 2])
            }
            Change::Expiry => {
                let action = tx.expire_snapshots().expire_older_than_ms(i64::MAX);
                (action.retain_last(1).apply(tx), vec![1, 2])
            }
            Change::Upgrade => {
                let action = tx.upgrade_table_version();
                let action = action.set_format_version(FormatVersion::V3);
                (action.apply(tx), vec![1, 2])
            }
            Change::Properties => {
                let action = tx.update_table_properties();
                let action = action.set("k".to_string(), "v".to_string());
                (action.apply(tx), vec![1, 2])
            }
        };
        (t, tx.unwrap(), ids)
    }
}

#[tokio::test]
async fn test_applied_commit_is_reported_as_success() {
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        for kind in [CommitErrorKind::Conflict, CommitErrorKind::StateUnknown] {
            for then in [Then::Nothing, Then::AnotherCommit] {
                let (mut t, tx, ids) = change.prepare().await;
                let (catalog, updates) = lose_response(&t, then, kind);
                t.table = tx
                    .commit(&catalog)
                    .await
                    .unwrap_or_else(|e| panic!("{change:?} {kind:?} {then:?}: {e}"));
                assert_eq!(updates.load(Ordering::SeqCst), 1, "{change:?} {then:?}");
                assert_eq!(t.ids().await, ids, "{change:?} {then:?}");
                let current = t.catalog.load_table(t.table.identifier()).await.unwrap();
                assert_eq!(current.metadata(), t.table.metadata());
            }
        }
    }
}

#[tokio::test]
async fn test_undetermined_commit_is_reported_as_unknown() {
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        let (mut t, tx, ids) = change.prepare().await;
        let (catalog, updates) =
            lose_response(&t, Then::CatalogIsUnreachable, CommitErrorKind::Conflict);
        let err = tx.commit(&catalog).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::Commit(CommitErrorKind::StateUnknown));
        assert!(!err.retryable());
        assert_eq!(updates.load(Ordering::SeqCst), 1);

        // Nothing that the commit wrote is gone.
        t.table = t.catalog.load_table(t.table.identifier()).await.unwrap();
        assert_eq!(t.ids().await, ids);
    }

    for change in Change::WITH_SNAPSHOT {
        let (t, tx, _) = change.prepare().await;
        let (catalog, updates) =
            lose_response(&t, Then::SnapshotIsExpired, CommitErrorKind::Conflict);
        let err = tx.commit(&catalog).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::Commit(CommitErrorKind::StateUnknown));
        assert_eq!(updates.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn test_expiry_lists_files_only_after_a_confirmed_commit() {
    for (then, listed) in [
        (Then::Nothing, true),
        (Then::AnotherCommit, true),
        (Then::CatalogIsUnreachable, false),
    ] {
        let (t, _, _) = Change::Expiry.prepare().await;
        let first = t.table.metadata().history()[0].snapshot_id;
        let first = t.table.metadata().snapshot_by_id(first).unwrap();
        let (catalog, _) = lose_response(&t, then, CommitErrorKind::Conflict);
        let action = Transaction::new(&t.table).expire_snapshots();
        let result = action
            .expire_older_than_ms(i64::MAX)
            .retain_last(1)
            .commit_and_list_files(&t.table, &catalog)
            .await;
        if listed {
            assert_eq!(result.unwrap().into_unreferenced_files().unwrap(), vec![
                first.manifest_list().to_string()
            ]);
        } else {
            let err = result.err().unwrap();
            assert_eq!(err.kind(), ErrorKind::Commit(CommitErrorKind::StateUnknown));
        }
    }
}
