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

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crate::catalog::MockCatalog;
use crate::memory::MemoryCatalog;
use crate::spec::{
    FormatVersion, MAIN_BRANCH, PrimitiveType, Snapshot, TableProperties, Transform, Type,
};
use crate::table::Table;
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::{AddColumn, ApplyTransactionAction, Transaction};
use crate::writer::base_writer::deletion_vector_writer::DeletionVectorWriter;
use crate::{Catalog, CommitErrorKind, Error, ErrorKind, TableCommit, TableCreation, TableUpdate};

/// What happens after the catalog applied the first update and before it reports a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Then {
    Nothing,
    AnotherCommit,
    SnapshotIsExpired,
    /// Main returns to the snapshot before the commit, whose files are then deleted.
    RolledBack,
    /// Like `RolledBack`, with another commit in place of the lost one.
    RolledBackAndReplaced,
    /// Someone adds a column and a partition field.
    SimilarChange,
    /// Like `SimilarChange`, but the table no longer lists its older metadata files.
    SimilarChangeWithoutLog,
    CatalogIsUnreachable,
}

fn lose_response(
    t: &LocalTable,
    then: Then,
    kind: CommitErrorKind,
) -> (MockCatalog, Arc<AtomicU32>) {
    let updates = Arc::new(AtomicU32::new(0));
    let mut catalog = MockCatalog::new();
    let before = t.table.metadata().current_snapshot_id();
    let local = t.clone();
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
        let (inner, mut local) = (inner.clone(), local.clone());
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
                Then::RolledBack | Then::RolledBackAndReplaced => {
                    local.set_ref("main", before.unwrap(), false).await;
                    if then == Then::RolledBackAndReplaced {
                        local.append(&[(9, "z")]).await;
                    }
                    let action = Transaction::new(&local.table).expire_snapshots();
                    let action = action.expire_older_than_ms(i64::MAX);
                    let expired = action.commit_and_list_files(&local.table, inner.as_ref());
                    for path in expired.await?.into_unreferenced_files()? {
                        local.table.file_io().delete(path).await?;
                    }
                }
                Then::SimilarChange | Then::SimilarChangeWithoutLog => {
                    local.reload().await;
                    if then == Then::SimilarChangeWithoutLog {
                        local.table = keep_one_log_entry(&local).await;
                    }
                    let tx = Transaction::new(&local.table);
                    let action = tx.update_schema();
                    let tx = action.add_column(int_column("theirs")).apply(tx)?;
                    let action = tx.update_partition_spec();
                    let tx = action
                        .add_field("theirs_part", "value", Transform::Identity)
                        .apply(tx)?;
                    tx.commit(inner.as_ref()).await?;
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

fn int_column(name: &str) -> AddColumn {
    AddColumn::optional(name, Type::Primitive(PrimitiveType::Int))
}

/// Makes the table forget all but its last metadata file.
async fn keep_one_log_entry(t: &LocalTable) -> Table {
    let mut t = t.clone();
    let property = TableProperties::PROPERTY_METADATA_PREVIOUS_VERSIONS_MAX;
    t.table = set_property(&t, property, "1").await;
    set_property(&t, "another", "x").await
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

/// A catalog that fails the first update without applying it, after `instead` ran, and that runs
/// `before_retry` when the table is loaded for the next attempt.
fn refuse_first<F, Fut, G, Gut>(
    t: &LocalTable,
    kind: CommitErrorKind,
    instead: F,
    before_retry: G,
) -> (MockCatalog, Arc<AtomicU32>)
where
    F: FnOnce(LocalTable) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
    G: FnOnce(LocalTable, TableCommit) -> Gut + Send + 'static,
    Gut: Future<Output = ()> + Send + 'static,
{
    let error = Error::new(ErrorKind::Commit(kind), "commit failed")
        .with_retryable(kind == CommitErrorKind::Conflict);
    refuse_first_with(t, error, instead, before_retry)
}

fn refuse_first_with<F, Fut, G, Gut>(
    t: &LocalTable,
    error: Error,
    instead: F,
    before_retry: G,
) -> (MockCatalog, Arc<AtomicU32>)
where
    F: FnOnce(LocalTable) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
    G: FnOnce(LocalTable, TableCommit) -> Gut + Send + 'static,
    Gut: Future<Output = ()> + Send + 'static,
{
    let updates = Arc::new(AtomicU32::new(0));
    let refused: Arc<Mutex<Option<TableCommit>>> = Arc::default();
    let mut catalog = MockCatalog::new();
    let (local, count, commit) = (t.clone(), updates.clone(), refused.clone());
    let (mut loads, mut before_retry) = (0, Some(before_retry));
    catalog.expect_load_table().returning_st(move |ident| {
        let (mut local, ident) = (local.clone(), ident.clone());
        loads += u32::from(count.load(Ordering::SeqCst) == 1);
        let retry = (loads == 2).then(|| before_retry.take()).flatten();
        let refused = retry.and_then(|retry| Some((retry, commit.lock().unwrap().take()?)));
        Box::pin(async move {
            if let Some((before_retry, refused)) = refused {
                local.reload().await;
                before_retry(local.clone(), refused).await;
            }
            local.catalog.load_table(&ident).await
        })
    });
    let (local, count) = (t.clone(), updates.clone());
    let mut instead = Some((instead, error));
    catalog.expect_update_table().returning_st(move |commit| {
        count.fetch_add(1, Ordering::SeqCst);
        let mut local = local.clone();
        let Some((instead, error)) = instead.take() else {
            return Box::pin(async move { local.catalog.update_table(commit).await });
        };
        *refused.lock().unwrap() = Some(commit);
        Box::pin(async move {
            local.reload().await;
            instead(local).await;
            Err(error)
        })
    });
    (catalog, updates)
}

async fn nothing(_: LocalTable) {}

async fn nothing_before_retry(_: LocalTable, _: TableCommit) {}

async fn another_commit(t: LocalTable) {
    empty_commit(&t.catalog, &t.table).await;
}

async fn another_property(t: LocalTable) {
    set_property(&t, "another", "x").await;
}

async fn set_property(t: &LocalTable, key: &str, value: &str) -> Table {
    let tx = Transaction::new(&t.table);
    let action = tx.update_table_properties();
    let action = action.set(key.to_string(), value.to_string());
    let tx = action.apply(tx).unwrap();
    tx.commit(t.catalog.as_ref()).await.unwrap()
}

#[derive(Clone, Copy, Debug)]
enum Change {
    AppendToV1,
    Append,
    Overwrite,
    RowDelta,
    Rewrite,
    Upgrade,
    Properties,
    Schema,
    PartitionSpec,
    Expiry,
    Rollback,
}

impl Change {
    const WITH_SNAPSHOT: [Change; 5] = [
        Change::AppendToV1,
        Change::Append,
        Change::Overwrite,
        Change::RowDelta,
        Change::Rewrite,
    ];
    const WITHOUT_SNAPSHOT: [Change; 6] = [
        Change::Upgrade,
        Change::Properties,
        Change::Schema,
        Change::PartitionSpec,
        Change::Expiry,
        Change::Rollback,
    ];

    /// A table with ids 1 and 2, a transaction, and the ids after its commit.
    async fn prepare(self) -> (LocalTable, Transaction, Vec<i32>) {
        let format_version = match self {
            Change::AppendToV1 => FormatVersion::V1,
            Change::Upgrade => FormatVersion::V2,
            _ => FormatVersion::V3,
        };
        let mut t = LocalTable::new(format_version).await;
        if matches!(self, Change::Expiry) {
            t.table = empty_commit(&t.catalog, &t.table).await;
        }
        let old = t.append(&[(1, "a"), (2, "b")]).await;
        let first = t.table.metadata().current_snapshot_id().unwrap();
        if matches!(self, Change::Rollback) {
            t.append(&[(4, "d")]).await;
        }
        let schema = t.table.metadata().current_schema().clone();
        let new = t.write(schema, None, vec![t.batch(&[(3, "c")])]).await;
        let planned = t.table.metadata().current_snapshot_id();
        let tx = Transaction::new(&t.table);
        let (tx, ids) = match self {
            Change::AppendToV1 => {
                let action = tx.fast_append().add_data_files(new);
                (action.apply(tx), vec![1, 2, 3])
            }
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
            Change::Schema => {
                let action = tx.update_schema().add_column(int_column("ours"));
                (action.apply(tx), vec![1, 2])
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
            Change::Rollback => (tx.rollback_to_snapshot(first).apply(tx), vec![1, 2]),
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

    fn requires_snapshot(self) -> bool {
        !matches!(
            self,
            Change::AppendToV1
                | Change::Upgrade
                | Change::Properties
                | Change::Schema
                | Change::Expiry
        )
    }

    fn adds_snapshot(self) -> bool {
        !matches!(
            self,
            Change::Upgrade
                | Change::Properties
                | Change::Schema
                | Change::PartitionSpec
                | Change::Expiry
                | Change::Rollback
        )
    }

    async fn assert_in_effect(self, t: &LocalTable, ids: &[i32], context: &str) {
        assert_eq!(t.ids().await, ids, "{context}");
        let metadata = t.table.metadata();
        assert!(match self {
            Change::Upgrade => metadata.format_version() == FormatVersion::V3,
            Change::Properties => metadata.properties().get("k").is_some_and(|v| v == "v"),
            Change::Schema => metadata.current_schema().field_by_name("ours").is_some(),
            Change::PartitionSpec => {
                let mut fields = metadata.default_partition_spec().fields().iter();
                fields.any(|field| field.name == "bucket")
            }
            Change::Expiry => metadata.snapshots().len() == 1,
            _ => true,
        });
    }
}

#[tokio::test]
async fn test_commit_that_was_not_applied_is_retried() {
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        for only_property in [false, true] {
            let context = format!("{change:?} {only_property}");
            let (mut t, tx, ids) = change.prepare().await;
            let instead = move |t| async move {
                if only_property {
                    another_property(t).await;
                }
            };
            let kind = CommitErrorKind::Conflict;
            let (catalog, updates) = refuse_first(&t, kind, instead, nothing_before_retry);
            let committed = tx.commit(&catalog).await;
            t.table = committed.unwrap_or_else(|e| panic!("{context}: {e}"));
            assert_eq!(updates.load(Ordering::SeqCst), 2, "{context}");
            change.assert_in_effect(&t, &ids, &context).await;
            t.reload().await;
            change.assert_in_effect(&t, &ids, &context).await;
        }
    }
}

#[tokio::test]
async fn test_commit_that_may_still_be_applied_is_unknown() {
    let kind = CommitErrorKind::StateUnknown;
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        let (t, tx, _) = change.prepare().await;
        let (catalog, updates) = refuse_first(&t, kind, nothing, nothing_before_retry);
        let err = tx.commit(&catalog).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::Commit(kind), "{change:?}");
        assert_eq!(updates.load(Ordering::SeqCst), 1);
    }
    for change in Change::WITH_SNAPSHOT {
        let (t, tx, _) = change.prepare().await;
        let (catalog, _) = refuse_first(&t, kind, another_property, nothing_before_retry);
        let err = tx.commit(&catalog).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::Commit(kind), "{change:?}");
    }
}

#[tokio::test]
async fn test_commit_that_lost_to_another_is_not_unknown() {
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        for kind in [CommitErrorKind::Conflict, CommitErrorKind::StateUnknown] {
            let context = format!("{change:?} {kind:?}");
            let (mut t, tx, ids) = change.prepare().await;
            let (catalog, updates) = refuse_first(&t, kind, another_commit, nothing_before_retry);
            let result = tx.commit(&catalog).await;
            if change.requires_snapshot() {
                let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
                assert_eq!(result.err().unwrap().kind(), stale, "{context}");
                assert_eq!(updates.load(Ordering::SeqCst), 1, "{context}");
            } else {
                t.table = result.unwrap_or_else(|e| panic!("{context}: {e}"));
                assert_eq!(updates.load(Ordering::SeqCst), 2, "{context}");
                change.assert_in_effect(&t, &ids, &context).await;
            }
        }
    }
}

#[tokio::test]
async fn test_commit_to_a_replaced_table_is_not_reported_as_success() {
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        let (t, tx, _) = change.prepare().await;
        let replace = |t: LocalTable| async move {
            let ident = t.table.identifier();
            t.catalog.drop_table(ident).await.unwrap();
            let creation = TableCreation::builder()
                .name(ident.name().to_string())
                .schema(t.table.metadata().current_schema().as_ref().clone())
                .format_version(FormatVersion::V3)
                .properties([("k".to_string(), "v".to_string())])
                .build();
            let namespace = ident.namespace();
            t.catalog.create_table(namespace, creation).await.unwrap();
        };
        let kind = CommitErrorKind::Conflict;
        let (catalog, updates) = refuse_first(&t, kind, replace, nothing_before_retry);
        let err = tx.commit(&catalog).await.err().unwrap();
        let unknown = ErrorKind::Commit(CommitErrorKind::StateUnknown);
        assert_eq!(err.kind(), unknown, "{change:?}");
        assert_eq!(updates.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn test_refused_change_without_effect_is_retried() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    t.table = set_property(&t, "k", "v").await;
    let tx = Transaction::new(&t.table);
    let action = tx.update_table_properties();
    let action = action.set("k".to_string(), "v".to_string());
    let tx = action.apply(tx).unwrap();
    let kind = CommitErrorKind::Conflict;
    let (catalog, updates) = refuse_first(&t, kind, nothing, nothing_before_retry);
    tx.commit(&catalog).await.unwrap();
    assert_eq!(updates.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn test_refused_commit_is_retried_after_a_rollback() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    t.append(&[(1, "a")]).await;
    let first = t.table.metadata().current_snapshot_id().unwrap();
    t.append(&[(2, "b")]).await;
    let schema = t.table.metadata().current_schema().clone();
    let new = t.write(schema, None, vec![t.batch(&[(3, "c")])]).await;
    let tx = Transaction::new(&t.table);
    let tx = tx.fast_append().add_data_files(new).apply(tx).unwrap();
    let roll_back = move |mut t: LocalTable| async move {
        t.set_ref("main", first, false).await;
    };
    let kind = CommitErrorKind::Conflict;
    let (catalog, updates) = refuse_first(&t, kind, roll_back, nothing_before_retry);
    t.table = tx.commit(&catalog).await.unwrap();
    assert_eq!(updates.load(Ordering::SeqCst), 2);
    assert_eq!(t.ids().await, vec![1, 3]);
}

#[tokio::test]
async fn test_commit_applied_after_the_failure_is_found_before_the_retry() {
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        for with_writer_on_top in [false, true] {
            let context = format!("{change:?} {with_writer_on_top}");
            let (mut t, tx, ids) = change.prepare().await;
            let base = t.table.metadata().snapshots().len();
            let apply = move |mut t: LocalTable, refused| async move {
                t.catalog.update_table(refused).await.unwrap();
                if with_writer_on_top {
                    t.reload().await;
                    another_commit(t).await;
                }
            };
            let kind = CommitErrorKind::Conflict;
            let (catalog, updates) = refuse_first(&t, kind, nothing, apply);
            let committed = tx.commit(&catalog).await;
            t.table = committed.unwrap_or_else(|e| panic!("{context}: {e}"));
            assert_eq!(updates.load(Ordering::SeqCst), 1, "{context}");
            if change.adds_snapshot() || !with_writer_on_top {
                change.assert_in_effect(&t, &ids, &context).await;
            }
            t.reload().await;
            if change.adds_snapshot() {
                let snapshots = t.table.metadata().snapshots().len();
                let writers = 1 + usize::from(with_writer_on_top);
                assert_eq!(snapshots, base + writers, "{context}");
            }
        }
    }
}

#[tokio::test]
async fn test_committed_table_does_not_include_a_later_writer() {
    for change in Change::WITH_SNAPSHOT {
        for metadata_is_gone in [false, true] {
            let (mut t, tx, ids) = change.prepare().await;
            let apply = move |mut t: LocalTable, refused| async move {
                t.catalog.update_table(refused).await.unwrap();
                t.reload().await;
                another_commit(t.clone()).await;
                if metadata_is_gone {
                    let ours = t.table.metadata_location().unwrap();
                    t.table.file_io().delete(ours).await.unwrap();
                }
            };
            let kind = CommitErrorKind::Conflict;
            let (catalog, _) = refuse_first(&t, kind, nothing, apply);
            let before = t.table.metadata().current_snapshot_id();
            t.table = tx.commit(&catalog).await.unwrap();
            assert_eq!(t.table.metadata_location().is_none(), metadata_is_gone);
            let ours = t.table.metadata().current_snapshot().unwrap().clone();
            assert_eq!(ours.parent_snapshot_id(), before);
            assert!(!ours.summary().additional_properties.contains_key("by"));
            assert_eq!(t.ids().await, ids);

            let schema = t.table.metadata().current_schema().clone();
            let new = t.write(schema, None, vec![t.batch(&[(9, "z")])]).await;
            let tx = Transaction::new(&t.table);
            let action = tx.overwrite().add_data_files(new);
            let action = action.require_snapshot(Some(ours.snapshot_id()));
            let tx = action.apply(tx).unwrap();
            let err = tx.commit(t.catalog.as_ref()).await.err().unwrap();
            let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
            assert_eq!(err.kind(), stale);
        }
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
                if then == Then::Nothing {
                    assert_eq!(current.metadata(), t.table.metadata());
                } else {
                    assert_eq!(t.ids().await, ids);
                    let snapshot = t.table.metadata().current_snapshot().unwrap();
                    let is_theirs = snapshot.summary().additional_properties.contains_key("by");
                    assert_eq!(is_theirs, !change.adds_snapshot());
                }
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

#[tokio::test]
async fn test_landed_commit_that_was_rolled_back_is_not_applied_again() {
    for change in Change::WITH_SNAPSHOT {
        for then in [Then::RolledBack, Then::RolledBackAndReplaced] {
            for kind in [CommitErrorKind::Conflict, CommitErrorKind::StateUnknown] {
                let context = format!("{change:?} {then:?} {kind:?}");
                let (mut t, tx, _) = change.prepare().await;
                let (catalog, updates) = lose_response(&t, then, kind);
                let err = tx.commit(&catalog).await.expect_err(&context);
                let unknown = ErrorKind::Commit(CommitErrorKind::StateUnknown);
                assert_eq!(err.kind(), unknown, "{context}");
                assert_eq!(updates.load(Ordering::SeqCst), 1, "{context}");
                t.reload().await;
                let expected: &[i32] = match then {
                    Then::RolledBack => &[1, 2],
                    _ => &[1, 2, 9],
                };
                assert_eq!(t.ids().await, expected, "{context}");
            }
        }
    }
}

#[tokio::test]
async fn test_landed_change_is_found_below_a_similar_one() {
    for change in Change::WITHOUT_SNAPSHOT {
        for kind in [CommitErrorKind::Conflict, CommitErrorKind::StateUnknown] {
            let context = format!("{change:?} {kind:?}");
            let (mut t, tx, ids) = change.prepare().await;
            let (catalog, updates) = lose_response(&t, Then::SimilarChange, kind);
            let committed = tx.commit(&catalog).await;
            t.table = committed.unwrap_or_else(|e| panic!("{context}: {e}"));
            assert_eq!(updates.load(Ordering::SeqCst), 1, "{context}");
            change.assert_in_effect(&t, &ids, &context).await;
            let schema = t.table.metadata().current_schema().clone();
            assert!(schema.field_by_name("theirs").is_some());
        }
    }
    for change in [Change::Schema, Change::PartitionSpec] {
        let (t, tx, _) = change.prepare().await;
        let kind = CommitErrorKind::Conflict;
        let (catalog, updates) = lose_response(&t, Then::SimilarChangeWithoutLog, kind);
        let err = tx.commit(&catalog).await.err().unwrap();
        let unknown = ErrorKind::Commit(CommitErrorKind::StateUnknown);
        assert_eq!(err.kind(), unknown, "{change:?}");
        assert_eq!(updates.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn test_certain_rejection_is_retried_if_the_log_is_short() {
    for change in Change::WITHOUT_SNAPSHOT {
        for is_certain in [false, true] {
            let context = format!("{change:?} {is_certain}");
            let (mut t, tx, ids) = change.prepare().await;
            let conflict = Error::new(ErrorKind::Commit(CommitErrorKind::Conflict), "conflict");
            let mut conflict = conflict.with_retryable(true);
            if is_certain {
                conflict = conflict.with_commit_rejected();
            }
            let shorten_log = |t: LocalTable| async move {
                keep_one_log_entry(&t).await;
            };
            let (catalog, updates) =
                refuse_first_with(&t, conflict, shorten_log, nothing_before_retry);
            let result = tx.commit(&catalog).await;
            if is_certain {
                t.table = result.unwrap_or_else(|e| panic!("{context}: {e}"));
                assert_eq!(updates.load(Ordering::SeqCst), 2, "{context}");
                change.assert_in_effect(&t, &ids, &context).await;
            } else {
                let unknown = ErrorKind::Commit(CommitErrorKind::StateUnknown);
                assert_eq!(result.err().unwrap().kind(), unknown, "{context}");
            }
        }
    }
}

/// The rejection of a retry does not prove that the catalog will not apply the first attempt.
#[tokio::test]
async fn test_rejection_does_not_cover_an_earlier_attempt() {
    let conflict = || {
        let conflict = Error::new(ErrorKind::Commit(CommitErrorKind::Conflict), "conflict");
        conflict.with_retryable(true)
    };
    let denied = || Error::new(ErrorKind::Unexpected, "access denied");
    for is_open in [false, true] {
        for last in [conflict, denied] {
            let mut t = LocalTable::new(FormatVersion::V2).await;
            t.append(&[(1, "a")]).await;
            t.table = set_property(&t, TableProperties::PROPERTY_COMMIT_NUM_RETRIES, "1").await;
            let schema = t.table.metadata().current_schema().clone();
            let files = t.write(schema, None, vec![t.batch(&[(2, "b")])]).await;
            let tx = Transaction::new(&t.table);
            let tx = tx.fast_append().add_data_files(files).apply(tx).unwrap();
            let commits = Arc::new(Mutex::new(vec![]));
            let mut catalog = MockCatalog::new();
            let inner = t.catalog.clone();
            catalog.expect_load_table().returning_st(move |ident| {
                let (inner, ident) = (inner.clone(), ident.clone());
                Box::pin(async move { inner.load_table(&ident).await })
            });
            let seen = commits.clone();
            catalog.expect_update_table().returning_st(move |commit| {
                seen.lock().unwrap().push(commit);
                let error = match seen.lock().unwrap().len() {
                    1 if is_open => conflict(),
                    1 => conflict().with_commit_rejected(),
                    _ => last().with_commit_rejected(),
                };
                Box::pin(async move { Err(error) })
            });
            let error = tx.commit(&catalog).await.err().unwrap();
            assert_eq!(error.kind(), last().kind());
            assert_eq!(error.is_commit_rejected(), !is_open, "{error}");
            let mut commits = std::mem::take(&mut *commits.lock().unwrap());
            assert_eq!(commits.len(), 2);
            t.catalog.update_table(commits.remove(0)).await.unwrap();
        }
    }
}

/// The catalog finds the conflict when it applies the commit to the table it loaded.
#[tokio::test]
async fn test_commit_refused_before_the_request_is_retried() {
    for change in [Change::AppendToV1, Change::Append] {
        let (mut t, tx, mut ids) = change.prepare().await;
        let catalog = t.racing_catalog(|mut t| async move {
            t.append(&[(8, "y")]).await;
            t.append(&[(9, "z")]).await;
            let tx = Transaction::new(&t.table);
            let action = tx.expire_snapshots().expire_older_than_ms(i64::MAX);
            let tx = action.retain_last(1).apply(tx).unwrap();
            t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
            keep_one_log_entry(&t).await;
        });
        let result = tx.commit(&catalog).await;
        if change.requires_snapshot() {
            let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
            assert_eq!(result.err().unwrap().kind(), stale);
        } else {
            t.table = result.unwrap();
            ids.extend([8, 9]);
            assert_eq!(t.ids().await, ids);
        }
    }
}

#[tokio::test]
async fn test_landed_commit_is_not_ruled_out_if_the_retry_cannot_load_its_table() {
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        for is_replaced in [false, true] {
            let (t, tx, _) = change.prepare().await;
            let apply = move |t: LocalTable, refused| async move {
                t.catalog.update_table(refused).await.unwrap();
                let ident = t.table.identifier();
                t.catalog.drop_table(ident).await.unwrap();
                if is_replaced {
                    let creation = TableCreation::builder()
                        .name(ident.name().to_string())
                        .schema(t.table.metadata().current_schema().as_ref().clone())
                        .build();
                    let namespace = ident.namespace();
                    t.catalog.create_table(namespace, creation).await.unwrap();
                }
            };
            let kind = CommitErrorKind::Conflict;
            let (catalog, updates) = refuse_first(&t, kind, nothing, apply);
            let err = tx.commit(&catalog).await.err().unwrap();
            let unknown = ErrorKind::Commit(CommitErrorKind::StateUnknown);
            assert_eq!(err.kind(), unknown, "{change:?} {is_replaced}");
            assert_eq!(updates.load(Ordering::SeqCst), 1);
        }
    }
}

/// A REST server checks nothing but the requirements.
#[tokio::test]
async fn test_requirements_alone_protect_against_a_replaced_table() {
    for change in Change::WITH_SNAPSHOT
        .into_iter()
        .chain(Change::WITHOUT_SNAPSHOT)
    {
        let (mut t, tx, _) = change.prepare().await;
        let catalog = t.racing_rest_catalog(|t| async move {
            let ident = t.table.identifier();
            t.catalog.drop_table(ident).await.unwrap();
            let creation = TableCreation::builder()
                .name(ident.name().to_string())
                .schema(t.table.metadata().current_schema().as_ref().clone())
                .partition_spec(t.table.metadata().default_partition_spec().as_ref().clone())
                .build();
            let namespace = ident.namespace();
            t.catalog.create_table(namespace, creation).await.unwrap();
        });
        let err = tx.commit(&catalog).await.err().unwrap();
        let replaced = ErrorKind::Commit(CommitErrorKind::TableReplaced);
        assert_eq!(err.kind(), replaced, "{change:?}");
        t.reload().await;
        assert!(t.table.metadata().metadata_log().is_empty(), "{change:?}");
    }
}

#[tokio::test]
async fn test_requirements_alone_protect_against_reused_field_ids() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    let base = t.table.metadata().current_schema_id();
    let tx = Transaction::new(&t.table);
    let tx = tx.update_schema().add_column(int_column("ours")).apply(tx);
    let catalog = t.racing_rest_catalog(move |mut t| async move {
        let tx = Transaction::new(&t.table);
        let tx = tx
            .update_schema()
            .add_column(int_column("theirs"))
            .apply(tx);
        t.table = tx.unwrap().commit(t.catalog.as_ref()).await.unwrap();
        t.update(vec![TableUpdate::SetCurrentSchema { schema_id: base }])
            .await;
    });
    t.table = tx.unwrap().commit(&catalog).await.unwrap();
    let field = |name| {
        let mut schemas = t.table.metadata().schemas_iter();
        schemas
            .find_map(|schema| schema.field_id_by_name(name))
            .unwrap()
    };
    assert_ne!(field("ours"), field("theirs"));
}

/// Tables accept a second snapshot with the same sequence number if it has no parent.
#[tokio::test]
async fn test_reused_sequence_number_does_not_rule_a_commit_out() {
    let t = LocalTable::new(FormatVersion::V2).await;
    let schema = t.table.metadata().current_schema().clone();
    let files = t.write(schema, None, vec![t.batch(&[(1, "a")])]).await;
    let tx = Transaction::new(&t.table);
    let tx = tx.fast_append().add_data_files(files).apply(tx).unwrap();
    let apply_and_undo = |mut t: LocalTable, refused| async move {
        t.catalog.update_table(refused).await.unwrap();
        t.reload().await;
        let ours = t.table.metadata().current_snapshot().unwrap().clone();
        let other = Snapshot::builder()
            .with_snapshot_id(1)
            .with_sequence_number(ours.sequence_number())
            .with_timestamp_ms(ours.timestamp_ms())
            .with_manifest_list(ours.manifest_list())
            .with_summary(ours.summary().clone())
            .build();
        t.update(vec![
            TableUpdate::RemoveSnapshotRef {
                ref_name: MAIN_BRANCH.to_string(),
            },
            TableUpdate::RemoveSnapshots {
                snapshot_ids: vec![ours.snapshot_id()],
            },
            TableUpdate::AddSnapshot { snapshot: other },
        ])
        .await;
    };
    let kind = CommitErrorKind::Conflict;
    let (catalog, updates) = refuse_first(&t, kind, nothing, apply_and_undo);
    let err = tx.commit(&catalog).await.err().unwrap();
    let unknown = ErrorKind::Commit(CommitErrorKind::StateUnknown);
    assert_eq!(err.kind(), unknown);
    assert_eq!(updates.load(Ordering::SeqCst), 1);
}

/// Adds a snapshot without a parent, under a number that is already used, to its own branch.
async fn add_root_snapshot(t: &mut LocalTable, like: &Snapshot, sequence_number: i64) {
    let root = Snapshot::builder()
        .with_snapshot_id(1)
        .with_sequence_number(sequence_number)
        .with_timestamp_ms(t.table.metadata().last_updated_ms())
        .with_manifest_list(like.manifest_list())
        .with_summary(like.summary().clone())
        .build();
    t.update(vec![TableUpdate::AddSnapshot { snapshot: root }])
        .await;
    t.set_ref("other", 1, false).await;
}

#[tokio::test]
async fn test_root_snapshot_with_our_number_does_not_rule_a_commit_out() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    t.append(&[(1, "a")]).await;
    let first = t.table.metadata().current_snapshot().unwrap().clone();
    let schema = t.table.metadata().current_schema().clone();
    let files = t.write(schema, None, vec![t.batch(&[(2, "b")])]).await;
    let tx = Transaction::new(&t.table);
    let tx = tx.fast_append().add_data_files(files).apply(tx).unwrap();
    let apply_and_undo = |mut t: LocalTable, refused| async move {
        t.catalog.update_table(refused).await.unwrap();
        t.reload().await;
        let ours = t.table.metadata().current_snapshot().unwrap().clone();
        t.set_ref(MAIN_BRANCH, first.snapshot_id(), false).await;
        t.update(vec![TableUpdate::RemoveSnapshots {
            snapshot_ids: vec![ours.snapshot_id()],
        }])
        .await;
        add_root_snapshot(&mut t, &first, ours.sequence_number()).await;
    };
    let kind = CommitErrorKind::Conflict;
    let (catalog, updates) = refuse_first(&t, kind, nothing, apply_and_undo);
    let err = tx.commit(&catalog).await.err().unwrap();
    let unknown = ErrorKind::Commit(CommitErrorKind::StateUnknown);
    assert_eq!(err.kind(), unknown);
    assert_eq!(updates.load(Ordering::SeqCst), 1);
}

/// The first snapshot of a branch can still be added after another one took its number.
#[tokio::test]
async fn test_superseded_first_snapshot_is_looked_for_before_the_retry() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    let schema = t.table.metadata().current_schema().clone();
    let files = t.write(schema, None, vec![t.batch(&[(1, "a")])]).await;
    let tx = Transaction::new(&t.table);
    let tx = tx.fast_append().add_data_files(files).apply(tx).unwrap();
    let mut other = LocalTable::new(FormatVersion::V2).await;
    other.append(&[(9, "z")]).await;
    let like = other.table.metadata().current_snapshot().unwrap().clone();
    let take_the_number = move |mut t: LocalTable| async move {
        add_root_snapshot(&mut t, &like, 1).await;
    };
    let apply = |t: LocalTable, refused: TableCommit| async move {
        let refused = refused.without_optional_base_metadata();
        t.catalog.update_table(refused).await.unwrap();
    };
    let kind = CommitErrorKind::Conflict;
    let (catalog, updates) = refuse_first(&t, kind, take_the_number, apply);
    t.table = tx.commit(&catalog).await.unwrap();
    assert_eq!(updates.load(Ordering::SeqCst), 1);
    assert_eq!(t.ids().await, vec![1]);
}
