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
use std::sync::Arc;

use crate::metadata_columns::schema_with_row_lineage;
use crate::spec::{
    DataFile, FormatVersion, Literal, ManifestContentType, ManifestStatus, Operation, Struct,
    Transform,
};
use crate::table::Table;
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::{ApplyTransactionAction, Transaction};
use crate::{Catalog, CommitErrorKind, Error, ErrorKind};

fn rewrite(table: &Table, old: &[DataFile], new: Vec<DataFile>) -> Transaction {
    let tx = Transaction::new(table);
    tx.rewrite_files()
        .delete_data_files(old.to_vec())
        .add_data_files(new)
        .apply(tx)
        .unwrap()
}

/// Writes all rows of the table to one file.
async fn compacted(t: &LocalTable, partition: Option<Struct>) -> Vec<DataFile> {
    let schema = t.table.metadata().current_schema();
    let (schema, batches) = if t.table.metadata().format_version() == FormatVersion::V3 {
        let schema = Arc::new(schema_with_row_lineage(schema).unwrap());
        (schema, t.lineage_batches().await)
    } else {
        let rows = t.rows().await;
        let rows: Vec<_> = rows.iter().map(|row| (row.0, row.1.as_str())).collect();
        (schema.clone(), vec![t.batch(&rows)])
    };
    t.write(schema, partition, batches).await
}

async fn commit(t: &mut LocalTable, tx: Transaction) {
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
}

fn assert_commit_error(result: crate::Result<Table>, kind: CommitErrorKind) {
    let err: Error = result.err().unwrap();
    assert_eq!(err.kind(), ErrorKind::Commit(kind), "{err}");
    assert!(!err.retryable());
}

async fn assert_conflict(t: &LocalTable, tx: Transaction) {
    assert_commit_error(
        tx.commit(t.catalog.as_ref()).await,
        CommitErrorKind::Conflict,
    );
}

fn id_partition(id: i32) -> Option<Struct> {
    Some(Struct::from_iter([Some(Literal::int(id))]))
}

#[tokio::test]
async fn test_rewrite_keeps_rows_and_their_lineage() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a"), (2, "b"), (3, "c")]).await;
    let b = t.append(&[(4, "d")]).await;
    t.delete(&[(a.file_path(), &[1])]).await;
    let before = t.rows().await;

    let new = compacted(&t, None).await;
    let tx = rewrite(&t.table, &[a, b], new.clone());
    commit(&mut t, tx).await;

    assert_eq!(t.rows().await, before);
    let live = t.live(ManifestContentType::Data).await;
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].file_path(), new[0].file_path());
    assert_eq!(live[0].sequence_number(), Some(3));
    assert_eq!(live[0].file_sequence_number, Some(4));
    assert!(t.live(ManifestContentType::Deletes).await.is_empty());

    let summary = t.table.metadata().current_snapshot().unwrap().summary();
    assert_eq!(summary.operation, Operation::Replace);
    let total = |name: &str| summary.additional_properties[name].as_str();
    assert_eq!(total("total-records"), "3");
    assert_eq!(total("total-delete-files"), "0");
    assert_eq!(total("total-position-deletes"), "0");
}

#[tokio::test]
async fn test_later_equality_deletes_apply_to_rewritten_rows() {
    for format_version in [FormatVersion::V2, FormatVersion::V3] {
        let mut t = LocalTable::new(format_version).await;
        let a = t.append(&[(1, "a"), (2, "b")]).await;
        let b = t.append(&[(3, "c")]).await;
        let new = compacted(&t, None).await;
        let tx = rewrite(&t.table, &[a, b], new);

        let deletes = t.equality_deletes(None, &[2]).await;
        t.commit_deletes(vec![deletes]).await;
        t.append(&[(2, "new")]).await;
        let before = t.rows().await;
        commit(&mut t, tx).await;
        assert_eq!(t.rows().await, before);
        assert_eq!(t.ids().await, vec![1, 2, 3]);

        let deletes = t.equality_deletes(None, &[1]).await;
        t.commit_deletes(vec![deletes]).await;
        assert_eq!(t.ids().await, vec![2, 3]);
    }
}

#[tokio::test]
async fn test_concurrent_changes_to_rewritten_files_conflict() {
    for format_version in [FormatVersion::V2, FormatVersion::V3] {
        for remove_file in [false, true] {
            let mut t = LocalTable::new(format_version).await;
            let a = t.append(&[(1, "a"), (2, "b")]).await;
            let b = t.append(&[(3, "c")]).await;
            let new = compacted(&t, None).await;
            let tx = rewrite(&t.table, &[a.clone(), b], new);

            if remove_file {
                let remove = Transaction::new(&t.table);
                let remove = remove
                    .overwrite()
                    .delete_data_files([a])
                    .apply(remove)
                    .unwrap();
                t.table = remove.commit(t.catalog.as_ref()).await.unwrap();
            } else if format_version == FormatVersion::V2 {
                let deletes = t.position_deletes(None, &[(a.file_path(), 0)]).await;
                t.commit_deletes(vec![deletes]).await;
            } else {
                t.delete(&[(a.file_path(), &[0])]).await;
            }
            let ids = t.ids().await;
            assert_conflict(&t, tx).await;
            t.reload().await;
            assert_eq!(t.ids().await, ids);
        }
    }
}

#[tokio::test]
async fn test_two_rewrites_of_the_same_file_do_not_duplicate_rows() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let first = compacted(&t, None).await;
    let second = compacted(&t, None).await;
    let first = rewrite(&t.table, std::slice::from_ref(&a), first);
    let second = rewrite(&t.table, &[a], second);
    commit(&mut t, first).await;
    assert_conflict(&t, second).await;
    t.reload().await;
    assert_eq!(t.ids().await, vec![1, 2]);
}

#[tokio::test]
async fn test_concurrent_append_does_not_conflict() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a")]).await;
    let new = compacted(&t, None).await;
    let tx = rewrite(&t.table, &[a], new);
    t.append(&[(2, "b")]).await;
    let before = t.rows().await;
    commit(&mut t, tx).await;
    assert_eq!(t.rows().await, before);
}

#[tokio::test]
async fn test_rewrite_moves_files_to_the_current_partition_spec() {
    for format_version in [FormatVersion::V2, FormatVersion::V3] {
        let mut t = LocalTable::new(format_version).await;
        let a = t.append(&[(1, "a")]).await;
        let b = t.append(&[(1, "b")]).await;
        let tx = Transaction::new(&t.table);
        let tx = tx
            .update_partition_spec()
            .add_field("id", "id", Transform::Identity)
            .apply(tx)
            .unwrap();
        commit(&mut t, tx).await;
        let c = t.append_in(id_partition(1), &[(1, "c")]).await;
        let before = t.rows().await;

        let new = compacted(&t, id_partition(1)).await;
        assert_ne!(new[0].partition_spec_id, a.partition_spec_id);
        let tx = rewrite(&t.table, &[a, b, c], new);
        commit(&mut t, tx).await;

        assert_eq!(t.rows().await, before);
        let live = t.live(ManifestContentType::Data).await;
        assert_eq!(live.len(), 1);
        assert_eq!(
            live[0].data_file().partition_spec_id,
            t.table.metadata().default_partition_spec_id()
        );
        let snapshot = t.table.metadata().current_snapshot().unwrap();
        let list = t.table.manifest_list_reader(snapshot).load().await.unwrap();
        let mut removed = 0;
        for file in list.entries() {
            let manifest = t.table.manifest_reader().read(file).await.unwrap();
            for entry in manifest.entries() {
                assert_eq!(entry.data_file().partition_spec_id, file.partition_spec_id);
                removed += usize::from(entry.status() == ManifestStatus::Deleted);
            }
        }
        assert_eq!(removed, 3);
    }
}

#[tokio::test]
async fn test_partitioned_equality_delete_conflicts_with_a_change_of_spec() {
    let mut t = LocalTable::with_spec(FormatVersion::V3, Some(LocalTable::by_id())).await;
    let a = t.append_in(id_partition(1), &[(1, "a")]).await;
    let old_spec = t.table.metadata().default_partition_spec_id();
    let deletes = t.equality_deletes(id_partition(1), &[1]).await;
    assert_eq!(deletes.partition_spec_id, old_spec);
    let tx = Transaction::new(&t.table);
    let tx = tx
        .update_partition_spec()
        .remove_field("id")
        .apply(tx)
        .unwrap();
    commit(&mut t, tx).await;
    let new = compacted(&t, None).await;
    let moved = rewrite(&t.table, &[a], new);

    // The delete does not apply to files of another spec, so the row would come back.
    t.commit_deletes(vec![deletes]).await;
    assert_eq!(t.ids().await, Vec::<i32>::new());
    assert_conflict(&t, moved).await;
}

#[tokio::test]
async fn test_rewrite_requires_the_given_snapshot() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a")]).await;
    let new = compacted(&t, None).await;
    let tx = Transaction::new(&t.table);
    let tx = tx
        .rewrite_files()
        .delete_data_files([a])
        .add_data_files(new)
        .require_snapshot(t.table.metadata().current_snapshot_id())
        .apply(tx)
        .unwrap();
    t.append(&[(2, "b")]).await;
    assert_commit_error(
        tx.commit(t.catalog.as_ref()).await,
        CommitErrorKind::StaleSnapshot,
    );
}

#[tokio::test]
async fn test_rewrite_refuses_other_rows_and_files() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a")]).await;
    let schema = t.table.metadata().current_schema().clone();
    let more = t
        .write(schema, None, vec![t.batch(&[(1, "a"), (2, "b")])])
        .await;
    let deletes = t.equality_deletes(None, &[1]).await;
    let new = compacted(&t, None).await;
    let missing = compacted(&t, None).await;
    let twice = [new.clone(), new.clone()].concat();

    for (old, new) in [
        (vec![], new.clone()),
        (vec![a.clone()], more),
        (vec![a.clone()], vec![deletes]),
        (vec![a.clone()], vec![a.clone()]),
        (vec![a.clone(), a.clone()], new.clone()),
        (vec![a.clone()], twice),
        (vec![a.clone(), missing[0].clone()], new.clone()),
    ] {
        let tx = rewrite(&t.table, &old, new);
        let err = tx.commit(t.catalog.as_ref()).await.err().unwrap();
        assert!(!err.retryable(), "{err}");
    }
    let current = t.catalog.load_table(t.table.identifier()).await.unwrap();
    assert_eq!(current.metadata(), t.table.metadata());
}

/// Checks that no row ID is used twice and returns the lineage by `id`.
async fn unique_row_ids(t: &LocalTable) -> HashMap<i32, i64> {
    let rows = t.rows().await;
    let ids: HashMap<i32, i64> = rows.iter().map(|row| (row.0, row.2.unwrap())).collect();
    let unique: HashSet<i64> = ids.values().copied().collect();
    assert_eq!(unique.len(), rows.len(), "{rows:?}");
    let next = t.table.metadata().next_row_id();
    assert!(unique.iter().all(|id| *id < next as i64));
    ids
}

#[tokio::test]
async fn test_upgraded_table_assigns_row_ids_once() {
    #[derive(Clone, Copy, Debug)]
    enum First {
        Append,
        Overwrite,
        Delete,
        Rewrite,
        PartialRewrite,
    }
    for first in [
        First::Append,
        First::Overwrite,
        First::Delete,
        First::Rewrite,
        First::PartialRewrite,
    ] {
        let mut t = LocalTable::new(FormatVersion::V2).await;
        let a = t.append(&[(1, "a"), (2, "b")]).await;
        let b = t.append(&[(3, "c"), (4, "d"), (5, "e")]).await;
        t.append(&[(6, "f")]).await;
        let deletes = t.position_deletes(None, &[(b.file_path(), 1)]).await;
        t.commit_deletes(vec![deletes]).await;
        t.upgrade(FormatVersion::V3).await;

        match first {
            First::Append => {
                t.append(&[(7, "g")]).await;
            }
            First::Delete => t.delete(&[(b.file_path(), &[2])]).await,
            First::Overwrite => {
                let schema = t.table.metadata().current_schema().clone();
                let new = t.write(schema, None, vec![t.batch(&[(8, "h")])]).await;
                let tx = Transaction::new(&t.table);
                let tx = tx
                    .overwrite()
                    .delete_data_files([a.clone()])
                    .add_data_files(new)
                    .apply(tx)
                    .unwrap();
                commit(&mut t, tx).await;
            }
            First::Rewrite => {
                let live = t.live(ManifestContentType::Data).await;
                let old: Vec<_> = live.iter().map(|e| e.data_file().clone()).collect();
                let new = compacted(&t, None).await;
                let tx = rewrite(&t.table, &old, new);
                commit(&mut t, tx).await;
            }
            First::PartialRewrite => {
                let schema = t.table.metadata().current_schema().clone();
                let new = t
                    .write(schema, None, vec![t.batch(&[(1, "a"), (2, "b")])])
                    .await;
                let tx = rewrite(&t.table, std::slice::from_ref(&a), new);
                commit(&mut t, tx).await;
            }
        }
        let ids = unique_row_ids(&t).await;

        t.append(&[(10, "j"), (11, "k")]).await;
        let grown = unique_row_ids(&t).await;
        assert!(
            ids.iter().all(|(id, row_id)| grown[id] == *row_id),
            "{first:?}"
        );

        let live = t.live(ManifestContentType::Data).await;
        let old: Vec<_> = live.iter().map(|e| e.data_file().clone()).collect();
        let new = compacted(&t, None).await;
        let before = t.rows().await;
        let tx = rewrite(&t.table, &old, new);
        commit(&mut t, tx).await;
        assert_eq!(t.rows().await, before, "{first:?}");

        t.append(&[(12, "l")]).await;
        let last = unique_row_ids(&t).await;
        assert!(
            grown.iter().all(|(id, row_id)| last[id] == *row_id),
            "{first:?}"
        );
    }
}

#[tokio::test]
async fn test_rewrite_planned_before_the_first_row_ids_conflicts() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    t.upgrade(FormatVersion::V3).await;
    let new = compacted(&t, None).await;
    let tx = rewrite(&t.table, &[a], new);
    t.append(&[(3, "c")]).await;
    let before = unique_row_ids(&t).await;
    assert_conflict(&t, tx).await;
    assert_eq!(unique_row_ids(&t).await, before);
}

/// Replaces `old` in an action of the transaction `tx`.
fn replace(tx: Transaction, is_rewrite: bool, old: &[DataFile], new: &[DataFile]) -> Transaction {
    let tx = if is_rewrite {
        let action = tx.rewrite_files().delete_data_files(old.to_vec());
        action.add_data_files(new.to_vec()).apply(tx)
    } else {
        let action = tx.overwrite().delete_data_files(old.to_vec());
        action.add_data_files(new.to_vec()).apply(tx)
    };
    tx.unwrap()
}

/// The rewritten rows would keep the sequence number of the planned snapshot, which is lower than
/// that of the snapshot that added them.
fn assert_refused(result: crate::Result<Table>, context: &str) {
    let err = result.err().unwrap();
    assert_eq!(
        err.kind(),
        ErrorKind::FeatureUnsupported,
        "{context}: {err}"
    );
    assert!(!err.retryable());
}

#[tokio::test]
async fn test_rewrite_drops_an_added_file_without_live_rows() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    t.append(&[(1, "a")]).await;
    let added = write(&t, &[(2, "b")]).await;
    let tx = Transaction::new(&t.table);
    let tx = tx.fast_append().add_data_files(added.clone()).apply(tx);
    commit(&mut t, replace(tx.unwrap(), true, &added, &[])).await;
    assert_eq!(t.ids().await, vec![1]);
}

/// The files of a rewrite have the sequence number of the planned snapshot, so rewriting them
/// again in the same transaction does not change their rows' lineage.
#[tokio::test]
async fn test_transaction_rewrites_files_twice() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let old = [t.append(&[(1, "a")]).await, t.append(&[(2, "b")]).await];
    let lineage = t.rows().await;
    let first = compacted(&t, None).await;
    let second = compacted(&t, None).await;
    let tx = replace(Transaction::new(&t.table), true, &old, &first);
    commit(&mut t, replace(tx, true, &first, &second)).await;
    assert_eq!(t.rows().await, lineage);
}

async fn write(t: &LocalTable, rows: &[(i32, &str)]) -> Vec<DataFile> {
    let schema = t.table.metadata().current_schema().clone();
    t.write(schema, None, vec![t.batch(rows)]).await
}

#[tokio::test]
async fn test_transaction_replaces_files_that_it_added() {
    for version in [FormatVersion::V1, FormatVersion::V2, FormatVersion::V3] {
        for is_rewrite in [false, true] {
            for has_rows in [false, true] {
                for is_raced in [false, true] {
                    let context = format!("{version:?} {is_rewrite} {has_rows} {is_raced}");
                    let mut t = LocalTable::new(version).await;
                    let mut old = vec![];
                    if has_rows {
                        old.push(t.append(&[(1, "a")]).await);
                    }
                    let first = write(&t, &[(1, "a"), (2, "b")]).await;
                    let second = write(&t, &[(1, "a"), (2, "b")]).await;
                    let third = write(&t, &[(2, "b")]).await;
                    let tx = Transaction::new(&t.table);
                    let tx = tx.fast_append().add_data_files(first.clone()).apply(tx);
                    let tx = replace(tx.unwrap(), is_rewrite, &[old, first].concat(), &second);
                    let tx = replace(tx, is_rewrite, &second, &third);
                    let catalog = t.racing_catalog(move |mut t| async move {
                        if is_raced {
                            t.append(&[(3, "c")]).await;
                        }
                    });
                    let committed = tx.commit(&catalog).await;
                    if is_rewrite && version == FormatVersion::V3 {
                        assert_refused(committed, &context);
                        t.reload().await;
                        assert_eq!(t.ids().await.len(), usize::from(has_rows), "{context}");
                        continue;
                    }
                    t.table = committed.unwrap_or_else(|e| panic!("{context}: {e}"));
                    let expected: &[i32] = if is_raced { &[2, 3] } else { &[2] };
                    assert_eq!(t.ids().await, expected, "{context}");
                }
            }
        }
    }
}

#[tokio::test]
async fn test_transaction_does_not_replace_files_that_others_added() {
    for is_rewrite in [false, true] {
        let mut t = LocalTable::new(FormatVersion::V3).await;
        t.append(&[(1, "a")]).await;
        let first = write(&t, &[(2, "b")]).await;
        let new = write(&t, &[(2, "b")]).await;
        let mut other = t.clone();
        let theirs = other.append(&[(3, "c")]).await;
        let tx = Transaction::new(&t.table);
        let tx = tx.fast_append().add_data_files(first.clone()).apply(tx);
        let tx = replace(
            tx.unwrap(),
            is_rewrite,
            &[vec![theirs], first].concat(),
            &new,
        );
        assert_conflict(&t, tx).await;
        t.reload().await;
        assert_eq!(t.ids().await, vec![1, 3]);
    }
}

/// Rewritten rows keep the sequence number of the planned snapshot. An equality delete between
/// that snapshot and the file they came from must not start to apply to them.
#[tokio::test]
async fn test_rewrite_of_an_added_file_does_not_expose_rows_to_older_deletes() {
    for is_raced in [false, true] {
        let mut t = LocalTable::new(FormatVersion::V2).await;
        t.append(&[(1, "old")]).await;
        let deletes = t.equality_deletes(None, &[1]).await;
        let first = write(&t, &[(1, "new"), (2, "b")]).await;
        let second = write(&t, &[(1, "new"), (2, "b")]).await;
        let mut tx = Transaction::new(&t.table);
        if !is_raced {
            let action = tx.row_delta();
            let action = action.add_unchecked_delete_files(vec![deletes.clone()]);
            tx = action.apply(tx).unwrap();
        }
        let tx = tx.fast_append().add_data_files(first.clone()).apply(tx);
        let tx = replace(tx.unwrap(), true, &first, &second);
        let catalog = t.racing_catalog(move |mut t| async move {
            if is_raced {
                t.commit_deletes(vec![deletes]).await;
            }
        });
        assert_commit_error(tx.commit(&catalog).await, CommitErrorKind::Conflict);
    }
}

/// The first commit after an upgrade gives row IDs to all rows, also to those of older files.
#[tokio::test]
async fn test_first_transaction_after_an_upgrade_replaces_only_files_that_it_added() {
    for replaces_older in [false, true] {
        for is_rewrite in [false, true] {
            let mut t = LocalTable::new(FormatVersion::V2).await;
            let mut old = vec![t.append(&[(1, "a")]).await];
            t.upgrade(FormatVersion::V3).await;
            let first = write(&t, &[(2, "b"), (3, "c")]).await;
            let new = write(&t, &[(2, "b"), (3, "c")]).await;
            let tx = Transaction::new(&t.table);
            let tx = tx.fast_append().add_data_files(first.clone()).apply(tx);
            old.truncate(usize::from(replaces_older));
            let tx = replace(tx.unwrap(), is_rewrite, &[old, first].concat(), &new);
            if replaces_older {
                assert_conflict(&t, tx).await;
            } else if is_rewrite {
                assert_refused(tx.commit(t.catalog.as_ref()).await, "");
            } else {
                commit(&mut t, tx).await;
                assert_eq!(unique_row_ids(&t).await.len(), 3);
            }
        }
    }
}

#[tokio::test]
async fn test_transaction_does_not_take_files_of_expired_snapshots_for_its_own() {
    for is_rewrite in [false, true] {
        let mut t = LocalTable::new(FormatVersion::V2).await;
        let first = write(&t, &[(1, "a")]).await;
        let new = write(&t, &[(2, "b")]).await;
        let tx = Transaction::new(&t.table);
        let tx = tx.fast_append().add_data_files(first).apply(tx).unwrap();
        let theirs = t.append(&[(2, "b")]).await;
        t.append(&[(3, "c")]).await;
        let expiry = Transaction::new(&t.table);
        let action = expiry.expire_snapshots().expire_older_than_ms(i64::MAX);
        let expiry = action.retain_last(1).apply(expiry).unwrap();
        commit(&mut t, expiry).await;
        assert_eq!(t.table.metadata().snapshots().len(), 1);
        assert_conflict(&t, replace(tx, is_rewrite, &[theirs], &new)).await;
    }
}
