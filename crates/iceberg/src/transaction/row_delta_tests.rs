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

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch};

use crate::metadata_columns::{
    RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER, schema_with_row_lineage,
};
use crate::spec::{
    DataContentType, DataFile, DataFileFormat, FormatVersion, Literal, ManifestContentType,
    Operation, Struct, Transform, UnboundPartitionField, UnboundPartitionSpec,
};
use crate::table::Table;
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::{ApplyTransactionAction, RowDeltaAction, Transaction};
use crate::writer::base_writer::deletion_vector_writer::{DeletionVectorWriter, DeletionVectors};
use crate::{CommitErrorKind, Error, ErrorKind};

async fn vectors(table: &Table, deletes: &[(&str, &[u64])]) -> DeletionVectors {
    let mut writer = DeletionVectorWriter::new(table);
    for (path, positions) in deletes {
        writer.delete(*path, positions.iter().copied());
    }
    writer.close().await.unwrap()
}

fn row_delta(table: &Table, build: impl FnOnce(RowDeltaAction) -> RowDeltaAction) -> Transaction {
    let tx = Transaction::new(table);
    build(tx.row_delta()).apply(tx).unwrap()
}

async fn delete(t: &mut LocalTable, deletes: &[(&str, &[u64])]) {
    let vectors = vectors(&t.table, deletes).await;
    let tx = row_delta(&t.table, |action| action.add_deletion_vectors(vectors));
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
}

fn overwrite(table: &Table, old: &DataFile, new: Vec<DataFile>) -> Transaction {
    let tx = Transaction::new(table);
    tx.overwrite()
        .delete_data_files([old.clone()])
        .add_data_files(new)
        .apply(tx)
        .unwrap()
}

fn assert_conflict(result: crate::Result<Table>) {
    let err: Error = result.err().unwrap();
    assert_eq!(
        err.kind(),
        ErrorKind::Commit(CommitErrorKind::Conflict),
        "{err}"
    );
    assert!(!err.retryable());
}

fn assert_invalid<T>(result: crate::Result<T>, message: &str) {
    let err = result.err().unwrap();
    assert_eq!(err.kind(), ErrorKind::DataInvalid, "{err}");
    assert!(err.message().contains(message), "{err}");
}

async fn live_deletes(t: &LocalTable) -> Vec<DataFile> {
    t.live(ManifestContentType::Deletes)
        .await
        .iter()
        .map(|entry| entry.data_file().clone())
        .collect()
}

#[tokio::test]
async fn test_second_vector_merges_and_replaces_the_first() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let rows: Vec<(i32, &str)> = (0..10).map(|i| (i, "v")).collect();
    let file = t.append(&rows).await;
    let before = t.rows().await;

    delete(&mut t, &[(file.file_path(), &[1, 3])]).await;
    let first = live_deletes(&t).await;
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].record_count(), 2);

    delete(&mut t, &[(file.file_path(), &[3, 5])]).await;
    let live = live_deletes(&t).await;
    assert_eq!(live.len(), 1);
    assert_ne!(live[0].file_path(), first[0].file_path());
    assert_eq!(live[0].record_count(), 3);
    assert_eq!(live[0].file_format(), DataFileFormat::Puffin);
    assert_eq!(
        live[0].referenced_data_file().as_deref(),
        Some(file.file_path())
    );

    let expected: Vec<_> = before
        .into_iter()
        .filter(|row| ![1, 3, 5].contains(&row.0))
        .collect();
    assert_eq!(t.rows().await, expected);
    let summary = t.table.metadata().current_snapshot().unwrap().summary();
    assert_eq!(summary.operation, Operation::Delete);
    assert_eq!(
        summary.additional_properties["total-position-deletes"], "3",
        "{summary:?}"
    );
}

#[tokio::test]
async fn test_replacing_one_vector_keeps_the_others_of_its_puffin_file() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let b = t.append(&[(3, "c"), (4, "d")]).await;
    delete(&mut t, &[(a.file_path(), &[0]), (b.file_path(), &[1])]).await;
    let first = live_deletes(&t).await;
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].file_path(), first[1].file_path());

    delete(&mut t, &[(a.file_path(), &[1])]).await;
    let files: HashSet<_> = live_deletes(&t)
        .await
        .iter()
        .map(|f| f.file_path().to_string())
        .collect();
    assert_eq!(files.len(), 2);
    assert_eq!(t.ids().await, vec![3]);
}

#[tokio::test]
async fn test_update_with_vector_and_new_file_keeps_the_row_id() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let file = t.append(&[(1, "a"), (2, "b"), (3, "c")]).await;

    let updated = t.lineage_batches().await.remove(0).slice(1, 1);
    let schema = Arc::new(schema_with_row_lineage(t.table.metadata().current_schema()).unwrap());
    let index = updated
        .schema()
        .index_of(RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER)
        .unwrap();
    let mut columns = updated.columns().to_vec();
    columns[index] = Arc::new(Int64Array::new_null(1)) as ArrayRef;
    let updated =
        RecordBatch::try_new(Arc::new(schema.as_ref().try_into().unwrap()), columns).unwrap();
    let new = t.write(schema, None, vec![updated]).await;

    let vectors = vectors(&t.table, &[(file.file_path(), &[1])]).await;
    let tx = row_delta(&t.table, |action| {
        action.add_data_files(new).add_deletion_vectors(vectors)
    });
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();

    let row = |id, value: &str, row_id, sequence_number| {
        (id, value.to_string(), Some(row_id), Some(sequence_number))
    };
    assert_eq!(t.rows().await, vec![
        row(1, "a", 0, 1),
        row(2, "b", 1, 2),
        row(3, "c", 2, 1),
    ]);
    let summary = t.table.metadata().current_snapshot().unwrap().summary();
    assert_eq!(summary.operation, Operation::Overwrite);
}

#[tokio::test]
async fn test_vector_merges_position_delete_files_from_before_the_upgrade() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    let rows: Vec<(i32, &str)> = (0..5).map(|i| (i, "v")).collect();
    let a = t.append(&rows).await;
    let b = t.append(&[(10, "w"), (11, "x")]).await;
    let only_a = t.position_deletes(None, &[(a.file_path(), 0)]).await;
    let mut both = [(a.file_path(), 1), (b.file_path(), 0)];
    both.sort();
    let both = t.position_deletes(None, &both).await;
    t.commit_deletes(vec![only_a, both.clone()]).await;
    assert_eq!(t.ids().await, vec![2, 3, 4, 11]);

    t.upgrade(FormatVersion::V3).await;
    delete(&mut t, &[(a.file_path(), &[2])]).await;
    assert_eq!(t.ids().await, vec![3, 4, 11]);

    let live = live_deletes(&t).await;
    assert_eq!(live.len(), 2);
    assert!(live.iter().any(|f| f.file_path() == both.file_path()));
    assert!(live.iter().any(|f| f.record_count() == 3));

    delete(&mut t, &[(a.file_path(), &[3]), (b.file_path(), &[1])]).await;
    assert_eq!(t.ids().await, vec![4]);
}

#[tokio::test]
async fn test_format_version_2_refuses_vectors() {
    let mut v3 = LocalTable::new(FormatVersion::V3).await;
    let file = v3.append(&[(1, "a")]).await;
    let vector = vectors(&v3.table, &[(file.file_path(), &[0])]).await;

    let mut t = LocalTable::new(FormatVersion::V2).await;
    let file = t.append(&[(1, "a")]).await;
    let mut writer = DeletionVectorWriter::new(&t.table);
    writer.delete(file.file_path(), [0]);
    assert_invalid(writer.close().await, "format version 3");

    let mut vector = vector.delete_files()[0].clone();
    vector.referenced_data_file = Some(file.file_path().to_string());
    let tx = row_delta(&t.table, |action| action.add_delete_files([vector]));
    assert_invalid(tx.commit(t.catalog.as_ref()).await, "format version 2");
}

#[tokio::test]
async fn test_writer_rejects_rows_and_files_that_do_not_exist() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let file = t.append(&[(1, "a")]).await;
    let mut writer = DeletionVectorWriter::new(&t.table);
    writer.delete(file.file_path(), [1]);
    assert_invalid(writer.close().await, "which has 1 rows");

    let mut writer = DeletionVectorWriter::new(&t.table);
    writer.delete("nowhere.parquet", [0]);
    assert_invalid(writer.close().await, "not in the table's current snapshot");

    let mut writer = DeletionVectorWriter::new(&t.table);
    writer.delete(file.file_path(), []);
    assert!(writer.close().await.unwrap().delete_files().is_empty());
}

#[tokio::test]
async fn test_vector_must_match_its_data_file() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let file = t.append(&[(1, "a"), (2, "b")]).await;
    let vector = vectors(&t.table, &[(file.file_path(), &[0])])
        .await
        .delete_files()[0]
        .clone();
    let commit = async |vectors: Vec<DataFile>| {
        row_delta(&t.table, |action| action.add_delete_files(vectors))
            .commit(t.catalog.as_ref())
            .await
    };

    let too_many = DataFile {
        record_count: 3,
        ..vector.clone()
    };
    assert_invalid(commit(vec![too_many]).await, "deletes 3 rows");
    let no_offset = DataFile {
        content_offset: None,
        ..vector.clone()
    };
    assert_invalid(commit(vec![no_offset]).await, "content offset");
    let no_reference = DataFile {
        referenced_data_file: None,
        ..vector.clone()
    };
    assert_invalid(commit(vec![no_reference]).await, "does not reference");
    assert_invalid(
        commit(vec![vector.clone(), vector]).await,
        "more than one deletion vector",
    );
}

#[tokio::test]
async fn test_vector_must_replace_the_existing_one() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let file = t.append(&[(1, "a"), (2, "b")]).await;
    delete(&mut t, &[(file.file_path(), &[0])]).await;
    let second = vectors(&t.table, &[(file.file_path(), &[1])]).await;
    let tx = row_delta(&t.table, |action| {
        action.add_delete_files(second.delete_files().to_vec())
    });
    assert_invalid(tx.commit(t.catalog.as_ref()).await, "does not replace");
}

#[tokio::test]
async fn test_concurrent_deletes_of_the_same_file_conflict() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let file = t.append(&[(1, "a"), (2, "b"), (3, "c")]).await;
    for ids in [vec![2, 3], vec![3]] {
        let position = 3 - ids.len() as u64;
        let stale = vectors(&t.table, &[(file.file_path(), &[position])]).await;
        let stale = row_delta(&t.table, |action| action.add_deletion_vectors(stale));
        delete(&mut t, &[(file.file_path(), &[position - 1])]).await;
        assert_conflict(stale.commit(t.catalog.as_ref()).await);
        assert_eq!(t.ids().await, ids);
    }
}

#[tokio::test]
async fn test_vectors_for_an_older_snapshot_than_the_transaction_conflict() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let file = t.append(&[(1, "a"), (2, "b"), (3, "c")]).await;
    let stale = vectors(&t.table, &[(file.file_path(), &[0])]).await;
    delete(&mut t, &[(file.file_path(), &[1])]).await;
    let tx = row_delta(&t.table, |action| action.add_deletion_vectors(stale));
    assert_conflict(tx.commit(t.catalog.as_ref()).await);
}

#[tokio::test]
async fn test_concurrent_removal_of_the_data_file_conflicts() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let file = t.append(&[(1, "a"), (2, "b")]).await;
    let stale = vectors(&t.table, &[(file.file_path(), &[0])]).await;
    let stale = row_delta(&t.table, |action| action.add_deletion_vectors(stale));
    t.table = overwrite(&t.table, &file, vec![])
        .commit(t.catalog.as_ref())
        .await
        .unwrap();
    assert_conflict(stale.commit(t.catalog.as_ref()).await);
}

#[tokio::test]
async fn test_unrelated_concurrent_commits_do_not_conflict() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let b = t.append(&[(3, "c"), (4, "d")]).await;
    let planned = vectors(&t.table, &[(a.file_path(), &[0])]).await;
    let planned = row_delta(&t.table, |action| action.add_deletion_vectors(planned));
    t.append(&[(5, "e")]).await;
    delete(&mut t, &[(b.file_path(), &[0])]).await;
    t.table = planned.commit(t.catalog.as_ref()).await.unwrap();
    assert_eq!(t.ids().await, vec![2, 4, 5]);
}

#[tokio::test]
async fn test_row_delta_requires_the_given_snapshot() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let file = t.append(&[(1, "a")]).await;
    let required = t.table.metadata().current_snapshot_id();
    let planned = vectors(&t.table, &[(file.file_path(), &[0])]).await;
    let planned = row_delta(&t.table, |action| {
        action
            .add_deletion_vectors(planned)
            .require_snapshot(required)
    });
    t.append(&[(2, "b")]).await;
    let err = planned.commit(t.catalog.as_ref()).await.err().unwrap();
    assert_eq!(
        err.kind(),
        ErrorKind::Commit(CommitErrorKind::StaleSnapshot)
    );
}

#[tokio::test]
async fn test_overwrite_removes_the_deletes_of_removed_files() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let b = t.append(&[(3, "c"), (4, "d")]).await;
    delete(&mut t, &[(a.file_path(), &[0]), (b.file_path(), &[0])]).await;
    t.table = overwrite(&t.table, &a, vec![])
        .commit(t.catalog.as_ref())
        .await
        .unwrap();
    let live = live_deletes(&t).await;
    assert_eq!(live.len(), 1);
    assert_eq!(
        live[0].referenced_data_file().as_deref(),
        Some(b.file_path())
    );
    assert_eq!(t.ids().await, vec![4]);

    let mut t = LocalTable::new(FormatVersion::V2).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let b = t.append(&[(3, "c"), (4, "d")]).await;
    let only_a = t.position_deletes(None, &[(a.file_path(), 0)]).await;
    let mut both = [(a.file_path(), 1), (b.file_path(), 0)];
    both.sort();
    let both = t.position_deletes(None, &both).await;
    t.commit_deletes(vec![only_a, both.clone()]).await;
    t.table = overwrite(&t.table, &a, vec![])
        .commit(t.catalog.as_ref())
        .await
        .unwrap();
    let live = live_deletes(&t).await;
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].file_path(), both.file_path());
    assert_eq!(t.ids().await, vec![4]);
}

#[tokio::test]
async fn test_overwrite_conflicts_with_deletes_committed_since_planning() {
    for format_version in [FormatVersion::V2, FormatVersion::V3] {
        for equality in [false, true] {
            let mut t = LocalTable::new(format_version).await;
            let a = t.append(&[(1, "a"), (2, "b")]).await;
            let schema = t.table.metadata().current_schema().clone();
            let new = t
                .write(schema, None, vec![t.batch(&[(1, "x"), (2, "y")])])
                .await;
            let stale = overwrite(&t.table, &a, new);

            if equality {
                let deletes = t.equality_deletes(None, &[1]).await;
                t.commit_deletes(vec![deletes]).await;
            } else if format_version == FormatVersion::V2 {
                let deletes = t.position_deletes(None, &[(a.file_path(), 0)]).await;
                t.commit_deletes(vec![deletes]).await;
            } else {
                delete(&mut t, &[(a.file_path(), &[0])]).await;
            }
            assert_eq!(t.ids().await, vec![2]);
            assert_conflict(stale.commit(t.catalog.as_ref()).await);
        }
    }
}

#[tokio::test]
async fn test_overwrite_ignores_new_deletes_in_other_partitions() {
    let spec = UnboundPartitionSpec::builder()
        .add_partition_field(
            UnboundPartitionField::builder()
                .source_ids(vec![1])
                .name("id".to_string())
                .transform(Transform::Identity)
                .build()
                .unwrap(),
        )
        .unwrap()
        .build();
    let mut t = LocalTable::with_spec(FormatVersion::V3, Some(spec)).await;
    let partition = |id| Some(Struct::from_iter([Some(Literal::int(id))]));
    let a = t.append_in(partition(1), &[(1, "a")]).await;
    t.append_in(partition(2), &[(2, "b")]).await;

    let first = overwrite(&t.table, &a, vec![]);
    let other = t.equality_deletes(partition(2), &[2]).await;
    t.commit_deletes(vec![other]).await;
    t.table = first.commit(t.catalog.as_ref()).await.unwrap();
    assert!(t.ids().await.is_empty());

    let b = t.append_in(partition(1), &[(1, "a")]).await;
    let stale = {
        let schema = t.table.metadata().current_schema().clone();
        let new = t
            .write(schema, partition(1), vec![t.batch(&[(1, "x")])])
            .await;
        overwrite(&t.table, &b, new)
    };
    let same = t.equality_deletes(partition(1), &[1]).await;
    assert_eq!(same.content_type(), DataContentType::EqualityDeletes);
    t.commit_deletes(vec![same]).await;
    assert_conflict(stale.commit(t.catalog.as_ref()).await);
}
