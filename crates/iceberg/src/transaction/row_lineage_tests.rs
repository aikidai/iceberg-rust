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

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_cast::cast;
use arrow_schema::DataType;
use futures::TryStreamExt;

use crate::arrow::ArrowReaderOptions;
use crate::cow_rewrite::{CowBatchRewrite, CowBatchRewriter, CowRewriteBuilder};
use crate::expr::Reference;
use crate::metadata_columns::{
    RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_COL_NAME_ROW_ID,
    RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_FIELD_ID_ROW_ID,
    schema_with_row_lineage,
};
use crate::spec::{
    DataFile, Datum, FormatVersion, ManifestContentType, ManifestFile, NestedField, PrimitiveType,
    Schema, Type,
};
use crate::test_utils::lakehouse::{LocalTable, lineage_rows};
use crate::transaction::{ApplyTransactionAction, Transaction};
use crate::writer::base_writer::deletion_vector_writer::DeletionVectorWriter;
use crate::{CommitErrorKind, ErrorKind, Result};

fn row(
    id: i32,
    value: &str,
    row_id: i64,
    sequence_number: i64,
) -> (i32, String, Option<i64>, Option<i64>) {
    (id, value.to_string(), Some(row_id), Some(sequence_number))
}

async fn replace(t: &mut LocalTable, old: Vec<DataFile>, new: Vec<DataFile>) {
    let tx = Transaction::new(&t.table);
    let tx = tx
        .overwrite()
        .delete_data_files(old)
        .add_data_files(new)
        .apply(tx)
        .unwrap();
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
}

/// Sets `value` to `changed` where `id` is even, and drops ids that are multiples of five.
struct ChangeEvenIds;

impl CowBatchRewriter for ChangeEvenIds {
    fn rewrite_batch(&self, batch: RecordBatch) -> Result<CowBatchRewrite> {
        let ids = batch["id"].as_primitive::<Int32Type>().clone();
        let even = |i: usize| ids.value(i) % 2 == 0;
        let values = batch["value"].as_string::<i32>();
        let sequence_numbers = cast(
            &batch[RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER],
            &DataType::Int64,
        )?;
        let sequence_numbers = sequence_numbers.as_primitive::<Int64Type>();
        let value: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..ids.len()).map(|i| if even(i) { "changed" } else { values.value(i) }),
        ));
        let sequence_number: ArrayRef = Arc::new(Int64Array::from_iter(
            (0..ids.len()).map(|i| (!even(i)).then(|| sequence_numbers.value(i))),
        ));
        let row_id = batch[RESERVED_COL_NAME_ROW_ID].clone();
        let schema = Arc::new((&schema_with_row_lineage(&table_schema())?).try_into()?);
        let output = RecordBatch::try_new(schema, vec![
            batch["id"].clone(),
            value,
            row_id,
            sequence_number,
        ])?;
        let keep = (0..ids.len())
            .map(|i| Some(ids.value(i) % 5 != 0))
            .collect();
        Ok(CowBatchRewrite {
            output: Some(arrow_select::filter::filter_record_batch(&output, &keep)?),
            changed: true,
        })
    }
}

fn table_schema() -> Schema {
    Schema::builder()
        .with_fields([
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::optional(2, "value", Type::Primitive(PrimitiveType::String)).into(),
        ])
        .build()
        .unwrap()
}

#[tokio::test]
async fn test_scanned_rows_keep_lineage_when_written_to_another_file() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let b = t.append(&[(3, "c"), (4, "d")]).await;
    let before = t.rows().await;
    assert_eq!(before, vec![
        row(1, "a", 0, 1),
        row(2, "b", 1, 1),
        row(3, "c", 2, 2),
        row(4, "d", 3, 2),
    ]);

    let schema = Arc::new(schema_with_row_lineage(t.table.metadata().current_schema()).unwrap());
    let files = t.write(schema, None, t.lineage_batches().await).await;
    assert_eq!(files.len(), 1);
    replace(&mut t, vec![a, b], files).await;

    assert_eq!(t.rows().await, before);

    // New rows never reuse an id.
    t.append(&[(5, "e")]).await;
    let last = t.rows().await.pop().unwrap();
    assert_eq!(last, row(5, "e", 8, 4));
}

#[tokio::test]
async fn test_cow_rewrite_keeps_row_ids_and_renews_changed_rows() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    t.append(&[(1, "a"), (2, "b"), (5, "c")]).await;
    t.append(&[(6, "d"), (7, "e")]).await;

    for sequence_number in [3, 4] {
        let result = CowRewriteBuilder::new(&t.table)
            .with_rewriter(Arc::new(ChangeEvenIds))
            .rewrite()
            .await
            .unwrap();
        replace(&mut t, result.removed_data_files, result.added_data_files).await;
        assert_eq!(t.rows().await, vec![
            row(1, "a", 0, 1),
            row(2, "changed", 1, sequence_number),
            row(6, "changed", 3, sequence_number),
            row(7, "e", 4, 2),
        ]);
    }
}

#[tokio::test]
async fn test_filtered_scan_of_rewritten_file_returns_stored_lineage() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let rows: Vec<(i32, &str)> = (0..100).map(|i| (i, "v")).collect();
    let old = t.append(&rows).await;
    let schema = Arc::new(schema_with_row_lineage(t.table.metadata().current_schema()).unwrap());
    let batch = t.lineage_batches().await.remove(0);
    // Reversed, so that a row's position differs from its id.
    let order = arrow_array::UInt32Array::from_iter_values((0..100).rev());
    let batch = arrow_select::take::take_record_batch(&batch, &order).unwrap();
    let files = t.write(schema, None, vec![batch]).await;
    replace(&mut t, vec![old], files).await;

    let batches: Vec<RecordBatch> = t
        .table
        .scan()
        .select(["value", "_last_updated_sequence_number", "_row_id", "id"])
        .with_filter(Reference::new("id").less_than(Datum::int(3)))
        .build()
        .unwrap()
        .to_arrow(ArrowReaderOptions::default())
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(lineage_rows(&batches), vec![
        row(0, "v", 0, 1),
        row(1, "v", 1, 1),
        row(2, "v", 2, 1),
    ]);
}

#[tokio::test]
async fn test_upgraded_table_gets_row_ids_with_its_first_v3_snapshot() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    t.append(&[(1, "a"), (2, "b")]).await;
    t.append(&[(3, "c")]).await;
    t.upgrade(FormatVersion::V3).await;
    let without_lineage = |id, value: &str| (id, value.to_string(), None, None);
    assert_eq!(t.rows().await, vec![
        without_lineage(1, "a"),
        without_lineage(2, "b"),
        without_lineage(3, "c"),
    ]);

    t.append(&[(4, "d")]).await;
    let rows = t.rows().await;
    let sequence_numbers: Vec<_> = rows.iter().map(|r| r.3.unwrap()).collect();
    assert_eq!(sequence_numbers, vec![1, 1, 2, 3]);
    let mut row_ids: Vec<_> = rows.iter().map(|r| r.2.unwrap()).collect();
    row_ids.sort();
    assert_eq!(row_ids, vec![0, 1, 2, 3]);
    assert_eq!(t.table.metadata().next_row_id(), 4);

    // Rewriting rows that had no lineage yet must not store nulls as if they were ids.
    let result = CowRewriteBuilder::new(&t.table)
        .with_rewriter(Arc::new(ChangeEvenIds))
        .rewrite()
        .await
        .unwrap();
    replace(&mut t, result.removed_data_files, result.added_data_files).await;
    let after = t.rows().await;
    assert_eq!(
        after.iter().map(|r| r.2).collect::<Vec<_>>(),
        rows.iter().map(|r| r.2).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn test_lineage_columns_have_no_metrics_in_the_manifest() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    t.append(&[(1, "a")]).await;
    let schema = Arc::new(schema_with_row_lineage(t.table.metadata().current_schema()).unwrap());
    let file = t
        .write(schema, None, t.lineage_batches().await)
        .await
        .remove(0);
    for id in [
        RESERVED_FIELD_ID_ROW_ID,
        RESERVED_FIELD_ID_LAST_UPDATED_SEQUENCE_NUMBER,
    ] {
        assert!(!file.lower_bounds().contains_key(&id));
        assert!(!file.upper_bounds().contains_key(&id));
        assert!(!file.value_counts().contains_key(&id));
        assert!(!file.null_value_counts().contains_key(&id));
    }
    assert!(file.lower_bounds().contains_key(&1));
}

#[test]
fn test_schema_with_row_lineage_refuses_a_name_in_use() {
    for name in [
        RESERVED_COL_NAME_ROW_ID,
        RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER,
    ] {
        let schema = Schema::builder()
            .with_fields([
                NestedField::optional(1, name, Type::Primitive(PrimitiveType::Long)).into(),
            ])
            .build()
            .unwrap();
        let err = schema_with_row_lineage(&schema).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
    }
}

#[tokio::test]
async fn test_append_requires_the_given_snapshot() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let schema = t.table.metadata().current_schema().clone();
    let files = t.write(schema, None, vec![t.batch(&[(1, "a")])]).await;
    let append = |t: &LocalTable, files: &[DataFile]| {
        let tx = Transaction::new(&t.table);
        tx.fast_append()
            .add_data_files(files.to_vec())
            .require_snapshot(t.table.metadata().current_snapshot_id())
            .apply(tx)
            .unwrap()
    };

    let stale = append(&t, &files);
    t.append(&[(2, "b")]).await;
    let err = stale.commit(t.catalog.as_ref()).await.unwrap_err();
    assert_eq!(
        err.kind(),
        ErrorKind::Commit(CommitErrorKind::StaleSnapshot)
    );
    assert!(!err.retryable());

    t.table = append(&t, &files).commit(t.catalog.as_ref()).await.unwrap();
    assert_eq!(t.ids().await, vec![1, 2]);
}

#[tokio::test]
async fn test_upgraded_table_reserves_row_ids_for_entries_deleted_before_the_upgrade() {
    for first_v3_commit_deletes in [false, true] {
        check_row_ids_after_upgrade(first_v3_commit_deletes).await;
    }
}

async fn check_row_ids_after_upgrade(first_v3_commit_deletes: bool) {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    let schema = t.table.metadata().current_schema().clone();
    let mut files = Vec::new();
    for rows in [&[(1, "a"), (2, "b")][..], &[(3, "c")], &[
        (4, "d"),
        (5, "e"),
    ]] {
        files.extend(t.write(schema.clone(), None, vec![t.batch(rows)]).await);
    }
    replace(&mut t, vec![], files.clone()).await;
    let first = files.remove(0);
    if first_v3_commit_deletes {
        t.upgrade(FormatVersion::V3).await;
        replace(&mut t, vec![first], vec![]).await;
        assert_eq!(t.rows().await, vec![
            row(3, "c", 0, 1),
            row(4, "d", 1, 1),
            row(5, "e", 2, 1)
        ]);
    } else {
        replace(&mut t, vec![first], vec![]).await;
        t.upgrade(FormatVersion::V3).await;
    }
    t.append(&[(6, "f"), (7, "g")]).await;

    let metadata = t.table.metadata();
    let snapshot = metadata.current_snapshot().unwrap();
    let list = t.table.manifest_list_reader(snapshot).load().await.unwrap();
    let mut ranges: Vec<(u64, u64)> = list
        .entries()
        .iter()
        .map(|m| {
            let start = m.first_row_id.unwrap();
            let deleted = m.deleted_rows_count.filter(|_| !first_v3_commit_deletes);
            let rows = [m.added_rows_count, m.existing_rows_count, deleted];
            (start, start + rows.iter().flatten().sum::<u64>())
        })
        .collect();
    ranges.sort();
    assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0), "{ranges:?}");
    assert!(ranges.last().unwrap().1 <= metadata.next_row_id());

    let mut row_ids: Vec<_> = t.rows().await.iter().map(|r| r.2.unwrap()).collect();
    assert_eq!(row_ids.len(), 5);
    row_ids.sort();
    row_ids.dedup();
    assert_eq!(row_ids.len(), 5);
}

#[tokio::test]
async fn test_retry_after_another_first_v3_commit_uses_its_row_ids() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let schema = t.table.metadata().current_schema().clone();
    let mut files = Vec::new();
    for rows in [&[(3, "c")][..], &[(4, "d"), (5, "e")]] {
        files.extend(t.write(schema.clone(), None, vec![t.batch(rows)]).await);
    }
    replace(&mut t, vec![], files.clone()).await;
    t.upgrade(FormatVersion::V3).await;

    let new = t.write(schema, None, vec![t.batch(&[(6, "f")])]).await;
    let tx = Transaction::new(&t.table);
    let tx = tx.fast_append().add_data_files(new).apply(tx).unwrap();
    let tx = tx
        .overwrite()
        .delete_data_files([files.remove(0)])
        .apply(tx)
        .unwrap();
    // Without the first file, the carried-forward rows get lower row IDs.
    let catalog = t.racing_rest_catalog(|mut t| async move {
        replace(&mut t, vec![a], vec![]).await;
        assert_eq!(t.rows().await, vec![
            row(3, "c", 0, 2),
            row(4, "d", 1, 2),
            row(5, "e", 2, 2),
        ]);
    });
    t.table = tx.commit(&catalog).await.unwrap();
    let rows = t.rows().await;
    assert_eq!(rows[..2], [row(4, "d", 1, 2), row(5, "e", 2, 2)]);
    assert_eq!(rows[2].0, 6);
    assert!(rows[2].2 > Some(2));
}

#[tokio::test]
async fn test_commit_that_races_an_upgrade_gets_row_ids() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    let schema = t.table.metadata().current_schema().clone();
    let new = t.write(schema, None, vec![t.batch(&[(1, "a")])]).await;
    let tx = Transaction::new(&t.table);
    let tx = tx.fast_append().add_data_files(new).apply(tx).unwrap();
    let catalog = t.racing_rest_catalog(|mut t| async move { t.upgrade(FormatVersion::V3).await });
    t.table = tx.commit(&catalog).await.unwrap();
    assert_eq!(t.rows().await, vec![(1, "a".to_string(), Some(0), Some(1))]);
}

/// The current snapshot's manifests, whose first row IDs must follow from their order.
async fn checked_manifests(t: &LocalTable) -> Vec<ManifestFile> {
    let snapshot = t.table.metadata().current_snapshot().unwrap();
    let list = t.table.manifest_list_reader(snapshot).load().await.unwrap();
    if let Some((mut next, _)) = snapshot.row_range() {
        for manifest in list.entries() {
            if manifest.content == ManifestContentType::Deletes {
                assert_eq!(manifest.first_row_id, None);
            } else if manifest.first_row_id >= Some(next) {
                assert_eq!(manifest.first_row_id, Some(next));
                next += manifest.added_rows_count.unwrap() + manifest.existing_rows_count.unwrap();
            }
        }
        assert_eq!(next, t.table.metadata().next_row_id());
    }
    list.entries().to_vec()
}

#[tokio::test]
async fn test_new_manifests_are_listed_first() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Commit {
        Append,
        Overwrite,
        Rewrite,
        RowDelta,
    }
    for upgrade in [false, true] {
        for commit in [
            Commit::Append,
            Commit::Overwrite,
            Commit::Rewrite,
            Commit::RowDelta,
        ] {
            let context = format!("{commit:?}, upgrade: {upgrade}");
            let mut t = LocalTable::new(FormatVersion::V2).await;
            let old = t.append(&[(1, "a"), (2, "b")]).await;
            let kept = t.append(&[(3, "c"), (4, "d"), (5, "e")]).await;
            if commit != Commit::Append {
                let delete = t.equality_deletes(None, &[4]).await;
                t.commit_deletes(vec![delete]).await;
            }
            if upgrade {
                t.upgrade(FormatVersion::V3).await;
            }
            let before = checked_manifests(&t).await;

            let schema = t.table.metadata().current_schema().clone();
            let new = [(1, "a"), (2, "b")];
            let new = t.write(schema, None, vec![t.batch(&new)]).await;
            let new_path = new[0].file_path().to_string();
            let tx = Transaction::new(&t.table);
            let tx = match commit {
                Commit::Append => tx.fast_append().add_data_files(new).apply(tx),
                Commit::Overwrite => {
                    let action = tx.overwrite().delete_data_files([old]);
                    action.add_data_files(new).apply(tx)
                }
                Commit::Rewrite => {
                    let action = tx.rewrite_files().delete_data_files([old]);
                    action.add_data_files(new).apply(tx)
                }
                Commit::RowDelta => {
                    let action = tx.row_delta().add_data_files(new);
                    if upgrade {
                        let mut writer = DeletionVectorWriter::new(&t.table);
                        writer.delete(kept.file_path(), [0]);
                        let vectors = writer.close().await.unwrap();
                        action.add_deletion_vectors(vectors).apply(tx)
                    } else {
                        let delete = t.equality_deletes(None, &[3]).await;
                        action.add_unchecked_delete_files([delete]).apply(tx)
                    }
                }
            };
            t.table = tx.unwrap().commit(t.catalog.as_ref()).await.unwrap();

            let manifests = checked_manifests(&t).await;
            let own = t.table.metadata().current_snapshot_id().unwrap();
            let is_added = |m: &ManifestFile| m.added_snapshot_id == own && m.has_added_files();
            let added = manifests.iter().take_while(|m| is_added(m)).count();
            assert_eq!(
                added,
                1 + usize::from(commit == Commit::RowDelta),
                "{context}"
            );
            assert!(!manifests[added..].iter().any(is_added), "{context}");
            let unchanged = |m: &&ManifestFile| m.added_snapshot_id != own;
            let paths = manifests.iter().filter(unchanged).map(|m| &m.manifest_path);
            let earlier = before.iter().map(|m| &m.manifest_path);
            let earlier =
                earlier.filter(|path| manifests.iter().any(|m| m.manifest_path == **path));
            assert!(paths.eq(earlier), "{context}");

            let live = t.live(ManifestContentType::Data).await;
            assert_eq!(live[0].file_path(), new_path, "{context}");
            if upgrade && commit == Commit::Append {
                let rows = t.rows().await;
                let row_id =
                    |id, row_id| rows.iter().any(|row| (row.0, row.2) == (id, Some(row_id)));
                // The new file's rows come first, then those of the last commit before the upgrade.
                assert!(
                    [(1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (1, 5), (2, 6)]
                        .iter()
                        .all(|(id, expected)| row_id(*id, *expected))
                );
                assert_eq!(rows.len(), 7);
            }
        }
    }
}
