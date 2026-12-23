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

use crate::spec::{FormatVersion, Literal, Struct, Transform};
use crate::table::Table;
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::{ApplyTransactionAction, Transaction, UpdatePartitionSpecAction};
use crate::{Catalog, CommitErrorKind, ErrorKind, Result};

type Update = fn(UpdatePartitionSpecAction) -> UpdatePartitionSpecAction;

async fn update(t: &mut LocalTable, build: Update) -> Result<()> {
    let tx = Transaction::new(&t.table);
    let tx = build(tx.update_partition_spec()).apply(tx).unwrap();
    t.table = tx.commit(t.catalog.as_ref()).await?;
    Ok(())
}

/// The default spec as `(field ID, name, transform)`.
fn spec(table: &Table) -> Vec<(i32, String, Transform)> {
    let spec = table.metadata().default_partition_spec();
    let fields = spec.fields().iter();
    fields
        .map(|field| (field.field_id, field.name.clone(), field.transform))
        .collect()
}

fn field(id: i32, name: &str, transform: Transform) -> (i32, String, Transform) {
    (id, name.to_string(), transform)
}

#[tokio::test]
async fn test_fields_are_added_removed_and_renamed() {
    for format_version in [FormatVersion::V2, FormatVersion::V3] {
        let mut t = LocalTable::new(format_version).await;
        t.append(&[(1, "a")]).await;
        update(&mut t, |a| {
            a.add_field("p", "id", Transform::Identity).add_field(
                "value_prefix",
                "value",
                Transform::Truncate(1),
            )
        })
        .await
        .unwrap();
        assert_eq!(spec(&t.table), vec![
            field(1000, "p", Transform::Identity),
            field(1001, "value_prefix", Transform::Truncate(1)),
        ]);

        update(&mut t, |a| {
            a.remove_field("p")
                .rename_field("value_prefix", "initial")
                .add_field("p", "id", Transform::Bucket(4))
        })
        .await
        .unwrap();
        assert_eq!(spec(&t.table), vec![
            field(1001, "initial", Transform::Truncate(1)),
            field(1002, "p", Transform::Bucket(4)),
        ]);
        assert_eq!(t.table.metadata().last_partition_id(), 1002);
        assert_eq!(t.ids().await, vec![1]);
    }
}

#[tokio::test]
async fn test_equal_fields_and_specs_reuse_their_ids() {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    let unpartitioned = t.table.metadata().default_partition_spec_id();
    let by_id: Update = |a| a.add_field("id", "id", Transform::Identity);
    update(&mut t, by_id).await.unwrap();
    let partitioned = t.table.metadata().default_partition_spec_id();

    update(&mut t, |a| a.remove_field("id")).await.unwrap();
    assert_eq!(
        t.table.metadata().default_partition_spec_id(),
        unpartitioned
    );
    update(&mut t, by_id).await.unwrap();
    assert_eq!(t.table.metadata().default_partition_spec_id(), partitioned);

    update(&mut t, |a| {
        a.remove_field("id")
            .add_field("bucket", "id", Transform::Bucket(4))
            .add_field("renamed", "id", Transform::Identity)
    })
    .await
    .unwrap();
    assert_eq!(spec(&t.table), vec![
        field(1001, "bucket", Transform::Bucket(4)),
        field(1000, "renamed", Transform::Identity),
    ]);
}

#[tokio::test]
async fn test_format_version_1_keeps_removed_fields_as_void() {
    let mut t = LocalTable::new(FormatVersion::V1).await;
    update(&mut t, |a| {
        a.add_field("p", "id", Transform::Identity)
            .add_field("value", "value", Transform::Identity)
    })
    .await
    .unwrap();
    update(&mut t, |a| a.remove_field("p")).await.unwrap();
    assert_eq!(spec(&t.table), vec![
        field(1000, "p", Transform::Void),
        field(1001, "value", Transform::Identity),
    ]);
    update(&mut t, |a| a.add_field("p", "id", Transform::Bucket(4)))
        .await
        .unwrap();
    assert_eq!(spec(&t.table), vec![
        field(1000, "p_1000", Transform::Void),
        field(1001, "value", Transform::Identity),
        field(1002, "p", Transform::Bucket(4)),
    ]);
    assert!(update(&mut t, |a| a.remove_field("p_1000")).await.is_err());

    // The identity field has an equivalent, but the current spec keeps its ID as void.
    update(&mut t, |a| a.add_field("q", "id", Transform::Identity))
        .await
        .unwrap();
    assert_eq!(spec(&t.table)[3], field(1003, "q", Transform::Identity));

    // Manifests of a spec with several void fields of one column can be read.
    update(&mut t, |a| a.remove_field("p").remove_field("q"))
        .await
        .unwrap();
    let value = Some(Literal::string("a"));
    let partition = Struct::from_iter([None, value, None, None]);
    t.append_in(Some(partition), &[(1, "a")]).await;
    assert_eq!(t.ids().await, vec![1]);
}

#[tokio::test]
async fn test_update_without_effect_keeps_the_spec() {
    let mut t = LocalTable::with_spec(FormatVersion::V3, Some(LocalTable::by_id())).await;
    let before = t.table.metadata().clone();
    let updates: [Update; 3] = [
        |a| a,
        |a| {
            a.remove_field("id")
                .add_field("id", "id", Transform::Identity)
        },
        |a| a.rename_field("id", "x").rename_field("x", "id"),
    ];
    for build in updates {
        update(&mut t, build).await.unwrap();
        let after = t.table.metadata();
        assert_eq!(
            after.default_partition_spec(),
            before.default_partition_spec()
        );
        assert_eq!(after.partition_specs_iter().len(), 1);
        assert_eq!(after.last_partition_id(), before.last_partition_id());
    }
}

#[tokio::test]
async fn test_invalid_updates_are_refused() {
    let mut t = LocalTable::with_spec(FormatVersion::V3, Some(LocalTable::by_id())).await;
    let updates: [Update; 9] = [
        |a| a.add_field("again", "id", Transform::Identity),
        |a| a.add_field("id", "value", Transform::Identity),
        |a| a.add_field("missing", "missing", Transform::Identity),
        |a| a.add_field("year", "value", Transform::Year),
        |a| a.add_field("void", "value", Transform::Void),
        // The name of a column can only be used for its identity transform.
        |a| a.add_field("value", "value", Transform::Truncate(2)),
        |a| a.remove_field("missing"),
        |a| a.rename_field("missing", "x"),
        |a| {
            a.add_field("b", "value", Transform::Identity)
                .rename_field("b", "id")
        },
    ];
    for (i, build) in updates.into_iter().enumerate() {
        let err = update(&mut t, build).await.err();
        let err = err.unwrap_or_else(|| panic!("update {i} was accepted"));
        assert_eq!(err.kind(), ErrorKind::DataInvalid, "{i}: {err}");
    }
    let current = t.catalog.load_table(t.table.identifier()).await.unwrap();
    assert_eq!(current.metadata(), t.table.metadata());
}

#[tokio::test]
async fn test_concurrent_updates_are_both_applied() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let tx = Transaction::new(&t.table);
    let stale = tx
        .update_partition_spec()
        .add_field("bucket", "id", Transform::Bucket(4))
        .apply(tx)
        .unwrap();
    update(&mut t, |a| a.add_field("id", "id", Transform::Identity))
        .await
        .unwrap();
    t.append_in(Some([Some(Literal::int(1))].into_iter().collect()), &[(
        1, "a",
    )])
    .await;
    t.table = stale.commit(t.catalog.as_ref()).await.unwrap();
    assert_eq!(spec(&t.table), vec![
        field(1000, "id", Transform::Identity),
        field(1001, "bucket", Transform::Bucket(4)),
    ]);
    assert_eq!(t.ids().await, vec![1]);
}

#[tokio::test]
async fn test_update_requires_the_given_snapshot() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let tx = Transaction::new(&t.table);
    let stale = tx
        .update_partition_spec()
        .add_field("id", "id", Transform::Identity)
        .require_snapshot(None)
        .apply(tx)
        .unwrap();
    t.append(&[(1, "a")]).await;
    let err = stale.commit(t.catalog.as_ref()).await.err().unwrap();
    assert_eq!(
        err.kind(),
        ErrorKind::Commit(CommitErrorKind::StaleSnapshot)
    );
    assert!(!err.retryable());
}
