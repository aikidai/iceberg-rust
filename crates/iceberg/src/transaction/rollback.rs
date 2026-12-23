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

use async_trait::async_trait;

use crate::error::invalid_data;
use crate::spec::{MAIN_BRANCH, SnapshotReference, SnapshotRetention, TableMetadataRef};
use crate::table::Table;
use crate::transaction::action::{ActionCommit, StatelessAction};
use crate::transaction::snapshot::conflicts::conflict;
use crate::transaction::snapshot::validate_required_snapshot;
use crate::util::snapshot::ancestors_of;
use crate::{Result, TableRequirement, TableUpdate};

/// A transaction action that makes an ancestor of the current snapshot the current one again.
///
/// The snapshots after it stay in the table until they expire, but no branch contains them. The
/// schema, the partition spec and all other metadata stay as they are.
#[derive(Clone)]
pub struct RollbackAction {
    snapshot_id: i64,
    loaded: TableMetadataRef,
}

impl RollbackAction {
    pub(crate) fn new(table: &Table, snapshot_id: i64) -> Self {
        Self {
            snapshot_id,
            loaded: table.metadata_ref(),
        }
    }

    fn is_ancestor_in(&self, metadata: &TableMetadataRef) -> bool {
        metadata.current_snapshot_id().is_some_and(|current| {
            ancestors_of(metadata, current)
                .any(|snapshot| snapshot.snapshot_id() == self.snapshot_id)
        })
    }
}

#[async_trait]
impl StatelessAction for RollbackAction {
    async fn commit(&self, table: &Table) -> Result<ActionCommit> {
        let current = self.loaded.current_snapshot_id();
        validate_required_snapshot(table, Some(current))?;
        let id = self.snapshot_id;
        if !self.is_ancestor_in(&self.loaded) {
            return Err(invalid_data!(
                "Cannot roll back to snapshot {id}: it is not an ancestor of the current snapshot"
            ));
        }
        if !self.is_ancestor_in(&table.metadata_ref()) {
            return Err(conflict(format!(
                "Cannot roll back to snapshot {id}: another commit has expired it"
            )));
        }

        let retention = match table.metadata().refs.get(MAIN_BRANCH) {
            Some(main) if main.is_branch() => main.retention.clone(),
            _ => SnapshotRetention::branch(None, None, None),
        };
        let update = TableUpdate::SetSnapshotRef {
            ref_name: MAIN_BRANCH.to_string(),
            reference: SnapshotReference::new(id, retention),
        };
        let requirement = TableRequirement::RefSnapshotIdMatch {
            r#ref: MAIN_BRANCH.to_string(),
            snapshot_id: current,
        };
        Ok(ActionCommit::new(vec![update], vec![requirement]))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use arrow_array::{BooleanArray, Int64Array};
    use futures::TryStreamExt;

    use super::*;
    use crate::spec::{FormatVersion, PrimitiveType, Type};
    use crate::test_utils::lakehouse::{LineageRow, LocalTable};
    use crate::transaction::{AddColumn, ApplyTransactionAction, Transaction};
    use crate::writer::base_writer::deletion_vector_writer::DeletionVectorWriter;
    use crate::{CommitErrorKind, ErrorKind};

    const VERSIONS: [FormatVersion; 3] = [FormatVersion::V1, FormatVersion::V2, FormatVersion::V3];

    fn plan(table: &Table, snapshot_id: i64) -> Transaction {
        let tx = Transaction::new(table);
        tx.rollback_to_snapshot(snapshot_id).apply(tx).unwrap()
    }

    async fn commit(t: &mut LocalTable, tx: Transaction) -> Result<()> {
        t.table = tx.commit(t.catalog.as_ref()).await?;
        Ok(())
    }

    async fn roll_back(t: &mut LocalTable, snapshot_id: i64) -> Result<()> {
        let tx = plan(&t.table, snapshot_id);
        commit(t, tx).await
    }

    fn current(t: &LocalTable) -> i64 {
        t.table.metadata().current_snapshot_id().unwrap()
    }

    fn log(t: &LocalTable) -> Vec<i64> {
        let entries = t.table.metadata().history().iter();
        entries.map(|entry| entry.snapshot_id).collect()
    }

    fn assert_kind(result: Result<()>, kind: ErrorKind) {
        let error = result.unwrap_err();
        assert_eq!((error.kind(), error.retryable()), (kind, false), "{error}");
    }

    /// A table that has ids 1, 2 and 3 from one snapshot each, and the snapshots.
    async fn three_appends(format_version: FormatVersion) -> (LocalTable, [i64; 3]) {
        let mut t = LocalTable::new(format_version).await;
        let mut snapshots = [0; 3];
        for (id, snapshot) in (1..).zip(&mut snapshots) {
            t.append(&[(id, "v")]).await;
            *snapshot = current(&t);
        }
        (t, snapshots)
    }

    #[tokio::test]
    async fn test_rollback_changes_only_the_current_snapshot_and_its_log() {
        for format_version in VERSIONS {
            let (mut t, [first, _, third]) = three_appends(format_version).await;
            let retention = SnapshotRetention::branch(Some(9), Some(3_456_000_000), None);
            let main = SnapshotReference::new(third, retention.clone());
            t.update(vec![TableUpdate::SetSnapshotRef {
                ref_name: MAIN_BRANCH.to_string(),
                reference: main,
            }])
            .await;
            let before = t.table.metadata().clone();
            let mut expected_log = log(&t);

            roll_back(&mut t, first).await.unwrap();

            let mut after = t.table.metadata().clone();
            assert_eq!(t.ids().await, vec![1]);
            assert_eq!(current(&t), first);
            assert_eq!(after.refs[MAIN_BRANCH].snapshot_id, first);
            assert_eq!(after.refs[MAIN_BRANCH].retention, retention);
            expected_log.push(first);
            assert_eq!(log(&t), expected_log);
            let entry = after.history().last().unwrap();
            assert_eq!(entry.timestamp_ms, after.last_updated_ms());
            assert!(entry.timestamp_ms >= before.last_updated_ms());

            after.refs = before.refs.clone();
            after.current_snapshot_id = before.current_snapshot_id;
            after.snapshot_log = before.snapshot_log.clone();
            after.last_updated_ms = before.last_updated_ms;
            after.metadata_log = before.metadata_log.clone();
            assert_eq!(after, before);

            t.reload().await;
            assert_eq!(log(&t), expected_log);
        }
    }

    #[tokio::test]
    async fn test_rollback_refuses_snapshots_that_are_not_ancestors() {
        let (mut t, [first, second, third]) = three_appends(FormatVersion::V3).await;
        roll_back(&mut t, second).await.unwrap();
        t.set_ref("other", third, false).await;
        t.append(&[(4, "v")]).await;
        let location = t.table.metadata_location().map(str::to_string);

        for wrong in [third, 12345] {
            assert_kind(roll_back(&mut t, wrong).await, ErrorKind::DataInvalid);
        }
        t.reload().await;
        assert_eq!(t.table.metadata_location(), location.as_deref());
        roll_back(&mut t, first).await.unwrap();
        assert_eq!(t.ids().await, vec![1]);

        let mut empty = LocalTable::new(FormatVersion::V3).await;
        assert_kind(roll_back(&mut empty, first).await, ErrorKind::DataInvalid);
    }

    #[tokio::test]
    async fn test_rollback_to_the_current_snapshot_changes_no_history() {
        let (mut t, [.., third]) = three_appends(FormatVersion::V3).await;
        let before = log(&t);
        roll_back(&mut t, third).await.unwrap();
        assert_eq!((current(&t), log(&t)), (third, before));
    }

    #[tokio::test]
    async fn test_rollback_fails_after_a_concurrent_commit() {
        let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
        let append = |mut t: LocalTable| async move {
            t.append(&[(4, "v")]).await;
        };
        for rest in [false, true] {
            let (mut t, [first, ..]) = three_appends(FormatVersion::V3).await;
            let catalog = match rest {
                true => t.racing_rest_catalog(append),
                false => t.racing_catalog(append),
            };
            let result = plan(&t.table, first).commit(&catalog).await;
            assert_kind(result.map(|_| ()), stale);
            let old = t.table.clone();
            t.reload().await;
            assert_eq!(t.ids().await, vec![1, 2, 3, 4]);

            let result = plan(&old, first).commit(t.catalog.as_ref()).await;
            assert_kind(result.map(|_| ()), stale);
        }
    }

    #[tokio::test]
    async fn test_rollback_to_a_concurrently_expired_snapshot_is_a_conflict() {
        let (mut t, [first, ..]) = three_appends(FormatVersion::V2).await;
        let old = t.table.clone();
        let tx = Transaction::new(&t.table);
        let action = tx.expire_snapshots().expire_snapshot_ids([first]);
        commit(&mut t, action.apply(tx).unwrap()).await.unwrap();

        let result = commit(&mut t, plan(&old, first)).await;
        assert_kind(result, ErrorKind::Commit(CommitErrorKind::Conflict));
        let result = roll_back(&mut t, first).await;
        assert_kind(result, ErrorKind::DataInvalid);
        assert_eq!(t.ids().await, vec![1, 2, 3]);
    }

    #[tokio::test]
    async fn test_row_ids_of_rolled_back_rows_are_not_used_again() {
        let (mut t, [first, ..]) = three_appends(FormatVersion::V3).await;
        let row_ids = |rows: &[LineageRow]| {
            let ids = rows.iter().map(|row| row.2.unwrap());
            ids.collect::<BTreeSet<_>>()
        };
        let before = t.rows().await;
        let next = t.table.metadata().next_row_id();
        roll_back(&mut t, first).await.unwrap();
        assert_eq!(t.table.metadata().next_row_id(), next);
        assert_eq!(t.rows().await, before[..1]);

        t.append(&[(4, "v")]).await;
        let snapshot = t.table.metadata().current_snapshot().unwrap().clone();
        assert_eq!(snapshot.parent_snapshot_id(), Some(first));
        assert_eq!(snapshot.sequence_number(), 4);
        assert_eq!(snapshot.first_row_id(), Some(next));
        let after = t.rows().await;
        assert_eq!(after[0], before[0]);
        assert!(row_ids(&after[1..]).is_disjoint(&row_ids(&before)));
    }

    #[tokio::test]
    async fn test_rollback_to_before_an_upgrade_and_back_to_row_ids() {
        let (mut t, [first, ..]) = three_appends(FormatVersion::V2).await;
        t.upgrade(FormatVersion::V3).await;
        t.append(&[(4, "v")]).await;
        let abandoned: BTreeSet<_> = t.rows().await.iter().map(|row| row.2).collect();
        let next = t.table.metadata().next_row_id();

        roll_back(&mut t, first).await.unwrap();
        assert_eq!(t.table.metadata().format_version(), FormatVersion::V3);
        assert_eq!(t.table.metadata().next_row_id(), next);
        assert!(t.rows().await.iter().all(|row| row.2.is_none()));

        t.append(&[(5, "v")]).await;
        let row_ids: BTreeSet<_> = t.rows().await.iter().map(|row| row.2).collect();
        assert_eq!(row_ids.len(), 2);
        assert!(!row_ids.contains(&None));
        assert!(row_ids.is_disjoint(&abandoned));
    }

    #[tokio::test]
    async fn test_rollback_and_append_in_one_transaction() {
        for format_version in VERSIONS {
            let (mut t, [first, second, third]) = three_appends(format_version).await;
            let schema = t.table.metadata().current_schema().clone();
            let new = t.write(schema, None, vec![t.batch(&[(4, "v")])]).await;
            let tx = plan(&t.table, first);
            let tx = tx.fast_append().add_data_files(new).apply(tx).unwrap();
            commit(&mut t, tx).await.unwrap();
            assert_eq!(t.ids().await, vec![1, 4]);
            assert_eq!(log(&t), [first, second, third, first, current(&t)]);
            let snapshot = t.table.metadata().current_snapshot().unwrap();
            assert_eq!(snapshot.parent_snapshot_id(), Some(first));
        }
    }

    #[tokio::test]
    async fn test_actions_that_remove_rows_cannot_follow_a_rollback() {
        let mut t = LocalTable::new(FormatVersion::V3).await;
        let old = t.append(&[(1, "v")]).await;
        let first = current(&t);
        t.append(&[(2, "v")]).await;
        let schema = t.table.metadata().current_schema().clone();
        let new = t.write(schema, None, vec![t.batch(&[(1, "v")])]).await;
        let mut vectors = DeletionVectorWriter::new(&t.table);
        vectors.delete(old.file_path(), [0]);
        let vectors = vectors.close().await.unwrap();

        let start = || plan(&t.table, first);
        let (overwrite, rewrite, delta) = (start(), start(), start());
        let overwritten = overwrite.overwrite().delete_data_files([old.clone()]);
        let rewritten = rewrite.rewrite_files().delete_data_files([old]);
        let deleted = delta.row_delta().add_deletion_vectors(vectors);
        for tx in [
            overwritten.apply(overwrite).unwrap(),
            rewritten.add_data_files(new).apply(rewrite).unwrap(),
            deleted.apply(delta).unwrap(),
        ] {
            let result = commit(&mut t, tx).await;
            assert_kind(result, ErrorKind::Commit(CommitErrorKind::Conflict));
        }
        t.reload().await;
        assert_eq!(t.ids().await, vec![1, 2]);
    }

    #[tokio::test]
    async fn test_rollback_after_an_append_in_the_same_transaction_is_refused() {
        let (mut t, [first, ..]) = three_appends(FormatVersion::V3).await;
        let tx = Transaction::new(&t.table);
        let action = tx.rollback_to_snapshot(first);
        let tx = tx
            .fast_append()
            .set_snapshot_properties([("k".into(), "v".into())].into())
            .apply(tx)
            .unwrap();
        let result = commit(&mut t, action.apply(tx).unwrap()).await;
        assert_kind(result, ErrorKind::Commit(CommitErrorKind::StaleSnapshot));
    }

    #[tokio::test]
    async fn test_expiry_after_a_rollback_removes_the_rolled_back_snapshots() {
        for format_version in VERSIONS {
            let mut t = LocalTable::new(format_version).await;
            let kept = t.append(&[(1, "v")]).await;
            let first = current(&t);
            let undone = t.append(&[(2, "v")]).await;
            roll_back(&mut t, first).await.unwrap();

            let action = Transaction::new(&t.table).expire_snapshots();
            let action = action.expire_older_than_ms(i64::MAX);
            let expired = action.commit_and_list_files(&t.table, t.catalog.as_ref());
            let files = expired.await.unwrap().into_unreferenced_files().unwrap();
            assert!(files.iter().any(|path| path == undone.file_path()));
            assert!(files.iter().all(|path| path != kept.file_path()));
            for path in files {
                t.table.file_io().delete(path).await.unwrap();
            }
            t.reload().await;
            assert_eq!(t.table.metadata().snapshots().len(), 1);
            assert_eq!(log(&t), [first]);
            assert_eq!(t.ids().await, vec![1]);
        }
    }

    #[tokio::test]
    async fn test_history_shows_which_snapshots_were_rolled_back() {
        let (mut t, [first, second, third]) = three_appends(FormatVersion::V2).await;
        roll_back(&mut t, second).await.unwrap();
        let history = t.table.inspect().history().scan().await.unwrap();
        let batches: Vec<_> = history.try_collect().await.unwrap();
        let columns = batches[0].columns();
        let ids = Int64Array::from(vec![first, second, third, second]);
        assert_eq!(columns[1].as_ref(), &ids);
        let ancestors = BooleanArray::from(vec![true, true, false, true]);
        assert_eq!(columns[3].as_ref(), &ancestors);
    }

    #[tokio::test]
    async fn test_rollback_keeps_the_schema() {
        let (mut t, [first, ..]) = three_appends(FormatVersion::V2).await;
        let tx = Transaction::new(&t.table);
        let column = AddColumn::optional("new", Type::Primitive(PrimitiveType::Int));
        let tx = tx.update_schema().add_column(column).apply(tx).unwrap();
        commit(&mut t, tx).await.unwrap();
        roll_back(&mut t, first).await.unwrap();
        assert!(
            t.table
                .metadata()
                .current_schema()
                .field_by_name("new")
                .is_some()
        );
        assert_eq!(t.ids().await, vec![1]);
    }
}
