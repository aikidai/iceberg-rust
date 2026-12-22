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

use std::collections::BTreeSet;
use std::path::Path;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use futures::TryStreamExt;

use crate::arrow::ArrowReaderOptions;
use crate::spec::{
    FormatVersion, ManifestContentType, SnapshotReference, SnapshotRetention, StatisticsFile,
};
use crate::table::Table;
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::{
    ApplyTransactionAction, ExpireSnapshotsAction, ExpiredSnapshots, Transaction,
};
use crate::{Catalog, Result, TableUpdate};

fn current_snapshot(t: &LocalTable) -> i64 {
    t.table.metadata().current_snapshot_id().unwrap()
}

async fn expire(t: &LocalTable, ids: &[i64]) -> Result<ExpiredSnapshots> {
    let tx = Transaction::new(&t.table);
    let action = tx.expire_snapshots().expire_older_than_ms(0);
    let action = action.expire_snapshot_ids(ids.iter().copied());
    action
        .commit_and_list_files(&t.table, t.catalog.as_ref())
        .await
}

async fn expire_all_but_current(t: &LocalTable) -> Result<ExpiredSnapshots> {
    let current = t.table.metadata().current_snapshot_id();
    let ids = t.table.metadata().snapshots().map(|s| s.snapshot_id());
    let ids: Vec<i64> = ids.filter(|id| Some(*id) != current).collect();
    expire(t, &ids).await
}

/// The table's files other than table metadata files.
fn files_on_disk(t: &LocalTable) -> BTreeSet<String> {
    fn visit(dir: &Path, files: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, files);
            } else if !path.to_string_lossy().ends_with(".metadata.json") {
                files.insert(format!("file://{}", path.display()).replace('\\', "/"));
            }
        }
    }
    let mut files = BTreeSet::new();
    visit(t._dir.path(), &mut files);
    files
}

/// The files that the snapshots of `table` need, read without the code under test.
pub(super) async fn files_in_use(table: &Table) -> BTreeSet<String> {
    let mut files = BTreeSet::new();
    for snapshot in table.metadata().snapshots() {
        files.insert(snapshot.manifest_list().to_string());
        let list = table.manifest_list_reader(snapshot).load().await.unwrap();
        for file in list.entries() {
            files.insert(file.manifest_path.clone());
            let manifest = table.manifest_reader().read(file).await.unwrap();
            let entries = manifest.entries().iter().filter(|e| e.is_alive());
            files.extend(entries.map(|e| e.file_path().to_string()));
        }
    }
    files
}

/// Checks the listed files, deletes them and returns them.
async fn delete_listed(t: &mut LocalTable, expired: ExpiredSnapshots) -> BTreeSet<String> {
    t.table = expired.table().clone();
    let listed = expired.into_unreferenced_files().unwrap();
    let unique: BTreeSet<String> = listed.iter().cloned().collect();
    assert_eq!(unique.len(), listed.len());
    let in_use = files_in_use(&t.table).await;
    assert!(unique.is_disjoint(&in_use));
    let known = unique.union(&in_use).map(|path| path.replace('\\', "/"));
    assert_eq!(known.collect::<BTreeSet<_>>(), files_on_disk(t));
    for path in &unique {
        t.table.file_io().delete(path).await.unwrap();
    }
    t.table = t.catalog.load_table(t.table.identifier()).await.unwrap();
    t.table.invalidate_object_cache();
    unique
}

/// Four snapshots or more, with files that are shared, replaced and removed.
async fn table_with_history(format_version: FormatVersion) -> (LocalTable, Vec<String>) {
    let mut t = LocalTable::new(format_version).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let b = t.append(&[(3, "c"), (4, "d")]).await;
    let mut removed = vec![a.file_path().to_string()];
    if format_version == FormatVersion::V3 {
        let (a, b) = (a.file_path(), b.file_path());
        t.delete(&[(a, &[0]), (b, &[0])]).await;
        t.delete(&[(b, &[1])]).await;
    } else {
        let only_a = t.position_deletes(None, &[(a.file_path(), 0)]).await;
        let only_b = t.position_deletes(None, &[(b.file_path(), 0)]).await;
        removed.push(only_a.file_path().to_string());
        t.commit_deletes(vec![only_a, only_b]).await;
    }
    let tx = Transaction::new(&t.table);
    let tx = tx.overwrite().delete_data_files([a]).apply(tx).unwrap();
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
    t.append(&[(5, "e")]).await;
    (t, removed)
}

#[tokio::test]
async fn test_only_files_of_expired_snapshots_are_listed() {
    for format_version in [FormatVersion::V2, FormatVersion::V3] {
        let (mut t, removed) = table_with_history(format_version).await;
        let before = t.rows().await;
        let expired = expire_all_but_current(&t).await.unwrap();
        let listed = delete_listed(&mut t, expired).await;
        assert_eq!(t.table.metadata().snapshots().len(), 1);
        assert!(removed.iter().all(|path| listed.contains(path)));
        assert_eq!(t.rows().await, before);
    }
}

#[tokio::test]
async fn test_puffin_file_is_kept_while_one_of_its_vectors_is_live() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a"), (2, "b")]).await;
    let b = t.append(&[(3, "c"), (4, "d")]).await;
    t.delete(&[(a.file_path(), &[0]), (b.file_path(), &[0])])
        .await;
    let shared = t.live(ManifestContentType::Deletes).await[0]
        .file_path()
        .to_string();
    t.delete(&[(a.file_path(), &[1])]).await;
    let expired = expire_all_but_current(&t).await.unwrap();
    assert!(!delete_listed(&mut t, expired).await.contains(&shared));

    t.delete(&[(b.file_path(), &[1])]).await;
    let expired = expire_all_but_current(&t).await.unwrap();
    assert!(delete_listed(&mut t, expired).await.contains(&shared));
}

#[tokio::test]
async fn test_files_of_snapshots_in_between_are_kept() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a")]).await;
    let first = current_snapshot(&t);
    t.append(&[(2, "b")]).await;
    let second = current_snapshot(&t);
    let tx = Transaction::new(&t.table);
    let tx = tx
        .overwrite()
        .delete_data_files([a.clone()])
        .apply(tx)
        .unwrap();
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();

    let expired = expire(&t, &[first]).await.unwrap();
    let listed = delete_listed(&mut t, expired).await;
    assert!(!listed.contains(a.file_path()));
    assert_eq!(listed.len(), 1, "only the manifest list: {listed:?}");

    let expired = expire(&t, &[second]).await.unwrap();
    assert!(delete_listed(&mut t, expired).await.contains(a.file_path()));
}

#[tokio::test]
async fn test_nothing_to_expire_lists_nothing() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    t.append(&[(1, "a")]).await;
    let expired = expire(&t, &[]).await.unwrap();
    assert!(expired.into_unreferenced_files().unwrap().is_empty());
}

#[tokio::test]
async fn test_unreadable_file_refuses_the_expiry() {
    for unreadable_is_expired in [false, true] {
        for list in [false, true] {
            let (t, _) = table_with_history(FormatVersion::V3).await;
            let metadata = t.table.metadata();
            let snapshot = if unreadable_is_expired {
                let id = metadata.history()[2].snapshot_id;
                metadata.snapshot_by_id(id).unwrap()
            } else {
                metadata.current_snapshot().unwrap()
            };
            let path = if list {
                snapshot.manifest_list().to_string()
            } else {
                let list = t.table.manifest_list_reader(snapshot).load().await.unwrap();
                let own = |id| id == snapshot.snapshot_id();
                let own = list.entries().iter().find(|m| own(m.added_snapshot_id));
                own.unwrap().manifest_path.clone()
            };
            t.table.file_io().delete(&path).await.unwrap();
            t.table.invalidate_object_cache();

            assert!(expire_all_but_current(&t).await.is_err());
            let current = t.catalog.load_table(t.table.identifier()).await.unwrap();
            assert_eq!(current.metadata(), t.table.metadata());
        }
    }
}

#[tokio::test]
async fn test_statistics_files_of_expired_snapshots_are_listed() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let mut paths = Vec::new();
    for id in 1..3 {
        t.append(&[(id, "v")]).await;
        let path = format!("{}/metadata/{id}.stats", t.table.metadata().location());
        let output = t.table.file_io().new_output(&path).unwrap();
        output.write("stats".into()).await.unwrap();
        let tx = Transaction::new(&t.table);
        let tx = tx
            .update_statistics()
            .set_statistics(StatisticsFile {
                snapshot_id: current_snapshot(&t),
                statistics_path: path.clone(),
                file_size_in_bytes: 5,
                file_footer_size_in_bytes: 1,
                key_metadata: None,
                blob_metadata: vec![],
            })
            .apply(tx)
            .unwrap();
        t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
        paths.push(path);
    }
    let expired = expire_all_but_current(&t).await.unwrap();
    let listed = expired.into_unreferenced_files().unwrap();
    assert!(listed.contains(&paths[0]));
    assert!(!listed.contains(&paths[1]));
}

fn expire_old(t: &LocalTable) -> ExpireSnapshotsAction {
    let action = Transaction::new(&t.table).expire_snapshots();
    action.expire_older_than_ms(i64::MAX).retain_last(1)
}

#[tokio::test]
async fn test_files_of_branches_and_tags_are_kept() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let mut removed = Vec::new();
    for (id, name) in [(1, "a tag"), (2, "a branch"), (3, "")] {
        let file = t.append(&[(id, "v")]).await;
        if !name.is_empty() {
            t.set_ref(name, current_snapshot(&t), id == 1).await;
        }
        let tx = Transaction::new(&t.table);
        let tx = tx
            .overwrite()
            .delete_data_files([file.clone()])
            .apply(tx)
            .unwrap();
        t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
        removed.push(file.file_path().to_string());
    }
    let action = expire_old(&t);
    let expired = action.commit_and_list_files(&t.table, t.catalog.as_ref());
    let expired = expired.await.unwrap();
    assert_eq!(expired.table().metadata().snapshots().len(), 3);
    let listed = delete_listed(&mut t, expired).await;
    let listed: Vec<bool> = removed.iter().map(|path| listed.contains(path)).collect();
    assert_eq!(listed, vec![false, false, true]);
    for (name, id) in [("a tag", 1), ("a branch", 2)] {
        let scan = t.table.scan().use_ref(name).select(["id"]).build().unwrap();
        let batches = scan.to_arrow(ArrowReaderOptions::default()).await.unwrap();
        let batches: Vec<RecordBatch> = batches.try_collect().await.unwrap();
        let ids = batches[0]["id"].as_primitive::<Int32Type>();
        assert_eq!(ids.values(), &[id]);
    }
}

#[tokio::test]
async fn test_ref_created_during_the_expiry_keeps_its_snapshot() {
    for is_tag in [false, true] {
        let mut t = LocalTable::new(FormatVersion::V3).await;
        let a = t.append(&[(1, "a")]).await;
        let first = current_snapshot(&t);
        let tx = Transaction::new(&t.table);
        let tx = tx
            .overwrite()
            .delete_data_files([a.clone()])
            .apply(tx)
            .unwrap();
        t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
        t.append(&[(2, "b")]).await;

        let catalog = t.racing_catalog(move |mut t| async move {
            t.set_ref("new", first, is_tag).await;
        });
        let action = expire_old(&t);
        let expired = action.commit_and_list_files(&t.table, &catalog).await;
        let expired = expired.unwrap();
        let refs = &expired.table().metadata().refs;
        assert_eq!(refs["new"].snapshot_id, first);
        assert_eq!(expired.table().metadata().snapshots().len(), 2);
        assert!(!delete_listed(&mut t, expired).await.contains(a.file_path()));
    }
}

#[tokio::test]
async fn test_ref_moved_during_the_expiry_is_not_removed() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    t.append(&[(1, "a")]).await;
    let first = current_snapshot(&t);
    t.append(&[(2, "b")]).await;
    let second = current_snapshot(&t);
    t.append(&[(3, "c")]).await;
    t.update(vec![TableUpdate::SetSnapshotRef {
        ref_name: "aged".to_string(),
        reference: SnapshotReference::new(first, SnapshotRetention::Tag {
            max_ref_age_ms: Some(-1),
        }),
    }])
    .await;

    let catalog = t.racing_catalog(move |mut t| async move {
        t.set_ref("aged", second, true).await;
    });
    let expired = expire_old(&t).commit_and_list_files(&t.table, &catalog);
    let expired = expired.await.unwrap();
    assert_eq!(expired.table().metadata().refs["aged"].snapshot_id, second);
    let snapshots = expired.table().metadata();
    assert!(snapshots.snapshot_by_id(first).is_none());
    assert!(snapshots.snapshot_by_id(second).is_some());
    delete_listed(&mut t, expired).await;
}

#[tokio::test]
async fn test_files_of_commits_during_the_expiry_are_listed() {
    let mut t = LocalTable::new(FormatVersion::V3).await;
    let a = t.append(&[(1, "a")]).await;
    t.append(&[(2, "b")]).await;
    let catalog = t.racing_catalog(|mut t| async move {
        let short_lived = t.append(&[(3, "c")]).await;
        let tx = Transaction::new(&t.table);
        let tx = tx
            .overwrite()
            .delete_data_files([a, short_lived])
            .apply(tx)
            .unwrap();
        tx.commit(t.catalog.as_ref()).await.unwrap();
    });
    let expired = expire_old(&t).commit_and_list_files(&t.table, &catalog);
    let expired = expired.await.unwrap();
    assert_eq!(expired.table().metadata().snapshots().len(), 1);
    let listed = delete_listed(&mut t, expired).await;
    let data = listed.iter().filter(|path| path.ends_with(".parquet"));
    assert_eq!(data.count(), 2);
    assert_eq!(t.ids().await, vec![2]);
}

/// Changes that leave every ref on its snapshot.
#[tokio::test]
async fn test_expiry_is_planned_again_if_its_settings_changed() {
    #[derive(Clone, Copy, Debug)]
    enum Setting {
        TagRetention,
        BranchRetention,
        GarbageCollection,
    }
    for setting in [
        Setting::TagRetention,
        Setting::BranchRetention,
        Setting::GarbageCollection,
    ] {
        let mut t = LocalTable::new(FormatVersion::V2).await;
        t.append(&[(1, "a")]).await;
        let first = current_snapshot(&t);
        for id in 2..5 {
            t.append(&[(id, "v")]).await;
        }
        let head = current_snapshot(&t);
        let set_ref = |name: &str, id, retention| TableUpdate::SetSnapshotRef {
            ref_name: name.to_string(),
            reference: SnapshotReference::new(id, retention),
        };
        let tag = move |max_ref_age_ms| {
            set_ref("audit", first, SnapshotRetention::Tag { max_ref_age_ms })
        };
        t.update(vec![tag(Some(-1))]).await;
        let change = match setting {
            Setting::TagRetention => tag(None),
            Setting::BranchRetention => set_ref(
                "main",
                head,
                SnapshotRetention::branch(Some(10), None, None),
            ),
            Setting::GarbageCollection => TableUpdate::SetProperties {
                updates: [("gc.enabled".to_string(), "false".to_string())].into(),
            },
        };
        let catalog = t.racing_catalog(move |mut t| async move { t.update(vec![change]).await });
        let expired = expire_old(&t).commit_and_list_files(&t.table, &catalog);
        let expired = expired.await;
        t.reload().await;
        let left = t.table.metadata().snapshots().len();
        match setting {
            Setting::GarbageCollection => {
                assert!(expired.is_err());
                assert_eq!(left, 4);
            }
            Setting::BranchRetention => {
                assert_eq!(left, 4);
                let listed = expired.unwrap().into_unreferenced_files().unwrap();
                assert!(listed.is_empty());
            }
            Setting::TagRetention => {
                assert_eq!(left, 2);
                assert_eq!(t.table.metadata().refs["audit"].snapshot_id, first);
                delete_listed(&mut t, expired.unwrap()).await;
                assert_eq!(t.ids().await, vec![1, 2, 3, 4]);
            }
        }
    }
}
