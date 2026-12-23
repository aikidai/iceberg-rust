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
//! Random histories of commits, some of them planned before or raced by another one, checked
//! against a model of the rows.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_cast::cast;
use arrow_schema::DataType;
use futures::TryStreamExt;
use rand::rngs::StdRng;
use rand::seq::{IndexedRandom, IteratorRandom};
use rand::{Rng, SeedableRng};

use super::expired_files_tests::files_in_use;
use crate::arrow::ArrowReaderOptions;
use crate::metadata_columns::{
    RESERVED_COL_NAME_FILE, RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_COL_NAME_POS,
    RESERVED_COL_NAME_ROW_ID, schema_with_row_lineage,
};
use crate::spec::{DataFile, FormatVersion, Literal, ManifestContentType, Struct, Transform};
use crate::test_utils::lakehouse::{LineageRow, LocalTable, lineage_rows};
use crate::transaction::{ApplyTransactionAction, Transaction};
use crate::util::snapshot::ancestors_of;
use crate::writer::base_writer::deletion_vector_writer::DeletionVectorWriter;
use crate::{Catalog, CommitErrorKind, ErrorKind, TableUpdate};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Append,
    /// Deletes rows with deletion vectors, or by overwriting files before format version 3.
    Delete,
    /// Like `Delete`, with a new version of each row in another file.
    Update,
    /// Replaces files, with some rows deleted and some updated.
    Overwrite,
    Rewrite,
    EqualityDelete,
    PositionDelete,
    ChangeSpec,
    Upgrade,
    ChangeRef,
    Expire,
    Rollback,
}

const OPS: [Op; 15] = [
    Op::Append,
    Op::Append,
    Op::Delete,
    Op::Delete,
    Op::Update,
    Op::Update,
    Op::Overwrite,
    Op::Rewrite,
    Op::EqualityDelete,
    Op::PositionDelete,
    Op::ChangeSpec,
    Op::Upgrade,
    Op::ChangeRef,
    Op::Expire,
    Op::Rollback,
];

#[derive(Clone, Debug)]
enum Change {
    Insert(String),
    Update(String),
    Delete,
}

/// `(position, row)` by data file.
type Files = BTreeMap<String, Vec<(u64, LineageRow)>>;

#[derive(Default)]
struct Seen {
    commits: usize,
    conflicts: usize,
    expired_files: usize,
    rollbacks: usize,
}

#[derive(Clone)]
struct World {
    t: LocalTable,
    rows: BTreeMap<i32, String>,
    lineage: BTreeMap<i32, LineageRow>,
    snapshots: BTreeMap<i64, Vec<LineageRow>>,
    id_by_row_id: BTreeMap<i64, i32>,
    counter: Arc<AtomicI32>,
    seen: Arc<Mutex<Seen>>,
}

impl World {
    async fn new(format_version: FormatVersion) -> Self {
        Self {
            t: LocalTable::new(format_version).await,
            rows: BTreeMap::new(),
            lineage: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            id_by_row_id: BTreeMap::new(),
            counter: Arc::default(),
            seen: Arc::default(),
        }
    }

    fn next(&self) -> i32 {
        self.counter.fetch_add(1, Ordering::SeqCst)
    }

    fn format_version(&self) -> FormatVersion {
        self.t.table.metadata().format_version()
    }

    fn partition(&self) -> Option<Struct> {
        let spec = self.t.table.metadata().default_partition_spec();
        Some(Struct::from_iter(spec.fields().iter().map(|field| {
            (field.transform != Transform::Void).then(|| Literal::int(0))
        })))
    }

    async fn read(&self, snapshot_id: Option<i64>) -> Files {
        let columns = [
            "id",
            "value",
            RESERVED_COL_NAME_ROW_ID,
            RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER,
            RESERVED_COL_NAME_FILE,
            RESERVED_COL_NAME_POS,
        ];
        let mut scan = self.t.table.scan().select(columns);
        if let Some(snapshot_id) = snapshot_id {
            scan = scan.snapshot_id(snapshot_id);
        }
        let batches = scan.build().unwrap();
        let batches = batches.to_arrow(ArrowReaderOptions::default()).await;
        let batches: Vec<RecordBatch> = batches.unwrap().try_collect().await.unwrap();
        let mut files = Files::new();
        for batch in batches {
            let paths = cast(&batch[RESERVED_COL_NAME_FILE], &DataType::Utf8).unwrap();
            let positions = cast(&batch[RESERVED_COL_NAME_POS], &DataType::Int64).unwrap();
            for index in 0..batch.num_rows() {
                let row = lineage_rows(&[batch.slice(index, 1)]).remove(0);
                let path = paths.as_string::<i32>().value(index).to_string();
                let position = positions.as_primitive::<Int64Type>().value(index) as u64;
                files.entry(path).or_default().push((position, row));
            }
        }
        files
    }

    async fn live_files(&self) -> BTreeMap<String, DataFile> {
        if self.t.table.metadata().current_snapshot().is_none() {
            return BTreeMap::new();
        }
        let entries = self.t.live(ManifestContentType::Data).await;
        let files = entries.iter().map(|entry| entry.data_file().clone());
        files
            .map(|file| (file.file_path().to_string(), file))
            .collect()
    }

    async fn write(&self, rows: &[LineageRow]) -> Vec<DataFile> {
        let mut schema = self.t.table.metadata().current_schema().clone();
        let mut columns = vec![
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|row| row.0))) as ArrayRef,
            Arc::new(StringArray::from_iter_values(rows.iter().map(|row| &row.1))),
        ];
        if self.format_version() == FormatVersion::V3 {
            schema = Arc::new(schema_with_row_lineage(&schema).unwrap());
            columns.push(Arc::new(Int64Array::from_iter(
                rows.iter().map(|row| row.2),
            )));
            columns.push(Arc::new(Int64Array::from_iter(
                rows.iter().map(|row| row.3),
            )));
        }
        let arrow_schema = Arc::new(schema.as_ref().try_into().unwrap());
        let batch = RecordBatch::try_new(arrow_schema, columns).unwrap();
        self.t.write(schema, self.partition(), vec![batch]).await
    }

    /// Prepares a transaction with its effect on the rows, `None` if there is nothing to change.
    async fn prepare(&self, op: Op, rng: &mut StdRng) -> Option<(Transaction, Vec<(i32, Change)>)> {
        let tx = Transaction::new(&self.t.table);
        let mut changes = Vec::new();
        let is_v3 = self.format_version() == FormatVersion::V3;
        let tx = match op {
            Op::Append => {
                let rows: Vec<LineageRow> = (0..rng.random_range(1..5))
                    .map(|_| (self.next(), format!("v{}", self.next()), None, None))
                    .collect();
                changes.extend(rows.iter().map(|r| (r.0, Change::Insert(r.1.clone()))));
                let files = self.write(&rows).await;
                tx.fast_append().add_data_files(files).apply(tx)
            }
            Op::Delete | Op::Update if is_v3 => {
                let files = self.read(None).await;
                let mut writer = DeletionVectorWriter::new(&self.t.table);
                let mut updated = Vec::new();
                for (path, rows) in files.iter().choose_multiple(rng, 2) {
                    let count = rng.random_range(1..=rows.len());
                    for (position, row) in rows.choose_multiple(rng, count) {
                        writer.delete(path, [*position]);
                        if op == Op::Delete {
                            changes.push((row.0, Change::Delete));
                        } else {
                            let value = format!("v{}", self.next());
                            changes.push((row.0, Change::Update(value.clone())));
                            updated.push((row.0, value, row.2, None));
                        }
                    }
                }
                if changes.is_empty() {
                    return None;
                }
                let mut action = tx.row_delta();
                if !updated.is_empty() {
                    action = action.add_data_files(self.write(&updated).await);
                }
                let vectors = writer.close().await.unwrap();
                action.add_deletion_vectors(vectors).apply(tx)
            }
            Op::Delete | Op::Update | Op::Overwrite | Op::Rewrite => {
                let live = self.live_files().await;
                let rows = self.read(None).await;
                let count = rng.random_range(1..4);
                let old = live.values().choose_multiple(rng, count);
                if old.is_empty() {
                    return None;
                }
                let mut new = Vec::new();
                for (_, row) in old.iter().flat_map(|f| rows.get(f.file_path())).flatten() {
                    let choice = rng.random_range(0..3);
                    if op == Op::Rewrite || (op == Op::Overwrite && choice == 0) {
                        new.push(row.clone());
                    } else if op == Op::Delete || (op == Op::Overwrite && choice == 1) {
                        changes.push((row.0, Change::Delete));
                    } else {
                        let value = format!("v{}", self.next());
                        changes.push((row.0, Change::Update(value.clone())));
                        new.push((row.0, value, row.2, None));
                    }
                }
                let mut files = Vec::new();
                for rows in new.chunks(rng.random_range(2..10)) {
                    files.extend(self.write(rows).await);
                }
                let old = old.into_iter().cloned().collect::<Vec<_>>();
                if op == Op::Rewrite {
                    let action = tx.rewrite_files().delete_data_files(old);
                    action.add_data_files(files).apply(tx)
                } else {
                    let action = tx.overwrite().delete_data_files(old);
                    action.add_data_files(files).apply(tx)
                }
            }
            Op::ChangeSpec => {
                let spec = self.t.table.metadata().default_partition_spec();
                let mut fields = spec.fields().iter();
                let action = tx.update_partition_spec();
                match fields.find(|field| field.transform != Transform::Void) {
                    Some(field) => action.remove_field(&field.name).apply(tx),
                    None => {
                        // Every row is in partition 0.
                        let transform = Transform::Truncate(1 << 30);
                        let name = format!("p{}", self.next());
                        action.add_field(name, "id", transform).apply(tx)
                    }
                }
            }
            Op::Upgrade => {
                let next = match self.format_version() {
                    FormatVersion::V1 => FormatVersion::V2,
                    FormatVersion::V2 => FormatVersion::V3,
                    FormatVersion::V3 => return None,
                };
                let action = tx.upgrade_table_version();
                action.set_format_version(next).apply(tx)
            }
            Op::Rollback => {
                let metadata = self.t.table.metadata_ref();
                let current = metadata.current_snapshot_id()?;
                let older = ancestors_of(&metadata, current).skip(1);
                let target = older.map(|snapshot| snapshot.snapshot_id()).choose(rng)?;
                let mut lost = self.rows.clone();
                for (id, value, ..) in &self.snapshots[&target] {
                    let change = match lost.remove(id) {
                        None => Change::Insert(value.clone()),
                        Some(_) => Change::Update(value.clone()),
                    };
                    changes.push((*id, change));
                }
                changes.extend(lost.into_keys().map(|id| (id, Change::Delete)));
                self.seen.lock().unwrap().rollbacks += 1;
                tx.rollback_to_snapshot(target).apply(tx)
            }
            Op::EqualityDelete | Op::PositionDelete | Op::ChangeRef | Op::Expire => return None,
        };
        Some((tx.unwrap(), changes))
    }

    /// Runs `op` without a concurrent commit.
    async fn run(&mut self, op: Op, rng: &mut StdRng) {
        match op {
            Op::EqualityDelete => self.delete_by_equality(rng).await,
            Op::PositionDelete => self.delete_by_position(rng).await,
            Op::ChangeRef => self.change_ref(rng).await,
            Op::Expire => {
                let catalog = self.t.catalog.clone();
                let (before, retained) = (self.clone(), rng.random_range(1..4));
                let listed = self.expire(catalog.as_ref(), retained).await;
                self.finish_expiry(&before, listed).await;
            }
            _ => {
                let Some((tx, changes)) = self.prepare(op, rng).await else {
                    return;
                };
                let result = tx.commit(self.t.catalog.as_ref()).await;
                result.unwrap_or_else(|e| panic!("{op:?}: {e}"));
                self.apply(changes);
            }
        }
        self.check().await;
    }

    fn apply(&mut self, changes: Vec<(i32, Change)>) {
        for (id, change) in changes {
            match change {
                Change::Insert(value) | Change::Update(value) => self.rows.insert(id, value),
                Change::Delete => self.rows.remove(&id),
            };
        }
    }

    /// Runs `op` while `other` is committed after it was planned or, if `racing`, only just
    /// before it is applied.
    async fn run_against(&mut self, op: Op, other: Op, racing: bool, rng: &mut StdRng) {
        let before = self.clone();
        let raced = Arc::new(Mutex::new(None));
        let (slot, mut world) = (raced.clone(), self.clone());
        let mut other_rng = StdRng::seed_from_u64(rng.random());
        let run_other = async move {
            world.t.reload().await;
            world.run(other, &mut other_rng).await;
            *slot.lock().unwrap() = Some(world);
        };
        let conflict = ErrorKind::Commit(match op {
            Op::Rollback if other != Op::Expire => CommitErrorKind::StaleSnapshot,
            _ => CommitErrorKind::Conflict,
        });
        let context = format!("{op:?} against {other:?}, racing: {racing}");
        if op == Op::Expire {
            let catalog = self.t.racing_catalog(move |_| run_other);
            let listed = self.expire(&catalog, 1).await;
            if let Some(world) = raced.lock().unwrap().take() {
                *self = world;
            }
            let before = self.clone();
            self.finish_expiry(&before, listed).await;
            return self.check().await;
        }
        let Some((tx, changes)) = self.prepare(op, rng).await else {
            return;
        };
        let result = if racing {
            let catalog = if rng.random() || (op, other) == (Op::Rollback, Op::Expire) {
                self.t.racing_catalog(move |_| run_other)
            } else {
                self.t.racing_rest_catalog(move |_| run_other)
            };
            tx.commit(&catalog).await
        } else {
            run_other.await;
            tx.commit(self.t.catalog.as_ref()).await
        };
        *self = raced.lock().unwrap().take().unwrap();
        match result {
            Ok(_) => {
                for (id, change) in &changes {
                    let untouched = before.rows.get(id) == self.rows.get(id);
                    let both_deleted =
                        matches!(change, Change::Delete) && !self.rows.contains_key(id);
                    assert!(
                        untouched || both_deleted,
                        "{context}: lost a change of {id}"
                    );
                }
                self.apply(changes);
            }
            Err(error) => {
                assert_eq!(error.kind(), conflict, "{context}: {error}");
                self.seen.lock().unwrap().conflicts += 1;
            }
        }
        self.check().await;
    }

    async fn delete_by_equality(&mut self, rng: &mut StdRng) {
        if self.format_version() == FormatVersion::V1 {
            return;
        }
        let ids = self.rows.keys().copied().choose_multiple(rng, 2);
        if ids.is_empty() {
            return;
        }
        let spec = self.t.table.metadata().default_partition_spec().clone();
        let (live, files) = (self.live_files().await, self.read(None).await);
        let delete = self.t.equality_deletes(self.partition(), &ids).await;
        self.t.commit_deletes(vec![delete]).await;
        for (path, rows) in files {
            if spec.is_unpartitioned() || live[&path].partition_spec_id == spec.spec_id() {
                for (_, row) in rows.iter().filter(|(_, row)| ids.contains(&row.0)) {
                    self.rows.remove(&row.0);
                }
            }
        }
    }

    async fn delete_by_position(&mut self, rng: &mut StdRng) {
        if self.format_version() != FormatVersion::V2 {
            return;
        }
        let spec_id = self.t.table.metadata().default_partition_spec_id();
        let (live, files) = (self.live_files().await, self.read(None).await);
        let mut deletes = Vec::new();
        let same_spec = files
            .iter()
            .filter(|(path, _)| live[*path].partition_spec_id == spec_id);
        for (path, rows) in same_spec.choose_multiple(rng, 2) {
            let (position, row) = rows.choose(rng).unwrap();
            deletes.push((path.as_str(), *position as i64));
            self.rows.remove(&row.0);
        }
        if !deletes.is_empty() {
            deletes.sort_unstable();
            let delete = self.t.position_deletes(self.partition(), &deletes).await;
            self.t.commit_deletes(vec![delete]).await;
        }
    }

    async fn change_ref(&mut self, rng: &mut StdRng) {
        let metadata = self.t.table.metadata().clone();
        let mut others: Vec<_> = metadata
            .refs
            .keys()
            .filter(|name| *name != "main")
            .collect();
        others.sort_unstable();
        if others.len() > 2 {
            let ref_name = others.choose(rng).unwrap().to_string();
            let update = TableUpdate::RemoveSnapshotRef { ref_name };
            return self.t.update(vec![update]).await;
        }
        if let Some(id) = self.snapshots.keys().choose(rng) {
            let name = format!("ref{}", self.next());
            self.t.set_ref(&name, *id, rng.random()).await;
        }
    }

    async fn expire(&self, catalog: &dyn Catalog, retained: usize) -> Vec<String> {
        let action = Transaction::new(&self.t.table).expire_snapshots();
        let action = action.expire_older_than_ms(i64::MAX).retain_last(retained);
        let expired = action.commit_and_list_files(&self.t.table, catalog);
        let expired = expired.await.unwrap();
        expired.into_unreferenced_files().unwrap()
    }

    /// Deletes the listed files after checking them against the files of `before`.
    async fn finish_expiry(&mut self, before: &Self, listed: Vec<String>) {
        self.t.reload().await;
        let used_before = files_in_use(&before.t.table).await;
        let used = files_in_use(&self.t.table).await;
        let listed: BTreeSet<String> = listed.into_iter().collect();
        let unused: BTreeSet<String> = used_before.difference(&used).cloned().collect();
        // A concurrent expiry can have listed some of them too.
        assert!(listed.is_superset(&unused));
        assert!(listed.is_disjoint(&used));
        for path in &listed {
            let file_io = self.t.table.file_io();
            assert!(!unused.contains(path) || file_io.exists(path).await.unwrap());
            if file_io.exists(path).await.unwrap() {
                file_io.delete(path).await.unwrap();
            }
        }
        self.t.table.invalidate_object_cache();
        let metadata = self.t.table.metadata();
        self.snapshots
            .retain(|id, _| metadata.snapshot_by_id(*id).is_some());
        self.seen.lock().unwrap().expired_files += listed.len();
        self.check_snapshots().await;
    }

    async fn check(&mut self) {
        self.t.reload().await;
        let Some(snapshot) = self.t.table.metadata().current_snapshot().cloned() else {
            return;
        };
        let rows = self.t.rows().await;
        if let Some(known) = self.snapshots.get(&snapshot.snapshot_id()) {
            assert_eq!(&rows, known);
            let values = rows.iter().map(|row| (row.0, row.1.clone()));
            assert_eq!(values.collect::<BTreeMap<_, _>>(), self.rows);
            self.lineage = rows.into_iter().map(|row| (row.0, row)).collect();
            return;
        }
        let values = rows.iter().map(|row| (row.0, row.1.clone()));
        assert_eq!(values.collect::<BTreeMap<_, _>>(), self.rows);
        assert_eq!(rows.len(), self.rows.len());
        for row in &rows {
            let (id, value, row_id, updated_at) = row;
            assert_eq!(row_id.is_some(), snapshot.first_row_id().is_some());
            if let Some(row_id) = row_id {
                assert_eq!(self.id_by_row_id.entry(*row_id).or_insert(*id), id);
                assert!((*row_id as u64) < self.t.table.metadata().next_row_id());
            }
            match self.lineage.get(id) {
                Some((_, old_value, old_row_id, old_updated_at)) => {
                    assert!(old_row_id.is_none() || old_row_id == row_id);
                    if old_value == value {
                        assert!(old_updated_at.is_none() || old_updated_at == updated_at);
                    } else if row_id.is_some() {
                        assert_eq!(*updated_at, Some(snapshot.sequence_number()));
                    }
                }
                None if row_id.is_some() => {
                    assert_eq!(*updated_at, Some(snapshot.sequence_number()));
                }
                None => {}
            }
        }
        self.lineage = rows.iter().map(|row| (row.0, row.clone())).collect();
        self.snapshots.insert(snapshot.snapshot_id(), rows);
        self.seen.lock().unwrap().commits += 1;
    }

    /// Every snapshot still has the rows that it had when it was committed.
    async fn check_snapshots(&self) {
        let metadata = self.t.table.metadata();
        assert_eq!(metadata.snapshots().len(), self.snapshots.len());
        for (id, expected) in &self.snapshots {
            let files = self.read(Some(*id)).await;
            let mut rows: Vec<_> = files.into_values().flatten().map(|(_, row)| row).collect();
            rows.sort();
            assert_eq!(&rows, expected);
        }
    }
}

async fn run_history(seed: u64) -> Arc<Mutex<Seen>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let versions = [FormatVersion::V1, FormatVersion::V2, FormatVersion::V3];
    let mut world = World::new(versions[seed as usize % 3]).await;
    for _ in 0..2 {
        world.run(Op::Append, &mut rng).await;
    }
    for _ in 0..25 {
        let (op, other) = (
            *OPS.choose(&mut rng).unwrap(),
            *OPS.choose(&mut rng).unwrap(),
        );
        // Two of these cannot be combined, which is reported as invalid.
        let is_schema_change = |op| matches!(op, Op::ChangeSpec | Op::Upgrade);
        let concurrent = rng.random_bool(0.6) && !(is_schema_change(op) && op == other);
        if concurrent {
            let racing = rng.random();
            world.run_against(op, other, racing, &mut rng).await;
        } else {
            world.run(op, &mut rng).await;
        }
    }
    world.run(Op::Expire, &mut rng).await;
    world.seen.clone()
}

async fn run_histories(seeds: std::ops::Range<u64>) {
    let mut total = Seen::default();
    for seed in seeds {
        eprintln!("history {seed}");
        let seen = run_history(seed).await;
        let seen = seen.lock().unwrap();
        total.commits += seen.commits;
        total.conflicts += seen.conflicts;
        total.expired_files += seen.expired_files;
        total.rollbacks += seen.rollbacks;
    }
    eprintln!(
        "{} commits, {} conflicts, {} expired files, {} rollbacks",
        total.commits, total.conflicts, total.expired_files, total.rollbacks
    );
    assert!(total.commits > 0 && total.conflicts > 0 && total.expired_files > 0);
    assert!(total.rollbacks > 0);
}

#[tokio::test]
async fn test_random_histories_0() {
    run_histories(0..3).await;
}

#[tokio::test]
async fn test_random_histories_1() {
    run_histories(3..6).await;
}

#[tokio::test]
async fn test_random_histories_2() {
    run_histories(6..9).await;
}

#[tokio::test]
async fn test_random_histories_3() {
    run_histories(9..12).await;
}
