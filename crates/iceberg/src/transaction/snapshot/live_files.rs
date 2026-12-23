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
//! Looks up data files and their position deletes in the current snapshot.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::{Stream, StreamExt, TryStreamExt};

use super::current_manifests;
use crate::delete_file_index::{PopulatedDeleteFileIndex, referenced_data_file};
use crate::error::{Result, invalid_data};
use crate::scan::{DeleteFileContext, FileScanTaskDeleteFile};
use crate::spec::{
    DataContentType, DataFile, DataFileFormat, Literal, ManifestContentType, ManifestEntryRef,
    ManifestFile, Struct,
};
use crate::table::Table;
use crate::util::available_parallelism;

/// Whether two files belong to the same partition of the same spec.
///
/// Manifests may store one value as `int` and `long` if the source column was promoted.
pub(crate) fn same_partition(left: &DataFile, right: &DataFile) -> bool {
    left.partition_spec_id == right.partition_spec_id
        && widened(left.partition()) == widened(right.partition())
}

fn widened(partition: &Struct) -> Struct {
    partition
        .iter()
        .map(|value| {
            value
                .and_then(Literal::as_primitive_literal)
                .and_then(|primitive| primitive.widen())
                .map(Literal::Primitive)
                .or_else(|| value.cloned())
        })
        .collect()
}

/// Whether `delete_file` only has deletes for one data file, so that it can be removed with it.
pub(crate) fn single_data_file(delete_file: &DataFile) -> Option<String> {
    match delete_file.content_type() {
        DataContentType::PositionDeletes => referenced_data_file(delete_file),
        _ => None,
    }
}

/// Reads the live entries of `manifests` that pass `keep`.
pub(crate) fn live_entries(
    table: &Table,
    manifests: impl IntoIterator<Item = ManifestFile>,
    keep: impl Fn(&ManifestEntryRef) -> bool,
) -> impl Stream<Item = Result<ManifestEntryRef>> {
    let reader = Arc::new(table.manifest_reader());
    let runtime = table.runtime().clone();
    let manifests: Vec<_> = manifests
        .into_iter()
        .filter(|manifest| manifest.has_added_files() || manifest.has_existing_files())
        .collect();
    futures::stream::iter(manifests)
        .map(move |manifest| {
            let reader = reader.clone();
            let read = runtime
                .io()
                .spawn(async move { reader.read(&manifest).await });
            async move { read.await? }
        })
        .buffered(available_parallelism().get())
        .map_ok(move |manifest| {
            let entries: Vec<_> = manifest
                .entries()
                .iter()
                .filter(|entry| entry.is_alive() && keep(entry))
                .cloned()
                .map(Ok)
                .collect();
            futures::stream::iter(entries)
        })
        .try_flatten()
}

/// Some data files of a table's current snapshot, with the position deletes that apply to them.
pub(crate) struct LiveFiles {
    data_files: HashMap<String, ManifestEntryRef>,
    position_deletes: PopulatedDeleteFileIndex,
}

impl LiveFiles {
    /// Loads the data files among `paths` that are in the current snapshot.
    pub(crate) async fn load(table: &Table, paths: &HashSet<&str>) -> Result<Self> {
        let (data, deletes): (Vec<_>, Vec<_>) = current_manifests(table)
            .await?
            .into_iter()
            .partition(|manifest| manifest.content == ManifestContentType::Data);

        let data_files = live_entries(table, data, |entry| paths.contains(entry.file_path()))
            .map_ok(|entry| (entry.file_path().to_string(), entry))
            .try_collect()
            .await?;
        let position_deletes = live_entries(table, deletes, |entry| {
            entry.content_type() == DataContentType::PositionDeletes
                && single_data_file(entry.data_file())
                    .is_none_or(|path| paths.contains(path.as_str()))
        })
        .map_ok(|entry| {
            let mut entry = entry.as_ref().clone();
            entry.data_file.partition = widened(&entry.data_file.partition);
            let partition_spec_id = entry.data_file.partition_spec_id;
            DeleteFileContext {
                manifest_entry: Arc::new(entry),
                partition_spec_id,
                partition_spec: None,
            }
        })
        .try_collect()
        .await?;

        Ok(Self {
            data_files,
            position_deletes: PopulatedDeleteFileIndex::new(position_deletes)?,
        })
    }

    pub(crate) fn get(&self, path: &str) -> Option<&DataFile> {
        self.data_files.get(path).map(|entry| entry.data_file())
    }

    fn matching(&self, path: &str) -> Result<Vec<&DeleteFileContext>> {
        let Some(entry) = self.data_files.get(path) else {
            return Err(invalid_data!(
                "Data file {path} is not in the table's current snapshot"
            ));
        };
        let mut data_file = entry.data_file().clone();
        data_file.partition = widened(&data_file.partition);
        self.position_deletes
            .matching_deletes(&data_file, entry.sequence_number())
    }

    /// The deletion vector or position delete files that apply to the data file at `path`.
    pub(crate) fn position_deletes(&self, path: &str) -> Result<Vec<FileScanTaskDeleteFile>> {
        self.matching(path)?
            .into_iter()
            .map(FileScanTaskDeleteFile::try_from)
            .collect()
    }

    /// Those of [`Self::position_deletes`] that apply to no other data file.
    pub(crate) fn exclusive_deletes(&self, path: &str) -> Result<Vec<DataFile>> {
        Ok(self
            .matching(path)?
            .into_iter()
            .map(|delete| delete.manifest_entry.data_file())
            .filter(|file| {
                file.file_format() == DataFileFormat::Puffin || single_data_file(file).is_some()
            })
            .cloned()
            .collect())
    }
}
