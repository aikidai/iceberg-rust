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
//! Writes deletion vectors, the row-level deletes of format version 3.

use std::collections::{BTreeMap, HashMap, HashSet};

use uuid::Uuid;

use crate::Result;
use crate::arrow::caching_delete_file_loader::CachingDeleteFileLoader;
use crate::compression::CompressionCodec;
use crate::delete_vector::DeleteVector;
use crate::error::invalid_data;
use crate::metadata_columns::RESERVED_FIELD_ID_POS;
use crate::puffin::{Blob, CREATED_BY_PROPERTY, DELETION_VECTOR_V1, PuffinWriter};
use crate::spec::{DataContentType, DataFile, DataFileFormat, FormatVersion};
use crate::table::Table;
use crate::transaction::snapshot::conflicts::PlannedSnapshot;
use crate::transaction::snapshot::live_files::LiveFiles;
use crate::writer::file_writer::location_generator::{
    DefaultLocationGenerator, LocationGenerator, ObjectStorageLocationGenerator,
};

const REFERENCED_DATA_FILE: &str = "referenced-data-file";
const CARDINALITY: &str = "cardinality";

/// Deletes rows of live data files by writing one deletion vector per data file.
///
/// Rows that existing deletion vectors and position delete files already delete stay deleted.
#[derive(Debug)]
pub struct DeletionVectorWriter {
    table: Table,
    positions: BTreeMap<String, DeleteVector>,
}

/// Deletion vectors to commit with
/// [`RowDeltaAction::add_deletion_vectors`](crate::transaction::RowDeltaAction::add_deletion_vectors).
#[derive(Clone, Debug)]
pub struct DeletionVectors {
    pub(crate) planned: PlannedSnapshot,
    pub(crate) delete_files: Vec<DataFile>,
    pub(crate) replaced_delete_files: Vec<DataFile>,
}

impl DeletionVectors {
    /// The new deletion vectors, at most one per data file.
    pub fn delete_files(&self) -> &[DataFile] {
        &self.delete_files
    }

    /// The delete files whose deletes are all contained in the new deletion vectors.
    pub fn replaced_delete_files(&self) -> &[DataFile] {
        &self.replaced_delete_files
    }
}

impl DeletionVectorWriter {
    /// Creates a writer for data files in the current snapshot of `table`.
    pub fn new(table: &Table) -> Self {
        Self {
            table: table.clone(),
            positions: BTreeMap::new(),
        }
    }

    /// Deletes the rows at the zero-based `positions` of the data file at `data_file_path`.
    pub fn delete(
        &mut self,
        data_file_path: impl Into<String>,
        positions: impl IntoIterator<Item = u64>,
    ) {
        let deleted = self.positions.entry(data_file_path.into()).or_default();
        for position in positions {
            deleted.insert(position);
        }
    }

    /// Merges the existing deletes of each data file and writes all vectors to one Puffin file.
    ///
    /// # Errors
    ///
    /// Fails if the table's format version is below 3, if a data file is not in the table's
    /// current snapshot, or if a position is past the end of its data file.
    pub async fn close(self) -> Result<DeletionVectors> {
        let Self {
            table,
            mut positions,
        } = self;
        let metadata = table.metadata();
        if metadata.format_version() < FormatVersion::V3 {
            return Err(invalid_data!(
                "Deletion vectors require format version 3, but the table has version {}",
                metadata.format_version()
            ));
        }
        positions.retain(|_, deleted| !deleted.is_empty());
        let mut result = DeletionVectors {
            planned: PlannedSnapshot::current(&table),
            delete_files: vec![],
            replaced_delete_files: vec![],
        };
        if positions.is_empty() {
            return Ok(result);
        }

        let paths: HashSet<&str> = positions.keys().map(String::as_str).collect();
        let live = LiveFiles::load(&table, &paths).await?;
        let mut existing = Vec::new();
        for path in positions.keys() {
            existing.extend(live.position_deletes(path)?);
        }
        let existing = CachingDeleteFileLoader::load_position_deletes(&table, existing).await?;

        let mut vectors = Vec::with_capacity(positions.len());
        for (path, mut deleted) in positions {
            let Some(data_file) = live.get(&path) else {
                return Err(invalid_data!(
                    "Data file {path} is not in the table's current snapshot"
                ));
            };
            if let Some(existing) = existing.get_delete_vector_for_path(&path) {
                deleted.merge(&existing.lock().unwrap());
            }
            if let Some(position) = deleted.last().filter(|p| *p >= data_file.record_count()) {
                return Err(invalid_data!(
                    "Cannot delete row {position} of {path}, which has {} rows",
                    data_file.record_count()
                ));
            }
            result
                .replaced_delete_files
                .extend(live.exclusive_deletes(&path)?);
            vectors.push((data_file, deleted));
        }
        result.delete_files = write_puffin(&table, vectors).await?;
        Ok(result)
    }
}

async fn write_puffin(
    table: &Table,
    vectors: Vec<(&DataFile, DeleteVector)>,
) -> Result<Vec<DataFile>> {
    let metadata = table.metadata();
    let file_name = format!("{}-deletes.{}", Uuid::now_v7(), DataFileFormat::Puffin);
    let location = if metadata.table_properties().write_object_storage_enabled()? {
        ObjectStorageLocationGenerator::new(metadata)?.generate_location(None, &file_name)
    } else {
        DefaultLocationGenerator::new(metadata)?.generate_location(None, &file_name)
    };

    let output = table.file_io().new_output(&location)?;
    let properties = HashMap::from([(
        CREATED_BY_PROPERTY.to_string(),
        format!("Apache Iceberg Rust {}", env!("CARGO_PKG_VERSION")),
    )]);
    let (mut writer, encrypted) = match table.encryption_manager() {
        Some(manager) => {
            let output = manager.encrypt(output);
            let writer = PuffinWriter::new_from_encrypted(&output, properties, false).await?;
            (writer, Some(output))
        }
        None => (PuffinWriter::new(&output, properties, false).await?, None),
    };

    for (data_file, deleted) in &vectors {
        let blob = Blob::builder()
            .r#type(DELETION_VECTOR_V1.to_string())
            .fields(vec![RESERVED_FIELD_ID_POS])
            .snapshot_id(-1)
            .sequence_number(-1)
            .data(deleted.serialize()?)
            .properties(HashMap::from([
                (
                    REFERENCED_DATA_FILE.to_string(),
                    data_file.file_path().to_string(),
                ),
                (CARDINALITY.to_string(), deleted.len().to_string()),
            ]))
            .build();
        writer.add(blob, CompressionCodec::None).await?;
    }
    let blobs = writer.written_blobs().to_vec();
    let file_metadata = writer.close().await?;
    let key_metadata = encrypted
        .map(|encrypted| {
            encrypted
                .key_metadata_with_saved_file_metadata(&file_metadata)
                .encode()
        })
        .transpose()?
        .map(Vec::from);

    vectors
        .into_iter()
        .zip(blobs)
        .map(|((data_file, deleted), blob)| {
            Ok(DataFile {
                content: DataContentType::PositionDeletes,
                file_path: location.clone(),
                file_format: DataFileFormat::Puffin,
                partition: data_file.partition().clone(),
                partition_spec_id: data_file.partition_spec_id,
                record_count: deleted.len(),
                file_size_in_bytes: file_metadata.size,
                key_metadata: key_metadata.clone(),
                referenced_data_file: Some(data_file.file_path().to_string()),
                content_offset: Some(blob.offset().try_into()?),
                content_size_in_bytes: Some(blob.length().try_into()?),
                column_sizes: HashMap::new(),
                value_counts: HashMap::new(),
                null_value_counts: HashMap::new(),
                nan_value_counts: HashMap::new(),
                lower_bounds: HashMap::new(),
                upper_bounds: HashMap::new(),
                split_offsets: None,
                equality_ids: None,
                sort_order_id: None,
                first_row_id: None,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::write_puffin;
    use crate::arrow::caching_delete_file_loader::CachingDeleteFileLoader;
    use crate::delete_vector::DeleteVector;
    use crate::scan::{DeleteFileContext, FileScanTaskDeleteFile};
    use crate::spec::{ManifestEntry, ManifestStatus};
    use crate::test_utils::{data_file, make_encrypted_table};

    #[tokio::test]
    async fn test_vectors_of_an_encrypted_table_can_be_read_back() {
        let table = make_encrypted_table().await;
        let files = [("a.parquet", 3), ("b.parquet", 9)]
            .map(|(path, position)| (data_file(&table, path, 10), position));
        let vectors = files
            .iter()
            .map(|(file, position)| {
                (
                    file,
                    DeleteVector::new([1, *position].into_iter().collect()),
                )
            })
            .collect();
        let written = write_puffin(&table, vectors).await.unwrap();
        assert!(written.iter().all(|file| file.key_metadata().is_some()));

        let tasks = written
            .into_iter()
            .map(|file| {
                FileScanTaskDeleteFile::try_from(&DeleteFileContext {
                    partition_spec_id: file.partition_spec_id,
                    partition_spec: None,
                    manifest_entry: Arc::new(
                        ManifestEntry::builder()
                            .status(ManifestStatus::Added)
                            .data_file(file)
                            .build(),
                    ),
                })
                .unwrap()
            })
            .collect();
        let read = CachingDeleteFileLoader::load_position_deletes(&table, tasks)
            .await
            .unwrap();
        for (file, position) in &files {
            let vector = read.get_delete_vector_for_path(file.file_path()).unwrap();
            let positions: Vec<u64> = vector.lock().unwrap().iter().collect();
            assert_eq!(positions, vec![1, *position]);
        }
    }
}
