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

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{ArrayRef, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_cast::cast;
use arrow_schema::DataType;
use futures::TryStreamExt;
use tempfile::TempDir;

use crate::arrow::ArrowReaderOptions;
use crate::catalog::MockCatalog;
use crate::cow_rewrite::writer::write_replacement_batches;
use crate::io::LocalFsStorageFactory;
use crate::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalog, MemoryCatalogBuilder};
use crate::metadata_columns::{
    RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_COL_NAME_ROW_ID,
};
use crate::spec::{
    DataContentType, DataFile, FormatVersion, ManifestContentType, ManifestEntryRef, NestedField,
    PartitionKey, PrimitiveType, Schema, SchemaRef, SnapshotReference, SnapshotRetention, Struct,
    TableProperties, Transform, Type, UnboundPartitionField, UnboundPartitionSpec,
};
use crate::table::Table;
use crate::transaction::{ApplyTransactionAction, Transaction};
use crate::writer::base_writer::deletion_vector_writer::DeletionVectorWriter;
use crate::writer::base_writer::position_delete_writer::position_delete_schema;
use crate::{Catalog, CatalogBuilder, NamespaceIdent, TableCommit, TableCreation, TableUpdate};

/// `(id, value, _row_id, _last_updated_sequence_number)`.
pub(crate) type LineageRow = (i32, String, Option<i64>, Option<i64>);

/// A table with columns `id int, value string` and real Parquet files in a temp directory.
#[derive(Clone)]
pub(crate) struct LocalTable {
    pub(crate) _dir: Arc<TempDir>,
    pub(crate) catalog: Arc<MemoryCatalog>,
    pub(crate) table: Table,
}

impl LocalTable {
    pub(crate) async fn new(format_version: FormatVersion) -> Self {
        Self::with_spec(format_version, None).await
    }

    pub(crate) async fn with_spec(
        format_version: FormatVersion,
        partition_spec: Option<UnboundPartitionSpec>,
    ) -> Self {
        let schema = Schema::builder()
            .with_fields([
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                NestedField::optional(2, "value", Type::Primitive(PrimitiveType::String)).into(),
            ])
            .build()
            .unwrap();
        Self::with_schema(format_version, schema, partition_spec).await
    }

    pub(crate) async fn with_schema(
        format_version: FormatVersion,
        schema: Schema,
        partition_spec: Option<UnboundPartitionSpec>,
    ) -> Self {
        let dir = TempDir::new().unwrap();
        let warehouse = format!("file://{}", dir.path().display());
        let catalog = MemoryCatalogBuilder::default()
            .with_storage_factory(Arc::new(LocalFsStorageFactory))
            .load(
                "memory",
                HashMap::from([(MEMORY_CATALOG_WAREHOUSE.to_string(), warehouse)]),
            )
            .await
            .unwrap();
        let namespace = NamespaceIdent::new("ns".to_string());
        catalog
            .create_namespace(&namespace, HashMap::new())
            .await
            .unwrap();
        let table = catalog
            .create_table(
                &namespace,
                TableCreation::builder()
                    .name("t".to_string())
                    .schema(schema)
                    .partition_spec_opt(partition_spec)
                    .format_version(format_version)
                    .properties(HashMap::from([(
                        TableProperties::PROPERTY_COMMIT_MIN_RETRY_WAIT_MS.to_string(),
                        "1".to_string(),
                    )]))
                    .build(),
            )
            .await
            .unwrap();
        Self {
            _dir: Arc::new(dir),
            catalog: Arc::new(catalog),
            table,
        }
    }

    /// A spec that partitions by `id`.
    pub(crate) fn by_id() -> UnboundPartitionSpec {
        UnboundPartitionSpec::builder()
            .add_partition_field(
                UnboundPartitionField::builder()
                    .source_ids(vec![1])
                    .name("id")
                    .transform(Transform::Identity)
                    .build()
                    .unwrap(),
            )
            .unwrap()
            .build()
    }

    pub(crate) fn batch(&self, rows: &[(i32, &str)]) -> RecordBatch {
        let schema = self.table.metadata().current_schema().as_ref();
        RecordBatch::try_new(Arc::new(schema.try_into().unwrap()), vec![
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))),
        ])
        .unwrap()
    }

    pub(crate) async fn write(
        &self,
        schema: SchemaRef,
        partition: Option<Struct>,
        batches: Vec<RecordBatch>,
    ) -> Vec<DataFile> {
        let spec = self.table.metadata().default_partition_spec();
        let key = PartitionKey::new(
            spec.as_ref().clone(),
            schema.clone(),
            partition.unwrap_or_else(Struct::empty),
        );
        write_replacement_batches(
            &self.table,
            schema,
            Some(key),
            futures::stream::iter(batches.into_iter().map(Ok)),
        )
        .await
        .unwrap()
    }

    pub(crate) async fn append(&mut self, rows: &[(i32, &str)]) -> DataFile {
        self.append_in(None, rows).await
    }

    pub(crate) async fn append_in(
        &mut self,
        partition: Option<Struct>,
        rows: &[(i32, &str)],
    ) -> DataFile {
        self.append_batch(partition, self.batch(rows)).await
    }

    pub(crate) async fn append_batch(
        &mut self,
        partition: Option<Struct>,
        batch: RecordBatch,
    ) -> DataFile {
        let schema = self.table.metadata().current_schema().clone();
        let mut files = self.write(schema, partition, vec![batch]).await;
        assert_eq!(files.len(), 1);
        let tx = Transaction::new(&self.table);
        let tx = tx
            .fast_append()
            .add_data_files(files.clone())
            .apply(tx)
            .unwrap();
        self.table = tx.commit(self.catalog.as_ref()).await.unwrap();
        files.remove(0)
    }

    /// Writes a format version 2 position delete file for `(path, position)` pairs.
    pub(crate) async fn position_deletes(
        &self,
        partition: Option<Struct>,
        deletes: &[(&str, i64)],
    ) -> DataFile {
        let schema = position_delete_schema();
        let batch = RecordBatch::try_new(Arc::new(schema.as_ref().try_into().unwrap()), vec![
            Arc::new(StringArray::from_iter_values(deletes.iter().map(|d| d.0))) as ArrayRef,
            Arc::new(Int64Array::from_iter_values(deletes.iter().map(|d| d.1))),
        ])
        .unwrap();
        let mut files = self.write(schema, partition, vec![batch]).await;
        DataFile {
            content: DataContentType::PositionDeletes,
            ..files.remove(0)
        }
    }

    /// Writes an equality delete file that deletes the rows with these ids.
    pub(crate) async fn equality_deletes(
        &self,
        partition: Option<Struct>,
        ids: &[i32],
    ) -> DataFile {
        let schema = Schema::builder()
            .with_fields([
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            ])
            .build()
            .unwrap();
        let batch = RecordBatch::try_new(Arc::new((&schema).try_into().unwrap()), vec![Arc::new(
            Int32Array::from(ids.to_vec()),
        )
            as ArrayRef])
        .unwrap();
        let mut files = self.write(Arc::new(schema), partition, vec![batch]).await;
        DataFile {
            content: DataContentType::EqualityDeletes,
            equality_ids: Some(vec![1]),
            ..files.remove(0)
        }
    }

    /// Deletes rows with deletion vectors.
    pub(crate) async fn delete(&mut self, deletes: &[(&str, &[u64])]) {
        let mut writer = DeletionVectorWriter::new(&self.table);
        for (path, positions) in deletes {
            writer.delete(*path, positions.iter().copied());
        }
        let vectors = writer.close().await.unwrap();
        let tx = Transaction::new(&self.table);
        let tx = tx
            .row_delta()
            .add_deletion_vectors(vectors)
            .apply(tx)
            .unwrap();
        self.table = tx.commit(self.catalog.as_ref()).await.unwrap();
    }

    /// Applies raw metadata updates, as another client could.
    pub(crate) async fn update(&mut self, updates: Vec<TableUpdate>) {
        let commit = TableCommit::builder()
            .ident(self.table.identifier().clone())
            .updates(updates)
            .requirements(vec![])
            .build();
        self.catalog.update_table(commit).await.unwrap();
        self.reload().await;
    }

    pub(crate) async fn reload(&mut self) {
        let table = self.catalog.load_table(self.table.identifier()).await;
        self.table = table.unwrap();
    }

    pub(crate) async fn set_ref(&mut self, name: &str, snapshot_id: i64, is_tag: bool) {
        let retention = if is_tag {
            SnapshotRetention::Tag {
                max_ref_age_ms: None,
            }
        } else {
            SnapshotRetention::branch(None, None, None)
        };
        let reference = SnapshotReference::new(snapshot_id, retention);
        self.update(vec![TableUpdate::SetSnapshotRef {
            ref_name: name.to_string(),
            reference,
        }])
        .await;
    }

    /// A catalog that runs `change` between planning and applying the first commit it gets.
    pub(crate) fn racing_catalog<F, Fut>(&self, change: F) -> MockCatalog
    where
        F: FnOnce(LocalTable) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.racing_catalog_with(change, |commit| commit)
    }

    /// Like `racing_catalog`, but checks no more than a REST server does.
    pub(crate) fn racing_rest_catalog<F, Fut>(&self, change: F) -> MockCatalog
    where
        F: FnOnce(LocalTable) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.racing_catalog_with(change, TableCommit::without_optional_base_metadata)
    }

    fn racing_catalog_with<F, Fut>(
        &self,
        change: F,
        received: fn(TableCommit) -> TableCommit,
    ) -> MockCatalog
    where
        F: FnOnce(LocalTable) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let mut catalog = MockCatalog::new();
        let inner = self.catalog.clone();
        catalog.expect_load_table().returning_st(move |ident| {
            let (inner, ident) = (inner.clone(), ident.clone());
            Box::pin(async move { inner.load_table(&ident).await })
        });
        let t = self.clone();
        let mut change = Some(change);
        catalog.expect_update_table().returning_st(move |commit| {
            let (mut t, change) = (t.clone(), change.take());
            Box::pin(async move {
                if let Some(change) = change {
                    t.reload().await;
                    change(t.clone()).await;
                }
                t.catalog.update_table(received(commit)).await
            })
        });
        catalog
    }

    /// Adds delete files without the checks that writers need.
    pub(crate) async fn commit_deletes(&mut self, delete_files: Vec<DataFile>) {
        let tx = Transaction::new(&self.table);
        let tx = tx
            .row_delta()
            .add_unchecked_delete_files(delete_files)
            .apply(tx)
            .unwrap();
        self.table = tx.commit(self.catalog.as_ref()).await.unwrap();
    }

    /// The live entries of the current snapshot's data or delete manifests.
    pub(crate) async fn live(&self, content: ManifestContentType) -> Vec<ManifestEntryRef> {
        let snapshot = self.table.metadata().current_snapshot().unwrap();
        let list = self
            .table
            .manifest_list_reader(snapshot)
            .load()
            .await
            .unwrap();
        let mut entries = Vec::new();
        for file in list.entries().iter().filter(|m| m.content == content) {
            let manifest = self.table.manifest_reader().read(file).await.unwrap();
            entries.extend(manifest.entries().iter().filter(|e| e.is_alive()).cloned());
        }
        entries
    }

    pub(crate) async fn upgrade(&mut self, format_version: FormatVersion) {
        let tx = Transaction::new(&self.table);
        let tx = tx
            .upgrade_table_version()
            .set_format_version(format_version)
            .apply(tx)
            .unwrap();
        self.table = tx.commit(self.catalog.as_ref()).await.unwrap();
    }

    /// Scans every column plus row lineage, batches as the reader emits them.
    pub(crate) async fn lineage_batches(&self) -> Vec<RecordBatch> {
        self.table
            .scan()
            .select([
                "id",
                "value",
                RESERVED_COL_NAME_ROW_ID,
                RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER,
            ])
            .build()
            .unwrap()
            .to_arrow(ArrowReaderOptions::default())
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap()
    }

    pub(crate) async fn rows(&self) -> Vec<LineageRow> {
        lineage_rows(&self.lineage_batches().await)
    }

    pub(crate) async fn ids(&self) -> Vec<i32> {
        self.rows().await.into_iter().map(|row| row.0).collect()
    }
}

/// The rows of `batches`, sorted by `id`.
pub(crate) fn lineage_rows(batches: &[RecordBatch]) -> Vec<LineageRow> {
    let mut rows = Vec::new();
    for batch in batches {
        let long =
            |name: &str| cast(batch.column_by_name(name).unwrap(), &DataType::Int64).unwrap();
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>()
            .clone();
        let values = batch
            .column_by_name("value")
            .unwrap()
            .as_string::<i32>()
            .clone();
        let row_ids = long(RESERVED_COL_NAME_ROW_ID);
        let sequence_numbers = long(RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER);
        rows.extend(
            ids.iter()
                .zip(values.iter())
                .zip(row_ids.as_primitive::<Int64Type>().iter())
                .zip(sequence_numbers.as_primitive::<Int64Type>().iter())
                .map(|(((id, value), row_id), sequence_number)| {
                    let value = value.unwrap_or_default().to_string();
                    (id.unwrap(), value, row_id, sequence_number)
                }),
        );
    }
    rows.sort();
    rows
}
