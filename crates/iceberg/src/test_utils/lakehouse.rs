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
use arrow_array::{ArrayRef, Int32Array, RecordBatch, StringArray};
use arrow_cast::cast;
use arrow_schema::DataType;
use futures::TryStreamExt;
use tempfile::TempDir;

use crate::arrow::ArrowReaderOptions;
use crate::cow_rewrite::writer::write_replacement_batches;
use crate::io::LocalFsStorageFactory;
use crate::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalog, MemoryCatalogBuilder};
use crate::metadata_columns::{
    RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER, RESERVED_COL_NAME_ROW_ID,
};
use crate::spec::{
    DataFile, FormatVersion, NestedField, PartitionKey, PrimitiveType, Schema, SchemaRef, Struct,
    TableProperties, Type, UnboundPartitionSpec,
};
use crate::table::Table;
use crate::transaction::{ApplyTransactionAction, Transaction};
use crate::{Catalog, CatalogBuilder, NamespaceIdent, TableCreation};

/// `(id, value, _row_id, _last_updated_sequence_number)`.
pub(crate) type LineageRow = (i32, String, Option<i64>, Option<i64>);

/// A table with columns `id int, value string` and real Parquet files in a temp directory.
pub(crate) struct LocalTable {
    pub(crate) _dir: TempDir,
    pub(crate) catalog: MemoryCatalog,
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
        let schema = Schema::builder()
            .with_fields([
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                NestedField::optional(2, "value", Type::Primitive(PrimitiveType::String)).into(),
            ])
            .build()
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
            _dir: dir,
            catalog,
            table,
        }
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
        let schema = self.table.metadata().current_schema().clone();
        let mut files = self.write(schema, partition, vec![self.batch(rows)]).await;
        assert_eq!(files.len(), 1);
        let tx = Transaction::new(&self.table);
        let tx = tx
            .fast_append()
            .add_data_files(files.clone())
            .apply(tx)
            .unwrap();
        self.table = tx.commit(&self.catalog).await.unwrap();
        files.remove(0)
    }

    pub(crate) async fn upgrade(&mut self, format_version: FormatVersion) {
        let tx = Transaction::new(&self.table);
        let tx = tx
            .upgrade_table_version()
            .set_format_version(format_version)
            .apply(tx)
            .unwrap();
        self.table = tx.commit(&self.catalog).await.unwrap();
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
