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

//! Leaves out what the Iceberg spec keeps out of Parquet files.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, ListArray, MapArray, RecordBatch, StructArray};
use arrow_schema::{ArrowError, DataType, Field, FieldRef, Fields, Schema, SchemaRef};

use crate::arrow::is_variant_field;
use crate::error::invalid_data;
use crate::{Error, ErrorKind, Result};

/// Converts batches of a table's Arrow schema to the columns that are stored in a file.
pub(super) struct StoredColumns {
    table_schema: SchemaRef,
    stored_schema: SchemaRef,
}

impl StoredColumns {
    pub(super) fn new(table_schema: SchemaRef) -> Result<Self> {
        let fields = stored_fields(table_schema.fields())?;
        if fields.is_empty() {
            return Err(only_unknown("The table"));
        }
        let stored_schema = Schema::new_with_metadata(fields, table_schema.metadata().clone());
        Ok(Self {
            table_schema,
            stored_schema: Arc::new(stored_schema),
        })
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        &self.stored_schema
    }

    pub(super) fn project(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        if !has_unknown(self.table_schema.fields()) {
            return Ok(batch.clone());
        }
        let (fields, columns) = stored_columns(
            self.table_schema.fields(),
            batch.schema_ref().fields(),
            batch.columns(),
        )?;
        let schema = Arc::new(Schema::new(fields));
        RecordBatch::try_new(schema, columns).map_err(mismatch)
    }
}

fn only_unknown(what: &str) -> Error {
    Error::new(
        ErrorKind::FeatureUnsupported,
        format!("{what} has only columns of type unknown, which Parquet files cannot store"),
    )
}

fn mismatch(error: ArrowError) -> Error {
    invalid_data!("The batch does not match the table schema").with_source(error)
}

fn has_unknown(fields: &Fields) -> bool {
    fields.iter().any(|field| is_unknown_in(field.data_type()))
}

fn is_unknown_in(data_type: &DataType) -> bool {
    match data_type {
        DataType::Null => true,
        DataType::Struct(fields) => has_unknown(fields),
        DataType::List(field) | DataType::Map(field, _) => is_unknown_in(field.data_type()),
        _ => false,
    }
}

fn stored_fields(fields: &Fields) -> Result<Fields> {
    fields
        .iter()
        .filter(|field| field.data_type() != &DataType::Null)
        .map(stored_field)
        .collect()
}

fn stored_field(field: &FieldRef) -> Result<FieldRef> {
    let data_type = match field.data_type() {
        // Parquet requires `value` in variants that are not shredded.
        DataType::Struct(fields) if is_variant_field(field) => DataType::Struct(
            fields
                .iter()
                .map(|field| field.as_ref().clone().with_nullable(false))
                .collect(),
        ),
        DataType::Struct(fields) => {
            let stored = stored_fields(fields)?;
            if stored.is_empty() {
                return Err(only_unknown(&format!("Column {}", field.name())));
            }
            DataType::Struct(stored)
        }
        DataType::List(element) => DataType::List(stored_element(field, element)?),
        DataType::Map(entries, sorted) => {
            let DataType::Struct(key_value) = entries.data_type() else {
                return Ok(field.clone());
            };
            let key_value = key_value
                .iter()
                .map(|element| stored_element(field, element))
                .collect::<Result<_>>()?;
            let entries = with_data_type(entries, DataType::Struct(key_value));
            DataType::Map(entries, *sorted)
        }
        _ => return Ok(field.clone()),
    };
    Ok(with_data_type(field, data_type))
}

fn stored_element(parent: &Field, element: &FieldRef) -> Result<FieldRef> {
    if element.data_type() == &DataType::Null {
        return Err(only_unknown(&format!("Column {}", parent.name())));
    }
    stored_field(element)
}

fn with_data_type(field: &Field, data_type: DataType) -> FieldRef {
    Arc::new(field.clone().with_data_type(data_type))
}

fn stored_columns(
    table_fields: &Fields,
    fields: &Fields,
    columns: &[ArrayRef],
) -> Result<(Vec<FieldRef>, Vec<ArrayRef>)> {
    if columns.len() != table_fields.len() {
        return Err(invalid_data!(
            "The batch has {} columns where the table schema has {}",
            columns.len(),
            table_fields.len()
        ));
    }
    let mut stored = (vec![], vec![]);
    for ((table_field, field), column) in table_fields.iter().zip(fields).zip(columns) {
        if table_field.data_type() == &DataType::Null {
            if column.logical_null_count() != column.len() {
                return Err(invalid_data!(
                    "Column {} of type unknown must be null",
                    table_field.name()
                ));
            }
            continue;
        }
        let column = stored_column(table_field.data_type(), column)?;
        stored
            .0
            .push(with_data_type(field, column.data_type().clone()));
        stored.1.push(column);
    }
    Ok(stored)
}

fn stored_column(table_type: &DataType, column: &ArrayRef) -> Result<ArrayRef> {
    if !is_unknown_in(table_type) {
        return Ok(column.clone());
    }
    let stored: ArrayRef = match (table_type, column.data_type()) {
        (DataType::Struct(table_fields), DataType::Struct(_)) => {
            Arc::new(stored_struct(table_fields, column.as_struct())?)
        }
        (DataType::List(table_element), DataType::List(_)) => {
            let (element, offsets, values, nulls) = column.as_list::<i32>().clone().into_parts();
            let values = stored_column(table_element.data_type(), &values)?;
            let element = with_data_type(&element, values.data_type().clone());
            Arc::new(ListArray::try_new(element, offsets, values, nulls).map_err(mismatch)?)
        }
        (DataType::Map(table_entries, _), DataType::Map(_, _)) => {
            let DataType::Struct(table_fields) = table_entries.data_type() else {
                return Ok(column.clone());
            };
            let (field, offsets, entries, nulls, sorted) = column.as_map().clone().into_parts();
            let entries = stored_struct(table_fields, &entries)?;
            let field = with_data_type(&field, entries.data_type().clone());
            Arc::new(MapArray::try_new(field, offsets, entries, nulls, sorted).map_err(mismatch)?)
        }
        (expected, found) => {
            return Err(invalid_data!(
                "The batch has a column of type {found} where the table schema has {expected}"
            ));
        }
    };
    Ok(stored)
}

fn stored_struct(table_fields: &Fields, column: &StructArray) -> Result<StructArray> {
    let (fields, columns) = stored_columns(table_fields, column.fields(), column.columns())?;
    StructArray::try_new(fields.into(), columns, column.nulls().cloned()).map_err(mismatch)
}
