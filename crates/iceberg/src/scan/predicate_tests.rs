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

//! Scans with literals outside the range of a column, and with null checks on nested columns.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, Float32Array, Float64Array, Int32Array, Int64Array, ListArray, MapArray, RecordBatch,
    StringArray, StructArray, new_null_array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Schema as ArrowSchema};
use futures::TryStreamExt;
use parquet::arrow::ArrowWriter;

use crate::Result;
use crate::arrow::ArrowReaderOptions;
use crate::expr::PredicateOperator::{self, *};
use crate::expr::{BinaryExpression, Predicate, Reference};
use crate::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, Datum, FormatVersion, ListType, MapType,
    NestedField, PrimitiveType, Schema, Struct, StructType, TableProperties, Type,
};
use crate::table::Table;
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::{AddColumn, ApplyTransactionAction, Transaction};

/// The IDs of the rows that match `filter`, read with and without skipping rows by statistics.
async fn matching(table: &Table, filter: Predicate) -> Result<Vec<i32>> {
    let mut results = vec![];
    for pruning in [false, true] {
        let options = ArrowReaderOptions::builder()
            .with_row_group_filtering_enabled(pruning)
            .with_row_selection_enabled(pruning)
            .with_bloom_filter_enabled(pruning)
            .build();
        let scan = table.scan().select(["id"]).with_filter(filter.clone());
        let batches = scan.build()?.to_arrow(options).await?;
        let batches: Vec<_> = batches.try_collect().await?;
        let ids = batches
            .iter()
            .flat_map(|batch| batch.column(0).as_primitive::<Int32Type>().values());
        let mut ids: Vec<i32> = ids.copied().collect();
        ids.sort_unstable();
        results.push(ids);
    }
    assert_eq!(results[0], results[1], "{filter}");
    Ok(results.remove(0))
}

fn compare(op: PredicateOperator, column: &str, literal: Datum) -> Predicate {
    Predicate::Binary(BinaryExpression::new(op, Reference::new(column), literal))
}

/// Every comparison with `literals` has to select the same rows from a column and from a copy of
/// it in a wider type, where the literals are in range.
async fn assert_same_as_wide_column(table: &Table, narrow: &str, wide: &str, literals: &[Datum]) {
    let mut filters: Vec<Box<dyn Fn(&str) -> Predicate>> = vec![];
    for literal in literals {
        for op in [
            LessThan,
            LessThanOrEq,
            GreaterThan,
            GreaterThanOrEq,
            Eq,
            NotEq,
        ] {
            let literal = literal.clone();
            filters.push(Box::new(move |column| compare(op, column, literal.clone())));
        }
        for other in literals {
            let set = [literal.clone(), other.clone()];
            let same = set.clone();
            filters.push(Box::new(move |column| {
                Reference::new(column).is_in(set.clone())
            }));
            filters.push(Box::new(move |column| {
                Reference::new(column).is_not_in(same.clone())
            }));
        }
    }
    for filter in filters {
        for negated in [false, true] {
            let [narrow, wide] = [narrow, wide].map(|column| {
                let filter = filter(column);
                if negated { !filter } else { filter }
            });
            let expected = matching(table, wide).await.unwrap();
            let message = narrow.to_string();
            assert_eq!(
                matching(table, narrow).await.unwrap(),
                expected,
                "{message}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_literals_out_of_the_range_of_a_column() {
    let fields = [
        ("id", PrimitiveType::Int),
        ("float", PrimitiveType::Float),
        ("double", PrimitiveType::Double),
        ("int", PrimitiveType::Int),
        ("long", PrimitiveType::Long),
    ];
    let fields = fields
        .into_iter()
        .zip(1..)
        .map(|((name, ty), id)| NestedField::optional(id, name, Type::Primitive(ty)).into());
    let schema = Schema::builder().with_fields(fields).build().unwrap();
    let mut t = LocalTable::with_schema(FormatVersion::V2, schema, None).await;
    let rows = [
        (Some(f32::INFINITY), Some(i32::MAX)),
        (Some(f32::NEG_INFINITY), Some(i32::MIN)),
        (Some(f32::NAN), Some(0)),
        (None, None),
        (Some(f32::MAX), Some(1)),
        (Some(f32::MIN), Some(-1)),
        (Some(1.5), Some(2)),
    ];
    let arrow: ArrowSchema = t
        .table
        .metadata()
        .current_schema()
        .as_ref()
        .try_into()
        .unwrap();
    let batch = |rows: &[(i32, (Option<f32>, Option<i32>))]| {
        let ids = rows.iter().map(|row| row.0);
        let floats = || rows.iter().map(|row| row.1.0);
        let ints = || rows.iter().map(|row| row.1.1);
        RecordBatch::try_new(Arc::new(arrow.clone()), vec![
            Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
            Arc::new(Float32Array::from_iter(floats())),
            Arc::new(Float64Array::from_iter(floats().map(|v| v.map(f64::from)))),
            Arc::new(Int32Array::from_iter(ints())),
            Arc::new(Int64Array::from_iter(ints().map(|v| v.map(i64::from)))),
        ])
        .unwrap()
    };
    let rows: Vec<_> = (0..).zip(rows).collect();
    t.append_batch(None, batch(&rows)).await;
    // One value per file, so that a wrong bound skips a whole file.
    for row in rows {
        t.append_batch(None, batch(&[row])).await;
    }

    let doubles = [f64::INFINITY, f64::NEG_INFINITY, 1e300, -1e300, 1.5].map(Datum::double);
    assert_same_as_wide_column(&t.table, "float", "double", &doubles).await;
    let longs = [i64::MAX, i64::MIN, 1 << 31, -(1 << 31) - 1, 2].map(Datum::long);
    assert_same_as_wide_column(&t.table, "int", "long", &longs).await;
}

fn nested_type(name: &str) -> Type {
    let int = Type::Primitive(PrimitiveType::Int);
    let string = Type::Primitive(PrimitiveType::String);
    match name {
        "struct" => Type::Struct(StructType::new(vec![
            NestedField::optional(5, "a", int).into(),
            NestedField::optional(6, "b", string).into(),
        ])),
        "list" => Type::List(ListType {
            element_field: NestedField::list_element(7, int, false).into(),
        }),
        _ => Type::Map(MapType {
            key_field: NestedField::map_key_element(8, string).into(),
            value_field: NestedField::map_value_element(9, int, false).into(),
        }),
    }
}

const NESTED: [&str; 3] = ["struct", "list", "map"];

/// A null for each `false` in `valid`, else a value whose own parts are partly null or empty.
fn nested_column(data_type: &DataType, valid: &[bool]) -> ArrayRef {
    let nulls = Some(NullBuffer::from(valid.to_vec()));
    // Every other valid list and map is empty.
    let lengths = valid
        .iter()
        .enumerate()
        .map(|(row, valid)| usize::from(*valid && row % 2 == 0));
    let offsets = OffsetBuffer::<i32>::from_lengths(lengths);
    let len = offsets.last() as usize;
    match data_type {
        DataType::Struct(fields) => {
            let columns = fields
                .iter()
                .map(|f| new_null_array(f.data_type(), valid.len()));
            Arc::new(StructArray::new(fields.clone(), columns.collect(), nulls))
        }
        DataType::List(field) => {
            let values = new_null_array(field.data_type(), len);
            Arc::new(ListArray::new(field.clone(), offsets, values, nulls))
        }
        DataType::Map(field, sorted) => {
            let DataType::Struct(fields) = field.data_type() else {
                unreachable!()
            };
            let keys = Arc::new(StringArray::from(vec!["k"; len]));
            let values = new_null_array(fields[1].data_type(), len);
            let entries = StructArray::new(fields.clone(), vec![keys, values], None);
            Arc::new(MapArray::new(
                field.clone(),
                offsets,
                entries,
                nulls,
                *sorted,
            ))
        }
        other => unreachable!("{other}"),
    }
}

/// Rows with these IDs. A nested column is null if the ID is divisible by 2, 3 or 5.
fn nested_batch(schema: &ArrowSchema, ids: std::ops::Range<i32>) -> RecordBatch {
    let columns = schema.fields().iter().map(|field| {
        let valid = |divisor| ids.clone().map(|id| id % divisor != 0).collect::<Vec<_>>();
        match field.name().as_str() {
            "id" => Arc::new(Int32Array::from_iter_values(ids.clone())) as ArrayRef,
            "struct" => nested_column(field.data_type(), &valid(2)),
            "list" => nested_column(field.data_type(), &valid(3)),
            _ => nested_column(field.data_type(), &valid(5)),
        }
    });
    RecordBatch::try_new(Arc::new(schema.clone()), columns.collect()).unwrap()
}

/// Checks null checks on every nested column of a table with the rows `ids`.
async fn assert_null_checks(
    table: &Table,
    ids: std::ops::Range<i32>,
    is_null: fn(&str, i32) -> bool,
) {
    let ids_where =
        |keep: &dyn Fn(i32) -> bool| ids.clone().filter(|id| keep(*id)).collect::<Vec<_>>();
    let id = || Reference::new("id");
    for name in NESTED {
        let null = || Reference::new(name).is_null();
        let not_null = || Reference::new(name).is_not_null();
        let cases: Vec<(Predicate, Box<dyn Fn(i32) -> bool>)> = vec![
            (null(), Box::new(move |id| is_null(name, id))),
            (not_null(), Box::new(move |id| !is_null(name, id))),
            (!null(), Box::new(move |id| !is_null(name, id))),
            (
                null().or(id().less_than(Datum::int(7))),
                Box::new(move |id| is_null(name, id) || id < 7),
            ),
            (
                id().greater_than(Datum::int(4)).and(not_null()),
                Box::new(move |id| id > 4 && !is_null(name, id)),
            ),
            (
                null()
                    .and(Reference::new("list").is_not_null())
                    .and(id().not_equal_to(Datum::int(8))),
                Box::new(move |id| is_null(name, id) && !is_null("list", id) && id != 8),
            ),
        ];
        for (filter, expected) in cases {
            let message = filter.to_string();
            let found = matching(table, filter).await.unwrap();
            assert_eq!(found, ids_where(&*expected), "{message}");
        }
    }
}

fn is_null(name: &str, id: i32) -> bool {
    let divisor = match name {
        "struct" => 2,
        "list" => 3,
        _ => 5,
    };
    id % divisor == 0
}

async fn nested_table() -> LocalTable {
    let nested = NESTED
        .iter()
        .zip(2..)
        .map(|(name, id)| NestedField::optional(id, *name, nested_type(name)));
    let id = NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int));
    let fields = std::iter::once(id).chain(nested).map(Arc::new);
    let schema = Schema::builder().with_fields(fields).build().unwrap();
    LocalTable::with_schema(FormatVersion::V2, schema, None).await
}

fn arrow_schema(t: &LocalTable) -> ArrowSchema {
    t.table
        .metadata()
        .current_schema()
        .as_ref()
        .try_into()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn test_null_checks_on_nested_columns() {
    let mut t = nested_table().await;
    let schema = arrow_schema(&t);
    t.append_batch(None, nested_batch(&schema, 0..40)).await;
    // Files where a column is always or never null.
    for id in 40..50 {
        t.append_batch(None, nested_batch(&schema, id..id + 1))
            .await;
    }
    assert_null_checks(&t.table, 0..50, is_null).await;

    let tx = Transaction::new(&t.table);
    let tx = tx
        .update_schema()
        .delete_column("struct.a")
        .apply(tx)
        .unwrap();
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
    let schema = arrow_schema(&t);
    t.append_batch(None, nested_batch(&schema, 50..60)).await;
    assert_null_checks(&t.table, 0..60, is_null).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_null_checks_on_nested_columns_missing_from_a_file() {
    let schema = Schema::builder()
        .with_fields([NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into()])
        .build()
        .unwrap();
    let mut t = LocalTable::with_schema(FormatVersion::V2, schema, None).await;
    let schema = arrow_schema(&t);
    t.append_batch(None, nested_batch(&schema, 0..10)).await;
    let tx = Transaction::new(&t.table);
    let update = NESTED.iter().fold(tx.update_schema(), |update, name| {
        update.add_column(AddColumn::optional(name, nested_type(name)))
    });
    let tx = update.apply(tx).unwrap();
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
    let schema = arrow_schema(&t);
    t.append_batch(None, nested_batch(&schema, 10..30)).await;
    assert_null_checks(&t.table, 0..30, |name, id| id < 10 || is_null(name, id)).await;
}

/// Files without field IDs, read by name mapping or by position.
#[tokio::test(flavor = "multi_thread")]
async fn test_null_checks_on_nested_columns_without_field_ids() {
    let mapping = r#"[{"field-id": 1, "names": ["id"]}, {"field-id": 2, "names": ["struct"]},
        {"field-id": 3, "names": ["list"]}, {"field-id": 4, "names": ["map"]}]"#;
    for mapping in [Some(mapping), None] {
        let mut t = nested_table().await;
        let batch = nested_batch(&without_ids(&arrow_schema(&t)), 0..40);
        let path = t._dir.path().join("no-ids.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let file = DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path(format!("file://{}", path.display()))
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(std::fs::metadata(&path).unwrap().len())
            .record_count(40)
            .partition(Struct::empty())
            .build()
            .unwrap();
        let tx = Transaction::new(&t.table);
        let mut tx = tx.fast_append().add_data_files([file]).apply(tx).unwrap();
        if let Some(mapping) = mapping {
            let key = TableProperties::PROPERTY_DEFAULT_NAME_MAPPING.to_string();
            let update = tx.update_table_properties().set(key, mapping.to_string());
            tx = update.apply(tx).unwrap();
        }
        t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
        assert_null_checks(&t.table, 0..40, is_null).await;
    }
}

fn without_ids(schema: &ArrowSchema) -> ArrowSchema {
    fn strip(field: &arrow_schema::FieldRef) -> arrow_schema::Field {
        let data_type = match field.data_type() {
            DataType::Struct(fields) => DataType::Struct(fields.iter().map(strip).collect()),
            DataType::List(element) => DataType::List(Arc::new(strip(element))),
            DataType::Map(entries, sorted) => DataType::Map(Arc::new(strip(entries)), *sorted),
            other => other.clone(),
        };
        arrow_schema::Field::new(field.name(), data_type, field.is_nullable())
    }
    ArrowSchema::new(schema.fields().iter().map(strip).collect::<Vec<_>>())
}

#[tokio::test]
async fn test_other_predicates_on_nested_columns_are_errors() {
    let mut t = nested_table().await;
    let schema = arrow_schema(&t);
    t.append_batch(None, nested_batch(&schema, 0..10)).await;
    for name in NESTED {
        let column = || Reference::new(name);
        for filter in [
            column().equal_to(Datum::int(1)),
            column().is_in([Datum::int(1), Datum::int(2)]),
            column().is_nan(),
        ] {
            assert!(matching(&t.table, filter).await.is_err());
        }
    }
}
