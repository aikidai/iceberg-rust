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

//! Scans with literals outside the range of a column, with columns that some files do not have,
//! and with null checks on nested columns.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, Decimal128Array, Float32Array, Float64Array, Int32Array, Int64Array, ListArray,
    MapArray, RecordBatch, StringArray, StructArray, new_null_array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Schema as ArrowSchema};
use futures::TryStreamExt;
use parquet::arrow::ArrowWriter;

use crate::Result;
use crate::arrow::ArrowReaderOptions;
use crate::expr::PredicateOperator::{self, *};
use crate::expr::{BinaryExpression, Bind, BoundPredicate, Predicate, Reference};
use crate::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, Datum, FormatVersion, ListType, Literal,
    MapType, NestedField, PrimitiveType, Schema, Struct, StructType, TableProperties, Transform,
    Type, UnboundPartitionField, UnboundPartitionSpec,
};
use crate::table::Table;
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::{AddColumn, ApplyTransactionAction, Transaction};
use crate::transform::create_transform_function;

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

/// Every comparison of `column` with `literals`, and its negation.
fn comparisons(column: &str, literals: &[Datum]) -> Vec<Predicate> {
    let mut filters = vec![];
    for literal in literals {
        for op in [
            LessThan,
            LessThanOrEq,
            GreaterThan,
            GreaterThanOrEq,
            Eq,
            NotEq,
        ] {
            filters.push(compare(op, column, literal.clone()));
        }
        for other in literals {
            let set = || [literal.clone(), other.clone()];
            filters.push(Reference::new(column).is_in(set()));
            filters.push(Reference::new(column).is_not_in(set()));
        }
    }
    with_negated(filters)
}

fn with_negated(filters: Vec<Predicate>) -> Vec<Predicate> {
    let negated: Vec<_> = filters.iter().map(|filter| !filter.clone()).collect();
    filters.into_iter().chain(negated).collect()
}

/// `filters` have to select the same rows from `column` and from `copy`, which has equal values.
async fn assert_same_as_copy(
    table: &Table,
    column: &str,
    copy: &str,
    filters: impl Fn(&str) -> Vec<Predicate>,
) {
    for (filter, on_copy) in filters(column).into_iter().zip(filters(copy)) {
        let message = filter.to_string();
        let expected = matching(table, on_copy).await.unwrap();
        let found = matching(table, filter).await.unwrap();
        assert_eq!(found, expected, "{message}");
    }
}

/// The ID and the values of the narrow columns.
type NumberRow = (i32, (Option<f32>, Option<i32>));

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
    let batch = |rows: &[NumberRow]| {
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
    assert_same_as_copy(&t.table, "float", "double", |c| comparisons(c, &doubles)).await;
    let longs = [i64::MAX, i64::MIN, 1 << 31, -(1 << 31) - 1, 2].map(Datum::long);
    assert_same_as_copy(&t.table, "int", "long", |c| comparisons(c, &longs)).await;
}

/// Columns that were added later read as null or as their default in older files. Filters on them
/// have to find the same rows as filters on columns that always had these values.
#[tokio::test(flavor = "multi_thread")]
async fn test_filters_on_columns_missing_from_a_file() {
    const DEFAULT: i32 = 5;
    let types = [
        ("int", PrimitiveType::Int),
        ("string", PrimitiveType::String),
        ("float", PrimitiveType::Float),
        ("default", PrimitiveType::Int),
    ];
    let copies = types.iter().zip(2..).map(|((name, ty), id)| {
        NestedField::optional(id, format!("{name}_copy"), Type::Primitive(ty.clone()))
    });
    let id = NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int));
    let fields = std::iter::once(id).chain(copies).map(Arc::new);
    let schema = Schema::builder().with_fields(fields).build().unwrap();
    let mut t = LocalTable::with_schema(FormatVersion::V3, schema, None).await;

    let batch = |t: &LocalTable, ids: std::ops::Range<i32>, is_old: bool| {
        let schema = arrow_schema(t);
        let present = |id: &i32| !is_old && id % 4 != 0;
        let columns = schema.fields().iter().map(|field| {
            let ids = ids.clone();
            match field.name().trim_end_matches("_copy") {
                "id" => Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
                "int" => Arc::new(Int32Array::from_iter(
                    ids.map(|id| Some(id).filter(present)),
                )),
                "string" => Arc::new(StringArray::from_iter(
                    ids.map(|id| Some(id.to_string()).filter(|_| present(&id))),
                )),
                "float" => Arc::new(Float32Array::from_iter(ids.map(|id| {
                    let value = if id % 3 == 0 { f32::NAN } else { id as f32 };
                    Some(value).filter(|_| present(&id))
                }))),
                _ => Arc::new(Int32Array::from_iter_values(
                    ids.map(|id| if is_old { DEFAULT } else { id }),
                )),
            }
        });
        RecordBatch::try_new(Arc::new(schema.clone()), columns.collect()).unwrap()
    };
    t.append_batch(None, batch(&t, 0..5, true)).await;
    let tx = Transaction::new(&t.table);
    let update = types
        .into_iter()
        .fold(tx.update_schema(), |update, (name, ty)| {
            let ty = Type::Primitive(ty);
            update.add_column(if name == "default" {
                AddColumn::required(name, ty, Literal::int(DEFAULT))
            } else {
                AddColumn::optional(name, ty)
            })
        });
    let tx = update.apply(tx).unwrap();
    t.table = tx.commit(t.catalog.as_ref()).await.unwrap();
    for ids in [5..12, 12..13, 13..14] {
        t.append_batch(None, batch(&t, ids, false)).await;
    }

    let ints = [Datum::int(5), Datum::int(9)];
    for name in ["int", "default"] {
        let copy = format!("{name}_copy");
        assert_same_as_copy(&t.table, name, &copy, |c| comparisons(c, &ints)).await;
    }
    let strings = [Datum::string("1"), Datum::string("9")];
    assert_same_as_copy(&t.table, "string", "string_copy", |c| {
        let starts = |prefix: &Datum| Reference::new(c).starts_with(prefix.clone());
        let not_starts = |prefix: &Datum| Reference::new(c).not_starts_with(prefix.clone());
        let prefixes = strings.iter().map(starts);
        let prefixes = prefixes.chain(strings.iter().map(not_starts));
        [comparisons(c, &strings), with_negated(prefixes.collect())].concat()
    })
    .await;
    let floats = [Datum::float(5.0_f32), Datum::float(9.0_f32)];
    assert_same_as_copy(&t.table, "float", "float_copy", |c| {
        let checks = vec![
            Reference::new(c).is_nan(),
            Reference::new(c).is_not_nan(),
            Reference::new(c).is_null(),
            Reference::new(c).is_not_null(),
        ];
        [comparisons(c, &floats), with_negated(checks)].concat()
    })
    .await;
}

/// The bounds of a type have no next value to project a filter to a partition with.
#[tokio::test(flavor = "multi_thread")]
async fn test_filters_at_the_limits_of_a_partitioned_column() {
    for transform in [Transform::Truncate(10), Transform::Bucket(4)] {
        let fields = ["id", "int", "long", "long_copy"].iter().zip(1..);
        let fields = fields.map(|(name, id)| {
            let is_long = name.starts_with("long");
            let ty = if is_long {
                PrimitiveType::Long
            } else {
                PrimitiveType::Int
            };
            NestedField::required(id, *name, Type::Primitive(ty)).into()
        });
        let schema = Schema::builder().with_fields(fields).build().unwrap();
        let source = |id: i32, name: &str| {
            UnboundPartitionField::builder()
                .source_ids(vec![id])
                .name(format!("{name}_part"))
                .transform(transform)
                .build()
                .unwrap()
        };
        let spec = UnboundPartitionSpec::builder()
            .add_partition_fields([source(2, "int"), source(3, "long")])
            .unwrap()
            .build();
        let mut t = LocalTable::with_schema(FormatVersion::V3, schema, Some(spec)).await;
        let function = create_transform_function(&transform).unwrap();
        let ints = [i32::MAX, i32::MAX - 9, 0, -1, i32::MIN + 10];
        for (id, int) in (0..).zip(ints) {
            let long = i64::from(int);
            let batch = RecordBatch::try_new(Arc::new(arrow_schema(&t)), vec![
                Arc::new(Int32Array::from(vec![id])) as ArrayRef,
                Arc::new(Int32Array::from(vec![int])),
                Arc::new(Int64Array::from(vec![long])),
                Arc::new(Int64Array::from(vec![long])),
            ]);
            let partition = [Datum::int(int), Datum::long(long)].map(|value| {
                let value = function.transform_literal_result(&value).unwrap();
                Some(Literal::Primitive(value.literal().clone()))
            });
            let partition = Some(Struct::from_iter(partition));
            t.append_batch(partition, batch.unwrap()).await;
        }
        let of_int = [i32::MAX, i32::MIN, i32::MIN + 1].map(Datum::long);
        let of_long = [i64::MAX, i64::MIN, i64::MIN + 1].map(Datum::long);
        for (name, literals) in [("int", of_int), ("long", of_long)] {
            let filters = |c: &str| comparisons(c, &literals);
            assert_same_as_copy(&t.table, name, "long_copy", filters).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_filters_at_the_limits_of_a_partitioned_decimal() {
    let (precision, scale) = (9, 2);
    let decimal = |mantissa| Datum::decimal_from_mantissa(mantissa, precision, scale).unwrap();
    // 7 does not divide the first value that is too large, so its multiple below still fits.
    for width in [10, 7] {
        let fields = ["id", "value", "copy"].iter().zip(1..).map(|(name, id)| {
            let ty = if id == 1 {
                PrimitiveType::Int
            } else {
                PrimitiveType::Decimal { precision, scale }
            };
            NestedField::required(id, *name, Type::Primitive(ty)).into()
        });
        let schema = Schema::builder().with_fields(fields).build().unwrap();
        let transform = Transform::Truncate(width);
        let field = UnboundPartitionField::builder()
            .source_ids(vec![2])
            .name("part".to_string())
            .transform(transform)
            .build()
            .unwrap();
        let spec = UnboundPartitionSpec::builder().add_partition_field(field);
        let spec = spec.unwrap().build();
        let mut t = LocalTable::with_schema(FormatVersion::V3, schema, Some(spec)).await;
        let function = create_transform_function(&transform).unwrap();
        for (id, mantissa) in (0..).zip([999_999_999, 999_999_980, 5, 0, -5, -999_999_980]) {
            let values = Decimal128Array::from(vec![mantissa]);
            let values = values.with_precision_and_scale(precision as u8, scale as i8);
            let values = Arc::new(values.unwrap()) as ArrayRef;
            let batch = RecordBatch::try_new(Arc::new(arrow_schema(&t)), vec![
                Arc::new(Int32Array::from(vec![id])) as ArrayRef,
                values.clone(),
                values,
            ]);
            let partition = function.transform_literal_result(&decimal(mantissa));
            let partition = Literal::Primitive(partition.unwrap().literal().clone());
            t.append_batch(Some(Struct::from_iter([Some(partition)])), batch.unwrap())
                .await;
        }
        let literals = [999_999_999, 999_999_998, 5, -5, -999_999_998, -999_999_999].map(decimal);
        let filters = |c: &str| comparisons(c, &literals);
        assert_same_as_copy(&t.table, "value", "copy", filters).await;
    }
}

/// A required field of an optional struct is null where the struct is.
#[test]
fn test_required_field_of_an_optional_struct_can_be_null() {
    let int = || Type::Primitive(PrimitiveType::Int);
    let inner = |id: i32| {
        Type::Struct(StructType::new(vec![
            NestedField::required(id, "a", int()).into(),
        ]))
    };
    let schema = Schema::builder()
        .with_fields([
            NestedField::optional(1, "optional", inner(3)).into(),
            NestedField::required(2, "required", inner(4)).into(),
        ])
        .build()
        .unwrap();
    let schema = Arc::new(schema);
    let too_large = || Datum::long(i64::MAX);
    for (parent, is_known) in [("optional", false), ("required", true)] {
        let column = || Reference::new(format!("{parent}.a"));
        for (filter, expected) in [
            (column().less_than(too_large()), BoundPredicate::AlwaysTrue),
            (
                column().not_equal_to(too_large()),
                BoundPredicate::AlwaysTrue,
            ),
            (
                column().is_not_in([too_large(), Datum::long(i64::MIN)]),
                BoundPredicate::AlwaysTrue,
            ),
            (column().is_not_null(), BoundPredicate::AlwaysTrue),
            (column().is_null(), BoundPredicate::AlwaysFalse),
        ] {
            let bound = filter.bind(schema.clone(), true).unwrap();
            assert_eq!(bound == expected, is_known, "{parent}: {bound}");
        }
    }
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

type Matches = Box<dyn Fn(i32) -> bool>;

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
        let cases: Vec<(Predicate, Matches)> = vec![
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
