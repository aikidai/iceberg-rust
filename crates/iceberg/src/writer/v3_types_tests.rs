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

use std::sync::Arc;

use arrow_array::builder::BinaryBuilder;
use arrow_array::{
    Array, ArrayRef, BinaryArray, Int32Array, LargeBinaryArray, ListArray, MapArray, NullArray,
    RecordBatch, StringArray, StructArray, TimestampNanosecondArray,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use futures::TryStreamExt;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{LogicalType, Repetition};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::Type as ParquetType;
use parquet_geospatial::testing::wkb_point_xy;

use crate::ErrorKind;
use crate::arrow::{ArrowReaderOptions, UTC_TIME_ZONE};
use crate::expr::{Predicate, Reference};
use crate::spec::{
    DataFile, Datum, FormatVersion, ListType, Literal, MapType, NestedField, NestedFieldRef,
    PrimitiveType, Schema, Struct, StructType, Transform, Type, UnboundPartitionField,
    UnboundPartitionSpec, VariantType,
};
use crate::test_utils::lakehouse::LocalTable;
use crate::writer::file_writer::{FileWriterBuilder, ParquetWriterBuilder};

const DAY: i64 = 86_400_000_000_000;

/// A table with a required int column `id` (field ID 1) and `fields`.
async fn table(fields: Vec<NestedField>, spec: Option<UnboundPartitionSpec>) -> LocalTable {
    let id = NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int));
    let fields = std::iter::once(id).chain(fields).map(NestedFieldRef::from);
    let schema = Schema::builder().with_fields(fields).build().unwrap();
    LocalTable::with_schema(FormatVersion::V3, schema, spec).await
}

/// `columns` follow an `id` column that counts from 1.
fn batch(t: &LocalTable, columns: Vec<ArrayRef>) -> RecordBatch {
    let schema: ArrowSchema = t
        .table
        .metadata()
        .current_schema()
        .as_ref()
        .try_into()
        .unwrap();
    let ids = Int32Array::from_iter_values(1..=columns[0].len() as i32);
    let columns = std::iter::once(Arc::new(ids) as ArrayRef)
        .chain(columns)
        .collect();
    RecordBatch::try_new(Arc::new(schema), columns).unwrap()
}

async fn scan(t: &LocalTable, filter: Option<Predicate>) -> Vec<RecordBatch> {
    let mut scan = t.table.scan();
    if let Some(filter) = filter {
        scan = scan.with_filter(filter);
    }
    let scan = scan.build().unwrap();
    let stream = scan.to_arrow(ArrowReaderOptions::default()).await.unwrap();
    stream.try_collect().await.unwrap()
}

/// Appends `columns` and checks that a scan returns them.
async fn round_trip(t: &mut LocalTable, columns: Vec<ArrayRef>) -> DataFile {
    let written = batch(t, columns);
    let file = t.append_batch(None, written.clone()).await;
    let read = scan(t, None).await;
    assert_eq!(read.len(), 1);
    assert_eq!(read[0], written);
    file
}

fn parquet_schema(file: &DataFile) -> Arc<ParquetType> {
    let path = file.file_path().strip_prefix("file://").unwrap();
    let file = std::fs::File::open(path).unwrap();
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    builder.parquet_schema().root_schema_ptr()
}

fn nanos(values: &[Option<i64>], utc: bool) -> ArrayRef {
    let array = TimestampNanosecondArray::from(values.to_vec());
    if utc {
        Arc::new(array.with_timezone(UTC_TIME_ZONE))
    } else {
        Arc::new(array)
    }
}

#[tokio::test]
async fn test_nanosecond_timestamps() {
    let types = [
        (PrimitiveType::TimestampNs, false),
        (PrimitiveType::TimestamptzNs, true),
    ];
    for (ty, utc) in types {
        let ts = NestedField::optional(2, "ts", Type::Primitive(ty));
        let mut t = table(vec![ts], None).await;
        let values = [Some(1_510_871_468_000_001_001), None, Some(-1)];
        let file = round_trip(&mut t, vec![nanos(&values, utc)]).await;
        let datum = |nanos| {
            if utc {
                Datum::timestamptz_nanos(nanos)
            } else {
                Datum::timestamp_nanos(nanos)
            }
        };
        assert_eq!(file.lower_bounds()[&2], datum(-1));
        assert_eq!(file.upper_bounds()[&2], datum(1_510_871_468_000_001_001));
        assert_eq!(file.null_value_counts()[&2], 1);

        for (bound, rows) in [
            (1_510_871_468_000_001_000, 1),
            (1_510_871_468_000_001_001, 0),
            (-2, 2),
        ] {
            let filter = Reference::new("ts").greater_than(datum(bound));
            let read = scan(&t, Some(filter)).await;
            let found: usize = read.iter().map(|batch| batch.num_rows()).sum();
            assert_eq!(found, rows, "{bound}");
        }
    }
}

#[tokio::test]
async fn test_partition_by_nanosecond_timestamps() {
    let value = 2 * DAY + 3_600_000_000_001;
    for (transform, partition) in [
        (Transform::Identity, Literal::long(value)),
        (Transform::Day, Literal::date(2)),
        (Transform::Hour, Literal::int(49)),
        (Transform::Month, Literal::int(0)),
    ] {
        for (ty, utc) in [
            (PrimitiveType::TimestampNs, false),
            (PrimitiveType::TimestamptzNs, true),
        ] {
            let field = UnboundPartitionField::builder()
                .source_ids(vec![2])
                .name("p")
                .transform(transform)
                .build()
                .unwrap();
            let spec = UnboundPartitionSpec::builder().add_partition_field(field);
            let ts = NestedField::optional(2, "ts", Type::Primitive(ty));
            let mut t = table(vec![ts], Some(spec.unwrap().build())).await;
            let written = batch(&t, vec![nanos(&[Some(value)], utc)]);
            let partition = Struct::from_iter([Some(partition.clone())]);
            t.append_batch(Some(partition), written.clone()).await;

            let datum = |nanos| {
                if utc {
                    Datum::timestamptz_nanos(nanos)
                } else {
                    Datum::timestamp_nanos(nanos)
                }
            };
            let ts = Reference::new("ts");
            let found = scan(&t, Some(ts.clone().equal_to(datum(value)))).await;
            assert_eq!(found, vec![written], "{transform}");
            let other = ts.greater_than_or_equal_to(datum(value + 40 * DAY));
            let scan = t.table.scan().with_filter(other).build().unwrap();
            let files: Vec<_> = scan
                .plan_files()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            assert!(files.is_empty(), "{transform}");
        }
    }
}

#[tokio::test]
async fn test_unknown_columns_are_left_out_of_data_files() {
    let unknown = || Type::Primitive(PrimitiveType::Unknown);
    let nested = StructType::new(vec![
        NestedField::optional(4, "nothing", unknown()).into(),
        NestedField::optional(5, "a", Type::Primitive(PrimitiveType::Int)).into(),
    ]);
    let fields = vec![
        NestedField::optional(2, "nothing", unknown()),
        NestedField::optional(3, "s", Type::Struct(nested.clone())),
    ];
    let mut t = table(fields, None).await;
    let schema: ArrowSchema = t
        .table
        .metadata()
        .current_schema()
        .as_ref()
        .try_into()
        .unwrap();
    let DataType::Struct(fields) = schema.field(2).data_type().clone() else {
        panic!("not a struct");
    };
    let s = StructArray::new(
        fields,
        vec![
            Arc::new(NullArray::new(3)),
            Arc::new(Int32Array::from(vec![Some(1), None, None])),
        ],
        Some(NullBuffer::from(vec![true, true, false])),
    );
    let file = round_trip(&mut t, vec![Arc::new(NullArray::new(3)), Arc::new(s)]).await;
    let schema = parquet_schema(&file);
    let names = |ty: &ParquetType| -> Vec<String> {
        ty.get_fields()
            .iter()
            .map(|f| f.name().to_string())
            .collect()
    };
    assert_eq!(names(&schema), vec!["id", "s"]);
    assert_eq!(names(&schema.get_fields()[1]), vec!["a"]);
    assert!(!file.value_counts().contains_key(&2));

    let filter = Reference::new("nothing").is_null();
    let rows: usize = scan(&t, Some(filter))
        .await
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rows, 3);
}

#[tokio::test]
async fn test_columns_that_hold_only_unknown_are_refused() {
    let unknown = || Type::Primitive(PrimitiveType::Unknown);
    let nested = StructType::new(vec![NestedField::optional(3, "x", unknown()).into()]);
    let list = ListType::new(NestedField::list_element(3, unknown(), false).into());
    for ty in [Type::Struct(nested), Type::List(list)] {
        let t = table(vec![NestedField::optional(2, "c", ty)], None).await;
        let schema = t.table.metadata().current_schema().clone();
        let output = t
            .table
            .file_io()
            .new_output("file:///never/written")
            .unwrap();
        let writer = ParquetWriterBuilder::new(WriterProperties::default(), schema);
        let err = writer.build(output).await.err().unwrap();
        assert_eq!(err.kind(), ErrorKind::FeatureUnsupported);
        assert!(err.message().contains("Column c"), "{err}");
    }
}

/// Variants 5, 6 and so on, null where `present` is false.
fn variants(field: &Field, present: &[bool]) -> ArrayRef {
    let DataType::Struct(fields) = field.data_type() else {
        panic!("not a struct");
    };
    let mut value = BinaryBuilder::new();
    for i in 0..present.len() {
        value.append_value([0x0c, 5 + i as u8]);
    }
    let metadata = BinaryArray::from_iter_values(present.iter().map(|_| b"\x01\x00\x00"));
    let columns: Vec<ArrayRef> = vec![Arc::new(metadata), Arc::new(value.finish())];
    let nulls = NullBuffer::from(present.to_vec());
    Arc::new(StructArray::new(fields.clone(), columns, Some(nulls)))
}

fn assert_parquet_variant(ty: &ParquetType) {
    let info = ty.get_basic_info();
    assert_eq!(
        info.logical_type_ref(),
        Some(&LogicalType::variant(Some(1)))
    );
    let fields = ty.get_fields();
    assert_eq!(fields.len(), 2);
    for (field, name) in fields.iter().zip(["metadata", "value"]) {
        assert_eq!(field.name(), name);
        assert_eq!(field.get_basic_info().repetition(), Repetition::REQUIRED);
        assert!(!field.get_basic_info().has_id());
    }
}

#[tokio::test]
async fn test_variants() {
    let variant = || Type::Variant(VariantType);
    let list = ListType::new(NestedField::list_element(4, variant(), false).into());
    let map = MapType::new(
        NestedField::map_key_element(6, Type::Primitive(PrimitiveType::String)).into(),
        NestedField::map_value_element(7, variant(), false).into(),
    );
    let nested = StructType::new(vec![NestedField::optional(9, "v", variant()).into()]);
    let fields = vec![
        NestedField::optional(2, "v", variant()),
        NestedField::optional(3, "l", Type::List(list)),
        NestedField::optional(5, "m", Type::Map(map)),
        NestedField::optional(8, "s", Type::Struct(nested)),
    ];
    let mut t = table(fields, None).await;
    let schema: ArrowSchema = t
        .table
        .metadata()
        .current_schema()
        .as_ref()
        .try_into()
        .unwrap();

    let v = variants(schema.field(1), &[true, false, true]);
    let DataType::List(element) = schema.field(2).data_type().clone() else {
        panic!("not a list");
    };
    let values = variants(&element, &[true, false, true]);
    let offsets = OffsetBuffer::new(vec![0, 2, 2, 3].into());
    let l = ListArray::new(element, offsets.clone(), values, None);
    let DataType::Map(entries, _) = schema.field(3).data_type().clone() else {
        panic!("not a map");
    };
    let DataType::Struct(key_value) = entries.data_type().clone() else {
        panic!("not a struct");
    };
    let values = variants(&key_value[1], &[false, true, true]);
    let keys = Arc::new(StringArray::from(vec!["a", "b", "c"]));
    let key_value = StructArray::new(key_value, vec![keys, values], None);
    let m = MapArray::new(entries, offsets, key_value, None, false);
    let DataType::Struct(fields) = schema.field(4).data_type().clone() else {
        panic!("not a struct");
    };
    let inner = variants(&fields[0], &[true, false, true]);
    let nulls = NullBuffer::from(vec![true, true, false]);
    let s = StructArray::new(fields, vec![inner], Some(nulls));

    let file = round_trip(&mut t, vec![v, Arc::new(l), Arc::new(m), Arc::new(s)]).await;
    let schema = parquet_schema(&file);
    let fields = schema.get_fields();
    assert_parquet_variant(&fields[1]);
    assert_parquet_variant(&fields[2].get_fields()[0].get_fields()[0]);
    assert_parquet_variant(&fields[3].get_fields()[0].get_fields()[1]);
    assert_parquet_variant(&fields[4].get_fields()[0]);
    let table_schema = t.table.metadata().current_schema();
    for name in ["v", "l.element", "m.value", "s.v"] {
        let id = table_schema.field_id_by_name(name).unwrap();
        assert!(!file.lower_bounds().contains_key(&id), "{name}");
    }
}

#[tokio::test]
async fn test_geometry_and_geography() {
    for ty in [
        "\"geometry\"",
        "\"geometry(EPSG:3857)\"",
        "\"geography\"",
        "\"geography(OGC:CRS84, karney)\"",
    ] {
        let ty: PrimitiveType = serde_json::from_str(ty).unwrap();
        let shape = NestedField::optional(2, "shape", Type::Primitive(ty.clone()));
        let mut t = table(vec![shape], None).await;
        let (a, b) = (wkb_point_xy(1.0, 2.0), wkb_point_xy(3.0, -4.0));
        let points = LargeBinaryArray::from(vec![Some(a.as_slice()), None, Some(b.as_slice())]);
        round_trip(&mut t, vec![Arc::new(points)]).await;

        let live = t.live(crate::spec::ManifestContentType::Data).await;
        let file = live[0].data_file();
        if matches!(ty, PrimitiveType::Geometry(_)) {
            let corner = |x: f64, y: f64| [x.to_le_bytes(), y.to_le_bytes()].concat();
            let bytes = |bound: &Datum| bound.to_bytes().unwrap().to_vec();
            assert_eq!(bytes(&file.lower_bounds()[&2]), corner(1.0, -4.0));
            assert_eq!(bytes(&file.upper_bounds()[&2]), corner(3.0, 2.0));
        } else {
            assert!(!file.lower_bounds().contains_key(&2));
        }
        let filter = Reference::new("shape").is_not_null();
        let rows: usize = scan(&t, Some(filter))
            .await
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(rows, 2);
    }
}
