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

//! What a scan returns when one of its background tasks panics, is cancelled or fails.

use std::time::Duration;

use futures::{StreamExt, TryStreamExt};
use tokio::time::timeout;

use crate::arrow::ArrowReaderOptions;
use crate::delete_file_index::PANIC_WHEN_INDEXED;
use crate::runtime::Runtime;
use crate::spec::{FormatVersion, ManifestContentType};
use crate::table::Table;
use crate::test_utils::faulty_storage::{Fault, faulty_table};
use crate::test_utils::lakehouse::LocalTable;
use crate::transaction::snapshot::current_manifests;
use crate::{Error, ErrorKind, Result};

/// Three appends of two rows; an equality delete removes the row with ID 1.
async fn table_with_a_delete() -> LocalTable {
    let mut t = LocalTable::new(FormatVersion::V2).await;
    for id in [1, 3, 5] {
        t.append(&[(id, "a"), (id + 1, "b")]).await;
    }
    let delete = t.equality_deletes(None, &[1]).await;
    t.commit_deletes(vec![delete]).await;
    t
}

async fn manifests(table: &Table, content: ManifestContentType) -> Vec<String> {
    let manifests = current_manifests(table).await.unwrap().into_iter();
    let manifests = manifests.filter(|manifest| manifest.content == content);
    manifests.map(|manifest| manifest.manifest_path).collect()
}

async fn within<T>(future: impl Future<Output = T>) -> T {
    let done = timeout(Duration::from_secs(20), future).await;
    done.expect("the scan hung")
}

async fn read(table: &Table) -> Result<usize> {
    let options = ArrowReaderOptions::builder().build();
    let batches = table.scan().build()?.to_arrow(options).await?;
    let batches: Vec<_> = batches.try_collect().await?;
    Ok(batches.iter().map(|batch| batch.num_rows()).sum())
}

/// Checks that every way to plan or read `table` fails, and that no planned file lacks its delete.
async fn assert_scan_fails(table: &Table) -> Error {
    let scan = table.scan().build().unwrap();
    let planned: Vec<_> = within(async { scan.plan_files().await.unwrap().collect().await }).await;
    assert!(planned.iter().any(|task| task.is_err()));
    for task in planned.iter().flatten() {
        assert_eq!(task.deletes().len(), 1);
    }
    let rewrite = within(async {
        let files = scan.plan_cow_rewrite_files().await?;
        files.try_collect::<Vec<_>>().await
    });
    assert!(rewrite.await.is_err());
    within(read(table)).await.unwrap_err()
}

#[tokio::test(flavor = "multi_thread")]
async fn test_panic_while_reading_a_manifest_fails_the_scan() {
    let t = table_with_a_delete().await;
    assert_eq!(within(read(&t.table)).await.unwrap(), 5);
    for content in [ManifestContentType::Data, ManifestContentType::Deletes] {
        for path in manifests(&t.table, content).await {
            // After 20 ms, the other manifests have been read.
            for after_ms in [0, 0, 0, 0, 20, 20, 20] {
                let fault = Fault::Panic { after_ms };
                assert_scan_fails(&faulty_table(&t.table, &path, fault)).await;
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_panic_while_indexing_deletes_fails_the_scan() {
    let mut t = table_with_a_delete().await;
    let mut delete = t.equality_deletes(None, &[3]).await;
    delete.file_path.push_str(PANIC_WHEN_INDEXED);
    t.commit_deletes(vec![delete]).await;
    for _ in 0..20 {
        assert_scan_fails(&t.table).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_unreadable_delete_manifest_never_yields_files_without_their_deletes() {
    let t = table_with_a_delete().await;
    let path = manifests(&t.table, ManifestContentType::Deletes)
        .await
        .remove(0);
    std::fs::remove_file(path.trim_start_matches("file://")).unwrap();
    for _ in 0..20 {
        // Without the cached manifest.
        let table = faulty_table(&t.table, "none", Fault::Stall);
        let error = assert_scan_fails(&table).await;
        assert!(format!("{error:?}").contains(&path), "{error:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_panic_while_reading_a_delete_file_fails_the_read() {
    for equality in [true, false] {
        let mut t = LocalTable::new(FormatVersion::V2).await;
        let data = t.append(&[(1, "a"), (2, "b")]).await;
        let delete = if equality {
            t.equality_deletes(None, &[1]).await
        } else {
            t.position_deletes(None, &[(data.file_path(), 0)]).await
        };
        for id in 3..10 {
            t.append(&[(id, "a")]).await;
        }
        t.commit_deletes(vec![delete.clone()]).await;
        assert_eq!(within(read(&t.table)).await.unwrap(), 8);
        for _ in 0..20 {
            let table = faulty_table(&t.table, delete.file_path(), Fault::Panic { after_ms: 0 });
            assert!(within(read(&table)).await.is_err());
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_missing_shared_equality_delete_file_fails_the_read() {
    let mut t = table_with_a_delete().await;
    let delete = t.equality_deletes(None, &[2]).await;
    t.commit_deletes(vec![delete.clone()]).await;
    let path = delete.file_path().trim_start_matches("file://");
    std::fs::remove_file(path).unwrap();
    let name = path.rsplit('/').next().unwrap();
    for _ in 0..200 {
        let error = within(read(&t.table)).await.unwrap_err();
        assert!(format!("{error:?}").contains(name), "{error:?}");
    }
}

#[test]
fn test_cancelled_tasks_fail_the_scan() {
    let runtime = || {
        let mut builder = tokio::runtime::Builder::new_multi_thread();
        builder.worker_threads(2).enable_all().build().unwrap()
    };
    let main = runtime();
    let t = main.block_on(table_with_a_delete());
    for stop_io in [true, false] {
        let (io, cpu) = (runtime(), runtime());
        let split = Runtime::new_with_split(&io, &cpu);
        let _running = if stop_io {
            io.shutdown_background();
            cpu
        } else {
            cpu.shutdown_background();
            io
        };
        let error = main.block_on(assert_scan_fails(&t.table.clone().with_runtime(split)));
        assert_eq!(error.kind(), ErrorKind::Unexpected);
    }
}

#[test]
fn test_dropping_the_stream_stops_its_tasks() {
    let main = tokio::runtime::Runtime::new().unwrap();
    let scans = tokio::runtime::Runtime::new().unwrap();
    let t = main.block_on(table_with_a_delete());
    let table = t.table.clone().with_runtime(Runtime::new(&scans));
    let stalled = main.block_on(manifests(&t.table, ManifestContentType::Data));
    let alive = || scans.metrics().num_alive_tasks();
    main.block_on(async {
        // The last manifest never arrives, so the scan yields two files and then waits.
        let table = faulty_table(&table, &stalled[2], Fault::Stall);
        let scan = table.scan().build().unwrap();
        let mut files = scan.plan_files().await.unwrap();
        for _ in 0..2 {
            assert!(within(files.next()).await.unwrap().is_ok());
        }
        assert!(futures::poll!(files.next()).is_pending());
        assert!(alive() > 0);
        drop(files);
        within(async {
            while alive() > 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await;
    });
}
