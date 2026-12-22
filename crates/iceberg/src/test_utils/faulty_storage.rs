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
use std::time::Duration;

use bytes::Bytes;
use futures::stream::BoxStream;

use crate::Result;
use crate::io::{
    FileIOBuilder, FileMetadata, FileRead, FileWrite, InputFile, LocalFsStorage, OutputFile,
    Storage, StorageConfig, StorageFactory,
};
use crate::table::Table;

/// What reading a chosen file of a [`faulty_table`] does.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) enum Fault {
    Panic { after_ms: u64 },
    Stall,
}

/// Local files, except that reading `path` ends in `fault`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct FaultyStorage {
    path: String,
    fault: Fault,
}

/// Returns `table` with a storage where reading `path` ends in `fault`.
pub(crate) fn faulty_table(table: &Table, path: &str, fault: Fault) -> Table {
    let storage = FaultyStorage {
        path: path.to_string(),
        fault,
    };
    Table::builder()
        .file_io(FileIOBuilder::new(Arc::new(storage)).build())
        .metadata(table.metadata_ref())
        .identifier(table.identifier().clone())
        .runtime(table.runtime().clone())
        .build()
        .unwrap()
}

impl FaultyStorage {
    async fn check(&self, path: &str) {
        if path == self.path {
            match self.fault {
                Fault::Panic { after_ms } => {
                    tokio::time::sleep(Duration::from_millis(after_ms)).await;
                    panic!("injected panic while reading {path}");
                }
                Fault::Stall => std::future::pending().await,
            }
        }
    }
}

#[typetag::serde(name = "test_faulty_storage_factory")]
impl StorageFactory for FaultyStorage {
    fn build(&self, _config: &StorageConfig) -> Result<Arc<dyn Storage>> {
        Ok(Arc::new(self.clone()))
    }
}

#[async_trait::async_trait]
#[typetag::serde(name = "test_faulty_storage")]
impl Storage for FaultyStorage {
    async fn exists(&self, path: &str) -> Result<bool> {
        LocalFsStorage.exists(path).await
    }

    async fn metadata(&self, path: &str) -> Result<FileMetadata> {
        LocalFsStorage.metadata(path).await
    }

    async fn read(&self, path: &str) -> Result<Bytes> {
        self.check(path).await;
        LocalFsStorage.read(path).await
    }

    async fn reader(&self, path: &str) -> Result<Box<dyn FileRead>> {
        self.check(path).await;
        LocalFsStorage.reader(path).await
    }

    async fn write(&self, path: &str, bs: Bytes) -> Result<()> {
        LocalFsStorage.write(path, bs).await
    }

    async fn writer(&self, path: &str) -> Result<Box<dyn FileWrite>> {
        LocalFsStorage.writer(path).await
    }

    async fn delete(&self, path: &str) -> Result<()> {
        LocalFsStorage.delete(path).await
    }

    async fn delete_prefix(&self, path: &str) -> Result<()> {
        LocalFsStorage.delete_prefix(path).await
    }

    async fn delete_stream(&self, paths: BoxStream<'static, String>) -> Result<()> {
        LocalFsStorage.delete_stream(paths).await
    }

    fn new_input(&self, path: &str) -> Result<InputFile> {
        Ok(InputFile::new(Arc::new(self.clone()), path.to_string()))
    }

    fn new_output(&self, path: &str) -> Result<OutputFile> {
        Ok(OutputFile::new(Arc::new(self.clone()), path.to_string()))
    }
}
