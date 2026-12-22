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

use async_trait::async_trait;

use crate::TableUpdate::UpgradeFormatVersion;
use crate::error::invalid_data;
use crate::spec::{FormatVersion, MAIN_BRANCH};
use crate::table::Table;
use crate::transaction::action::{ActionCommit, StatelessAction};
use crate::transaction::snapshot::validate_required_snapshot;
use crate::{Result, TableRequirement};

/// A transaction action to upgrade a table's format version.
///
/// This action is used within a transaction to indicate that the
/// table's format version should be upgraded to a specified version.
/// The location remains optional until explicitly set via [`UpgradeFormatVersionAction::set_format_version`].
#[derive(Clone)]
pub struct UpgradeFormatVersionAction {
    format_version: Option<FormatVersion>,
    required_snapshot: Option<Option<i64>>,
}

impl UpgradeFormatVersionAction {
    /// Creates a new `UpgradeFormatVersionAction` with no version set.
    pub(crate) fn new() -> Self {
        UpgradeFormatVersionAction {
            format_version: None,
            required_snapshot: None,
        }
    }

    /// Sets the target format version for the upgrade.
    ///
    /// # Arguments
    ///
    /// * `format_version` - The version to upgrade the table format to.
    ///
    /// # Returns
    ///
    /// Returns the updated `UpgradeFormatVersionAction` with the format version set.
    pub fn set_format_version(mut self, format_version: FormatVersion) -> Self {
        self.format_version = Some(format_version);
        self
    }

    /// Require `snapshot_id` to still be the table's current snapshot, `None` for no snapshot.
    ///
    /// # Errors
    ///
    /// The commit fails with [`crate::CommitErrorKind::StaleSnapshot`], without retrying, if
    /// another snapshot is current.
    pub fn require_snapshot(mut self, snapshot_id: Option<i64>) -> Self {
        self.required_snapshot = Some(snapshot_id);
        self
    }
}

#[async_trait]
impl StatelessAction for UpgradeFormatVersionAction {
    async fn commit(&self, table: &Table) -> Result<ActionCommit> {
        validate_required_snapshot(table, self.required_snapshot)?;
        let format_version = self.format_version.ok_or_else(|| {
            invalid_data!("FormatVersion is not set for UpgradeFormatVersionAction!")
        })?;

        let requirements =
            self.required_snapshot
                .map(|snapshot_id| TableRequirement::RefSnapshotIdMatch {
                    r#ref: MAIN_BRANCH.to_string(),
                    snapshot_id,
                });
        Ok(ActionCommit::new(
            vec![UpgradeFormatVersion { format_version }],
            requirements.into_iter().collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use as_any::Downcast;

    use crate::spec::FormatVersion;
    use crate::test_utils::lakehouse::LocalTable;
    use crate::transaction::Transaction;
    use crate::transaction::action::{ActionEntry, ApplyTransactionAction};
    use crate::transaction::upgrade_format_version::UpgradeFormatVersionAction;
    use crate::{CommitErrorKind, ErrorKind};

    #[test]
    fn test_upgrade_format_version() {
        let table = crate::transaction::tests::make_v1_table();
        let tx = Transaction::new(&table);
        let tx = tx
            .upgrade_table_version()
            .set_format_version(FormatVersion::V2)
            .apply(tx)
            .unwrap();

        assert_eq!(tx.actions.len(), 1);

        let action = (*tx.actions[0])
            .downcast_ref::<ActionEntry<UpgradeFormatVersionAction>>()
            .unwrap()
            .action();

        assert_eq!(action.format_version, Some(FormatVersion::V2));
    }

    #[tokio::test]
    async fn test_upgrade_requires_the_given_snapshot() {
        let mut t = LocalTable::new(FormatVersion::V2).await;
        let upgrade = |t: &LocalTable| {
            let tx = Transaction::new(&t.table);
            let action = tx.upgrade_table_version();
            let action = action.set_format_version(FormatVersion::V3);
            let snapshot_id = t.table.metadata().current_snapshot_id();
            action.require_snapshot(snapshot_id).apply(tx).unwrap()
        };
        let append = |mut t: LocalTable| async move {
            t.append(&[(1, "a")]).await;
        };
        let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
        // The REST catalog only gets the requirements to check.
        for catalog in [t.racing_catalog(append), t.racing_rest_catalog(append)] {
            let err = upgrade(&t).commit(&catalog).await.err().unwrap();
            assert_eq!((err.kind(), err.retryable()), (stale, false));
            t.reload().await;
            assert_eq!(t.table.metadata().format_version(), FormatVersion::V2);
        }
        let table = upgrade(&t).commit(t.catalog.as_ref()).await.unwrap();
        assert_eq!(table.metadata().format_version(), FormatVersion::V3);
    }
}
