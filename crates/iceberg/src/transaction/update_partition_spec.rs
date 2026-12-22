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

use crate::error::{Result, invalid_data};
use crate::spec::{
    FormatVersion, MAIN_BRANCH, PartitionField, Transform, UnboundPartitionField,
    UnboundPartitionSpec,
};
use crate::table::Table;
use crate::transaction::Transaction;
use crate::transaction::action::{ActionCommit, StatelessAction};
use crate::transaction::snapshot::validate_required_snapshot;
use crate::{TableRequirement, TableUpdate};

#[derive(Clone, Debug)]
enum Change {
    Add {
        name: String,
        source: String,
        transform: Transform,
    },
    Remove {
        name: String,
    },
    Rename {
        name: String,
        new_name: String,
    },
}

/// Changes the partition spec that new data files are written with.
///
/// Changes are applied in the order they were made. Existing data files keep their spec.
#[derive(Clone, Debug)]
pub struct UpdatePartitionSpecAction {
    changes: Vec<Change>,
    required_snapshot: Option<Option<i64>>,
}

impl UpdatePartitionSpecAction {
    pub(crate) fn new() -> Self {
        Self {
            changes: vec![],
            required_snapshot: None,
        }
    }

    /// Partition by `transform` of the column `source`, as the last partition field.
    pub fn add_field(
        mut self,
        name: impl Into<String>,
        source: impl Into<String>,
        transform: Transform,
    ) -> Self {
        self.changes.push(Change::Add {
            name: name.into(),
            source: source.into(),
            transform,
        });
        self
    }

    /// Stop partitioning by the partition field `name`.
    ///
    /// In format version 1 the field stays, with a [`Transform::Void`] transform.
    pub fn remove_field(mut self, name: impl Into<String>) -> Self {
        self.changes.push(Change::Remove { name: name.into() });
        self
    }

    /// Rename the partition field `name`.
    pub fn rename_field(mut self, name: impl Into<String>, new_name: impl Into<String>) -> Self {
        self.changes.push(Change::Rename {
            name: name.into(),
            new_name: new_name.into(),
        });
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

    fn new_fields(&self, table: &Table) -> Result<Vec<UnboundPartitionField>> {
        let metadata = table.metadata();
        let mut fields: Vec<UnboundPartitionField> = metadata
            .default_partition_spec()
            .fields()
            .iter()
            .cloned()
            .map(PartitionField::into_unbound)
            .collect();
        for change in &self.changes {
            match change {
                Change::Add {
                    name,
                    source,
                    transform,
                } => add(table, &mut fields, name, source, *transform)?,
                Change::Remove { name } => {
                    let index = position(&fields, name)?;
                    if metadata.format_version() == FormatVersion::V1 {
                        fields[index] = with(&fields[index], name.clone(), Transform::Void)?;
                    } else {
                        fields.remove(index);
                    }
                }
                Change::Rename { name, new_name } => {
                    let index = position(&fields, name)?;
                    free_name(&mut fields, new_name)?;
                    let transform = fields[index].transform();
                    fields[index] = with(&fields[index], new_name.clone(), transform)?;
                }
            }
        }
        Ok(fields)
    }
}

fn add(
    table: &Table,
    fields: &mut Vec<UnboundPartitionField>,
    name: &str,
    source: &str,
    transform: Transform,
) -> Result<()> {
    if transform == Transform::Void {
        return Err(invalid_data!(
            "Cannot add partition field {name} with a void transform"
        ));
    }
    let source_id = table
        .metadata()
        .current_schema()
        .field_by_name(source)
        .ok_or_else(|| invalid_data!("Cannot partition by {source}: there is no such column"))?
        .id;
    if let Some(existing) = fields.iter().find(|field| {
        field.source_ids() == [source_id]
            && field.transform().dedup_name() == transform.dedup_name()
    }) {
        return Err(invalid_data!(
            "Cannot add partition field {name}: {} already partitions by {source}",
            existing.name()
        ));
    }
    free_name(fields, name)?;
    fields.push(
        UnboundPartitionField::builder()
            .source_ids(vec![source_id])
            .name(name)
            .transform(transform)
            .build()?,
    );
    Ok(())
}

/// The index of the field `name` that is not void.
fn position(fields: &[UnboundPartitionField], name: &str) -> Result<usize> {
    fields
        .iter()
        .position(|field| field.name() == name && field.transform() != Transform::Void)
        .ok_or_else(|| invalid_data!("Cannot find partition field {name}"))
}

/// Renames a void field called `name`, which a removal in format version 1 leaves behind.
fn free_name(fields: &mut [UnboundPartitionField], name: &str) -> Result<()> {
    if let Some(field) = fields.iter_mut().find(|field| field.name() == name) {
        let (Transform::Void, Some(id)) = (field.transform(), field.field_id()) else {
            return Err(invalid_data!("Partition field {name} already exists"));
        };
        *field = with(field, format!("{name}_{id}"), Transform::Void)?;
    }
    Ok(())
}

fn with(
    field: &UnboundPartitionField,
    name: String,
    transform: Transform,
) -> Result<UnboundPartitionField> {
    UnboundPartitionField::builder()
        .source_ids(field.source_ids().to_vec())
        .field_id_opt(field.field_id())
        .name(name)
        .transform(transform)
        .build()
}

#[async_trait]
impl StatelessAction for UpdatePartitionSpecAction {
    async fn commit(&self, table: &Table) -> Result<ActionCommit> {
        validate_required_snapshot(table, self.required_snapshot)?;
        let metadata = table.metadata();
        let current = metadata.default_partition_spec();
        let spec = UnboundPartitionSpec {
            spec_id: None,
            fields: self.new_fields(table)?,
        };

        let updates = vec![TableUpdate::AddSpec { spec }, TableUpdate::SetDefaultSpec {
            spec_id: -1,
        }];
        let updated = Transaction::update_table_metadata(table.clone(), &updates)?;
        if updated.metadata().default_partition_spec_id() == current.spec_id() {
            return Ok(ActionCommit::new(vec![], vec![]));
        }

        let mut requirements = vec![
            TableRequirement::UuidMatch {
                uuid: metadata.uuid(),
            },
            TableRequirement::DefaultSpecIdMatch {
                default_spec_id: current.spec_id(),
            },
            TableRequirement::LastAssignedPartitionIdMatch {
                last_assigned_partition_id: metadata.last_partition_id(),
            },
        ];
        if self.required_snapshot.is_some() {
            requirements.push(TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: metadata.current_snapshot_id(),
            });
        }
        Ok(ActionCommit::new(updates, requirements))
    }
}
