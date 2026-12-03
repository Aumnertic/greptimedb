// Copyright 2023 Greptime Team
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use api::v1::region::RegionRequestHeader;
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{Column, ScalarValue};
use datafusion_expr::expr::Cast;
use datafusion_expr::{
    BinaryExpr, Expr, FetchType, LogicalPlan, LogicalPlanBuilder, Operator, SkipType, TableScan,
};
use datatypes::arrow::datatypes::{
    DataType as ArrowDataType, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef,
};
use datatypes::arrow::ipc::{convert, writer};
use prost::Message;
use serde::{Deserialize, Serialize};
use store_api::region_engine::ScanColumnBinding;
use store_api::storage::{RegionId, TableId};

use crate::request::base64_serde;

/// Current wire version for Flight `GetFlightInfo` batch scan estimation payloads.
pub const BATCH_SCAN_ESTIMATE_WIRE_VERSION: u32 = 2;

const MAX_SCAN_ESTIMATE_CONJUNCTS: usize = 256;
const MAX_SCAN_ESTIMATE_OPERAND_BYTES: usize = 4 * 1024;
const MAX_SCAN_ESTIMATE_SORT_KEYS: usize = 256;
const MAX_FLIGHT_ESTIMATE_PLAN_BYTES: usize = 64 * 1024;
const MAX_FLIGHT_ESTIMATE_SCHEMA_BYTES: usize = 128 * 1024;
const MAX_FLIGHT_ESTIMATE_FIELD_COMPARISONS: usize = 256 * 1024;

/// In-memory request to estimate expected output rows for a batch of regions of one table
/// sharing the same remote scan subplan.
#[derive(Clone, Debug)]
pub struct BatchScanEstimateRequest {
    /// Optional request header carrying query context (snapshot fences, flow extensions, etc.).
    pub header: Option<RegionRequestHeader>,
    /// Expected table id that every target region must belong to.
    pub table_id: TableId,
    /// Captured Arrow schema of the table observed by the frontend planner.
    pub table_schema: ArrowSchemaRef,
    /// Stable column bindings in `table_schema` field order.
    pub column_bindings: Arc<[ScanColumnBinding]>,
    /// Target regions on this datanode to estimate.
    pub region_ids: Vec<RegionId>,
    /// Shared remote scan logical subplan (`MergeScanLogicalPlan::input()`).
    pub plan: Arc<LogicalPlan>,
    /// Absolute planning deadline on the current process's monotonic clock.
    pub deadline: Instant,
    /// Optional maximum metadata work units (SSTs / row groups) for this batch.
    pub max_work_units: Option<usize>,
}

impl BatchScanEstimateRequest {
    /// Preserves scan fetches as explicit limits since Substrait reads omit `TableScan.fetch`.
    pub fn plan_for_flight(&self) -> datafusion_common::Result<LogicalPlan> {
        self.plan
            .as_ref()
            .clone()
            .transform_up(|node| match node {
                LogicalPlan::TableScan(mut scan) if scan.fetch.is_some() => {
                    let fetch = scan.fetch.take();
                    let plan = LogicalPlanBuilder::from(LogicalPlan::TableScan(scan))
                        .limit(0, fetch)?
                        .build()?;
                    Ok(Transformed::yes(plan))
                }
                other => Ok(Transformed::no(other)),
            })
            .map(|plan| plan.data)
    }

    /// Builds a minimal empty-plan request for transport and forwarding tests.
    pub fn empty_for_test(table_id: TableId, region_ids: Vec<RegionId>, timeout: Duration) -> Self {
        Self {
            header: None,
            table_id,
            table_schema: Arc::new(ArrowSchema::empty()),
            column_bindings: Arc::default(),
            region_ids,
            plan: Arc::new(LogicalPlan::EmptyRelation(datafusion_expr::EmptyRelation {
                produce_one_row: false,
                schema: Arc::new(datafusion_common::DFSchema::empty()),
            })),
            deadline: Instant::now() + timeout,
            max_work_units: Some(128),
        }
    }
}

/// Static predicates and the per-region row cap shared by scan estimators.
#[derive(Debug)]
pub struct ValidatedScanSubplan {
    /// Deduplicated, unqualified conjuncts in scan order.
    pub filters: Vec<Expr>,
    /// The smallest fetch accepted by the scan estimator.
    pub per_region_limit: Option<usize>,
}

/// Accepts a single table scan under supported static predicates, column projections,
/// aliases and column sorts. A fetch can appear only above all explicit filters, and a
/// limit must have zero skip. Visits column references in wrappers and predicates.
pub fn validate_scan_estimate_plan<'a>(
    mut plan: &'a LogicalPlan,
    deadline: Instant,
    mut visit_column: impl FnMut(&'a str),
) -> Option<(ValidatedScanSubplan, &'a TableScan)> {
    let mut seen_filter = false;
    let mut per_region_limit = None;
    let mut predicates = Vec::new();
    let mut remaining_sort_keys = MAX_SCAN_ESTIMATE_SORT_KEYS;
    let mut cap_fetch = |fetch: usize| {
        per_region_limit = Some(per_region_limit.map_or(fetch, |bound: usize| bound.min(fetch)));
    };

    loop {
        if Instant::now() >= deadline {
            return None;
        }
        match plan {
            LogicalPlan::Limit(limit) => {
                if seen_filter || !matches!(limit.get_skip_type(), Ok(SkipType::Literal(0))) {
                    return None;
                }
                match limit.get_fetch_type().ok()? {
                    FetchType::Literal(Some(fetch)) => cap_fetch(fetch),
                    FetchType::Literal(None) => {}
                    _ => return None,
                }
                plan = &limit.input;
            }
            LogicalPlan::Sort(sort) => {
                if let Some(fetch) = sort.fetch {
                    if seen_filter {
                        return None;
                    }
                    cap_fetch(fetch);
                }
                remaining_sort_keys = remaining_sort_keys.checked_sub(sort.expr.len())?;
                for expr in &sort.expr {
                    if Instant::now() >= deadline {
                        return None;
                    }
                    let Expr::Column(col) = &expr.expr else {
                        return None;
                    };
                    if col.name.len() > MAX_SCAN_ESTIMATE_OPERAND_BYTES {
                        return None;
                    }
                    visit_column(&col.name);
                }
                plan = &sort.input;
            }
            LogicalPlan::SubqueryAlias(alias) => plan = &alias.input,
            LogicalPlan::Projection(proj) => {
                for expr in &proj.expr {
                    if Instant::now() >= deadline {
                        return None;
                    }
                    let column = match expr {
                        Expr::Column(col) => col,
                        Expr::Alias(alias) => match alias.expr.as_ref() {
                            Expr::Column(col) if !seen_filter || alias.name == col.name => col,
                            _ => return None,
                        },
                        _ => return None,
                    };
                    visit_column(&column.name);
                }
                plan = &proj.input;
            }
            LogicalPlan::Filter(filter) => {
                seen_filter = true;
                predicates.push(&filter.predicate);
                plan = &filter.input;
            }
            LogicalPlan::TableScan(scan) => {
                if let Some(fetch) = scan.fetch {
                    if seen_filter {
                        return None;
                    }
                    cap_fetch(fetch);
                }
                let filters = normalize_scan_predicates(
                    predicates.into_iter().chain(&scan.filters),
                    deadline,
                    &mut visit_column,
                )?;
                return (Instant::now() < deadline).then_some((
                    ValidatedScanSubplan {
                        filters,
                        per_region_limit,
                    },
                    scan,
                ));
            }
            _ => return None,
        }
    }
}

fn normalize_scan_predicates<'a>(
    predicates: impl IntoIterator<Item = &'a Expr>,
    deadline: Instant,
    visit_column: &mut impl FnMut(&'a str),
) -> Option<Vec<Expr>> {
    let mut pending = Vec::new();
    let mut seen = HashSet::new();
    let mut filters = Vec::new();
    let mut conjuncts = 0;
    for predicate in predicates {
        pending.push(predicate);
        while let Some(expr) = pending.pop() {
            // Every pending expression yields at least one conjunct. This also
            // bounds the split stack and any rehash of the deduplication set.
            if conjuncts + pending.len() >= MAX_SCAN_ESTIMATE_CONJUNCTS
                || Instant::now() >= deadline
            {
                return None;
            }
            if let Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::And,
                right,
            }) = expr
            {
                pending.push(right);
                pending.push(left);
                continue;
            }
            conjuncts += 1;
            let normalized = normalize_scan_conjunct(expr, visit_column)?;
            if seen.insert(normalized.clone()) {
                filters.push(normalized);
            }
        }
    }
    Some(filters)
}

// The estimators consume boolean constants, column null checks, time comparisons,
// and equality on the leading tag (including a lossless UTF-8 cast). Inspect the
// borrowed shape before copying any operands. The estimators use unqualified
// names and literal values, so expression metadata and diagnostic spans are omitted.
fn normalize_scan_conjunct<'a>(
    expr: &'a Expr,
    visit_column: &mut impl FnMut(&'a str),
) -> Option<Expr> {
    let mut normalize_column = |expr: &'a Expr| {
        let Expr::Column(col) = expr else {
            return None;
        };
        if col.name.len() > MAX_SCAN_ESTIMATE_OPERAND_BYTES {
            return None;
        }
        visit_column(&col.name);
        Some(Expr::Column(Column::new_unqualified(col.name.as_str())))
    };

    match expr {
        Expr::Literal(value @ ScalarValue::Boolean(_), _) => {
            Some(Expr::Literal(value.clone(), None))
        }
        Expr::IsNotNull(inner) => normalize_column(inner).map(Expr::is_not_null),
        Expr::BinaryExpr(binary)
            if matches!(
                binary.op,
                Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            ) =>
        {
            let (column, scalar, literal_first) =
                match (binary.left.as_ref(), binary.right.as_ref()) {
                    (column, Expr::Literal(scalar, _)) => (column, scalar, false),
                    (Expr::Literal(scalar, _), column) => (column, scalar, true),
                    _ => return None,
                };
            if !scan_literal_is_bounded(scalar) {
                return None;
            }
            let column = match column {
                Expr::Cast(cast)
                    if binary.op == Operator::Eq
                        && cast.field.data_type() == &ArrowDataType::Utf8 =>
                {
                    Expr::Cast(Cast::new(
                        Box::new(normalize_column(&cast.expr)?),
                        ArrowDataType::Utf8,
                    ))
                }
                _ => normalize_column(column)?,
            };
            let literal = Expr::Literal(scalar.clone(), None);
            let (left, right) = if literal_first {
                (literal, column)
            } else {
                (column, literal)
            };
            Some(Expr::BinaryExpr(BinaryExpr::new(
                Box::new(left),
                binary.op,
                Box::new(right),
            )))
        }
        _ => None,
    }
}

fn scan_literal_is_bounded(value: &ScalarValue) -> bool {
    match value {
        ScalarValue::FixedSizeList(_)
        | ScalarValue::List(_)
        | ScalarValue::LargeList(_)
        | ScalarValue::ListView(_)
        | ScalarValue::LargeListView(_)
        | ScalarValue::Struct(_)
        | ScalarValue::Map(_)
        | ScalarValue::Union(..)
        | ScalarValue::RunEndEncoded(..) => return false,
        ScalarValue::Dictionary(key, value)
            if key.as_ref() != &ArrowDataType::UInt32
                || !matches!(value.as_ref(), ScalarValue::Utf8(_)) =>
        {
            return false;
        }
        _ => {}
    }
    value.size() <= MAX_SCAN_ESTIMATE_OPERAND_BYTES
}

/// Wire payload carried inside `FlightDescriptor::cmd` for `GetFlightInfo` batch scan estimation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchScanEstimateWireRequest {
    /// Wire format version; receivers reject unknown versions cleanly.
    pub version: u32,
    /// Optional prost-encoded [`RegionRequestHeader`].
    #[serde(default)]
    pub header_bytes: Option<String>,
    /// Expected table id for all target regions.
    pub table_id: TableId,
    /// Arrow IPC flatbuffer schema message bytes.
    #[serde(with = "base64_serde::bytes")]
    pub schema_ipc_bytes: Vec<u8>,
    /// Stable column bindings in the captured Arrow schema's field order.
    #[serde(default)]
    pub column_bindings: Vec<ScanColumnBinding>,
    /// Target region ids encoded as `u64`.
    pub region_ids: Vec<u64>,
    /// Shared Substrait-encoded logical plan bytes.
    #[serde(with = "base64_serde::bytes")]
    pub substrait_plan: Vec<u8>,
    /// Remaining planning timeout budget in microseconds.
    pub timeout_micros: u64,
    /// Optional maximum metadata work units for this batch.
    #[serde(default)]
    pub max_work_units: Option<usize>,
}

impl BatchScanEstimateWireRequest {
    /// Builds a wire request from a [`BatchScanEstimateRequest`] and its encoded Substrait plan.
    pub fn try_new(
        request: &BatchScanEstimateRequest,
        substrait_plan: Vec<u8>,
    ) -> Result<Self, String> {
        let header_bytes = request.header.as_ref().map(|header| {
            base64::Engine::encode(
                &base64::engine::general_purpose::STANDARD,
                header.encode_to_vec(),
            )
        });
        let schema_ipc_bytes = encode_arrow_schema_ipc(request.table_schema.as_ref())?;
        let region_ids = request.region_ids.iter().map(|id| id.as_u64()).collect();
        let column_bindings = request.column_bindings.to_vec();
        let remaining = request.deadline.saturating_duration_since(Instant::now());
        let timeout_micros = u64::try_from(remaining.as_micros()).unwrap_or(u64::MAX);

        Ok(Self {
            version: BATCH_SCAN_ESTIMATE_WIRE_VERSION,
            header_bytes,
            table_id: request.table_id,
            schema_ipc_bytes,
            column_bindings,
            region_ids,
            substrait_plan,
            timeout_micros,
            max_work_units: request.max_work_units,
        })
    }

    /// Serializes the wire request into JSON bytes for `FlightDescriptor::cmd`.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|err| err.to_string())
    }

    /// Deserializes and version-checks a wire request from `FlightDescriptor::cmd`.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, String> {
        let decoded: Self = serde_json::from_slice(bytes).map_err(|err| err.to_string())?;
        if decoded.version != BATCH_SCAN_ESTIMATE_WIRE_VERSION {
            return Err(format!(
                "Unsupported batch scan estimate wire version: {}",
                decoded.version
            ));
        }
        Ok(decoded)
    }

    /// Bounds the work of decoding the captured schema and converting the Substrait plan.
    /// The receiver must verify that the decoded schema has one field per column binding
    /// before passing it to the plan decoder.
    pub fn within_plan_decode_budget(&self) -> bool {
        let plan_bytes = self.substrait_plan.len();
        // DataFusion matches every ReadRel base-schema field against the entire
        // captured schema before applying projection. Each encoded base-schema
        // field needs at least two bytes for the tag and length of its Type
        // message. This bounds the sum of field counts across all reads, including
        // reads outside the main relation tree, without an extra protobuf decode.
        let max_wire_fields = plan_bytes / 2;
        self.schema_ipc_bytes.len() <= MAX_FLIGHT_ESTIMATE_SCHEMA_BYTES
            && plan_bytes <= MAX_FLIGHT_ESTIMATE_PLAN_BYTES
            && self.column_bindings.len().saturating_mul(max_wire_fields)
                <= MAX_FLIGHT_ESTIMATE_FIELD_COMPARISONS
    }

    /// Decodes the optional [`RegionRequestHeader`] carried by this wire request.
    pub fn decode_header(&self) -> Result<Option<RegionRequestHeader>, String> {
        let Some(encoded) = self.header_bytes.as_deref() else {
            return Ok(None);
        };
        let raw = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, encoded)
            .map_err(|err| err.to_string())?;
        RegionRequestHeader::decode(raw.as_slice())
            .map(Some)
            .map_err(|err| err.to_string())
    }

    /// Decodes the captured Arrow table schema carried by this wire request.
    pub fn decode_table_schema(&self) -> Result<ArrowSchemaRef, String> {
        decode_arrow_schema_ipc(&self.schema_ipc_bytes).map(Arc::new)
    }

    /// Returns the decoded [`RegionId`] list.
    pub fn decoded_region_ids(&self) -> Vec<RegionId> {
        self.region_ids
            .iter()
            .copied()
            .map(RegionId::from_u64)
            .collect()
    }

    /// Returns the remaining timeout budget carried by this wire request.
    pub fn timeout(&self) -> Duration {
        Duration::from_micros(self.timeout_micros)
    }
}

/// Wire payload carried inside `FlightInfo::app_metadata` for batch scan estimation responses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchScanEstimateWireResponse {
    /// Wire format version; callers reject unknown versions cleanly.
    pub version: u32,
    /// Per-region estimated output row counts (`None` means unknown / unsupported).
    pub estimates: Vec<(u64, Option<u64>)>,
}

impl BatchScanEstimateWireResponse {
    /// Creates a wire response from per-region estimates.
    pub fn from_estimates(estimates: &[(RegionId, Option<u64>)]) -> Self {
        Self {
            version: BATCH_SCAN_ESTIMATE_WIRE_VERSION,
            estimates: estimates
                .iter()
                .map(|(region_id, rows)| (region_id.as_u64(), *rows))
                .collect(),
        }
    }

    /// Serializes the wire response into JSON bytes for `FlightInfo::app_metadata`.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|err| err.to_string())
    }

    /// Deserializes and version-checks a wire response from `FlightInfo::app_metadata`.
    pub fn decode_estimates(bytes: &[u8]) -> Result<Vec<(RegionId, Option<u64>)>, String> {
        let decoded: Self = serde_json::from_slice(bytes).map_err(|err| err.to_string())?;
        if decoded.version != BATCH_SCAN_ESTIMATE_WIRE_VERSION {
            return Err(format!(
                "Unsupported batch scan estimate response wire version: {}",
                decoded.version
            ));
        }
        Ok(decoded
            .estimates
            .into_iter()
            .map(|(id, rows)| (RegionId::from_u64(id), rows))
            .collect())
    }
}

fn encode_arrow_schema_ipc(schema: &ArrowSchema) -> Result<Vec<u8>, String> {
    let write_options = writer::IpcWriteOptions::default();
    let mut dict_tracker = writer::DictionaryTracker::new(false);
    let encoded = writer::IpcDataGenerator::default().schema_to_bytes_with_dictionary_tracker(
        schema,
        &mut dict_tracker,
        &write_options,
    );
    Ok(encoded.ipc_message)
}

fn decode_arrow_schema_ipc(bytes: &[u8]) -> Result<ArrowSchema, String> {
    convert::try_schema_from_flatbuffer_bytes(bytes).map_err(|err| err.to_string())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use api::v1::SemanticType;
    use datafusion_expr::{LogicalTableSource, col, lit};
    use datatypes::arrow::datatypes::{DataType, Field, TimeUnit};

    use super::*;

    #[test]
    fn scan_predicates_decline_large_conjuncts_before_copying_operands() {
        let in_list = col("tag").in_list((0..4096).map(lit).collect(), false);
        let large_literal = col("tag").eq(lit("x".repeat(MAX_SCAN_ESTIMATE_OPERAND_BYTES)));
        let deadline = Instant::now() + Duration::from_secs(2);
        for expr in [in_list, large_literal] {
            assert!(
                normalize_scan_predicates([&expr], deadline, &mut |_| {
                    panic!("unsupported conjunct should not visit columns")
                })
                .is_none()
            );
        }
    }

    #[test]
    fn scan_predicates_preserve_leading_tag_cast_and_bound_deduplication() {
        let literal = Expr::Literal(
            ScalarValue::Dictionary(
                Box::new(DataType::UInt32),
                Box::new(ScalarValue::Utf8(Some("tag value".to_string()))),
            ),
            None,
        );
        let tag_eq = |name| {
            literal
                .clone()
                .eq(Expr::Cast(Cast::new(Box::new(col(name)), DataType::Utf8)))
        };
        let qualified = tag_eq("events.tag");
        let unqualified = tag_eq("tag");
        let deadline = Instant::now() + Duration::from_secs(2);
        assert_eq!(
            normalize_scan_predicates([&qualified, &unqualified], deadline, &mut |_| {}),
            Some(vec![unqualified.clone()])
        );
        assert!(
            normalize_scan_predicates(
                std::iter::repeat_n(&unqualified, MAX_SCAN_ESTIMATE_CONJUNCTS + 1),
                deadline,
                &mut |_| {}
            )
            .is_none()
        );
    }

    #[test]
    fn scan_estimate_sort_preserves_column_fetch_and_declines_computed_keys() {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "tag",
            DataType::Utf8,
            false,
        )]));
        let input = Arc::new(
            LogicalPlanBuilder::scan("events", Arc::new(LogicalTableSource::new(schema)), None)
                .unwrap()
                .build()
                .unwrap(),
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        let plan = |expr: Expr| {
            LogicalPlan::Sort(datafusion_expr::logical_plan::Sort {
                expr: vec![expr.sort(true, false)],
                input: input.clone(),
                fetch: Some(3),
            })
        };
        let column_sort = plan(col("tag"));
        let (validated, _) = validate_scan_estimate_plan(&column_sort, deadline, |_| {}).unwrap();
        assert_eq!(validated.per_region_limit, Some(3));

        let computed_sort = plan(col("tag").eq(lit("x".repeat(MAX_SCAN_ESTIMATE_OPERAND_BYTES))));
        assert!(validate_scan_estimate_plan(&computed_sort, deadline, |_| {}).is_none());
    }

    #[test]
    fn scan_estimate_flight_budget_charges_captured_and_encoded_fields() {
        let binding = ScanColumnBinding {
            column_id: 0,
            semantic_type: SemanticType::Tag,
        };
        let mut wire = BatchScanEstimateWireRequest {
            version: BATCH_SCAN_ESTIMATE_WIRE_VERSION,
            header_bytes: None,
            table_id: 1024,
            schema_ipc_bytes: Vec::new(),
            column_bindings: vec![binding; 256],
            region_ids: Vec::new(),
            substrait_plan: vec![0; MAX_FLIGHT_ESTIMATE_FIELD_COMPARISONS / 256 * 2],
            timeout_micros: 1000,
            max_work_units: None,
        };
        assert!(wire.within_plan_decode_budget());
        wire.column_bindings.push(binding);
        assert!(!wire.within_plan_decode_budget());
        wire.column_bindings.pop();
        wire.substrait_plan.extend([0, 0]);
        assert!(!wire.within_plan_decode_budget());
    }

    #[test]
    fn wire_request_and_response_roundtrip() {
        let mut field_meta = HashMap::new();
        field_meta.insert("greptime:tag".to_string(), "true".to_string());
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("device_id", DataType::Int64, false).with_metadata(field_meta),
            Field::new(
                "host",
                DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("label", DataType::Utf8, true),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Millisecond, None),
                false,
            ),
        ]));
        let header = RegionRequestHeader {
            dbname: "greptime-public".to_string(),
            tracing_context: HashMap::from([("traceparent".to_string(), "00-trace".to_string())]),
            query_context: None,
        };
        let req = BatchScanEstimateRequest {
            header: Some(header.clone()),
            table_id: 1024,
            table_schema: schema.clone(),
            column_bindings: [
                SemanticType::Tag,
                SemanticType::Tag,
                SemanticType::Field,
                SemanticType::Timestamp,
            ]
            .into_iter()
            .enumerate()
            .map(|(index, semantic_type)| ScanColumnBinding {
                column_id: index as u32 + 10,
                semantic_type,
            })
            .collect(),
            region_ids: vec![RegionId::new(1024, 0), RegionId::new(1024, 2)],
            plan: Arc::new(LogicalPlanBuilder::empty(false).build().unwrap()),
            deadline: Instant::now() + Duration::from_secs(2),
            max_work_units: Some(4096),
        };

        let wire = BatchScanEstimateWireRequest::try_new(&req, b"substrait-bytes".to_vec())
            .expect("wire request encode");
        let bytes = wire.to_bytes().expect("json serialize");
        let decoded = BatchScanEstimateWireRequest::from_slice(&bytes).expect("json deserialize");
        assert_eq!(decoded.table_id, 1024);
        assert_eq!(
            decoded.decoded_region_ids(),
            vec![RegionId::new(1024, 0), RegionId::new(1024, 2)]
        );
        assert_eq!(decoded.substrait_plan, b"substrait-bytes");
        assert_eq!(
            decoded.column_bindings.as_slice(),
            req.column_bindings.as_ref()
        );
        assert_eq!(decoded.timeout(), wire.timeout());
        assert!(decoded.timeout() <= Duration::from_secs(2));
        assert_eq!(decoded.max_work_units, Some(4096));
        assert_eq!(decoded.decode_header().unwrap(), Some(header));
        assert_eq!(
            decoded.decode_table_schema().unwrap().as_ref(),
            schema.as_ref()
        );

        let estimates = vec![
            (RegionId::new(1024, 0), Some(3334)),
            (RegionId::new(1024, 2), None),
        ];
        let resp_bytes = BatchScanEstimateWireResponse::from_estimates(&estimates)
            .to_bytes()
            .expect("response serialize");
        let decoded_estimates =
            BatchScanEstimateWireResponse::decode_estimates(&resp_bytes).expect("response decode");
        assert_eq!(decoded_estimates, estimates);
    }

    #[test]
    fn wire_rejects_unknown_version() {
        let bad = br#"{"version":99,"table_id":1,"schema_ipc_bytes":"","region_ids":[],"substrait_plan":"","timeout_micros":1000}"#;
        assert!(BatchScanEstimateWireRequest::from_slice(bad).is_err());

        let bad_resp = br#"{"version":99,"estimates":[]}"#;
        assert!(BatchScanEstimateWireResponse::decode_estimates(bad_resp).is_err());
    }

    #[test]
    fn wire_declines_legacy_estimates_without_column_bindings() {
        let request = include_bytes!(
            "../../../../../tests/compatibility/wire/join_scan_estimate/legacy_request.json"
        );
        assert_eq!(
            BatchScanEstimateWireRequest::from_slice(request).unwrap_err(),
            "Unsupported batch scan estimate wire version: 1"
        );
        let response = include_bytes!(
            "../../../../../tests/compatibility/wire/join_scan_estimate/legacy_response.json"
        );
        assert_eq!(
            BatchScanEstimateWireResponse::decode_estimates(response).unwrap_err(),
            "Unsupported batch scan estimate response wire version: 1"
        );
    }
}
