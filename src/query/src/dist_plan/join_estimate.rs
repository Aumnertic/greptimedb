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

//! Frontend planning-time join cardinality estimation admission, occurrence binding,
//! `HeartbeatUniform` in-memory `RegionStat` snapshot cache, and all-or-nothing merging.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use common_catalog::consts::{MITO_ENGINE, MITO2_ENGINE};
use common_meta::datanode::{RegionStat, Stat};
use common_query::request::{ValidatedScanSubplan, validate_scan_estimate_plan};
use common_time::Timestamp;
use common_time::timestamp::TimeUnit as TimestampUnit;
use datafusion::execution::context::SessionState;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{JoinType, Result as DfResult, ScalarValue};
use datafusion_expr::expr::{Exists, InSubquery, SetComparison};
use datafusion_expr::{Expr, LogicalPlan, Operator, UserDefinedLogicalNode};
use datatypes::arrow::datatypes::DataType as ArrowDataType;
use datatypes::data_type::DataType;
use session::context::QueryContext;
use store_api::mito_engine_options::APPEND_MODE_KEY;
use store_api::region_engine::{RegionRole, RegionStatistic};
use store_api::storage::RegionId;
use table::metadata::TableInfo;
use tokio::sync::Semaphore;

use crate::dist_plan::RemoteDynFilterProducerId;
use crate::dist_plan::merge_scan::MergeScanLogicalPlan;
use crate::options::{FlowQueryExtensions, JoinEstimateMode, JoinEstimateOptions};

/// Cached in-memory region statistics snapshot for one `(peer_id, region_id)` pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionStatSnapshotEntry {
    /// Storage engine name (only `mito` is eligible for `HeartbeatUniform`).
    pub engine: String,
    /// Total rows in owned SSTs + memtables reported by the region.
    pub num_rows: u64,
    /// Whether the count covers all visible data.
    pub has_complete_row_count: bool,
    /// Partition expression version used by the scan view that produced the sample.
    pub partition_expr_version: Option<u64>,
    /// Earliest timestamp reported by the region, if non-empty.
    pub min_timestamp: Option<Timestamp>,
    /// Latest timestamp reported by the region, if non-empty.
    pub max_timestamp: Option<Timestamp>,
    /// Whether the region has unrecovered pending WAL tails.
    pub has_pending_tails: bool,
    /// Sample timestamp in epoch milliseconds (`<= 0` skips wall-clock age checks).
    pub sampled_at_millis: i64,
}

impl RegionStatSnapshotEntry {
    /// Builds a snapshot entry from a heartbeat [`RegionStat`] and its datanode sample timestamp.
    pub fn from_region_stat(sampled_at_millis: i64, stat: &RegionStat) -> Self {
        Self {
            engine: stat.engine.clone(),
            num_rows: stat.num_rows,
            has_complete_row_count: stat.has_complete_row_count,
            partition_expr_version: stat.partition_expr_version,
            min_timestamp: stat.min_timestamp,
            max_timestamp: stat.max_timestamp,
            has_pending_tails: stat.has_pending_tails,
            sampled_at_millis,
        }
    }

    /// Builds a snapshot entry directly from an engine [`RegionStatistic`] (e.g. Standalone).
    pub fn from_region_statistic(
        engine: impl Into<String>,
        sampled_at_millis: i64,
        stat: &RegionStatistic,
    ) -> Self {
        Self {
            engine: engine.into(),
            num_rows: stat.num_rows,
            has_complete_row_count: stat.has_complete_row_count,
            partition_expr_version: stat.partition_expr_version,
            min_timestamp: stat.min_timestamp,
            max_timestamp: stat.max_timestamp,
            has_pending_tails: stat.has_pending_tails,
            sampled_at_millis,
        }
    }
}

/// Pure in-memory `(peer_id, region_id)` snapshot table for `HeartbeatUniform` join estimation.
///
/// Planning reads only this in-memory map and never issues Metasrv KV RPCs.
#[derive(Debug, Default)]
pub struct RegionStatSnapshotCache {
    entries: RwLock<HashMap<(u64, RegionId), RegionStatSnapshotEntry>>,
}

/// Shared reference to a [`RegionStatSnapshotCache`].
pub type RegionStatSnapshotCacheRef = Arc<RegionStatSnapshotCache>;

impl RegionStatSnapshotCache {
    /// Creates an empty snapshot cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or updates a single `(peer_id, region_id)` snapshot entry.
    pub fn upsert(&self, peer_id: u64, region_id: RegionId, entry: RegionStatSnapshotEntry) {
        self.entries
            .write()
            .unwrap()
            .insert((peer_id, region_id), entry);
    }

    /// Upserts all [`RegionStat`] entries from one datanode heartbeat [`Stat`].
    pub fn upsert_datanode_stat(&self, stat: &Stat) {
        let mut guard = self.entries.write().unwrap();
        for region_stat in &stat.region_stats {
            guard.insert(
                (stat.id, region_stat.id),
                RegionStatSnapshotEntry::from_region_stat(stat.timestamp_millis, region_stat),
            );
        }
    }

    /// Replaces the cache with the latest steady-state leader samples.
    pub fn replace_datanode_stats(&self, stats: &[Stat]) {
        let mut entries = stats
            .iter()
            .flat_map(|stat| {
                stat.region_stats
                    .iter()
                    .filter(|region| {
                        region.role == RegionRole::Leader && region.engine == MITO_ENGINE
                    })
                    .map(move |region| {
                        (
                            (stat.id, region.id),
                            RegionStatSnapshotEntry::from_region_stat(
                                stat.timestamp_millis,
                                region,
                            ),
                        )
                    })
            })
            .collect();
        std::mem::swap(&mut *self.entries.write().unwrap(), &mut entries);
    }

    /// Upserts a single [`RegionStatistic`] sample for `(peer_id, region_id)`.
    pub fn upsert_region_statistic(
        &self,
        peer_id: u64,
        region_id: RegionId,
        engine: &str,
        sampled_at_millis: i64,
        stat: &RegionStatistic,
    ) {
        self.upsert(
            peer_id,
            region_id,
            RegionStatSnapshotEntry::from_region_statistic(engine, sampled_at_millis, stat),
        );
    }

    /// Looks up the cached snapshot for `(peer_id, region_id)` without any I/O or RPC.
    pub fn get(&self, peer_id: u64, region_id: RegionId) -> Option<RegionStatSnapshotEntry> {
        self.entries
            .read()
            .unwrap()
            .get(&(peer_id, region_id))
            .cloned()
    }

    /// Clears all cached region statistics.
    pub fn clear(&self) {
        self.entries.write().unwrap().clear();
    }

    /// Returns the number of cached `(peer_id, region_id)` entries.
    pub fn len(&self) -> usize {
        self.entries.read().unwrap().len()
    }

    /// Returns true if the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Unique identity of one [`MergeScanLogicalPlan`] occurrence within an optimized query plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MergeScanOccurrenceKey {
    /// Assigned per-occurrence by `DistPlannerAnalyzer` (`1, 2, ...` even for self-joins).
    ProducerId(RemoteDynFilterProducerId),
    /// Fallback data-pointer identity when `remote_dyn_filter_producer_id` is unset.
    NodePtr(usize),
}

/// Computes the occurrence identity of a [`MergeScanLogicalPlan`] extension node.
pub(crate) fn occurrence_key_for_node(
    node: &dyn UserDefinedLogicalNode,
    merge_scan: &MergeScanLogicalPlan,
) -> MergeScanOccurrenceKey {
    match merge_scan.remote_dyn_filter_producer_id() {
        Some(id) => MergeScanOccurrenceKey::ProducerId(id),
        None => MergeScanOccurrenceKey::NodePtr(
            node as *const dyn UserDefinedLogicalNode as *const () as usize,
        ),
    }
}

/// Query-scoped budget and occurrence whitelist attached to a cloned `SessionState`
/// inside `DfQueryPlanner::create_physical_plan`.
#[derive(Debug)]
pub(crate) struct JoinEstimateQueryScope {
    pub(crate) options: JoinEstimateOptions,
    pub(crate) deadline: Instant,
    remaining_regions: AtomicUsize,
    pub(crate) peer_semaphore: Arc<Semaphore>,
    eligible_scans: HashMap<MergeScanOccurrenceKey, ValidatedScanSubplan>,
}

impl JoinEstimateQueryScope {
    /// Returns the validated scan for an occurrence that belongs to an admitted JOIN.
    pub(crate) fn scan(&self, key: MergeScanOccurrenceKey) -> Option<&ValidatedScanSubplan> {
        self.eligible_scans.get(&key)
    }

    /// Atomically reserves `count` regions from the query's `max_regions` budget.
    pub(crate) fn try_reserve_regions(&self, count: usize) -> bool {
        self.remaining_regions
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |rem| {
                rem.checked_sub(count)
            })
            .is_ok()
    }
}

/// Returns `true` when `query_ctx` carries any snapshot sequence fences, `sst_min_sequence`
/// bounds, or Flow incremental/watermark extensions (`FlowQueryExtensions`), or when flow
/// extension parsing fails.
///
/// Purely read-only: never mutates `QueryContext` snapshot maps or extensions.
pub fn query_context_has_sequence_or_flow_fences(query_ctx: &QueryContext) -> bool {
    if !query_ctx.snapshots().is_empty() || !query_ctx.sst_min_sequences().is_empty() {
        return true;
    }
    !matches!(
        FlowQueryExtensions::parse_flow_extensions(&query_ctx.extensions()),
        Ok(None)
    )
}

/// Inspects the post-Analyzer, post-Optimizer logical plan and builds a [`JoinEstimateQueryScope`]
/// iff `JoinEstimateOptions` is enabled and at least one eligible equijoin passes the bilateral guard.
pub(crate) fn build_join_estimate_query_scope(
    plan: &LogicalPlan,
    session_state: &SessionState,
) -> Option<Arc<JoinEstimateQueryScope>> {
    let config = session_state.config_options();
    let options = config.extensions.get::<JoinEstimateOptions>()?.clone();
    if options.mode == JoinEstimateMode::Off
        || options.timeout.is_zero()
        || options.max_regions == 0
    {
        return None;
    }
    let target_partitions = session_state.config().target_partitions();
    // DataFusion uses CollectLeft directly when joins cannot be repartitioned. In Auto mode
    // estimates can still affect partition mode with reordering disabled.
    let can_repartition = target_partitions > 1 && config.optimizer.repartition_joins;
    if (can_repartition && !config.optimizer.prefer_hash_join)
        || (!can_repartition && !config.optimizer.join_reordering)
    {
        return None;
    }
    let deadline = Instant::now().checked_add(options.timeout)?;
    if let Some(query_ctx) = session_state.config().get_extension::<QueryContext>()
        && query_context_has_sequence_or_flow_fences(&query_ctx)
    {
        return None;
    }

    let eligible_scans = collect_eligible_scans(plan, deadline)?;
    Some(Arc::new(JoinEstimateQueryScope {
        remaining_regions: AtomicUsize::new(options.max_regions),
        peer_semaphore: Arc::new(Semaphore::new(options.max_concurrent_peers.max(1))),
        options,
        deadline,
        eligible_scans,
    }))
}

fn collect_eligible_scans(
    plan: &LogicalPlan,
    deadline: Instant,
) -> Option<HashMap<MergeScanOccurrenceKey, ValidatedScanSubplan>> {
    let mut validated = HashMap::new();
    let mut eligible = HashSet::new();
    let visited = visit_join_estimate_plan(plan, deadline, &mut |node| {
        if let LogicalPlan::Join(join) = node
            && is_eligible_hash_join(join.join_type, !join.on.is_empty(), join.null_aware)
            && let (Some((left_key, left_plan)), Some((right_key, right_plan))) = (
                merge_scan_occurrence(&join.left, deadline),
                merge_scan_occurrence(&join.right, deadline),
            )
            && [(left_key, left_plan), (right_key, right_plan)]
                .into_iter()
                .all(|(key, plan)| {
                    validated
                        .entry(key)
                        .or_insert_with(|| {
                            validate_scan_estimate_plan(plan, deadline, |_| {})
                                .map(|(scan, _)| scan)
                        })
                        .is_some()
                })
        {
            eligible.extend([left_key, right_key]);
        }
    })
    .ok()?;

    if !matches!(visited, TreeNodeRecursion::Continue) || eligible.is_empty() {
        return None;
    }
    let mut scans = HashMap::with_capacity(eligible.len());
    for key in eligible {
        if Instant::now() >= deadline {
            return None;
        }
        scans.insert(key, validated.remove(&key)??);
    }
    (Instant::now() < deadline).then_some(scans)
}

// DataFusion's apply_with_subqueries calls its visitor only for plans. Visit
// expressions here so finding subqueries can also stop at the deadline.
fn visit_join_estimate_plan(
    plan: &LogicalPlan,
    deadline: Instant,
    visit: &mut impl FnMut(&LogicalPlan),
) -> DfResult<TreeNodeRecursion> {
    plan.apply(|plan| {
        if Instant::now() >= deadline {
            return Ok(TreeNodeRecursion::Stop);
        }
        visit(plan);
        if Instant::now() >= deadline {
            return Ok(TreeNodeRecursion::Stop);
        }
        plan.apply_expressions(|expr| {
            expr.apply(|expr| {
                if Instant::now() >= deadline {
                    return Ok(TreeNodeRecursion::Stop);
                }
                match expr {
                    Expr::ScalarSubquery(subquery)
                    | Expr::InSubquery(InSubquery { subquery, .. })
                    | Expr::Exists(Exists { subquery, .. })
                    | Expr::SetComparison(SetComparison { subquery, .. }) => {
                        visit_join_estimate_plan(&subquery.subquery, deadline, visit)
                    }
                    _ => Ok(TreeNodeRecursion::Continue),
                }
            })
        })
    })
}

fn is_eligible_hash_join(join_type: JoinType, has_equijoin_keys: bool, null_aware: bool) -> bool {
    if !has_equijoin_keys || null_aware {
        return false;
    }
    matches!(
        join_type,
        JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi
    ) || join_type.supports_swap()
}

/// Returns the occurrence and remote subplan under row-count-preserving wrappers.
fn merge_scan_occurrence(
    mut plan: &LogicalPlan,
    deadline: Instant,
) -> Option<(MergeScanOccurrenceKey, &LogicalPlan)> {
    loop {
        if Instant::now() >= deadline {
            return None;
        }
        match plan {
            LogicalPlan::Projection(proj) => plan = &proj.input,
            LogicalPlan::SubqueryAlias(alias) => plan = &alias.input,
            LogicalPlan::Sort(sort) if sort.fetch.is_none() => plan = &sort.input,
            LogicalPlan::Extension(ext) => {
                let merge_scan = ext.node.as_any().downcast_ref::<MergeScanLogicalPlan>()?;
                return (!merge_scan.is_placeholder()).then(|| {
                    (
                        occurrence_key_for_node(ext.node.as_ref(), merge_scan),
                        merge_scan.input(),
                    )
                });
            }
            _ => return None,
        }
    }
}

/// Whether the table can supply scan estimates to the frontend.
pub(crate) fn is_append_only_mito_table(table_info: &TableInfo) -> bool {
    matches!(table_info.meta.engine.as_str(), MITO_ENGINE | MITO2_ENGINE)
        && table_info
            .meta
            .options
            .extra_options
            .get(APPEND_MODE_KEY)
            .map(|v| v.trim())
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1")
}

/// Time window and fetch prepared once for a `HeartbeatUniform` scan.
#[derive(Debug)]
pub struct HeartbeatScanEstimate {
    window: DiscreteTimeWindow,
    time_unit: TimestampUnit,
    per_region_limit: Option<usize>,
}

impl HeartbeatScanEstimate {
    /// Resolves the static predicates against the captured table schema.
    pub fn prepare(
        subplan: &ValidatedScanSubplan,
        table_info: &TableInfo,
        deadline: Instant,
    ) -> Option<Self> {
        if Instant::now() >= deadline || !is_append_only_mito_table(table_info) {
            return None;
        }
        let time_col = table_info.meta.schema.timestamp_column()?;
        let time_unit = time_col.data_type.as_timestamp()?.unit();
        let time_arrow_type = time_col.data_type.as_arrow_type();

        let mut window = DiscreteTimeWindow::default();
        for expr in &subplan.filters {
            if Instant::now() >= deadline {
                return None;
            }
            if let Expr::Literal(ScalarValue::Boolean(b), _) = expr {
                match b {
                    Some(true) => continue,
                    Some(false) | None => {
                        window.low = 1;
                        window.high = 0;
                        continue;
                    }
                }
            }
            if window.apply_conjunct(expr, &time_col.name, &time_arrow_type) {
                continue;
            }
            if let Expr::IsNotNull(inner) = expr {
                let Expr::Column(col) = inner.as_ref() else {
                    return None;
                };
                let col_schema = table_info.meta.schema.column_schema_by_name(&col.name)?;
                // `RegionStat` carries no Parquet null_count; only non-nullable columns are provably non-null.
                if col_schema.is_nullable() {
                    return None;
                }
                continue;
            }
            return None;
        }

        (Instant::now() < deadline).then_some(Self {
            window,
            time_unit,
            per_region_limit: subplan.per_region_limit,
        })
    }

    /// Estimates rows using a complete, current sample for the routed partition.
    pub fn estimate_rows(
        &self,
        entry: &RegionStatSnapshotEntry,
        partition_expr_version: u64,
        now_millis: i64,
        max_stat_age: Duration,
    ) -> Option<u64> {
        if entry.engine != MITO_ENGINE
            || !entry.has_complete_row_count
            || entry.has_pending_tails
            || entry.partition_expr_version != Some(partition_expr_version)
        {
            return None;
        }

        if entry.sampled_at_millis > 0 && !max_stat_age.is_zero() {
            let max_age_ms = i64::try_from(max_stat_age.as_millis()).unwrap_or(i64::MAX);
            if now_millis.saturating_sub(entry.sampled_at_millis) > max_age_ms {
                return None;
            }
        }

        let window = self.window;
        if window.is_empty() {
            return Some(0);
        }

        let mut rows = if entry.num_rows == 0 {
            // A complete empty sample cannot have data bounds.
            if entry.min_timestamp.is_some() || entry.max_timestamp.is_some() {
                return None;
            }
            0
        } else {
            let min_ts = entry.min_timestamp?.convert_to(self.time_unit)?.value();
            let max_ts = entry.max_timestamp?.convert_to(self.time_unit)?.value();
            if min_ts > max_ts {
                return None;
            }
            let s = i128::from(min_ts);
            let e = i128::from(max_ts);
            let total_ticks = u128::try_from(e - s + 1).ok()?;
            let h_low = s.max(window.low);
            let h_high = e.min(window.high);
            if h_low > h_high {
                0
            } else if h_low == s && h_high == e {
                entry.num_rows
            } else {
                let hit_ticks = u128::try_from(h_high - h_low + 1).ok()?;
                let scaled = u128::from(entry.num_rows)
                    .checked_mul(hit_ticks)?
                    .checked_add(total_ticks / 2)?
                    / total_ticks;
                u64::try_from(scaled).ok()?.min(entry.num_rows)
            }
        };

        if let Some(fetch) = self.per_region_limit {
            rows = rows.min(u64::try_from(fetch).unwrap_or(u64::MAX));
        }
        Some(rows)
    }
}

#[derive(Debug, Clone, Copy)]
struct DiscreteTimeWindow {
    low: i128,
    high: i128,
}

impl Default for DiscreteTimeWindow {
    fn default() -> Self {
        Self {
            low: i128::from(i64::MIN),
            high: i128::from(i64::MAX),
        }
    }
}

impl DiscreteTimeWindow {
    fn is_empty(&self) -> bool {
        self.low > self.high
    }

    fn apply_conjunct(
        &mut self,
        expr: &Expr,
        col_name: &str,
        col_arrow_type: &ArrowDataType,
    ) -> bool {
        let Expr::BinaryExpr(binary) = expr else {
            return false;
        };
        let (op, value) = match (binary.left.as_ref(), binary.right.as_ref()) {
            (Expr::Column(col), Expr::Literal(val, _)) if col.name == col_name => (binary.op, val),
            (Expr::Literal(val, _), Expr::Column(col)) if col.name == col_name => {
                let Some(flipped) = flip_comparison_op(binary.op) else {
                    return false;
                };
                (flipped, val)
            }
            _ => return false,
        };
        if !matches!(
            op,
            Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
        ) {
            return false;
        }
        if value.is_null() || !same_timestamp_unit(&value.data_type(), col_arrow_type) {
            return false;
        }
        let Some(tick) = extract_timestamp_tick(value) else {
            return false;
        };
        let v = i128::from(tick);
        match op {
            Operator::Eq => {
                self.low = self.low.max(v);
                self.high = self.high.min(v);
            }
            Operator::GtEq => {
                self.low = self.low.max(v);
            }
            Operator::Gt => {
                self.low = self.low.max(v + 1);
            }
            Operator::LtEq => {
                self.high = self.high.min(v);
            }
            Operator::Lt => {
                self.high = self.high.min(v - 1);
            }
            _ => unreachable!(),
        }
        true
    }
}

fn same_timestamp_unit(lhs: &ArrowDataType, rhs: &ArrowDataType) -> bool {
    matches!(
        (lhs, rhs),
        (
            ArrowDataType::Timestamp(u1, _),
            ArrowDataType::Timestamp(u2, _)
        ) if u1 == u2
    )
}

fn flip_comparison_op(op: Operator) -> Option<Operator> {
    match op {
        Operator::Eq => Some(Operator::Eq),
        Operator::Lt => Some(Operator::Gt),
        Operator::LtEq => Some(Operator::GtEq),
        Operator::Gt => Some(Operator::Lt),
        Operator::GtEq => Some(Operator::LtEq),
        _ => None,
    }
}

fn extract_timestamp_tick(scalar: &ScalarValue) -> Option<i64> {
    match scalar {
        ScalarValue::TimestampSecond(Some(v), _)
        | ScalarValue::TimestampMillisecond(Some(v), _)
        | ScalarValue::TimestampMicrosecond(Some(v), _)
        | ScalarValue::TimestampNanosecond(Some(v), _) => Some(*v),
        _ => None,
    }
}

/// Strictly merges per-region estimates across `selected_regions` with all-or-nothing semantics:
/// - rejects duplicate `selected_regions`, duplicate response `RegionId`s, unrequested `RegionId`s,
///   any `None` entry, missing `RegionId`s, and `usize` overflows;
/// - applies optional `per_region_cap` before summing with `checked_add`.
pub fn merge_all_or_nothing_region_estimates(
    selected_regions: &[RegionId],
    responses: impl IntoIterator<Item = (RegionId, Option<u64>)>,
    per_region_cap: Option<usize>,
) -> Option<usize> {
    if selected_regions.is_empty() {
        return Some(0);
    }

    let expected: HashSet<RegionId> = selected_regions.iter().copied().collect();
    if expected.len() != selected_regions.len() {
        return None;
    }

    let mut resolved: HashMap<RegionId, usize> = HashMap::with_capacity(selected_regions.len());
    for (region_id, maybe_rows) in responses {
        if !expected.contains(&region_id) {
            return None;
        }
        let rows = usize::try_from(maybe_rows?).ok()?;
        if resolved.insert(region_id, rows).is_some() {
            return None;
        }
    }

    if resolved.len() != expected.len() {
        return None;
    }

    let mut total = 0usize;
    for region_id in selected_regions {
        let mut rows = *resolved.get(region_id)?;
        if let Some(cap) = per_region_cap {
            rows = rows.min(cap);
        }
        total = total.checked_add(rows)?;
    }
    Some(total)
}

#[cfg(test)]
mod tests {
    use datafusion::functions_aggregate::count::count;
    use datafusion_expr::{LogicalPlanBuilder, LogicalTableSource, col};
    use datatypes::arrow::datatypes::{Field, Schema as ArrowSchema, TimeUnit};
    use datatypes::prelude::ConcreteDataType;
    use datatypes::schema::{ColumnSchema, Schema};
    use table::metadata::{TableIdent, TableInfoBuilder, TableMetaBuilder};
    use table::requests::TableOptions;

    use super::*;

    fn test_table_info(append_mode: bool) -> TableInfo {
        let schema = Arc::new(Schema::new(vec![
            ColumnSchema::new("device_id", ConcreteDataType::int64_datatype(), false),
            ColumnSchema::new("nullable_tag", ConcreteDataType::string_datatype(), true),
            ColumnSchema::new(
                "ts",
                ConcreteDataType::timestamp_millisecond_datatype(),
                false,
            )
            .with_time_index(true),
        ]));
        let mut options = TableOptions::default();
        if append_mode {
            options
                .extra_options
                .insert(APPEND_MODE_KEY.to_string(), "true".to_string());
        }
        let meta = TableMetaBuilder::empty()
            .schema(schema)
            .primary_key_indices(vec![0])
            .engine(MITO_ENGINE)
            .next_column_id(3)
            .options(options)
            .build()
            .unwrap();
        TableInfoBuilder::new("events", meta)
            .ident(TableIdent {
                table_id: 100,
                version: 1,
            })
            .build()
            .unwrap()
    }

    fn ts_ms(ms: i64) -> Expr {
        Expr::Literal(ScalarValue::TimestampMillisecond(Some(ms), None), None)
    }

    #[test]
    fn merge_all_or_nothing_rejects_missing_duplicate_out_of_bounds_and_overflow() {
        let r0 = RegionId::new(1, 0);
        let r1 = RegionId::new(1, 1);
        let r2 = RegionId::new(1, 2);

        // Complete valid set with per-region cap
        assert_eq!(
            merge_all_or_nothing_region_estimates(
                &[r0, r1],
                vec![(r0, Some(500)), (r1, Some(100))],
                Some(250),
            ),
            Some(350)
        );
        // Empty selected regions -> Some(0)
        assert_eq!(
            merge_all_or_nothing_region_estimates(&[], Vec::new(), None),
            Some(0)
        );
        // Missing r1
        assert_eq!(
            merge_all_or_nothing_region_estimates(&[r0, r1], vec![(r0, Some(10))], None),
            None
        );
        // None entry
        assert_eq!(
            merge_all_or_nothing_region_estimates(
                &[r0, r1],
                vec![(r0, Some(10)), (r1, None)],
                None
            ),
            None
        );
        // Duplicate r0
        assert_eq!(
            merge_all_or_nothing_region_estimates(
                &[r0, r1],
                vec![(r0, Some(10)), (r0, Some(10)), (r1, Some(20))],
                None
            ),
            None
        );
        // Out-of-bounds r2
        assert_eq!(
            merge_all_or_nothing_region_estimates(
                &[r0, r1],
                vec![(r0, Some(10)), (r1, Some(20)), (r2, Some(30))],
                None
            ),
            None
        );
        // Overflow
        assert_eq!(
            merge_all_or_nothing_region_estimates(
                &[r0, r1],
                vec![(r0, Some(u64::MAX)), (r1, Some(10))],
                None
            ),
            None
        );
    }

    #[test]
    fn heartbeat_uniform_interpolates_and_guards_shared_or_stale_stats() {
        let info = test_table_info(true);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("device_id", ArrowDataType::Int64, false),
            Field::new("nullable_tag", ArrowDataType::Utf8, true),
            Field::new(
                "ts",
                ArrowDataType::Timestamp(TimeUnit::Millisecond, None),
                false,
            ),
        ]));
        let source = Arc::new(LogicalTableSource::new(arrow_schema));
        let narrow_plan = LogicalPlanBuilder::scan("events", source.clone(), None)
            .unwrap()
            .filter(
                col("ts")
                    .gt_eq(ts_ms(0))
                    .and(col("ts").lt(ts_ms(10)))
                    .and(col("device_id").is_not_null()),
            )
            .unwrap()
            .build()
            .unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        let (subplan, _) = validate_scan_estimate_plan(&narrow_plan, deadline, |_| {}).unwrap();
        let estimate = HeartbeatScanEstimate::prepare(&subplan, &info, deadline).unwrap();
        let stat = RegionStatSnapshotEntry {
            engine: MITO_ENGINE.to_string(),
            num_rows: 10_000,
            has_complete_row_count: true,
            partition_expr_version: Some(0),
            min_timestamp: Some(Timestamp::new_millisecond(0)),
            max_timestamp: Some(Timestamp::new_millisecond(9_999)),
            has_pending_tails: false,
            sampled_at_millis: 1_000,
        };
        let max_stat_age = Duration::from_secs(60);
        // 10ms out of 10,000ms uniform -> 10 rows.
        assert_eq!(
            estimate.estimate_rows(&stat, 0, 2_000, max_stat_age),
            Some(10)
        );
        assert_eq!(estimate.estimate_rows(&stat, 0, 70_000, max_stat_age), None);
        // Mixed owned and shared SSTs can report nonzero rows with only partial coverage.
        let incomplete = RegionStatSnapshotEntry {
            has_complete_row_count: false,
            ..stat.clone()
        };
        assert_eq!(
            estimate.estimate_rows(&incomplete, 0, 2_000, max_stat_age),
            None
        );
        let missing = RegionStat::from(&api::v1::meta::RegionStat {
            engine: MITO_ENGINE.to_string(),
            ..Default::default()
        });
        let missing = RegionStatSnapshotEntry::from_region_stat(1_000, &missing);
        assert_eq!(
            estimate.estimate_rows(&missing, 0, 2_000, max_stat_age),
            None
        );
        let empty = RegionStatSnapshotEntry {
            has_complete_row_count: true,
            partition_expr_version: Some(0),
            ..missing
        };
        assert_eq!(
            estimate.estimate_rows(&empty, 0, 2_000, max_stat_age),
            Some(0)
        );

        // Nullable IS NOT NULL cannot be proven from a heartbeat sample.
        let nullable_pred_plan = LogicalPlanBuilder::scan("events", source, None)
            .unwrap()
            .filter(col("nullable_tag").is_not_null())
            .unwrap()
            .build()
            .unwrap();
        let (subplan, _) =
            validate_scan_estimate_plan(&nullable_pred_plan, deadline, |_| {}).unwrap();
        assert!(HeartbeatScanEstimate::prepare(&subplan, &info, deadline).is_none());
    }

    #[test]
    fn bilateral_guard_skips_aggregate_cte_join_and_binds_self_join_occurrences() {
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("device_id", ArrowDataType::Int64, false),
            Field::new(
                "ts",
                ArrowDataType::Timestamp(TimeUnit::Millisecond, None),
                false,
            ),
        ]));
        let source = Arc::new(LogicalTableSource::new(arrow_schema));

        let scan_left = MergeScanLogicalPlan::new(
            LogicalPlanBuilder::scan("events", source.clone(), None)
                .unwrap()
                .filter(col("ts").lt(ts_ms(10_000)))
                .unwrap()
                .build()
                .unwrap(),
            false,
        )
        .with_remote_dyn_filter_producer_id(RemoteDynFilterProducerId::new(1))
        .into_logical_plan();

        let scan_right = MergeScanLogicalPlan::new(
            LogicalPlanBuilder::scan("events", source.clone(), None)
                .unwrap()
                .filter(col("ts").lt(ts_ms(10)))
                .unwrap()
                .build()
                .unwrap(),
            false,
        )
        .with_remote_dyn_filter_producer_id(RemoteDynFilterProducerId::new(2))
        .into_logical_plan();

        let self_join = LogicalPlanBuilder::from(scan_left.clone())
            .alias("e1")
            .unwrap()
            .join(
                LogicalPlanBuilder::from(scan_right)
                    .alias("e2")
                    .unwrap()
                    .build()
                    .unwrap(),
                JoinType::Inner,
                (vec!["e1.device_id"], vec!["e2.device_id"]),
                None,
            )
            .unwrap()
            .build()
            .unwrap();

        let mut cfg = datafusion::execution::config::SessionConfig::new().with_target_partitions(4);
        cfg.options_mut()
            .extensions
            .insert(JoinEstimateOptions::with_mode(JoinEstimateMode::BatchedRpc));
        let state = datafusion::execution::SessionStateBuilder::new()
            .with_config(cfg)
            .build();
        let scope = build_join_estimate_query_scope(&self_join, &state)
            .expect("self-join should be admitted");
        for (producer, upper_bound) in [(1, 10_000), (2, 10)] {
            let key = MergeScanOccurrenceKey::ProducerId(RemoteDynFilterProducerId::new(producer));
            let scan = scope.scan(key).unwrap();
            assert_eq!(scan.filters, [col("ts").lt(ts_ms(upper_bound))]);
        }
        assert!(collect_eligible_scans(&self_join, Instant::now()).is_none());

        // CTE aggregate + LIMIT 5 join (`cte_join_build_side` shape): bilateral guard must skip!
        let bounded_cte_right = MergeScanLogicalPlan::new(
            LogicalPlanBuilder::scan("events", source, None)
                .unwrap()
                .aggregate(vec![col("device_id")], vec![count(col("ts"))])
                .unwrap()
                .limit(0, Some(5))
                .unwrap()
                .build()
                .unwrap(),
            false,
        )
        .with_remote_dyn_filter_producer_id(RemoteDynFilterProducerId::new(3))
        .into_logical_plan();
        let cte_join = LogicalPlanBuilder::from(scan_left)
            .alias("t")
            .unwrap()
            .join(
                LogicalPlanBuilder::from(bounded_cte_right)
                    .alias("td")
                    .unwrap()
                    .build()
                    .unwrap(),
                JoinType::LeftSemi,
                (vec!["t.device_id"], vec!["td.device_id"]),
                None,
            )
            .unwrap()
            .build()
            .unwrap();
        assert!(
            build_join_estimate_query_scope(&cte_join, &state).is_none(),
            "CTE aggregate join must not inject single-side expected row estimates"
        );

        // [P1-3] QueryContext carrying snapshot sequence fences, sst_min_sequences, or
        // FlowQueryExtensions must be rejected at Frontend scope admission without mutating maps!
        let snapshot_ctx = QueryContext::arc();
        snapshot_ctx.set_snapshot(RegionId::new(100, 1).as_u64(), 42);
        assert!(query_context_has_sequence_or_flow_fences(&snapshot_ctx));
        let mut fenced_state = state.clone();
        fenced_state
            .config_mut()
            .set_extension(snapshot_ctx.clone());
        assert!(build_join_estimate_query_scope(&self_join, &fenced_state).is_none());
        assert_eq!(snapshot_ctx.snapshots().len(), 1);

        let sst_min_ctx = Arc::new(
            session::context::QueryContextBuilder::default()
                .sst_min_sequences(Arc::new(RwLock::new(HashMap::from([(
                    RegionId::new(100, 1).as_u64(),
                    7u64,
                )]))))
                .build(),
        );
        assert!(query_context_has_sequence_or_flow_fences(&sst_min_ctx));
        let mut sst_min_state = state.clone();
        sst_min_state.config_mut().set_extension(sst_min_ctx);
        assert!(build_join_estimate_query_scope(&self_join, &sst_min_state).is_none());

        let flow_ctx = Arc::new(
            session::context::QueryContextBuilder::default()
                .set_extension(
                    crate::options::FLOW_RETURN_REGION_SEQ.to_string(),
                    "true".to_string(),
                )
                .build(),
        );
        assert!(query_context_has_sequence_or_flow_fences(&flow_ctx));
        let mut flow_state = state;
        flow_state.config_mut().set_extension(flow_ctx);
        assert!(build_join_estimate_query_scope(&self_join, &flow_state).is_none());
    }
}
