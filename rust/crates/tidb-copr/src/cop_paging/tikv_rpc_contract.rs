// Copyright 2026 PingCAP, Inc.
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

//! Wire-ready unary TiKV request/response contract without a transport.

use prost::Message;
use tidb_proto::{
    CoprocessorRequest, CoprocessorResponse, KvrpcContext, KvrpcPeer, KvrpcRegionEpoch,
    KvrpcRequestOrigin, KvrpcResourceControlContext,
};
use tidb_kv::{
    endpoint_type, inject_source_stmt, map_replica_read_type, ClientReplicaReadType, EndpointType,
    TraceInfo,
};

use super::{CopReadTaskResponse, PreparedCopReadTask};
use tidb_kv::KvRequestMetadata;

/// Native unary coprocessor request plus wrapper-owned send metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct TikvUnaryRequest {
    /// Endpoint selected by TiDB's store-type mapping.
    pub endpoint: EndpointType,
    /// Client-go replica-read selection.
    pub replica_read_type: ClientReplicaReadType,
    /// Whether follower-capable replica routing is active.
    pub replica_read: bool,
    /// Whether this is a stale-read attempt.
    pub stale_read: bool,
    /// Input request source before client-go appends retry metadata.
    pub input_request_source: String,
    /// Caller-supplied predicted read bytes for resource control.
    pub predicted_read_bytes: u64,
    /// Replica scope retained by the request wrapper.
    pub read_replica_scope: String,
    /// Transaction scope retained by the request wrapper.
    pub txn_scope: String,
    /// Task-local timeout override; `None` means the process-global default.
    pub timeout_override_ms: Option<u64>,
    /// Protobuf context the sender attaches before dispatch.
    pub context: KvrpcContext,
    /// Native request body before the sender attaches its context.
    pub request: CoprocessorRequest,
}

/// Constructs the complete unary request owned before network dispatch.
///
/// `predicted_read_bytes` is supplied by the runtime's shared EMA owner. This
/// function does not choose an address, query PD/RegionCache, allocate a
/// replica seed, send bytes, or schedule retries.
#[must_use]
pub fn build_tikv_unary_request(
    prepared: &PreparedCopReadTask,
    metadata: &KvRequestMetadata,
    predicted_read_bytes: u64,
    trace: Option<&TraceInfo>,
    cluster_id: u64,
) -> TikvUnaryRequest {
    let context = build_tikv_unary_context(prepared, metadata, trace, cluster_id);
    let task = prepared.task();
    let replica_read_type = if context.stale_read {
        ClientReplicaReadType::Mixed
    } else {
        map_replica_read_type(metadata.replica_read.raw())
    };
    // RegionRequestSender/client-go keeps Context on the request wrapper and
    // RPCClient attaches it to the command body immediately before the send.
    TikvUnaryRequest {
        // PreparedCopReadTask is produced only after the coordinator rejects
        // every non-TiKV store. TiFlash resource-group clearing and
        // disaggregated endpoint selection therefore remain outside this API.
        endpoint: endpoint_type(metadata.store_type.raw(), false),
        replica_read_type,
        replica_read: context.replica_read,
        stale_read: context.stale_read,
        input_request_source: context.request_source.clone(),
        predicted_read_bytes,
        read_replica_scope: metadata.read_replica_scope.clone(),
        txn_scope: metadata.txn_scope.clone(),
        timeout_override_ms: (task.tikv_client_read_timeout_ms > 0)
            .then_some(task.tikv_client_read_timeout_ms),
        context,
        request: prepared.request().to_proto(),
    }
}

/// Go `handleTaskOnce`'s replica read for one unary cop request:
/// `tikvrpc.NewReplicaReadRequest(..., options.GetTiKVReplicaReadType(
/// worker.req.ReplicaRead), ...)`, `req.EnableStaleWithMixedReplicaRead()`
/// for a staleness read, and `tikv.WithMatchLabels(worker.req.MatchStoreLabels)`
/// when the request carries match labels (a closest read's zone, then
/// `closest-read-labels` such as host). The busy threshold is the context's
/// (Go `BusyThresholdMs`). A leader read is the default config.
#[must_use]
pub fn tikv_unary_replica_read_config(
    metadata: &KvRequestMetadata,
    context: &KvrpcContext,
) -> tikv_client::ReplicaReadConfig {
    use tikv_client::ReplicaReadType;
    let read_type = if metadata.is_staleness {
        ReplicaReadType::Mixed
    } else {
        match map_replica_read_type(metadata.replica_read.raw()) {
            ClientReplicaReadType::Leader => ReplicaReadType::Leader,
            ClientReplicaReadType::Follower => ReplicaReadType::Follower,
            ClientReplicaReadType::Mixed => ReplicaReadType::Mixed,
            ClientReplicaReadType::Learner => ReplicaReadType::Learner,
            ClientReplicaReadType::PreferLeader => ReplicaReadType::PreferLeader,
        }
    };
    tikv_client::ReplicaReadConfig {
        read_type,
        stale_read: metadata.is_staleness,
        labels: metadata
            .match_store_labels
            .iter()
            .map(|label| tikv_client::proto::metapb::StoreLabel {
                key: label.key.clone(),
                value: label.value.clone(),
            })
            .collect(),
        busy_threshold_ms: context.busy_threshold_ms,
        ..Default::default()
    }
}

pub(super) fn build_tikv_unary_context(
    prepared: &PreparedCopReadTask,
    metadata: &KvRequestMetadata,
    trace: Option<&TraceInfo>,
    cluster_id: u64,
) -> KvrpcContext {
    let task = prepared.task();
    let stale_read = metadata.is_staleness;
    let replica_read = !stale_read
        && map_replica_read_type(metadata.replica_read.raw()) != ClientReplicaReadType::Leader;

    let resource_group_tag = metadata
        .resource_group_tagger
        .as_ref()
        .map(|tagger| {
            let key = task
                .ranges
                .get(0)
                .map_or(&[][..], |range| range.start_key.as_slice());
            tagger.encode_tag_with_key(key)
        })
        .unwrap_or_default();
    // By calling variable.EnableGlobalResourceControlFunc() and setting global variables,
    // tikv/client-go can sense whether the rg function is enabled
    // But for tiflash, it check if rgName is empty to decide if resource control is enabled or not.
    let rg_name = if metadata.store_type == tidb_kv::StoreType::TiFlash
        && !tidb_vardef::ENABLE_RESOURCE_CONTROL.load(std::sync::atomic::Ordering::Relaxed)
    {
        String::new()
    } else {
        metadata.resource_group_name.clone()
    };
    let mut context = KvrpcContext {
        region_id: task.region_id,
        region_epoch: task.region_epoch.map(|epoch| KvrpcRegionEpoch {
            conf_ver: epoch.conf_ver,
            version: epoch.version,
        }),
        peer: task.peer.map(|peer| KvrpcPeer {
            id: peer.id,
            store_id: peer.store_id,
            role: peer.role,
            is_witness: peer.is_witness,
        }),
        priority: metadata.priority.raw() as i32,
        isolation_level: metadata.isolation_level.raw() as i32,
        not_fill_cache: metadata.not_fill_cache,
        record_time_stat: true,
        record_scan_stat: true,
        replica_read,
        task_id: metadata.task_id,
        stale_read,
        resource_group_tag,
        request_source: tikv_client::util::build_request_source(
            metadata.request_source.internal,
            &metadata.request_source.source_type,
            &metadata.request_source.explicit_source_type,
        ),
        busy_threshold_ms: task.store_busy_threshold_ms as u32,
        resource_control_context: Some(KvrpcResourceControlContext {
            resource_group_name: rg_name,
            override_priority: 0,
            ..Default::default()
        }),
        // cmd/tidb-server sets client-go's process default to TiDB, and
        // tikvrpc.NewRequest fills an unknown context from that default before
        // the request is attached. This builder is TiDB-owned, so encode the
        // resulting wire value directly rather than leaking the pre-fill zero.
        request_origin: KvrpcRequestOrigin::TiDb as i32,
        buckets_version: task.buckets_version,
        cluster_id,
        ..KvrpcContext::default()
    };
    inject_source_stmt(&mut context, trace);
    context
}

/// Decodes all response bytes before returning a coordinator envelope.
///
/// Decode failure has no coordinator reference and therefore cannot mutate
/// task/cache/paging state. Error precedence matches Go's unary response path:
/// region, lock, other error, then batch or ordinary success.
pub fn decode_tikv_unary_response(
    raw_response: impl prost::bytes::Buf,
) -> Result<CopReadTaskResponse, prost::DecodeError> {
    // Decoded from the transport's own buffer: the response `data` is a
    // slice of it (`bytes` field), not a copy.
    Ok(classify_tikv_unary_response(CoprocessorResponse::decode(raw_response)?))
}

pub(crate) fn classify_tikv_unary_response(response: CoprocessorResponse) -> CopReadTaskResponse {
    if response.region_error.is_some() {
        return CopReadTaskResponse::region_error(response);
    }
    if response.locked.is_some() {
        return CopReadTaskResponse::lock_error(response);
    }
    if !response.other_error.is_empty() {
        let message = response.other_error.clone();
        return CopReadTaskResponse::other_error(response, message);
    }
    // Batched children ride a successful parent; the coordinator serves them
    // (Go `handleBatchCopResponse`).
    CopReadTaskResponse::success(response)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn label(key: &str, value: &str) -> tidb_kv::StoreLabel {
        tidb_kv::StoreLabel { key: key.to_owned(), value: value.to_owned() }
    }

    /// tidb-one: Go `handleTaskOnce` sends a stale cop request as a mixed
    /// stale read with the request's match labels, so the sender picks the
    /// closest (same-host) replica instead of the leader.
    #[test]
    fn a_stale_closest_request_selects_its_replica_by_match_labels() {
        let mut metadata = KvRequestMetadata::default();
        metadata.is_staleness = true;
        metadata.replica_read = tidb_kv::ReplicaReadType::Closest;
        metadata.match_store_labels = vec![label("zone", "z1"), label("host", "h1")];
        let context = KvrpcContext { busy_threshold_ms: 7, ..KvrpcContext::default() };
        let config = tikv_unary_replica_read_config(&metadata, &context);
        assert_eq!(config.read_type, tikv_client::ReplicaReadType::Mixed);
        assert!(config.stale_read);
        assert_eq!(
            config.labels.iter().map(|l| (l.key.as_str(), l.value.as_str())).collect::<Vec<_>>(),
            [("zone", "z1"), ("host", "h1")]
        );
        assert_eq!(config.busy_threshold_ms, 7);

        // A stale read without closest-replicas is still a mixed stale read
        // (Go `EnableStaleWithMixedReplicaRead`), with no labels.
        metadata.replica_read = tidb_kv::ReplicaReadType::Leader;
        metadata.match_store_labels.clear();
        let config = tikv_unary_replica_read_config(&metadata, &KvrpcContext::default());
        assert_eq!(config.read_type, tikv_client::ReplicaReadType::Mixed);
        assert!(config.stale_read);
        assert!(config.labels.is_empty());
    }

    /// A non-stale closest read is a mixed replica read with its labels; a
    /// leader read is the sender's default.
    #[test]
    fn a_fresh_request_keeps_its_replica_read_type() {
        let mut metadata = KvRequestMetadata::default();
        metadata.replica_read = tidb_kv::ReplicaReadType::Closest;
        metadata.match_store_labels = vec![label("zone", "z1")];
        let config = tikv_unary_replica_read_config(&metadata, &KvrpcContext::default());
        assert_eq!(config.read_type, tikv_client::ReplicaReadType::Mixed);
        assert!(!config.stale_read);
        assert_eq!(config.labels.len(), 1);

        let config =
            tikv_unary_replica_read_config(&KvRequestMetadata::default(), &KvrpcContext::default());
        assert_eq!(config, tikv_client::ReplicaReadConfig::default());

        metadata.match_store_labels.clear();
        metadata.replica_read = tidb_kv::ReplicaReadType::Follower;
        let config = tikv_unary_replica_read_config(&metadata, &KvrpcContext::default());
        assert_eq!(config.read_type, tikv_client::ReplicaReadType::Follower);
    }
}
