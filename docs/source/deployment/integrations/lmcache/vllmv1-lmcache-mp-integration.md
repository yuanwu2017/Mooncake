# vLLM V1 Disaggregated Serving with Mooncake Store and LMCache [MP]

## Overview

This guide shows a single-machine 1-prefill/1-decode deployment using vLLM V1,
LMCache's multiprocess server, and Mooncake Store as the LMCache L2 backend.

LMCache supports both non-MP mode and MP mode with Mooncake Store. This page
covers the MP path, where vLLM instances connect to an LMCache server through
`LMCacheMPConnector`, and the LMCache server connects to Mooncake Store through
the `mooncake_store` L2 adapter. For the non-MP `LMCacheConnectorV1` path, see
[vLLM V1 Disaggregated Serving with Mooncake Store and LMCache](vllmv1-lmcache-integration.md).

In this setup, one machine runs Mooncake master, one LMCache MP server, the
disaggregated proxy, the prefiller vLLM instance, and the decoder vLLM
instance. The prefiller and decoder should use different GPUs.

This example uses `"metadata_server":"P2PHANDSHAKE"` for Mooncake transfer
metadata, so the Mooncake HTTP metadata server is not needed. If you switch to
HTTP metadata, remember that Mooncake's HTTP metadata server also defaults to
`8080`, which conflicts with LMCache's HTTP API on a single host.

## Prerequisites

Install Mooncake, vLLM, and LMCache on the machine. The example assumes an RDMA
deployment and uses:

- local host address: `{IP of Machine}`
- RDMA device: `{RDMA device}`
- LMCache checkout path: `/path/to/LMCache`

Replace these values with the local hostname/IP, RDMA device, and LMCache
checkout path for your environment.

LMCache requirement: This example requires LMCache v0.4.5 or later. LMCache
must also be built from source with Mooncake support enabled, because the
`mooncake_store` MP L2 adapter depends on the optional
`lmcache.lmcache_mooncake` C++ extension.

The standard prebuilt LMCache wheels currently include the Python Mooncake
adapter files, but do not include the optional `lmcache.lmcache_mooncake`
native extension.

```bash
BUILD_MOONCAKE=1 \
MOONCAKE_INCLUDE_DIR=/path/to/mooncake/include \
MOONCAKE_LIB_DIR=/path/to/mooncake/lib \
pip install -e /path/to/LMCache --verbose
```

## Deployment

### 1. Start Mooncake Master

```bash
mooncake_master -v=1 \
  --rpc_port=50051 \
  --metrics_port=9003
```

### 2. Start the LMCache Multiprocess Server

Start one LMCache MP server and configure Mooncake Store as the L2 adapter.

```bash
lmcache server \
  --host 127.0.0.1 \
  --port 5555 \
  --http-host 127.0.0.1 \
  --http-port 8080 \
  --l1-size-gb 32 \
  --eviction-policy LRU \
  --no-l1-use-lazy \
  --l2-adapter '{
    "type": "mooncake_store",
    "local_hostname": "{IP of Machine}",
    "metadata_server": "P2PHANDSHAKE",
    "protocol": "rdma",
    "rdma_devices": "{RDMA device}",
    "global_segment_size": 32212254720,
    "local_buffer_size": 1073741824,
    "master_server_addr": "127.0.0.1:50051"
  }'
```

### 3. Start the Disaggregated Proxy

The proxy receives client requests, sends prefill requests to the prefiller,
sends decode requests to the decoder, and receives LMCache request telemetry
from the prefiller.

```bash
python /path/to/LMCache/examples/disagg_prefill_mp/disagg_proxy_server.py \
  --host 127.0.0.1 \
  --port 8000 \
  --prefiller-host 127.0.0.1 \
  --prefiller-port 8100 \
  --decoder-host 127.0.0.1 \
  --decoder-port 8200 \
  --telemetry-port 5768
```

### 4. Start the vLLM Prefiller

The prefiller reports request telemetry back to the proxy so the proxy knows
when KV cache storage has completed.

```bash
CUDA_VISIBLE_DEVICES=0 \
LMCACHE_REQUEST_TELEMETRY_TYPE=fastapi \
LMCACHE_REQUEST_TELEMETRY_ENDPOINT=http://127.0.0.1:5768/api/v1/telemetry \
vllm serve Qwen/Qwen3-4B \
  --host 127.0.0.1 \
  --port 8100 \
  --gpu-memory-utilization 0.8 \
  --no-enable-log-requests \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "LMCacheMPConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "lmcache.mp.host": "tcp://127.0.0.1",
      "lmcache.mp.port": 5555
    }
  }'
```

### 5. Start the vLLM Decoder

The decoder connects to the same local LMCache MP server. It does not need
request telemetry environment variables; only the prefiller reports the "KV
cache is stored" event back to the proxy.

```bash
CUDA_VISIBLE_DEVICES=1 \
vllm serve Qwen/Qwen3-4B \
  --host 127.0.0.1 \
  --port 8200 \
  --gpu-memory-utilization 0.8 \
  --no-enable-log-requests \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "LMCacheMPConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "lmcache.mp.host": "tcp://127.0.0.1",
      "lmcache.mp.port": 5555
    }
  }'
```

### 6. Send a Test Request

Send traffic to the proxy, not directly to either vLLM instance.

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B",
    "messages": [
      {
        "role": "user",
        "content": "Explain how KV cache reuse helps long-context serving."
      }
    ],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

## Port and Configuration Checklist

When changing ports away from these defaults, update all dependent settings
together:

- Mooncake master `--rpc_port` must match LMCache `master_server_addr`.
- The vLLM prefiller and decoder should connect to the local LMCache MP server
  via `kv_connector_extra_config.lmcache.mp.host` and
  `kv_connector_extra_config.lmcache.mp.port`.
- Proxy `--prefiller-port` and `--decoder-port` must match the two vLLM
  `--port` values.
- `LMCACHE_REQUEST_TELEMETRY_ENDPOINT` on the prefiller must point to the proxy
  telemetry endpoint.
- If `metadata_server` is changed from `P2PHANDSHAKE` to an HTTP metadata URL,
  enable Mooncake HTTP metadata server and make sure its port does not conflict
  with LMCache `--http-port`.

## Optional: Layerwise QAT for Single-Server Prefix Reuse

This opt-in L2 plugin is for a **single MP server** serving repeated prefixes.
It uses private Store keys and an in-process index. Do not substitute it for
the shared L2 in the disaggregated prefill example above: independent MP
servers cannot discover each other's entries. Restart does not recover the
index; an unclean shutdown can leave records in the Store. Only a single
memory replica per group has been validated.

Use a QAT-enabled Store build with `put_compressed` from
[Mooncake PR 6029](https://github.com/kvcache-ai/Mooncake/pull/6029) and
`get_compressed_into` and `batch_get_compressed_into` from
[Mooncake PR 6777](https://github.com/kvcache-ai/Mooncake/pull/6777). Its
Python extension must match the MP process interpreter. Install matched
[LMCache-Layerwise](https://github.com/LMCache/LMCache-Layerwise) and LMCache
builds with the `take_load_fill` interface. The tested revisions were
Layerwise `ecb4eff` and LMCache `b63ffb18`. Enable QAT device access in the MP
process; installing the module alone does not provide hardware access.

For example, this is the tested layout for **Qwen3-32B, BF16, TP=1,
256 tokens/chunk, four layers per batch**. Each of the 64 layers occupies
1 MiB per object. For other models, supply the exclusive byte ends of the
actual contiguous ranges for each object-group ID. Do not reuse these offsets
for a different dtype, chunk size, sharding, or object layout.

```bash
lmcache server --host 127.0.0.1 --port 5555 --chunk-size 256 \
  --l1-size-gb 1 --l1-init-size-gb 1 --eviction-policy LRU \
  --l2-store-policy skip_l1 --l2-prefetch-policy skip_l1 \
  --supported-transfer-mode lmcache_driven \
  --server-module '{"module_path":"lmcache_layerwise.v1.multiprocess.modules.layerwise_transfer","config":{"batch_layers":4}}' \
  --l2-adapter '{"type":"plugin","module_path":"mooncake.lmcache_layerwise_qat","class_name":"MooncakeLayerwiseQatAdapter","adapter_params":{"capacity_bytes":83886080,"group_ends":{"0":[4194304,8388608,12582912,16777216,20971520,25165824,29360128,33554432,37748736,41943040,46137344,50331648,54525952,58720256,62914560,67108864]},"setup":{"local_hostname":"127.0.0.1","metadata_server":"P2PHANDSHAKE","global_segment_size":536870912,"local_buffer_size":134217728,"protocol":"tcp","rdma_devices":"","master_server_addr":"127.0.0.1:50051"}}}'
```

Set vLLM's `kv_connector` to `LMCacheLayerwiseMPConnector`,
`kv_connector_module_path` to `lmcache_layerwise.integration.vllm.lmcache_mp_connector`,
`kv_role` to `kv_both`, and `kv_load_failure_policy` to `recompute`.
Point `lmcache.mp.host` and `lmcache.mp.port` at this MP server.

Writes start raw. At 70% of the configured L2 budget, a worker tries cold
objects in LRU order. It retains the original unless all compressed groups
are present and their combined physical size is smaller. Provision Store
headroom above the index budget for the temporary second copy. The adapter
decodes into preallocated L1 host buffers. For homogeneous compressed batches,
each group becomes available for GPU transfer only after every object returns
the expected byte count. A failed group may contain partial writes and is not
published. Both `skip_l1` policies are needed to drop L1 copies after writes
and reads in this example. Homogeneous batches can overlap reads with GPU transfer;
mixed batches wait for full completion. Set `migration_enabled` to `false`
in `adapter_params` for a raw baseline. In the MP HTTP `/status` response,
inspect `storage_manager.l2_adapters`: `migrated_objects` counts committed
migrations and `grouped_reads` counts completed compressed-object reads.
An L1 hit or a successful generation alone does not demonstrate a QAT read.

## Additional Resources

* [Mooncake x LMCache: Unite to Pioneer KVCache-Centric LLM Serving System](index.md)
* [LMCache MP `mooncake_store` L2 adapter](https://docs.lmcache.ai/mp/l2_storage.html#mooncake-store-mooncake-store-native-connector)
* [LMCache multiprocess disaggregated prefill example](https://github.com/LMCache/LMCache/tree/dev/examples/disagg_prefill_mp)
