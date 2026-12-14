#pragma once

#include <stdint.h>

#include "ffi/zig_slice.h"

#ifdef __cplusplus
extern "C" {
#endif

// C wrapper over XLA's gRPC distributed runtime (the coordination service JAX
// uses for `jax.distributed`). XLA calls the processes of a job nodes or tasks.
//
// Every fallible call returns an `absl::StatusCode` (0 is OK). On failure,
// `*error` receives a malloc'd message, freed with `zml_coordination_free`.
// Returned values are malloc'd too, and are never NULL on success.

typedef struct zml_coordination_service zml_coordination_service;
typedef struct zml_coordination_client zml_coordination_client;

typedef struct {
    int32_t num_nodes;
    int64_t heartbeat_timeout_ms;
    int64_t cluster_register_timeout_ms;
    int64_t shutdown_timeout_ms;
} zml_coordination_service_options;

typedef struct {
    int32_t node_id;
    int64_t rpc_timeout_ms;
    int64_t init_timeout_ms;
    int64_t shutdown_timeout_ms;
    int64_t heartbeat_timeout_ms;
} zml_coordination_client_options;

// Starts serving on `address`, e.g. `[::]:1234`.
int zml_coordination_service_start(zig_slice address,
                                   const zml_coordination_service_options *options,
                                   zml_coordination_service **out, zig_slice *error);
void zml_coordination_service_destroy(zml_coordination_service *service);

// Connects to the service at `address`, e.g. `10.0.0.1:1234`, and blocks until
// every process has connected or `init_timeout_ms` expires.
int zml_coordination_client_connect(zig_slice address,
                                    const zml_coordination_client_options *options,
                                    zml_coordination_client **out, zig_slice *error);
// Blocks until every process has called shutdown or the shutdown timeout expires.
int zml_coordination_client_shutdown(zml_coordination_client *client, zig_slice *error);
void zml_coordination_client_destroy(zml_coordination_client *client);

int zml_coordination_client_get(zml_coordination_client *client, zig_slice key,
                                int64_t timeout_ms, zig_slice *value, zig_slice *error);
// Returns NOT_FOUND (5) immediately when `key` is missing.
int zml_coordination_client_try_get(zml_coordination_client *client, zig_slice key,
                                    zig_slice *value, zig_slice *error);
// Fails with ALREADY_EXISTS (6) when `key` is already set: XLA's default.
int zml_coordination_client_set(zml_coordination_client *client, zig_slice key,
                                zig_slice value, zig_slice *error);
// Blocks until every process reaches `barrier_id`. XLA counts the uses of each
// id, so an id can be used again once its previous barrier has passed.
int zml_coordination_client_wait_at_barrier(zml_coordination_client *client,
                                            zig_slice barrier_id, int64_t timeout_ms,
                                            zig_slice *error);

void zml_coordination_free(zig_slice slice);

#ifdef __cplusplus
}
#endif
