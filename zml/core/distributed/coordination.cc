#include "zml/core/distributed/coordination.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/pjrt/distributed/client.h"
#include "xla/pjrt/distributed/distributed.h"
#include "xla/pjrt/distributed/service.h"

struct zml_coordination_service {
    std::unique_ptr<xla::DistributedRuntimeService> service;
};

struct zml_coordination_client {
    std::shared_ptr<xla::DistributedRuntimeClient> client;
};

namespace {

absl::string_view view(zig_slice slice) {
    return absl::string_view(static_cast<const char *>(slice.ptr), slice.len);
}

// Always returns a non-NULL pointer so empty values stay distinguishable.
zig_slice copy(absl::string_view text) {
    void *ptr = std::malloc(text.empty() ? 1 : text.size());
    if (ptr == nullptr) return zig_slice{nullptr, 0};
    if (!text.empty()) std::memcpy(ptr, text.data(), text.size());
    return zig_slice{ptr, text.size()};
}

int fail(const absl::Status &status, zig_slice *error) {
    if (error != nullptr) *error = copy(status.message());
    return static_cast<int>(status.code());
}

int finish(absl::StatusOr<std::string> result, zig_slice *value, zig_slice *error) {
    if (!result.ok()) return fail(result.status(), error);
    *value = copy(*result);
    if (value->ptr == nullptr) return fail(absl::ResourceExhaustedError("out of memory"), error);
    return 0;
}

}  // namespace

extern "C" {

int zml_coordination_service_start(zig_slice address,
                                   const zml_coordination_service_options *options,
                                   zml_coordination_service **out, zig_slice *error) {
    xla::CoordinationServiceImpl::Options service_options;
    service_options.num_nodes = options->num_nodes;
    service_options.heartbeat_timeout = absl::Milliseconds(options->heartbeat_timeout_ms);
    service_options.cluster_register_timeout =
        absl::Milliseconds(options->cluster_register_timeout_ms);
    service_options.shutdown_timeout = absl::Milliseconds(options->shutdown_timeout_ms);

    auto service = xla::GetDistributedRuntimeService(std::string(view(address)), service_options);
    if (!service.ok()) return fail(service.status(), error);
    *out = new zml_coordination_service{std::move(*service)};
    return 0;
}

void zml_coordination_service_destroy(zml_coordination_service *service) {
    if (service == nullptr) return;
    service->service->Shutdown();
    delete service;
}

int zml_coordination_client_connect(zig_slice address,
                                    const zml_coordination_client_options *options,
                                    zml_coordination_client **out, zig_slice *error) {
    xla::DistributedRuntimeClient::Options client_options;
    client_options.node_id = options->node_id;
    client_options.rpc_timeout = absl::Milliseconds(options->rpc_timeout_ms);
    client_options.init_timeout = absl::Milliseconds(options->init_timeout_ms);
    client_options.shutdown_timeout = absl::Milliseconds(options->shutdown_timeout_ms);
    client_options.heartbeat_timeout = absl::Milliseconds(options->heartbeat_timeout_ms);
    // `Distributed.deinit` shuts down explicitly, in the job-wide order.
    client_options.shutdown_on_destruction = false;

    auto client = xla::GetDistributedRuntimeClient(std::string(view(address)), client_options);
    absl::Status status = client->Connect();
    if (!status.ok()) return fail(status, error);
    *out = new zml_coordination_client{std::move(client)};
    return 0;
}

int zml_coordination_client_shutdown(zml_coordination_client *client, zig_slice *error) {
    absl::Status status = client->client->Shutdown();
    if (!status.ok()) return fail(status, error);
    return 0;
}

void zml_coordination_client_destroy(zml_coordination_client *client) { delete client; }

int zml_coordination_client_get(zml_coordination_client *client, zig_slice key,
                                int64_t timeout_ms, zig_slice *value, zig_slice *error) {
    return finish(client->client->BlockingKeyValueGet(view(key), absl::Milliseconds(timeout_ms)),
                  value, error);
}

int zml_coordination_client_try_get(zml_coordination_client *client, zig_slice key,
                                    zig_slice *value, zig_slice *error) {
    return finish(client->client->KeyValueTryGet(view(key)), value, error);
}

int zml_coordination_client_set(zml_coordination_client *client, zig_slice key,
                                zig_slice value, zig_slice *error) {
    absl::Status status =
        client->client->KeyValueSet(view(key), view(value), /*allow_overwrite=*/true);
    if (!status.ok()) return fail(status, error);
    return 0;
}

int zml_coordination_client_wait_at_barrier(zml_coordination_client *client,
                                            zig_slice barrier_id, int64_t timeout_ms,
                                            zig_slice *error) {
    absl::Status status = client->client->WaitAtBarrier(
        std::string(view(barrier_id)), absl::Milliseconds(timeout_ms), std::nullopt);
    if (!status.ok()) return fail(status, error);
    return 0;
}

void zml_coordination_free(zig_slice slice) { std::free(slice.ptr); }

}  // extern "C"
