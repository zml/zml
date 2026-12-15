#include "tpuinfo.h"

#include <chrono>
#include <memory>
#include <string>

#include <grpcpp/grpcpp.h>

#include "tpu_metric_service.grpc.pb.h"
#include "tpu_metric_service.pb.h"

using tpu::monitoring::runtime::MetricRequest;
using tpu::monitoring::runtime::MetricResponse;
using tpu::monitoring::runtime::RuntimeMetricService;

static MetricResponse FetchMetric(const char* address, const char* metric_name,
                                  bool* ok) {
  auto channel =
      grpc::CreateChannel(address, grpc::InsecureChannelCredentials());
  auto stub = RuntimeMetricService::NewStub(channel);
  
  grpc::ClientContext ctx;
  ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(1));
  
  MetricRequest req;
  req.set_metric_name(metric_name);
  
  MetricResponse resp;
  auto status = stub->GetRuntimeMetric(&ctx, req, &resp);
  *ok = status.ok();
  
  return resp;
}

extern "C" int tpu_query_int(const char* address, const char* metric_name,
                              long long* device_ids, long long* values,
                              int max_n) {
  bool ok;
  auto resp = FetchMetric(address, metric_name, &ok);
  if (!ok) return -1;

  // Ids repeat when each chiplet has its own process: keep every entry.
  int i = 0;
  for (const auto& m : resp.metric().metrics()) {
    if (i >= max_n) break;

    device_ids[i] = m.attribute().value().int_attr();
    values[i] = m.gauge().as_int();
    ++i;
  }

  return i;
}

extern "C" int tpu_query_double(const char* address, const char* metric_name,
                                 long long* device_ids, double* values,
                                 int max_n) {
  bool ok;
  auto resp = FetchMetric(address, metric_name, &ok);
  if (!ok) return -1;

  // Ids repeat when each chiplet has its own process: keep every entry.
  int i = 0;
  for (const auto& m : resp.metric().metrics()) {
    if (i >= max_n) break;

    device_ids[i] = m.attribute().value().int_attr();
    values[i] = m.gauge().as_double();
    ++i;
  }

  return i;
}
