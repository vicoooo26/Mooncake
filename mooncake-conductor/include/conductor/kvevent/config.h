#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "conductor/common/types.h"

namespace mooncake::conductor::kvevent {

// Startup-only configuration. Do not add these fields to the RPC ServiceConfig.
struct StaticServiceConfig {
    common::ServiceConfig service;
    // nullopt means a legacy config; an empty value is a configured but
    // invalid address. Neither case prevents subscribing to KV events.
    std::optional<std::string> engine_http_base_url;
    // A `sglang-hybrid-v1` declaration that certifies the deployment's
    // complete cache-group and object layout. nullopt leaves the context on
    // the ordinary full-prefix path.
    std::optional<std::string> cache_layout;
};

// Loads the static service list from CONDUCTOR_CONFIG_PATH (default
// ~/.mooncake/conductor_config.json).
//  - .yaml and .yml use YAML, other paths use JSON/JSONC;
//  - file missing/unreadable: warn, return empty list (do not exit);
//  - config parse failure: log error and exit(1);
//  - unknown service type: log error, skip the entry;
//  - *http_server_port is set from the file's http_server_port field;
//    an absent field leaves the port as 0.
//  - *rpc_server_port is set from the file's rpc_server_port field;
//    an absent field keeps the caller's incoming value (an explicit 0
//    disables the RPC channel).
//  - *max_blocks_per_context (when non-null) is set from the file's
//    max_blocks_per_context field; an absent field keeps the caller's
//    incoming value, 0 disables capacity eviction, and a negative or
//    non-integer value logs an error and exits(1).
//  - a service's cache_layout (declaration text or object) or
//    cache_layout_path (file contents) becomes its cache_layout declaration;
//    an unreadable or conflicting value logs an error and leaves the service
//    without one.
//  - *storage_probe_endpoints (when non-null) is filled from the file's
//    storage_probe_endpoints object, which maps a declared layout's
//    storage_domain to the Store admin base URL used to probe object
//    existence at query time; invalid entries are logged and dropped.
std::vector<StaticServiceConfig> ParseConfig(
    int* http_server_port, int* rpc_server_port,
    size_t* max_blocks_per_context = nullptr,
    std::map<std::string, std::string>* storage_probe_endpoints = nullptr);

}  // namespace mooncake::conductor::kvevent
