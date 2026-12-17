#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "conductor/prefixindex/cache_layout.h"
#include "conductor/zmq/event_type.h"

namespace mooncake::conductor::prefixindex {

// Producer-specific layout parsers and event assertions share the common
// CacheLayout representation used by the grouped matcher.

// Shared layout interpretation for vLLM and vLLM-Ascend. The current complete
// deployment declaration uses the connector's ascend-store-v1 wire schema;
// recovery policies remain constrained by the built-in model catalog.
std::string ResolveVllmDeployment(const common::ServiceConfig& service,
                                  std::string_view declaration,
                                  SourceLayout* result);

// A declared hybrid deployment: the unavailable layout a context registers
// before activation, plus the complete binding the declaration certifies.
struct SglangDeclaration {
    std::shared_ptr<const CacheLayout> placeholder;
    SourceLayout binding;
};

// Parse a `sglang-hybrid-v1` declaration published by a SGLang engine's
// `/get_hicache_l3_cache_layout` endpoint or supplied as static JSON. The
// declaration enumerates every (rank, component) object key the deployment
// writes, so a hybrid context can be certified without the model catalog.
// Group zero must be the dense KV group: engine page events resolve to it.
std::string ResolveSglangDeclaration(const common::ServiceConfig& service,
                                     std::string_view declaration,
                                     SglangDeclaration* result);

// Ordinary contexts accept only the default full-prefix cache group.
std::string ValidateVllmGroup(std::optional<int64_t> group);
std::string ValidateVllmStoredAssertions(const zmq::VllmStoredEvent& event,
                                         const common::ServiceConfig& service);

// The caller resolves the group and medium before checking its layout.
std::string ValidateVllmGroupedStoredAssertions(
    const zmq::VllmStoredEvent& event, const common::ServiceConfig& service,
    const CacheLayout& layout, const CacheGroupLayout& group, StorageTier tier);

}  // namespace mooncake::conductor::prefixindex
