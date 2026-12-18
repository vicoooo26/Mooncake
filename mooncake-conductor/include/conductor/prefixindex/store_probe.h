#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mooncake::conductor::prefixindex {

// Live object-existence probe against a storage backend. An engine restores a
// prefix only for the objects it finds in the Store, so a query that must
// agree with the engine cannot be derived from the event index alone: the
// index is in-memory and loses everything the Store publisher emitted while
// Conductor was not listening.
class StoreProbe {
   public:
    virtual ~StoreProbe() = default;

    // Returns an empty string on success and fills present with one entry per
    // key (1 when the object exists). On failure present is left untouched.
    virtual std::string BatchExists(const std::vector<std::string>& keys,
                                    std::vector<char>* present) const = 0;
};

// Mooncake master admin plane: GET <endpoint>/batch_query_keys?keys=a,b,c.
// The admin read grants no lease and needs no Store client or transfer
// engine. Returns nullptr when the endpoint is not an HTTP(S) URL.
std::shared_ptr<StoreProbe> CreateHttpStoreProbe(const std::string& endpoint);

// Builds one probe per storage domain; unusable endpoints are dropped.
std::map<std::string, std::shared_ptr<StoreProbe>> CreateStoreProbes(
    const std::map<std::string, std::string>& endpoints);

}  // namespace mooncake::conductor::prefixindex
