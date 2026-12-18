#include <gtest/gtest.h>
#include <json/json.h>

#include <algorithm>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "conductor/common/types.h"
#include "conductor/prefixindex/hash_strategy.h"
#include "conductor/prefixindex/hybrid_index.h"
#include "conductor/prefixindex/layout_parser.h"
#include "conductor/prefixindex/prefix_indexer.h"
#include "conductor/prefixindex/store_probe.h"

namespace mooncake::conductor {
namespace {

using namespace prefixindex;
using common::PublisherKind;

constexpr const char* kKeyPrefix = "Qwen-Qwen4-35B-A3B-dtype_bfloat16_";
constexpr size_t kBlockTokens = 16;
constexpr size_t kTokenCount = 160;

HashProfile SglangProfile() {
    common::HashProfileConfig config{"sglang", "sha256_raw", "0", "first64_be"};
    HashProfile profile;
    EXPECT_EQ(ResolveHashProfile(config, &profile), "");
    return profile;
}

common::ServiceConfig Service() {
    return {.endpoint = "tcp://127.0.0.1:19876",
            .publisher_kind = PublisherKind::kSglang,
            .model_name = "Qwen/Qwen4-35B-A3B",
            .tenant_id = "default",
            .instance_id = "p0",
            .block_size = static_cast<int64_t>(kBlockTokens),
            .hash_profile = SglangProfile()};
}

ContextKey ContextOf(const common::ServiceConfig& service) {
    return {service.tenant_id, service.model_name, service.lora_name,
            service.block_size};
}

Json::Value Part(const char* suffix) {
    Json::Value part(Json::objectValue);
    part["key_suffix"] = suffix;
    return part;
}

Json::Value Group(int64_t id, const char* kind, const char* match,
                  std::vector<Json::Value> parts) {
    Json::Value group(Json::objectValue);
    group["group_idx"] = id;
    group["kind"] = kind;
    group["match"] = match;
    group["block_tokens"] = static_cast<int64_t>(kBlockTokens);
    group["alignment_tokens"] = static_cast<int64_t>(kBlockTokens);
    group["required"] = true;
    Json::Value array(Json::arrayValue);
    for (auto& part : parts) array.append(std::move(part));
    group["parts"] = std::move(array);
    return group;
}

Json::Value Declaration() {
    Json::Value root(Json::objectValue);
    root["format"] = "sglang-hybrid-v1";
    root["layout_id"] = "Qwen-Qwen4-35B-A3B-dtype_bfloat16_p16";
    root["hash_unit_tokens"] = static_cast<int64_t>(kBlockTokens);
    root["alignment_tokens"] = static_cast<int64_t>(kBlockTokens);
    root["storage_domain"] = "mooncake";
    root["key_prefix"] = kKeyPrefix;
    Json::Value groups(Json::arrayValue);
    groups.append(Group(0, "full_attention", "dense",
                        {Part("_0_k"), Part("_0_v")}));
    groups.append(Group(1, "mamba", "checkpoint",
                        {Part("_0_temporal"), Part("_0_state_0")}));
    root["groups"] = std::move(groups);
    return root;
}

std::string Text(const Json::Value& value) {
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    return Json::writeString(writer, value);
}

std::vector<int32_t> Tokens() {
    std::vector<int32_t> tokens(kTokenCount);
    std::iota(tokens.begin(), tokens.end(), 1);
    return tokens;
}

std::vector<HashBlock> StorageHashes(const common::ServiceConfig& service) {
    std::vector<HashBlock> blocks;
    std::string error;
    auto strategy = CreateHashStrategy(service.hash_profile, &error,
                                       HashDomain::kSglangStorage);
    EXPECT_NE(strategy, nullptr) << error;
    if (strategy) {
        EXPECT_EQ(strategy->Compute(ContextOf(service), Tokens(), std::nullopt,
                                    &blocks),
                  "");
    }
    return blocks;
}

// Answers from a fixed object set, the way the Store admin plane does.
class FakeProbe : public StoreProbe {
   public:
    std::set<std::string> existing;
    mutable std::vector<std::string> last_keys;

    std::string BatchExists(const std::vector<std::string>& keys,
                            std::vector<char>* present) const override {
        last_keys = keys;
        present->assign(keys.size(), 0);
        for (size_t i = 0; i < keys.size(); ++i)
            (*present)[i] = existing.contains(keys[i]) ? 1 : 0;
        return "";
    }
};

struct Fixture {
    common::ServiceConfig service = Service();
    ContextKey context = ContextOf(service);
    std::vector<HashBlock> storage = StorageHashes(service);
    std::shared_ptr<FakeProbe> probe = std::make_shared<FakeProbe>();
    PrefixCacheTable table;

    Fixture() {
        SglangDeclaration declaration;
        EXPECT_EQ(ResolveSglangDeclaration(service, Text(Declaration()),
                                           &declaration),
                  "");
        EXPECT_TRUE(table
                        .Register({.context = context,
                                   .profile = service.hash_profile,
                                   .instance_id = "p0",
                                   .dp_rank = 0,
                                   .effective_block_size = service.block_size,
                                   .publisher_kind = PublisherKind::kSglang,
                                   .layout = declaration.placeholder,
                                   .readable_domains =
                                       declaration.binding.readable_domains})
                        .error.empty());
        EXPECT_EQ(table.ActivateDeployment(context, service.hash_profile,
                                           declaration.binding, "p0", 0),
                  "");
        table.SetStoreProbes({{"mooncake", probe}});
    }

    // Object key of one declared part at the page that ends at `boundary`.
    std::string Key(size_t boundary, const char* suffix) const {
        return kKeyPrefix +
               DigestToHex(storage.at(boundary / kBlockTokens - 1).digest) +
               suffix;
    }

    void AddKv(size_t pages) {
        for (size_t page = 1; page <= pages; ++page) {
            probe->existing.insert(Key(page * kBlockTokens, "_0_k"));
            probe->existing.insert(Key(page * kBlockTokens, "_0_v"));
        }
    }

    void AddState(size_t boundary) {
        probe->existing.insert(Key(boundary, "_0_temporal"));
        probe->existing.insert(Key(boundary, "_0_state_0"));
    }

    int64_t Disk() const { return table.Query(context, Tokens()).at("p0").disk; }
};

TEST(HybridStoreProbe, ReportsStoreBoundaryWithoutAnyIndexEvent) {
    Fixture fixture;
    // A restarted Conductor has no events; the Store still holds the objects.
    EXPECT_EQ(fixture.Disk(), 0);

    fixture.AddKv(10);
    EXPECT_EQ(fixture.Disk(), 0) << "KV alone is not recoverable";

    fixture.AddState(64);
    EXPECT_EQ(fixture.Disk(), 64);

    fixture.AddState(160);
    const auto full = fixture.table.Query(fixture.context, Tokens()).at("p0");
    EXPECT_EQ(full.disk, 160);
    EXPECT_EQ(full.longest_match_tokens, 160);
}

TEST(HybridStoreProbe, IncompleteStateSetAndDenseHolesAreRejected) {
    Fixture fixture;
    fixture.AddKv(10);
    fixture.AddState(64);
    fixture.AddState(160);
    EXPECT_EQ(fixture.Disk(), 160);

    fixture.probe->existing.erase(fixture.Key(160, "_0_state_0"));
    EXPECT_EQ(fixture.Disk(), 64);

    // A KV page missing before the checkpoint invalidates every later boundary.
    fixture.probe->existing.erase(fixture.Key(32, "_0_v"));
    EXPECT_EQ(fixture.Disk(), 0);
}

TEST(HybridStoreProbe, ProbeKeysFollowTheDeclaredObjectRules) {
    Fixture fixture;
    fixture.AddKv(10);
    fixture.AddState(64);
    EXPECT_EQ(fixture.Disk(), 64);

    const auto& keys = fixture.probe->last_keys;
    const size_t rules = 4;
    ASSERT_EQ(keys.size(), (kTokenCount / kBlockTokens) * rules);
    EXPECT_EQ(keys[0], fixture.Key(16, "_0_k"));
    EXPECT_EQ(keys[1], fixture.Key(16, "_0_v"));
    EXPECT_EQ(keys[2], fixture.Key(16, "_0_temporal"));
    EXPECT_EQ(keys[3], fixture.Key(16, "_0_state_0"));
    EXPECT_EQ(keys[keys.size() - 1], fixture.Key(160, "_0_state_0"));
}

}  // namespace
}  // namespace mooncake::conductor
