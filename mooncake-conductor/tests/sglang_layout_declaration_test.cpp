#include <gtest/gtest.h>
#include <json/json.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "conductor/common/types.h"
#include "conductor/kvevent/config.h"
#include "conductor/prefixindex/hash_strategy.h"
#include "conductor/prefixindex/hybrid_index.h"
#include "conductor/prefixindex/layout_parser.h"
#include "conductor/prefixindex/prefix_indexer.h"

namespace mooncake::conductor {
namespace {

using namespace prefixindex;
using common::PublisherKind;

constexpr const char* kKeyPrefix = "Qwen-Qwen4-35B-A3B-dtype_bfloat16_";

HashProfile SglangProfile() {
    common::HashProfileConfig config{"sglang", "sha256_raw", "0", "first64_be"};
    HashProfile profile;
    EXPECT_EQ(ResolveHashProfile(config, &profile), "");
    return profile;
}

common::ServiceConfig Service(PublisherKind kind = PublisherKind::kSglang) {
    return {.endpoint = "tcp://127.0.0.1:19876",
            .publisher_kind = kind,
            .model_name = "Qwen/Qwen4-35B-A3B",
            .tenant_id = "default",
            .instance_id = "p0",
            .block_size = 16,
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
    group["block_tokens"] = 16;
    group["alignment_tokens"] = 16;
    group["required"] = true;
    Json::Value array(Json::arrayValue);
    for (auto& part : parts) array.append(std::move(part));
    group["parts"] = std::move(array);
    return group;
}

// The declared deployment: dense KV pages plus a recurrent-state checkpoint
// whose objects exist only at the boundaries the engine checkpointed.
Json::Value Declaration() {
    Json::Value root(Json::objectValue);
    root["format"] = "sglang-hybrid-v1";
    root["layout_id"] = "Qwen-Qwen4-35B-A3B-dtype_bfloat16_p16";
    root["hash_unit_tokens"] = 16;
    root["alignment_tokens"] = 16;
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

std::vector<int32_t> Tokens(size_t count = 160) {
    std::vector<int32_t> tokens(count);
    std::iota(tokens.begin(), tokens.end(), 1);
    return tokens;
}

std::vector<HashBlock> Hashes(const common::ServiceConfig& service,
                              HashDomain domain) {
    std::vector<HashBlock> blocks;
    std::string error;
    auto strategy = CreateHashStrategy(service.hash_profile, &error, domain);
    EXPECT_NE(strategy, nullptr) << error;
    if (strategy) {
        EXPECT_EQ(strategy->Compute(ContextOf(service), Tokens(), std::nullopt,
                                    &blocks),
                  "");
    }
    return blocks;
}

TEST(SglangLayoutDeclaration, ResolvesPlaceholderAndCompleteBinding) {
    const auto service = Service();
    SglangDeclaration declaration;
    ASSERT_EQ(ResolveSglangDeclaration(service, Text(Declaration()),
                                       &declaration),
              "");
    ASSERT_NE(declaration.placeholder, nullptr);
    EXPECT_EQ(declaration.placeholder->id,
              "Qwen-Qwen4-35B-A3B-dtype_bfloat16_p16");
    EXPECT_EQ(declaration.placeholder->hash_unit_tokens, 16);
    EXPECT_TRUE(declaration.placeholder->groups.empty());
    EXPECT_FALSE(declaration.placeholder->unavailable_reason.empty());

    const auto& binding = declaration.binding;
    ASSERT_NE(binding.layout, nullptr);
    EXPECT_TRUE(binding.layout->unavailable_reason.empty());
    ASSERT_EQ(binding.layout->groups.size(), 2u);
    EXPECT_EQ(binding.layout->groups[0].match, MatchPolicy::kDense);
    EXPECT_EQ(binding.layout->groups[0].event_kind, "full_attention");
    EXPECT_EQ(binding.layout->groups[1].match, MatchPolicy::kCheckpoint);
    EXPECT_EQ(binding.layout->groups[1].event_kind, "mamba");
    EXPECT_EQ(binding.source, LayoutSource::kSglang);
    EXPECT_EQ(binding.hash_domain, HashDomain::kSglangEvent);
    EXPECT_EQ(binding.storage_domain, "mooncake");
    EXPECT_EQ(binding.readable_domains, std::set<std::string>{"mooncake"});
    ASSERT_EQ(binding.groups.size(), 2u);
    EXPECT_EQ(binding.groups.at(0), 0u);
    EXPECT_EQ(binding.groups.at(1), 1u);
    ASSERT_EQ(binding.objects.size(), 4u);
    EXPECT_EQ(binding.objects[0].key_prefix, kKeyPrefix);
    EXPECT_EQ(binding.objects[0].key_suffix, "_0_k");
    EXPECT_EQ(binding.objects[0].group, 0u);
    EXPECT_EQ(binding.objects[0].part, 0u);
    EXPECT_EQ(binding.objects[3].group, 1u);
    EXPECT_EQ(binding.objects[3].part, 1u);

    // The Store publisher projects the storage hash namespace instead.
    SglangDeclaration store;
    ASSERT_EQ(ResolveSglangDeclaration(Service(PublisherKind::kMooncake),
                                       Text(Declaration()), &store),
              "");
    EXPECT_EQ(store.binding.source, LayoutSource::kMooncake);
    EXPECT_EQ(store.binding.hash_domain, HashDomain::kSglangStorage);
    EXPECT_EQ(*store.placeholder, *declaration.placeholder);
}

TEST(SglangLayoutDeclaration, RejectsDeclarationsThatCannotCertifyRecovery) {
    const auto service = Service();
    const auto rejects = [&](const Json::Value& root, const char* what) {
        SCOPED_TRACE(what);
        SglangDeclaration declaration;
        EXPECT_FALSE(
            ResolveSglangDeclaration(service, Text(root), &declaration).empty());
    };

    auto root = Declaration();
    root["format"] = "ascend-store-v1";
    rejects(root, "unsupported format");

    root = Declaration();
    root["hash_unit_tokens"] = 32;
    rejects(root, "hash unit conflicts with the registered block size");

    root = Declaration();
    root["key_prefix"] = "Qwen-Qwen4-35B-A3B-dtype_bfloat16";
    rejects(root, "prefix must end at the hash separator");

    root = Declaration();
    root["groups"][0]["match"] = "checkpoint";
    rejects(root, "engine pages resolve to group zero, which must be dense");

    root = Declaration();
    root["groups"][0]["parts"].append(Part("_0_k"));
    rejects(root, "duplicate part");

    root = Declaration();
    root["groups"][0]["parts"].append(Part("_k"));
    rejects(root, "nested suffix matches two rules");

    root = Declaration();
    {
        Json::Value groups(Json::arrayValue);
        groups.append(root["groups"][1]);
        root["groups"] = std::move(groups);
    }
    rejects(root, "missing dense KV group");

    root = Declaration();
    root["groups"][1]["parts"].append(Part("0_state_0"));
    rejects(root, "suffix must start at the separator");

    SglangDeclaration declaration;
    EXPECT_FALSE(ResolveSglangDeclaration(Service(PublisherKind::kVllm),
                                          Text(Declaration()), &declaration)
                     .empty());
    auto vllm_profile = Service();
    vllm_profile.hash_profile = [] {
        common::HashProfileConfig config{"vllm_v1", "sha256_cbor", "0",
                                         "low64_be"};
        HashProfile profile;
        EXPECT_EQ(ResolveHashProfile(config, &profile), "");
        return profile;
    }();
    EXPECT_FALSE(
        ResolveSglangDeclaration(vllm_profile, Text(Declaration()),
                                 &declaration)
            .empty());
}

TEST(SglangLayoutDeclaration, JointKvAndStateBoundaryDrivesReportedPrefix) {
    const auto service = Service();
    SglangDeclaration declaration;
    ASSERT_EQ(ResolveSglangDeclaration(service, Text(Declaration()),
                                       &declaration),
              "");
    const auto context = ContextOf(service);
    const auto tokens = Tokens();

    PrefixCacheTable table;
    ASSERT_TRUE(table
                    .Register({.context = context,
                               .profile = service.hash_profile,
                               .instance_id = "p0",
                               .dp_rank = 0,
                               .effective_block_size = 16,
                               .publisher_kind = PublisherKind::kSglang,
                               .layout = declaration.placeholder,
                               .readable_domains =
                                   declaration.binding.readable_domains})
                    .error.empty());
    // An unavailable context never reports a recoverable prefix.
    EXPECT_EQ(table.Query(context, tokens).at("p0").longest_match_tokens, 0);
    ASSERT_EQ(table.ActivateDeployment(context, service.hash_profile,
                                       declaration.binding, "p0", 0),
              "");

    GroupMutation kv{.context = context,
                     .group = 0,
                     .tier = StorageTier::kDevice,
                     .owner = EngineOwner{"stream", "p0", 0},
                     .hash_domain = HashDomain::kSglangEvent};
    for (const auto& hash : Hashes(service, HashDomain::kSglangEvent)) {
        kv.prefixes.push_back(hash.projected);
    }
    ASSERT_EQ(table.StoreGrouped(kv), "");

    const auto storage = Hashes(service, HashDomain::kSglangStorage);
    const auto state = [&](size_t boundary, size_t part,
                           const std::string& object) {
        return GroupMutation{
            .context = context,
            .prefixes = {storage.at(boundary / 16 - 1).projected},
            .group = 1,
            .part = part,
            .tier = StorageTier::kDisk,
            .owner = SharedObjectOwner{"store", "backend", object},
            .storage_domain = "mooncake",
            .hash_domain = HashDomain::kSglangStorage};
    };

    // KV alone is not a recoverable prefix: the state group is required.
    EXPECT_EQ(table.Query(context, tokens).at("p0").disk, 0);

    ASSERT_EQ(table.StoreGrouped(state(64, 0, "s0-temporal")), "");
    ASSERT_EQ(table.StoreGrouped(state(64, 1, "s0-state")), "");
    EXPECT_EQ(table.Query(context, tokens).at("p0").disk, 64);

    ASSERT_EQ(table.StoreGrouped(state(160, 0, "s1-temporal")), "");
    ASSERT_EQ(table.StoreGrouped(state(160, 1, "s1-state")), "");
    const auto full = table.Query(context, tokens).at("p0");
    EXPECT_EQ(full.disk, 160);
    EXPECT_EQ(full.longest_match_tokens, 160);

    // One missing state component invalidates that boundary only.
    ASSERT_EQ(table.RemoveGrouped(state(160, 1, "s1-state")), "");
    const auto shortened = table.Query(context, tokens).at("p0");
    EXPECT_EQ(shortened.disk, 64);
    EXPECT_EQ(shortened.longest_match_tokens, 64);
}

class ConfigEnvGuard {
   public:
    ConfigEnvGuard() { unsetenv("CONDUCTOR_CONFIG_PATH"); }
    ~ConfigEnvGuard() { unsetenv("CONDUCTOR_CONFIG_PATH"); }
    void SetPath(const std::string& path) {
        setenv("CONDUCTOR_CONFIG_PATH", path.c_str(), 1);
    }
};

TEST(ParseConfig, ReadsInlineAndFileCacheLayoutDeclarations) {
    ConfigEnvGuard guard;
    const std::string declaration_path =
        ::testing::TempDir() + "conductor_cache_layout.json";
    {
        std::ofstream out(declaration_path);
        out << Text(Declaration());
    }
    const std::string path =
        ::testing::TempDir() + "conductor_cfg_declaration.json";
    {
        const auto service = [](const char* type, int port) {
            Json::Value entry(Json::objectValue);
            entry["endpoint"] = "tcp://127.0.0.1:" + std::to_string(port);
            entry["type"] = type;
            entry["modelname"] = "m1";
            entry["block_size"] = 16;
            entry["dp_rank"] = 0;
            Json::Value profile(Json::objectValue);
            profile["strategy"] = "sglang";
            profile["algorithm"] = "sha256_raw";
            profile["index_projection"] = "first64_be";
            entry["hash_profile"] = std::move(profile);
            return entry;
        };

        Json::Value instances(Json::objectValue);

        Json::Value inline_object = service("SGLang", 5557);
        inline_object["cache_layout"] = Declaration();
        instances["inline-object"] = std::move(inline_object);

        Json::Value inline_text = service("SGLang", 5558);
        inline_text["cache_layout"] = Text(Declaration());
        instances["inline-text"] = std::move(inline_text);

        Json::Value from_file = service("Mooncake", 5559);
        from_file["cache_layout_path"] = declaration_path;
        instances["from-file"] = std::move(from_file);

        Json::Value conflicting = service("SGLang", 5560);
        conflicting["cache_layout"] = Text(Declaration());
        conflicting["cache_layout_path"] = declaration_path;
        instances["conflicting"] = std::move(conflicting);

        Json::Value unreadable = service("SGLang", 5561);
        unreadable["cache_layout_path"] = "/nonexistent/layout.json";
        instances["unreadable"] = std::move(unreadable);

        instances["undeclared"] = service("SGLang", 5562);

        Json::Value config(Json::objectValue);
        config["kvevent_instance"] = std::move(instances);

        std::ofstream out(path);
        out << Text(config);
    }
    guard.SetPath(path);

    int port = 0;
    int rpc_port = 0;
    const auto services = kvevent::ParseConfig(&port, &rpc_port);
    ASSERT_EQ(services.size(), 6u);
    const auto find = [&](const std::string& instance) {
        const auto it = std::find_if(
            services.begin(), services.end(), [&](const auto& entry) {
                return entry.service.instance_id == instance;
            });
        EXPECT_NE(it, services.end()) << instance;
        return it == services.end() ? kvevent::StaticServiceConfig{}
                                    : *it;
    };

    const auto inline_object = find("inline-object");
    ASSERT_TRUE(inline_object.cache_layout.has_value());
    Json::Value parsed;
    std::string parse_error;
    std::istringstream declaration_stream(*inline_object.cache_layout);
    ASSERT_TRUE(Json::parseFromStream(Json::CharReaderBuilder(),
                                      declaration_stream, &parsed,
                                      &parse_error))
        << parse_error;
    EXPECT_EQ(parsed["format"].asString(), "sglang-hybrid-v1");
    EXPECT_EQ(parsed["groups"].size(), 2u);

    EXPECT_EQ(find("inline-text").cache_layout, Text(Declaration()));
    EXPECT_EQ(find("from-file").cache_layout, Text(Declaration()));
    // An unusable declaration leaves the service configured without one.
    EXPECT_FALSE(find("conflicting").cache_layout.has_value());
    EXPECT_FALSE(find("unreadable").cache_layout.has_value());
    EXPECT_FALSE(find("undeclared").cache_layout.has_value());

    std::remove(path.c_str());
    std::remove(declaration_path.c_str());
}

}  // namespace
}  // namespace mooncake::conductor
