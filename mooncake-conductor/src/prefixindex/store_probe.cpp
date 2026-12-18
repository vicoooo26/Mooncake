#include "conductor/prefixindex/store_probe.h"

#include <curl/curl.h>
#include <json/json.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace mooncake::conductor::prefixindex {
namespace {

// The admin plane splits the decoded `keys` value on commas, so a key that
// contains one cannot be expressed. Object keys are prefix + hex + suffix.
constexpr size_t kKeysPerRequest = 512;
constexpr long kConnectTimeoutMs = 1000;
constexpr long kTimeoutMs = 5000;
constexpr size_t kMaxResponseBytes = 256U * 1024U * 1024U;

struct ResponseBody {
    std::string text;
    bool too_large = false;
};

size_t AppendResponse(char* data, size_t size, size_t count, void* user) {
    auto* body = static_cast<ResponseBody*>(user);
    const size_t bytes = size * count;
    if (bytes > kMaxResponseBytes - body->text.size()) {
        body->too_large = true;
        return 0;
    }
    body->text.append(data, bytes);
    return bytes;
}

bool EnsureCurlRuntime() {
    static const CURLcode status = curl_global_init(CURL_GLOBAL_DEFAULT);
    return status == CURLE_OK;
}

class HttpStoreProbe final : public StoreProbe {
   public:
    explicit HttpStoreProbe(std::string endpoint)
        : endpoint_(std::move(endpoint)) {}

    std::string BatchExists(const std::vector<std::string>& keys,
                            std::vector<char>* present) const override;

   private:
    std::string Query(const std::vector<std::string>& keys,
                      std::vector<char>* present) const;

    const std::string endpoint_;
};

std::string HttpStoreProbe::Query(const std::vector<std::string>& keys,
                                  std::vector<char>* present) const {
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
        curl_easy_init(), curl_easy_cleanup);
    if (!curl) return "could not create the HTTP client";

    std::string joined;
    for (const auto& key : keys) {
        if (key.empty() || key.find(',') != std::string::npos)
            return "object key cannot be expressed in a batch query";
        if (!joined.empty()) joined.push_back(',');
        joined += key;
    }
    char* escaped = curl_easy_escape(curl.get(), joined.c_str(),
                                     static_cast<int>(joined.size()));
    if (escaped == nullptr) return "could not encode the batch query";
    std::string url = endpoint_ + "/batch_query_keys?keys=" + escaped;
    curl_free(escaped);

    ResponseBody body;
    if (curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str()) != CURLE_OK ||
        curl_easy_setopt(curl.get(), CURLOPT_PROXY, "") != CURLE_OK ||
        curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L) != CURLE_OK ||
        curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L) != CURLE_OK ||
        curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT_MS,
                         kConnectTimeoutMs) != CURLE_OK ||
        curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT_MS, kTimeoutMs) !=
            CURLE_OK ||
        curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, AppendResponse) !=
            CURLE_OK ||
        curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &body) != CURLE_OK) {
        return "could not configure the HTTP client";
    }

    const CURLcode status = curl_easy_perform(curl.get());
    if (body.too_large) return "probe response exceeds the size limit";
    if (status != CURLE_OK) return curl_easy_strerror(status);
    long http_status = 0;
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_status);
    if (http_status != 200)
        return "probe HTTP status " + std::to_string(http_status);

    Json::CharReaderBuilder builder;
    Json::Value root;
    std::string error;
    const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    if (!reader->parse(body.text.data(), body.text.data() + body.text.size(),
                       &root, &error) ||
        !root.isObject() || !root["success"].asBool()) {
        return "probe response is not a successful batch query: " + error;
    }
    const Json::Value& data = root["data"];
    if (!data.isObject()) return "probe response has no key data";
    for (size_t i = 0; i < keys.size(); ++i) {
        const Json::Value& entry = data[keys[i]];
        (*present)[i] =
            entry.isObject() && entry["ok"].isBool() && entry["ok"].asBool();
    }
    return "";
}

std::string HttpStoreProbe::BatchExists(const std::vector<std::string>& keys,
                                        std::vector<char>* present) const {
    if (present == nullptr) return "probe output is null";
    if (!EnsureCurlRuntime()) return "could not initialize libcurl";
    std::vector<char> resolved(keys.size(), 0);
    for (size_t start = 0; start < keys.size(); start += kKeysPerRequest) {
        const size_t end = std::min(keys.size(), start + kKeysPerRequest);
        const std::vector<std::string> chunk(keys.begin() + start,
                                             keys.begin() + end);
        std::vector<char> chunk_present(chunk.size(), 0);
        if (auto error = Query(chunk, &chunk_present); !error.empty())
            return error;
        std::copy(chunk_present.begin(), chunk_present.end(),
                  resolved.begin() + start);
    }
    *present = std::move(resolved);
    return "";
}

}  // namespace

std::shared_ptr<StoreProbe> CreateHttpStoreProbe(const std::string& endpoint) {
    if (!endpoint.starts_with("http://") && !endpoint.starts_with("https://"))
        return nullptr;
    return std::make_shared<HttpStoreProbe>(endpoint);
}

std::map<std::string, std::shared_ptr<StoreProbe>> CreateStoreProbes(
    const std::map<std::string, std::string>& endpoints) {
    std::map<std::string, std::shared_ptr<StoreProbe>> probes;
    for (const auto& [domain, endpoint] : endpoints) {
        if (domain.empty()) continue;
        if (auto probe = CreateHttpStoreProbe(endpoint)) {
            probes.emplace(domain, std::move(probe));
        }
    }
    return probes;
}

}  // namespace mooncake::conductor::prefixindex
