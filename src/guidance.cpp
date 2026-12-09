#include "guidance.hpp"
#include "sha256.hpp"
#include <openssl/evp.h>
#include <openssl/x509.h>
#include <openssl/core_names.h>
#include <ctime>
#include <fstream>
#include <sstream>
#include <regex>
#include <algorithm>

namespace xe2 {

namespace fs = std::filesystem;

// Static member initialization
std::optional<GuidanceSet> GuidanceState::active_set_ = std::nullopt;
std::string GuidanceState::injection_string_ = "";
bool GuidanceState::enforce_ = false;
bool GuidanceState::strict_ = false;

std::optional<GuidanceSet> GuidanceLoader::load(const fs::path& guidance_dir) {
    if (!fs::exists(guidance_dir) || !fs::is_directory(guidance_dir)) {
        return std::nullopt;
    }

    fs::path index_path = guidance_dir / "README.md";
    if (!fs::exists(index_path)) {
        return std::nullopt;
    }

    auto index = parse_index(index_path);
    if (!index.has_value()) {
        return std::nullopt;
    }

    GuidanceSet set;
    set.version = index->version;
    set.index = *index;

    for (const auto& doc_path : index->document_paths) {
        fs::path full_path = guidance_dir / doc_path;
        auto doc = parse_document(full_path);
        if (!doc.has_value()) {
            // Document referenced in index but doesn't exist or can't be parsed
            return std::nullopt;
        }
        set.documents[doc_path] = *doc;
    }

    if (!validate_dependencies(set)) {
        return std::nullopt;
    }

    // Circular dependencies are allowed in guidance sets (mutual references are part of the methodology)
    // The recursive quality check traces dependencies through the chain until reaching a self-contained source
    // The validator ensures the chain terminates, not that there are no cycles

    set.system_prompt_injection = GuidanceInjector::format_for_injection(set);

    // Check the seal. A mismatch is recorded on the set and does not prevent the load: a
    // deployment that cannot reproduce the signature still needs the guidance. The warning
    // is printed here so every path that loads a set sees it, including the CLI.
    set.seal_state = GuidanceSeal::verify(guidance_dir);
    if (set.seal_state == SealState::Mismatch) {
        std::fprintf(stderr,
                     "[guidance] WARNING: SEAL.manifest does not match the documents. "
                     "The set was loaded anyway.\n");
        return set;
    }

    // Hashes match. Now check that the manifest is the one that was signed, so the hashes
    // cannot be rewritten along with the documents.
    if (set.seal_state == SealState::Verified) {
        const auto& pub = GuidanceSignature::embedded_public_key();
        if (pub.empty()) {
            // This build ships no public key, so nothing can verify. Not a failure of the set.
            set.seal_state = SealState::Unsigned;
            set.signature_verified = false;
        } else if (!GuidanceSignature::verify_file(
                       guidance_dir, GuidanceSeal::kManifestName,
                       GuidanceSignature::kSignatureName, pub)) {
            set.seal_state = SealState::Unsigned;
            set.signature_verified = false;
            std::fprintf(stderr,
                         "[guidance] WARNING: SEAL.sig is missing or does not verify against "
                         "the embedded key. The set was loaded anyway.\n");
        } else {
            set.signature_verified = true;
        }
    }
    return set;
}

std::optional<GuidanceDocument> GuidanceLoader::parse_document(const fs::path& path) {
    if (!fs::exists(path) || !fs::is_regular_file(path)) {
        return std::nullopt;
    }

    std::ifstream file(path);
    if (!file.is_open()) {
        return std::nullopt;
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();

    GuidanceDocument doc;
    doc.path = path.string();
    doc.content = content;

    std::regex status_re(R"(\*\*Record status:\*\*\s+(.*))");
    std::regex version_re(R"(\*\*Version:\*\*\s+([0-9]+\.[0-9]+\.[0-9]+))");
    std::regex owner_re(R"(\*\*Responsible owner:\*\*\s+(.*))");
    std::regex created_re(R"(\*\*Created:\*\*\s+(.*))");
    std::regex updated_re(R"(\*\*Last updated:\*\*\s+(.*))");
    std::regex scope_re(R"(\*\*Scope:\*\*\s+(.*))");

    std::smatch match;

    if (std::regex_search(content, match, status_re)) {
        doc.status = match[1].str();
    }
    if (std::regex_search(content, match, version_re)) {
        doc.version = match[1].str();
    }
    if (std::regex_search(content, match, owner_re)) {
        doc.responsible_owner = match[1].str();
    }
    if (std::regex_search(content, match, created_re)) {
        doc.created_date = match[1].str();
    }
    if (std::regex_search(content, match, updated_re)) {
        doc.last_updated_date = match[1].str();
    }
    if (std::regex_search(content, match, scope_re)) {
        doc.scope = match[1].str();
    }

    std::regex dep_re(R"(\[([^\]]+)\]\(([^\)]+)\))");
    auto words_begin = std::sregex_iterator(content.begin(), content.end(), dep_re);
    auto words_end = std::sregex_iterator();
    for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
        std::smatch match = *i;
        std::string link = match[2].str();
        if (link.find(".md") != std::string::npos) {
            doc.dependencies.push_back(link);
        }
    }

    return doc;
}

std::optional<GuidanceIndex> GuidanceLoader::parse_index(const fs::path& path) {
    if (!fs::exists(path) || !fs::is_regular_file(path)) {
        return std::nullopt;
    }

    std::ifstream file(path);
    if (!file.is_open()) {
        return std::nullopt;
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();

    GuidanceIndex index;

    std::regex version_re(R"(\*\*Version:\*\*\s+([0-9]+\.[0-9]+\.[0-9]+))");
    std::regex owner_re(R"(\*\*Responsible owner:\*\*\s+(.*))");
    std::regex scope_re(R"(\*\*Scope:\*\*\s+(.*))");

    std::smatch match;

    if (std::regex_search(content, match, version_re)) {
        index.version = match[1].str();
    }
    if (std::regex_search(content, match, owner_re)) {
        index.responsible_owner = match[1].str();
    }

    std::regex doc_link_re(R"(\[([^\]]+)\]\(([^\)]+\.md)\))");
    auto words_begin = std::sregex_iterator(content.begin(), content.end(), doc_link_re);
    auto words_end = std::sregex_iterator();
    for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
        std::smatch match = *i;
        std::string link = match[2].str();
        std::string scope = match[1].str();
        index.document_paths.push_back(link);
        index.document_scopes[link] = scope;
    }

    return index;
}

bool GuidanceLoader::validate_dependencies(const GuidanceSet& guidance_set) {
    for (const auto& [path, doc] : guidance_set.documents) {
        for (const auto& dep : doc.dependencies) {
            if (guidance_set.documents.find(dep) == guidance_set.documents.end()) {
                return false;
            }
        }
    }
    return true;
}

bool GuidanceLoader::has_circular_dependencies(const GuidanceSet& guidance_set) {
    // Build dependency graph
    std::map<std::string, std::vector<std::string>> graph;
    for (const auto& [path, doc] : guidance_set.documents) {
        graph[path] = doc.dependencies;
    }

    // DFS with 3-color marking: 0=white (unvisited), 1=gray (in stack), 2=black (done)
    std::map<std::string, int> state;
    for (const auto& [path, _] : guidance_set.documents) {
        state[path] = 0;
    }

    std::function<bool(const std::string&)> dfs = [&](const std::string& node) -> bool {
        if (state[node] == 1) {
            // Back edge found - circular dependency
            return true;
        }
        if (state[node] == 2) {
            // Already fully processed, no cycle through this node
            return false;
        }

        state[node] = 1;  // Mark as gray (in current DFS path)
        
        auto it = graph.find(node);
        if (it != graph.end()) {
            for (const auto& neighbor : it->second) {
                if (graph.find(neighbor) != graph.end()) {
                    if (dfs(neighbor)) {
                        return true;
                    }
                }
            }
        }
        
        state[node] = 2;  // Mark as black (fully processed)
        return false;
    };

    for (const auto& [path, _] : guidance_set.documents) {
        if (state[path] == 0) {
            if (dfs(path)) {
                return true;
            }
        }
    }

    return false;
}

std::string GuidanceInjector::inject(const GuidanceSet& guidance_set, const std::string& original_system_prompt) {
    std::string injection = format_for_injection(guidance_set);
    if (injection.empty()) {
        return original_system_prompt;
    }
    return injection + "\n\n" + original_system_prompt;
}

std::string GuidanceInjector::format_for_injection(const GuidanceSet& guidance_set) {
    std::stringstream ss;
    ss << "# Active Guidance Set\n\n";
    ss << "Version: " << guidance_set.version << "\n\n";

    for (const auto& [path, doc] : guidance_set.documents) {
        ss << "## " << doc.scope << "\n\n";
        ss << doc.content << "\n\n";
    }

    // Wrap in an instruction so the model knows the header rule is directive, not just context.
    ss << "---\n\n";
    ss << "Every reply, summary, sub-output, and derived view under this guidance set begins with a ";
    ss << "compact header carrying five fields:\n\n";
    ss << "Status: <complete | pending input | incomplete | cannot verify>; ";
    ss << "Responsible owner: <person>; Author: <person or assistant>; ";
    ss << "Date: <date>; Scope: <task or subject>\n\n";
    ss << "This header is mandatory across the board, not just on consequential items.";

    return ss.str();
}

std::string GuidanceInjector::current_utc_date() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#if defined(_WIN32)
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    char buf[16];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", &utc);
    return std::string(buf);
}

std::string GuidanceInjector::date_directive() {
    return "Current UTC date: " + current_utc_date() +
           "\nUse this value, and no other, for the Date field of the reply header. It is the only "
           "date source in the request; if it were absent the field would have to be reported as "
           "unavailable rather than guessed.";
}

ReplyHeader GuidanceValidator::parse_header(const std::string& reply) {
    ReplyHeader header;

    std::regex header_re(R"(Status: (.*?); Responsible owner: (.*?); Author: (.*?); Date: (.*?); Scope: (.*))");
    std::smatch match;

    if (std::regex_search(reply, match, header_re)) {
        header.status = match[1].str();
        header.responsible_owner = match[2].str();
        header.author = match[3].str();
        header.date = match[4].str();
        header.scope = match[5].str();
        header.valid = true;
    } else {
        header.valid = false;
        header.error_message = "Header not found or malformed";
    }

    return header;
}

ValidationResult GuidanceValidator::validate_header(const ReplyHeader& header) {
    ValidationResult result;
    result.header = header;

    if (!header.valid) {
        result.valid = false;
        result.error_message = header.error_message;
        return result;
    }

    if (header.status.empty()) {
        result.valid = false;
        result.error_message = "Missing status field";
        return result;
    }

    if (header.responsible_owner.empty()) {
        result.valid = false;
        result.error_message = "Missing responsible_owner field";
        return result;
    }

    if (header.author.empty()) {
        result.valid = false;
        result.error_message = "Missing author field";
        return result;
    }

    if (header.date.empty()) {
        result.valid = false;
        result.error_message = "Missing date field";
        return result;
    }

    if (header.scope.empty()) {
        result.valid = false;
        result.error_message = "Missing scope field";
        return result;
    }

    result.valid = true;
    return result;
}

ValidationResult GuidanceValidator::validate_reply(const std::string& reply, const GuidanceSet& guidance_set) {
    ValidationResult result;
    (void)guidance_set;  // reserved: a future rule could require a document named by the active set

    auto header_opt = extract_header(reply);
    if (!header_opt.has_value()) {
        result.valid = false;
        result.error_message = "No header found in reply";
        return result;
    }

    ReplyHeader header = parse_header(reply);
    result.header = header;

    auto header_result = validate_header(header);
    if (!header_result.valid) {
        result.valid = false;
        result.error_message = header_result.error_message;
        return result;
    }

    result.valid = true;
    return result;
}

bool GuidanceValidator::has_valid_header_format(const std::string& reply) {
    std::regex header_re(R"(Status: .*?; Responsible owner: .*?; Author: .*?; Date: .*?; Scope: .*)");
    return std::regex_search(reply, header_re);
}

std::optional<std::string> GuidanceValidator::extract_header(const std::string& reply) {
    std::regex header_re(R"(Status: (.*?); Responsible owner: (.*?); Author: (.*?); Date: (.*?); Scope: (.*))");
    std::smatch match;

    if (std::regex_search(reply, match, header_re)) {
        return match[0].str();
    }

    return std::nullopt;
}

GuidanceCliConfig parse_guidance_cli_args(const std::vector<std::string>& args) {
    GuidanceCliConfig config;

    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--guidance-dir" && i + 1 < args.size()) {
            config.guidance_dir = fs::path(args[i + 1]);
            i++;
        } else if (args[i] == "--guidance-version" && i + 1 < args.size()) {
            config.guidance_version = args[i + 1];
            i++;
        } else if (args[i] == "--enforce-guidance") {
            config.enforce_validation = true;
        } else if (args[i] == "--strict-guidance") {
            config.strict_mode = true;
        }
    }

    return config;
}

// ---- offline tamper seal -------------------------------------------------------------------

namespace {

std::string sha256_of_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    xe2::Sha256 sha;
    std::vector<uint8_t> buf(65536);
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const auto got = ifs.gcount();
        if (got > 0) sha.update(std::span(buf.data(), static_cast<size_t>(got)));
    }
    return xe2::sha256_hex(sha.finish());
}

} // namespace

std::string GuidanceSeal::manifest_for(const fs::path& guidance_dir) {
    auto set = GuidanceLoader::load(guidance_dir);
    std::string out;
    if (!set.has_value()) return out;
    // Index order, so the manifest is stable across runs and independent of the
    // filesystem's directory enumeration.
    for (const auto& name : set->index.document_paths) {
        const std::string hex = sha256_of_file(guidance_dir / name);
        out += hex + "  " + name + "\n";
    }
    return out;
}

SealState GuidanceSeal::verify(const fs::path& guidance_dir) {
    const fs::path manifest_path = guidance_dir / kManifestName;
    std::ifstream mf(manifest_path);
    if (!mf) return SealState::Absent;

    // Read the document list straight from the index rather than through
    // GuidanceLoader::load(), which calls this function and would recurse.
    std::ifstream idx(guidance_dir / "README.md");
    if (!idx) return SealState::Mismatch;

    bool all_match = true;
    std::string line;
    while (std::getline(mf, line)) {
        if (line.empty()) continue;
        const auto sp = line.find("  ");
        if (sp == std::string::npos) { all_match = false; continue; }
        const std::string expected = line.substr(0, sp);
        const std::string name = line.substr(sp + 2);
        const std::string actual = sha256_of_file(guidance_dir / name);
        if (actual != expected) { all_match = false; break; }
    }
    return all_match ? SealState::Verified : SealState::Mismatch;
}

// ---- Ed25519 signature over the manifest -----------------------------------------------

namespace {

std::string base64_encode(const uint8_t* data, size_t len) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < len) {
        const uint32_t v = (data[i] << 16) | (data[i+1] << 8) | data[i+2];
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back(tbl[v & 63]);
        i += 3;
    }
    if (i < len) {
        const uint32_t v = data[i] << 16;
        const bool two = (i + 1 < len);
        const uint32_t vv = two ? (v | (data[i+1] << 8)) : v;
        out.push_back(tbl[(vv >> 18) & 63]);
        out.push_back(tbl[(vv >> 12) & 63]);
        out.push_back(two ? tbl[(vv >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

std::vector<uint8_t> base64_decode(const std::string& in) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<uint8_t> out;
    int acc = 0, bits = 0;
    for (char c : in) {
        if (c == '=' || c == '\n' || c == '\r') continue;
        const int v = val(c);
        if (v < 0) return {};
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

// Parse a DER or raw Ed25519 public key into an EVP_PKEY.
EVP_PKEY* load_public_key(const std::vector<uint8_t>& pub) {
    if (pub.empty()) return nullptr;
    // Raw 32-byte Ed25519 key: wrap it in the DER SubjectPublicKeyInfo prefix.
    if (pub.size() == 32) {
        static const uint8_t prefix[] = {
            0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00
        };
        std::vector<uint8_t> der;
        der.insert(der.end(), prefix, prefix + sizeof(prefix));
        der.insert(der.end(), pub.begin(), pub.end());
        const unsigned char* p = der.data();
        return d2i_PUBKEY(nullptr, &p, static_cast<long>(der.size()));
    }
    const unsigned char* p = pub.data();
    return d2i_PUBKEY(nullptr, &p, static_cast<long>(pub.size()));
}

} // namespace

std::string GuidanceSignature::sign(const std::string& manifest,
                                    const std::vector<uint8_t>& priv_der) {
    if (priv_der.empty() || manifest.empty()) return {};
    const unsigned char* p = priv_der.data();
    EVP_PKEY* pkey = d2i_PrivateKey(EVP_PKEY_ED25519, nullptr, &p,
                                    static_cast<long>(priv_der.size()));
    if (!pkey) return {};

    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    std::string out;
    if (ctx) {
        if (EVP_DigestSignInit(ctx, nullptr, nullptr, nullptr, pkey) == 1) {
            size_t slen = 0;
            if (EVP_DigestSign(ctx, nullptr, &slen,
                               reinterpret_cast<const unsigned char*>(manifest.data()),
                               manifest.size()) == 1 && slen > 0) {
                std::vector<uint8_t> sig(slen);
                if (EVP_DigestSign(ctx, sig.data(), &slen,
                                   reinterpret_cast<const unsigned char*>(manifest.data()),
                                   manifest.size()) == 1) {
                    out = base64_encode(sig.data(), slen);
                }
            }
        }
        EVP_MD_CTX_free(ctx);
    }
    EVP_PKEY_free(pkey);
    return out;
}

bool GuidanceSignature::verify(const std::string& manifest, const std::string& sig_b64,
                               const std::vector<uint8_t>& pub) {
    if (manifest.empty() || sig_b64.empty() || pub.empty()) return false;
    const auto sig = base64_decode(sig_b64);
    if (sig.empty()) return false;

    EVP_PKEY* pkey = load_public_key(pub);
    if (!pkey) return false;

    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    bool ok = false;
    if (ctx) {
        if (EVP_DigestVerifyInit(ctx, nullptr, nullptr, nullptr, pkey) == 1) {
            ok = (EVP_DigestVerify(ctx, sig.data(), sig.size(),
                                   reinterpret_cast<const unsigned char*>(manifest.data()),
                                   manifest.size()) == 1);
        }
        EVP_MD_CTX_free(ctx);
    }
    EVP_PKEY_free(pkey);
    return ok;
}

bool GuidanceSignature::verify_file(const fs::path& guidance_dir,
                                    const std::string& manifest_name,
                                    const std::string& signature_name,
                                    const std::vector<uint8_t>& pub) {
    std::ifstream mf(guidance_dir / manifest_name, std::ios::binary);
    if (!mf) return false;
    std::string manifest((std::istreambuf_iterator<char>(mf)),
                          std::istreambuf_iterator<char>());

    std::ifstream sf(guidance_dir / signature_name, std::ios::binary);
    if (!sf) return false;
    std::string sig((std::istreambuf_iterator<char>(sf)),
                     std::istreambuf_iterator<char>());
    // Trim trailing whitespace from the signature file.
    while (!sig.empty() && (sig.back() == '\n' || sig.back() == '\r' || sig.back() == ' '))
        sig.pop_back();

    return verify(manifest, sig, pub);
}

const std::vector<uint8_t>& GuidanceSignature::embedded_public_key() {
    // Compiled in at build time from XE_GUIDANCE_PUBKEY_HEX. A build without a key ships an
    // empty vector, so no signature can verify and the set loads unsigned rather than refusing.
    static const std::vector<uint8_t> key = [] {
        std::vector<uint8_t> out;
#if defined(XE_GUIDANCE_PUBKEY_HEX)
        const std::string hex = XE_GUIDANCE_PUBKEY_HEX;
        auto nib = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        for (size_t i = 0; i + 1 < hex.size(); i += 2) {
            const int hi = nib(hex[i]), lo = nib(hex[i+1]);
            if (hi < 0 || lo < 0) break;
            out.push_back(static_cast<uint8_t>((hi << 4) | lo));
        }
#endif
        return out;
    }();
    return key;
}

bool GuidanceState::initialize(const fs::path& guidance_dir) {
    auto set = GuidanceLoader::load(guidance_dir);
    if (!set.has_value()) {
        return false;
    }

    active_set_ = *set;
    injection_string_ = GuidanceInjector::format_for_injection(*set);
    return true;
}

const GuidanceSet* GuidanceState::get_active_set() {
    if (active_set_.has_value()) {
        return &*active_set_;
    }
    return nullptr;
}

bool GuidanceState::is_loaded() {
    return active_set_.has_value();
}

std::string GuidanceState::get_injection_string() {
    return injection_string_;
}

ValidationResult GuidanceState::validate(const std::string& reply) {
    if (!active_set_.has_value()) {
        ValidationResult result;
        result.valid = true;
        result.warnings.push_back("No guidance set loaded; validation skipped");
        return result;
    }

    return GuidanceValidator::validate_reply(reply, *active_set_);
}

}  // namespace xe2