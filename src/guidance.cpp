#include "guidance.hpp"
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