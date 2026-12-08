#pragma once

#include <string>
#include <vector>
#include <map>
#include <optional>
#include <filesystem>

namespace xe2 {

namespace fs = std::filesystem;

/**
 * Guidance document metadata extracted from document headers
 */
struct GuidanceDocument {
    std::string path;
    std::string status;           // accepted, pending decision, pending review, replaced, deliberately unknown
    std::string responsible_owner;
    std::string created_date;
    std::string last_updated_date;
    std::string scope;
    std::string version;
    std::vector<std::string> dependencies;  // paths to companion documents
    std::string content;          // full document content
};
struct GuidanceIndex {
    std::string version;
    std::string responsible_owner;
    std::vector<std::string> document_paths;
    std::map<std::string, std::string> document_scopes;  // path -> scope
};
struct GuidanceSet {
    std::string version;
    GuidanceIndex index;
    std::map<std::string, GuidanceDocument> documents;  // path -> document
    std::string system_prompt_injection;  // formatted guidance for injection
};
struct ReplyHeader {
    std::string status;
    std::string responsible_owner;
    std::string author;
    std::string date;
    std::string scope;
    bool valid = false;
    std::string error_message;  // if invalid, describes why
};
struct ValidationResult {
    bool valid;
    std::optional<ReplyHeader> header;
    std::string error_message;
    std::vector<std::string> warnings;
};
class GuidanceLoader {
public:
    static std::optional<GuidanceSet> load(const fs::path& guidance_dir);
    static std::optional<GuidanceDocument> parse_document(const fs::path& path);
    static std::optional<GuidanceIndex> parse_index(const fs::path& path);
    static bool validate_dependencies(const GuidanceSet& guidance_set);
    static bool has_circular_dependencies(const GuidanceSet& guidance_set);
};

/**
 * Guidance injector: injects guidance into system prompt
 */
class GuidanceInjector {
public:
    static std::string inject(const GuidanceSet& guidance_set, const std::string& original_system_prompt);
    static std::string format_for_injection(const GuidanceSet& guidance_set);

    /**
     * Current UTC date as "YYYY-MM-DD", for the reply-header Date field.
     *
     * The reply header mandates a date and nothing in a request supplies one, so a model that has to
     * produce the field otherwise completes it with a plausible value. This is the source for that
     * field. It is rendered per request (not baked into the cached guidance block) so a long-running
     * server never reports the date it started on.
     */
    static std::string current_utc_date();

    /**
     * The date line appended to the leading system block: a labelled source for the Date field.
     */
    static std::string date_directive();
};

/**
 * Guidance validator: validates reply headers against guidance spec
 */
class GuidanceValidator {
public:
    static ReplyHeader parse_header(const std::string& reply);
    static ValidationResult validate_header(const ReplyHeader& header);
    static ValidationResult validate_reply(const std::string& reply, const GuidanceSet& guidance_set);
    static bool has_valid_header_format(const std::string& reply);
    static std::optional<std::string> extract_header(const std::string& reply);
};

/**
 * CLI configuration for guidance system
 */
struct GuidanceCliConfig {
    std::optional<fs::path> guidance_dir;
    std::optional<std::string> guidance_version;
    bool enforce_validation = false;
    bool strict_mode = false;  // reject non-compliant responses vs warn
};

GuidanceCliConfig parse_guidance_cli_args(const std::vector<std::string>& args);

/**
 * Global guidance state (loaded once at startup)
 */
class GuidanceState {
public:
    static bool initialize(const fs::path& guidance_dir);
    static const GuidanceSet* get_active_set();
    static bool is_loaded();
    static std::string get_injection_string();
    static ValidationResult validate(const std::string& reply);

    // Enforcement switches. Both default to false so a deployment that does not pass
    // --enforce-guidance / --strict-guidance sees no change in behaviour. Set once at startup by
    // main(); read on the response path. Validation never mutates the reply: it records whether
    // the reply complied and leaves the bytes alone, because the reply is the product and the
    // bit-exact parity invariant requires the served bytes to be what the decoder produced.
    static void set_enforce(bool on) { enforce_ = on; }
    static void set_strict(bool on) { strict_ = on; }
    static bool enforce_enabled() { return enforce_; }
    static bool strict_enabled() { return strict_; }

private:
    static std::optional<GuidanceSet> active_set_;
    static std::string injection_string_;
    static bool enforce_;
    static bool strict_;
};

}  // namespace xe2