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

/**
 * Guidance set index (from README.md or equivalent)
 */
struct GuidanceIndex {
    std::string version;
    std::string responsible_owner;
    std::vector<std::string> document_paths;
    std::map<std::string, std::string> document_scopes;  // path -> scope
};

/**
 * Loaded guidance set with all documents and metadata
 */
struct GuidanceSet {
    std::string version;
    GuidanceIndex index;
    std::map<std::string, GuidanceDocument> documents;  // path -> document
    std::string system_prompt_injection;  // formatted guidance for injection
};

/**
 * Reply header parsed from model output
 */
struct ReplyHeader {
    std::string status;
    std::string responsible_owner;
    std::string author;
    std::string date;
    std::string scope;
    bool valid = false;
    std::string error_message;  // if invalid, describes why
};

/**
 * Validation result for a generated reply
 */
struct ValidationResult {
    bool valid;
    std::optional<ReplyHeader> header;
    std::string error_message;
    std::vector<std::string> warnings;
};

/**
 * Guidance loader: loads guidance documents from directory
 */
class GuidanceLoader {
public:
    /**
     * Load guidance set from directory
     * @param guidance_dir Path to guidance directory containing README.md and document files
     * @return GuidanceSet if successful, nullopt if loading fails
     */
    static std::optional<GuidanceSet> load(const fs::path& guidance_dir);

    /**
     * Parse a single guidance document and extract metadata from header
     * @param path Path to document file
     * @return GuidanceDocument if successful, nullopt if parsing fails
     */
    static std::optional<GuidanceDocument> parse_document(const fs::path& path);

    /**
     * Parse guidance index from README.md or equivalent
     * @param path Path to index file
     * @return GuidanceIndex if successful, nullopt if parsing fails
     */
    static std::optional<GuidanceIndex> parse_index(const fs::path& path);

    /**
     * Validate document dependencies (check all referenced documents exist)
     * @param guidance_set The loaded guidance set
     * @return true if all dependencies are satisfied, false otherwise
     */
    static bool validate_dependencies(const GuidanceSet& guidance_set);

    /**
     * Detect circular dependencies in document graph
     * @param guidance_set The loaded guidance set
     * @return true if circular dependencies detected, false otherwise
     */
    static bool has_circular_dependencies(const GuidanceSet& guidance_set);
};

/**
 * Guidance injector: injects guidance into system prompt
 */
class GuidanceInjector {
public:
    /**
     * Inject guidance set into system prompt
     * @param guidance_set The loaded guidance set
     * @param original_system_prompt The original system prompt
     * @return System prompt with guidance injected
     */
    static std::string inject(const GuidanceSet& guidance_set, const std::string& original_system_prompt);

    /**
     * Format guidance documents for injection (concatenate with proper separators)
     * @param guidance_set The loaded guidance set
     * @return Formatted string ready for injection
     */
    static std::string format_for_injection(const GuidanceSet& guidance_set);
};

/**
 * Guidance validator: validates reply headers against guidance spec
 */
class GuidanceValidator {
public:
    /**
     * Parse reply header from model output
     * @param reply The generated reply text
     * @return ReplyHeader with parsed fields, or invalid header with error message
     */
    static ReplyHeader parse_header(const std::string& reply);

    /**
     * Validate reply header completeness and format
     * @param header The parsed header
     * @return ValidationResult indicating success or failure with details
     */
    static ValidationResult validate_header(const ReplyHeader& header);

    /**
     * Validate entire reply (header + content compliance)
     * @param reply The generated reply text
     * @param guidance_set The active guidance set
     * @return ValidationResult indicating compliance or violations
     */
    static ValidationResult validate_reply(const std::string& reply, const GuidanceSet& guidance_set);

    /**
     * Check if reply has required header format
     * @param reply The generated reply text
     * @return true if reply starts with valid header format, false otherwise
     */
    static bool has_valid_header_format(const std::string& reply);

    /**
     * Extract header from reply text
     * @param reply The generated reply text
     * @return Header string if found, nullopt otherwise
     */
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

/**
 * Parse guidance-related CLI arguments
 * @param args Command line arguments
 * @return GuidanceCliConfig with parsed settings
 */
GuidanceCliConfig parse_guidance_cli_args(const std::vector<std::string>& args);

/**
 * Global guidance state (loaded once at startup)
 */
class GuidanceState {
public:
    /**
     * Initialize guidance state from directory
     * @param guidance_dir Path to guidance directory
     * @return true if initialization successful, false otherwise
     */
    static bool initialize(const fs::path& guidance_dir);

    /**
     * Get the active guidance set
     * @return Pointer to active guidance set, or nullptr if not initialized
     */
    static const GuidanceSet* get_active_set();

    /**
     * Check if guidance is loaded and active
     * @return true if guidance is loaded, false otherwise
     */
    static bool is_loaded();

    /**
     * Get the system prompt injection string
     * @return Formatted guidance injection string, or empty string if not loaded
     */
    static std::string get_injection_string();

    /**
     * Validate a reply against active guidance
     * @param reply The reply to validate
     * @return ValidationResult indicating compliance
     */
    static ValidationResult validate(const std::string& reply);

private:
    static std::optional<GuidanceSet> active_set_;
    static std::string injection_string_;
};

}  // namespace xe2