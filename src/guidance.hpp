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
// Result of checking a directory against its SEAL.manifest. Absent means the
// directory carries no seal, which is not a failure: an unsigned set loads.
enum class SealState {
    Absent,      // no SEAL.manifest; nothing to check
    Verified,    // every document hash matches the manifest
    Mismatch,    // at least one document differs from the manifest
    Unsigned,    // hashes match but no signature, or the signature does not verify
    Forged,      // hashes match but the signature verifies against the wrong key
};

struct GuidanceSet {
    std::string version;
    GuidanceIndex index;
    std::map<std::string, GuidanceDocument> documents;  // path -> document
    std::string system_prompt_injection;  // formatted guidance for injection
    SealState seal_state = SealState::Absent;
    // Whether the manifest carries a signature that verifies against the embedded key.
    // False when the set is unsigned, when the signature is malformed, or when it was made
    // with a different key. A build without an embedded key cannot verify anything.
    bool signature_verified = false;
};

// Offline seal verification. A seal is a manifest of per-document SHA-256 hashes.
// Verification reads the manifest and hashes the files on disk; it performs no
// network access, so an air-gapped deployment can check its own copy.
//
// A mismatch is reported, never enforced by refusing to load. A deployment that
// cannot reproduce the signature still receives the guidance, because refusing would
// break the offline systems the seal exists to protect.
class GuidanceSeal {
public:
    static constexpr const char* kManifestName = "SEAL.manifest";

    // SHA-256 of the documents named by the index, in index order, formatted as the
    // manifest the loader expects. Used to create a seal and to re-derive it in tests.
    static std::string manifest_for(const fs::path& guidance_dir);

    // Compare the directory against its manifest. Returns Absent when no manifest exists.
    static SealState verify(const fs::path& guidance_dir);
};

// Ed25519 signature over the manifest, so the manifest cannot be rewritten along with the
// documents. The private key signs once at release time and is never in the repository;
// the public key is embedded and verification is local, so an air-gapped deployment can
// still check its own copy. Verification uses libcrypto.
class GuidanceSignature {
public:
    static constexpr const char* kSignatureName = "SEAL.sig";

    // Sign the manifest text with a PKCS#8 Ed25519 private key. Returns base64, or empty
    // on failure. Release-time only; the loader never calls this.
    static std::string sign(const std::string& manifest, const std::vector<uint8_t>& priv_der);

    // Verify a signature over the manifest text against a DER or raw Ed25519 public key.
    static bool verify(const std::string& manifest, const std::string& sig_b64,
                       const std::vector<uint8_t>& pub);

    // Read the manifest and signature from a directory and verify them against the public
    // key. Returns false when either file is missing; a missing seal is not a failure.
    static bool verify_file(const fs::path& guidance_dir,
                            const std::string& manifest_name,
                            const std::string& signature_name,
                            const std::vector<uint8_t>& pub);

    // The public key compiled into this binary. Empty when the build was made without one,
    // in which case no signature can verify and the set loads unsigned.
    static const std::vector<uint8_t>& embedded_public_key();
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