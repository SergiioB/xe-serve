// Tests for guidance injection system
// Validates guidance loading, injection, and reply header compliance

#include <gtest/gtest.h>
#include "../src/guidance.hpp"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

namespace guidance_test {

namespace fs = std::filesystem;

// Helper to create temporary guidance directory
struct TempGuidanceDir {
    fs::path path;
    
    TempGuidanceDir() {
        path = fs::temp_directory_path() / ("guidance_test_" + std::to_string(rand()));
        fs::create_directories(path);
    }
    
    ~TempGuidanceDir() {
        if (fs::exists(path)) {
            fs::remove_all(path);
        }
    }
    
    void write_file(const std::string& name, const std::string& content) {
        std::ofstream ofs(path / name);
        ofs << content;
    }
};

// ============================================================================
// Guidance document loading tests
// ============================================================================

TEST(GuidanceLoaderTest, LoadsValidGuidanceDirectory) {
    TempGuidanceDir tmp;
    
    // Create valid guidance set with linear dependency chain (no circular refs)
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Decision recording](decision-recording.md)
- [Uncertainty and memory](uncertainty-and-memory.md)
)");
    
    tmp.write_file("decision-recording.md", R"(# Decision recording
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Decision recording standards

See [Uncertainty and memory](uncertainty-and-memory.md) for memory operations.
)");
    
    tmp.write_file("uncertainty-and-memory.md", R"(# Uncertainty and memory
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Uncertainty handling

This is the terminal document.
)");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    EXPECT_EQ(set->version, "1.0.0");
    EXPECT_EQ(set->documents.size(), 2u);
    EXPECT_TRUE(set->documents.count("decision-recording.md") > 0);
    EXPECT_TRUE(set->documents.count("uncertainty-and-memory.md") > 0);
}

TEST(GuidanceLoaderTest, RejectsInvalidGuidanceDirectory) {
    // Test missing index file
    {
        TempGuidanceDir tmp;
        auto set = xe2::GuidanceLoader::load(tmp.path);
        EXPECT_FALSE(set.has_value());
    }
    
    // Test broken references
    {
        TempGuidanceDir tmp;
        tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Missing doc](nonexistent.md)
)");
        
        auto set = xe2::GuidanceLoader::load(tmp.path);
        EXPECT_FALSE(set.has_value());
    }
}

TEST(GuidanceLoaderTest, HandlesVersionedDocuments) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc A](doc-a.md)
)");
    
    tmp.write_file("doc-a.md", R"(# Doc A
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope
)");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    EXPECT_EQ(set->version, "1.0.0");
    
    auto doc = set->documents["doc-a.md"];
    EXPECT_EQ(doc.version, "1.0.0");
    EXPECT_EQ(doc.status, "Accepted");
}

TEST(GuidanceLoaderTest, ValidatesRecursiveApplication) {
    // Test that mutual dependencies are allowed (part of the guidance methodology)
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc A](doc-a.md)
- [Doc B](doc-b.md)
)");
    
    tmp.write_file("doc-a.md", R"(# Doc A
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

See [Doc B](doc-b.md)
)");
    
    tmp.write_file("doc-b.md", R"(# Doc B
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

See [Doc A](doc-a.md)
)");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    // Mutual dependencies are allowed - the recursive quality check traces through the chain
    // The validator ensures the chain terminates, not that there are no cycles
    EXPECT_TRUE(set.has_value());
}

// ============================================================================
// Guidance injection tests
// ============================================================================

TEST(GuidanceInjectorTest, InjectsGuidanceIntoSystemPrompt) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc A](doc-a.md)
)");
    
    tmp.write_file("doc-a.md", R"(# Doc A
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

This is test content.
)");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    
    std::string original = "Original system prompt";
    std::string injected = xe2::GuidanceInjector::inject(*set, original);
    
    EXPECT_TRUE(injected.find("Active Guidance Set") != std::string::npos);
    EXPECT_TRUE(injected.find("Test scope") != std::string::npos);
    EXPECT_TRUE(injected.find("Original system prompt") != std::string::npos);
}

TEST(GuidanceInjectorTest, InjectsOnlyActiveGuidanceSet) {
    TempGuidanceDir tmp;
    
    // Create guidance set with one document
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Active Doc](active.md)
)");
    
    tmp.write_file("active.md", R"(# Active Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Active scope

Active content.
)");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    
    std::string injected = xe2::GuidanceInjector::format_for_injection(*set);
    EXPECT_TRUE(injected.find("Active scope") != std::string::npos);
    EXPECT_TRUE(injected.find("Active content") != std::string::npos);
}

TEST(GuidanceInjectorTest, HandlesGuidanceUpdates) {
    TempGuidanceDir tmp;
    
    // Create initial guidance set
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc](doc.md)
)");
    
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Initial content.
)");
    
    auto set1 = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set1.has_value());
    EXPECT_EQ(set1->version, "1.0.0");
    
    // Update to version 1.1.0
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.1.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Updated content.
)");
    
    auto set2 = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set2.has_value());
    EXPECT_EQ(set2->version, "1.0.0");  // Index version unchanged
    
    auto doc = set2->documents["doc.md"];
    EXPECT_EQ(doc.version, "1.1.0");  // Document version updated
}

TEST(GuidanceInjectorTest, MaintainsGuidanceAcrossConversation) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc](doc.md)
)");
    
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Guidance content.
)");
    
    ASSERT_TRUE(xe2::GuidanceState::initialize(tmp.path));
    
    // Guidance should remain loaded
    EXPECT_TRUE(xe2::GuidanceState::is_loaded());
    
    std::string injection = xe2::GuidanceState::get_injection_string();
    EXPECT_TRUE(injection.find("Test scope") != std::string::npos);
    
    // Simulate multiple requests - guidance should persist
    for (int i = 0; i < 5; ++i) {
        EXPECT_TRUE(xe2::GuidanceState::is_loaded());
        std::string inj = xe2::GuidanceState::get_injection_string();
        EXPECT_TRUE(inj.find("Guidance content") != std::string::npos);
    }
}

// ============================================================================
// Reply header validation tests
// ============================================================================

TEST(GuidanceValidatorTest, ValidatesCompleteHeader) {
    std::string reply = R"(Status: complete; Responsible owner: Alice; Author: Bob; Date: 2026-12-07; Scope: test scope
This is the reply content.)";
    
    auto header = xe2::GuidanceValidator::parse_header(reply);
    EXPECT_TRUE(header.valid);
    EXPECT_EQ(header.status, "complete");
    EXPECT_EQ(header.responsible_owner, "Alice");
    EXPECT_EQ(header.author, "Bob");
    EXPECT_EQ(header.date, "2026-12-07");
    EXPECT_EQ(header.scope, "test scope");
    
    auto result = xe2::GuidanceValidator::validate_header(header);
    EXPECT_TRUE(result.valid);
}

TEST(GuidanceValidatorTest, RejectsIncompleteHeader) {
    // Missing status
    {
        std::string reply = "Responsible owner: Alice; Author: Bob; Date: 2026-12-07; Scope: test scope";
        auto header = xe2::GuidanceValidator::parse_header(reply);
        auto result = xe2::GuidanceValidator::validate_header(header);
        EXPECT_FALSE(result.valid);
    }
    
    // Missing owner
    {
        std::string reply = "Status: complete; Author: Bob; Date: 2026-12-07; Scope: test scope";
        auto header = xe2::GuidanceValidator::parse_header(reply);
        auto result = xe2::GuidanceValidator::validate_header(header);
        EXPECT_FALSE(result.valid);
    }
}

TEST(GuidanceValidatorTest, ValidatesHeaderFormat) {
    // Valid header
    {
        std::string reply = "Status: complete; Responsible owner: Alice; Author: Bob; Date: 2026-12-07; Scope: test";
        EXPECT_TRUE(xe2::GuidanceValidator::has_valid_header_format(reply));
    }
    
    // Invalid format (missing fields)
    {
        std::string reply = "Status: complete; Owner: Alice";
        EXPECT_FALSE(xe2::GuidanceValidator::has_valid_header_format(reply));
    }
    
    // No header at all
    {
        std::string reply = "Just some text without a header";
        EXPECT_FALSE(xe2::GuidanceValidator::has_valid_header_format(reply));
    }
}

TEST(GuidanceValidatorTest, ValidatesDependencyTrace) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Parent](parent.md)
- [Child](child.md)
)");
    
    tmp.write_file("parent.md", R"(# Parent
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Parent scope

See [Child](child.md)
)");
    
    tmp.write_file("child.md", R"(# Child
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Child scope

This is the terminal document.
)");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    
    // Both documents should be loaded
    EXPECT_TRUE(set->documents.count("parent.md") > 0);
    EXPECT_TRUE(set->documents.count("child.md") > 0);
    
    // Dependencies should be valid (linear chain, no cycles)
    EXPECT_TRUE(xe2::GuidanceLoader::validate_dependencies(*set));
    EXPECT_FALSE(xe2::GuidanceLoader::has_circular_dependencies(*set));
}

TEST(GuidanceValidatorTest, ValidatesRecursiveApplication) {
    TempGuidanceDir tmp;
    
    // Create a chain: A -> B -> C
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc A](a.md)
- [Doc B](b.md)
- [Doc C](c.md)
)");
    
    tmp.write_file("a.md", R"(# Doc A
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Scope A

References [Doc B](b.md)
)");
    
    tmp.write_file("b.md", R"(# Doc B
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Scope B

References [Doc C](c.md)
)");
    
    tmp.write_file("c.md", R"(# Doc C
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Scope C

Terminal document.
)");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    
    // All three documents should be loaded
    EXPECT_EQ(set->documents.size(), 3u);
    
    // Dependencies should be valid (no circular refs)
    EXPECT_TRUE(xe2::GuidanceLoader::validate_dependencies(*set));
    EXPECT_FALSE(xe2::GuidanceLoader::has_circular_dependencies(*set));
}

// ============================================================================
// Integration tests
// ============================================================================

TEST(GuidanceIntegrationTest, EndToEndGuidanceEnforcement) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc](doc.md)
)");
    
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Test content.
)");
    
    ASSERT_TRUE(xe2::GuidanceState::initialize(tmp.path));
    
    // Simulate a compliant response
    std::string compliant_reply = R"(Status: complete; Responsible owner: Alice; Author: Bob; Date: 2026-12-07; Scope: test
This is a compliant response.)";
    
    auto result = xe2::GuidanceState::validate(compliant_reply);
    EXPECT_TRUE(result.valid);
}

TEST(GuidanceIntegrationTest, RejectsNonCompliantResponse) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc](doc.md)
)");
    
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Test content.
)");
    
    ASSERT_TRUE(xe2::GuidanceState::initialize(tmp.path));
    
    // Simulate a non-compliant response (missing header)
    std::string non_compliant_reply = "This response has no header.";
    
    auto result = xe2::GuidanceState::validate(non_compliant_reply);
    EXPECT_FALSE(result.valid);
    EXPECT_FALSE(result.error_message.empty());
}

TEST(GuidanceIntegrationTest, HandlesGuidanceVersionMismatch) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc](doc.md)
)");
    
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Version 1.0.0 content.
)");
    
    ASSERT_TRUE(xe2::GuidanceState::initialize(tmp.path));
    
    auto set1 = xe2::GuidanceState::get_active_set();
    ASSERT_TRUE(set1 != nullptr);
    EXPECT_EQ(set1->version, "1.0.0");
    
    // Update document
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.1.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Version 1.1.0 content.
)");
    
    // Reload
    ASSERT_TRUE(xe2::GuidanceState::initialize(tmp.path));
    
    auto set2 = xe2::GuidanceState::get_active_set();
    ASSERT_TRUE(set2 != nullptr);
    
    auto doc = set2->documents.at("doc.md");
    EXPECT_EQ(doc.version, "1.1.0");
}

TEST(GuidanceIntegrationTest, ValidatesMultipleConcurrentRequests) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc](doc.md)
)");
    
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Test content.
)");
    
    ASSERT_TRUE(xe2::GuidanceState::initialize(tmp.path));
    
    // Simulate multiple concurrent validations
    std::string reply = R"(Status: complete; Responsible owner: Alice; Author: Bob; Date: 2026-12-07; Scope: test
Response content.)";
    
    for (int i = 0; i < 10; ++i) {
        auto result = xe2::GuidanceState::validate(reply);
        EXPECT_TRUE(result.valid);
    }
}

// ============================================================================
// Edge case tests
// ============================================================================

TEST(GuidanceEdgeCaseTest, HandlesEmptyGuidanceSet) {
    TempGuidanceDir tmp;
    
    // Create empty guidance directory (no README.md)
    auto set = xe2::GuidanceLoader::load(tmp.path);
    EXPECT_FALSE(set.has_value());
    
    // Initialize with empty directory should fail
    EXPECT_FALSE(xe2::GuidanceState::initialize(tmp.path));
}

TEST(GuidanceEdgeCaseTest, HandlesMalformedGuidanceDocuments) {
    TempGuidanceDir tmp;
    
    // Create index with malformed document reference
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Valid](valid.md)
- [Invalid](invalid.md)
)");
    
    tmp.write_file("valid.md", R"(# Valid
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Valid scope

Valid content.
)");
    
    // invalid.md doesn't exist, should cause load to fail
    auto set = xe2::GuidanceLoader::load(tmp.path);
    EXPECT_FALSE(set.has_value());
}

TEST(GuidanceEdgeCaseTest, HandlesVeryLongGuidanceSet) {
    TempGuidanceDir tmp;
    
    // Create index with many documents
    std::stringstream index;
    index << "# Guidance Index\n**Version:** 1.0.0\n**Responsible owner:** Test Owner\n\n## Documents\n";
    
    for (int i = 0; i < 100; ++i) {
        index << "- [Doc " << i << "](doc" << i << ".md)\n";
    }
    
    tmp.write_file("README.md", index.str());
    
    // Create 100 documents
    for (int i = 0; i < 100; ++i) {
        std::stringstream doc;
        doc << "# Doc " << i << "\n"
            << "**Record status:** Accepted\n"
            << "**Version:** 1.0.0\n"
            << "**Responsible owner:** Test Owner\n"
            << "**Created:** 2026-12-07\n"
            << "**Last updated:** 2026-12-07\n"
            << "**Scope:** Scope " << i << "\n\n"
            << "Content for document " << i << ".\n";
        tmp.write_file("doc" + std::to_string(i) + ".md", doc.str());
    }
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    EXPECT_EQ(set->documents.size(), 100u);
}

TEST(GuidanceEdgeCaseTest, HandlesSpecialCharactersInGuidance) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Unicode Doc](unicode.md)
)");
    
    // Use actual UTF-8 bytes for emoji instead of escape sequences
    tmp.write_file("unicode.md", "# Unicode Doc\n"
        "**Record status:** Accepted\n"
        "**Version:** 1.0.0\n"
        "**Responsible owner:** Test Owner\n"
        "**Created:** 2026-12-07\n"
        "**Last updated:** 2026-12-07\n"
        "**Scope:** Unicode test \xF0\x9F\x98\x80\n\n"
        "Content with unicode: \xF0\x9F\x98\x80 \xF0\x9F\x98\x81 \xF0\x9F\x98\x82\n");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    
    auto doc = set->documents.at("unicode.md");
    // Check for the UTF-8 byte sequence for 😀 (U+1F600)
    std::string emoji_utf8 = "\xF0\x9F\x98\x80";
    EXPECT_TRUE(doc.content.find(emoji_utf8) != std::string::npos);
}

// ============================================================================
// Performance tests
// ============================================================================

TEST(GuidancePerfTest, MeasuresGuidanceLoadingTime) {
    TempGuidanceDir tmp;
    
    // Create guidance set with 5 documents
    std::stringstream index;
    index << "# Guidance Index\n**Version:** 1.0.0\n**Responsible owner:** Test Owner\n\n## Documents\n";
    for (int i = 0; i < 5; ++i) {
        index << "- [Doc " << i << "](doc" << i << ".md)\n";
    }
    tmp.write_file("README.md", index.str());
    
    for (int i = 0; i < 5; ++i) {
        std::stringstream doc;
        doc << "# Doc " << i << "\n"
            << "**Record status:** Accepted\n"
            << "**Version:** 1.0.0\n"
            << "**Responsible owner:** Test Owner\n"
            << "**Created:** 2026-12-07\n"
            << "**Last updated:** 2026-12-07\n"
            << "**Scope:** Scope " << i << "\n\n"
            << "Content.\n";
        tmp.write_file("doc" + std::to_string(i) + ".md", doc.str());
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    auto set = xe2::GuidanceLoader::load(tmp.path);
    auto end = std::chrono::high_resolution_clock::now();
    
    ASSERT_TRUE(set.has_value());
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    EXPECT_LT(duration.count(), 100);  // Should load in < 100ms
}

TEST(GuidancePerfTest, MeasuresValidationOverhead) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc](doc.md)
)");
    
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Test content.
)");
    
    ASSERT_TRUE(xe2::GuidanceState::initialize(tmp.path));
    
    std::string reply = R"(Status: complete; Responsible owner: Alice; Author: Bob; Date: 2026-12-07; Scope: test
Response.)";
    
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        auto result = xe2::GuidanceState::validate(reply);
        EXPECT_TRUE(result.valid);
    }
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    // 100 validations should take < 100ms (1ms per validation)
    EXPECT_LT(duration.count(), 100);
}

TEST(GuidancePerfTest, MeasuresInjectionOverhead) {
    TempGuidanceDir tmp;
    
    tmp.write_file("README.md", R"(# Guidance Index
**Version:** 1.0.0
**Responsible owner:** Test Owner

## Documents
- [Doc](doc.md)
)");
    
    tmp.write_file("doc.md", R"(# Doc
**Record status:** Accepted
**Version:** 1.0.0
**Responsible owner:** Test Owner
**Created:** 2026-12-07
**Last updated:** 2026-12-07
**Scope:** Test scope

Test content.
)");
    
    auto set = xe2::GuidanceLoader::load(tmp.path);
    ASSERT_TRUE(set.has_value());
    
    std::string original = "Original prompt";
    
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; ++i) {
        std::string injected = xe2::GuidanceInjector::inject(*set, original);
        EXPECT_FALSE(injected.empty());
    }
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    // 100 injections should take < 500ms (5ms per injection)
    EXPECT_LT(duration.count(), 500);
}

// -----------------------------------------------------------------------------------------------
// Discovery: the guidance flags must appear in the usage text.
//
// The value of injecting a guidance set at the serving layer is that every client of that server
// receives it, including ones that know nothing about the contract. That only happens if someone can
// find the flag. `print_usage()` in main.cpp lists the other serving flags (--dflash-k, --mtp-k,
// --prefix-cache-mb) but not --guidance-dir, so a user discovering the binary has no way to learn the
// feature exists. This test is expected to FAIL until the usage text documents the flags; it exists to
// keep the gap visible rather than to pass.
//
// It shells out to the built binary rather than calling print_usage(), because that function is static
// to main.cpp and because the contract under test is what a user actually sees.
// -----------------------------------------------------------------------------------------------

TEST(GuidanceDiscoveryTest, UsageTextDocumentsTheGuidanceFlags) {
    // Locate the binary relative to this test executable: <build>/test_guidance -> <build>/xe-serve.
    fs::path self = fs::canonical("/proc/self/exe");
    fs::path bin = self.parent_path() / "xe-serve";
    if (!fs::exists(bin)) {
        GTEST_SKIP() << "xe-serve binary not found next to the test executable; "
                     << "run this from the build directory";
    }

    // Capture stderr: xe-serve writes its usage there and exits non-zero without a model directory.
    const std::string cmd = "\"" + bin.string() + "\" --help 2>&1 || true";
    FILE* pipe = ::popen(cmd.c_str(), "r");
    ASSERT_NE(pipe, nullptr);
    std::string out;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) out.append(buf, n);
    ::pclose(pipe);

    // Every flag that turns the feature on has to be discoverable, or the feature is invisible.
    EXPECT_NE(out.find("--guidance-dir"), std::string::npos)
        << "--guidance-dir is parsed but absent from the usage text, so the guidance feature is "
           "undiscoverable to anyone reading --help";
    EXPECT_NE(out.find("--enforce-guidance"), std::string::npos)
        << "--enforce-guidance is parsed but absent from the usage text";
    EXPECT_NE(out.find("--strict-guidance"), std::string::npos)
        << "--strict-guidance is parsed but absent from the usage text";
}

}  // namespace guidance_test