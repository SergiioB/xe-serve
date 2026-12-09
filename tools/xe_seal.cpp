// xe-serve-seal — sign a guidance directory with an Ed25519 key.
//
// Usage:
//   xe-serve-seal <guidance-dir> <private-key.der>
//
// The tool writes SEAL.manifest and SEAL.sig into the guidance directory.
// The manifest is a stable hash list; the signature is over that manifest.

#include "guidance.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

using namespace xe2;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <guidance-dir> <private-key.der>\n";
        return 1;
    }

    const fs::path guidance_dir = argv[1];
    const fs::path private_key_path = argv[2];

    // Read the private key.
    std::ifstream key_file(private_key_path, std::ios::binary);
    if (!key_file) {
        std::cerr << "Error: cannot read private key: " << private_key_path << "\n";
        return 1;
    }
    std::vector<uint8_t> priv_der((std::istreambuf_iterator<char>(key_file)),
                                  std::istreambuf_iterator<char>());
    if (priv_der.empty()) {
        std::cerr << "Error: private key is empty\n";
        return 1;
    }

    // Generate the manifest.
    std::string manifest = GuidanceSeal::manifest_for(guidance_dir);
    if (manifest.empty()) {
        std::cerr << "Error: failed to generate manifest\n";
        return 1;
    }

    // Write the manifest.
    const fs::path manifest_path = guidance_dir / GuidanceSeal::kManifestName;
    std::ofstream manifest_out(manifest_path, std::ios::binary);
    if (!manifest_out) {
        std::cerr << "Error: cannot write manifest: " << manifest_path << "\n";
        return 1;
    }
    manifest_out << manifest;
    manifest_out.close();

    // Sign the manifest.
    std::string signature = GuidanceSignature::sign(manifest, priv_der);
    if (signature.empty()) {
        std::cerr << "Error: signing failed\n";
        return 1;
    }

    // Write the signature.
    const fs::path sig_path = guidance_dir / GuidanceSignature::kSignatureName;
    std::ofstream sig_out(sig_path, std::ios::binary);
    if (!sig_out) {
        std::cerr << "Error: cannot write signature: " << sig_path << "\n";
        return 1;
    }
    sig_out << signature;
    sig_out.close();

    std::cout << "Seal created:\n"
              << "  " << manifest_path.string() << "\n"
              << "  " << sig_path.string() << "\n";
    return 0;
}