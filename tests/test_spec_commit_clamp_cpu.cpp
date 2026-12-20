// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen4_verify_rows.hpp"
#include "spec_adaptive_backoff.hpp"

#include <cstdio>
#include <set>
#include <vector>

// The batched verifier must commit exactly the rows plain decoding would feed,
// including the anchor but excluding the final emitted token.
int main() {
    const std::set<int> eos{99};
    int cases = 0;
    for (int k = 0; k < xe2::kQ4ExactVerifyRows; ++k) {
        for (int stop = 0; stop <= k; ++stop) {
            std::vector<int> proposed(k + 1);
            for (int i = 0; i <= k; ++i) proposed[i] = i == stop ? 99 : i + 1;
            for (bool stop_on_eos : {false, true}) {
                for (int remaining = 1; remaining <= k + 1; ++remaining) {
                    std::vector<int> serial;
                    for (int token : proposed) {
                        serial.push_back(token);
                        if ((stop_on_eos && eos.contains(token)) || (int)serial.size() == remaining) break;
                    }
                    int accepted = k, bonus = proposed.back();
                    const int rows = xe2::clamp_spec_accepted_tokens(
                        proposed.data(), accepted, bonus, 7, 7 + remaining, stop_on_eos, eos);
                    const int dflash = xe2::q4_dflash_commit_count(
                        proposed.data(), k, 7, 7 + remaining, [&](int t) { return stop_on_eos && eos.contains(t); });
                    if (rows != (int)serial.size() || dflash != rows || accepted != rows - 1 ||
                        bonus != serial.back()) {
                        std::fprintf(stderr, "Mismatch: k=%d stop=%d stop_on_eos=%d remaining=%d\n",
                                     k, stop, stop_on_eos, remaining);
                        return 1;
                    }
                    ++cases;
                }
            }
        }
    }
    std::printf("Speculative commit boundaries: %d cases passed\n", cases);
    return 0;
}
