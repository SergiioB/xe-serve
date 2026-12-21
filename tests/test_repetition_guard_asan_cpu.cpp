// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// tests/test_repetition_guard_cpu.cpp again, built with AddressSanitizer and UndefinedBehaviorSanitizer
// (tests/cpu_suites.py sets the flags). RepetitionGuard indexes fixed-size ring and hash-chain arrays on every token.
#include "test_repetition_guard_cpu.cpp"
