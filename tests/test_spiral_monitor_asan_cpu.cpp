// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// tests/test_spiral_monitor_cpu.cpp again, built with AddressSanitizer and UndefinedBehaviorSanitizer
// (tests/cpu_suites.py sets the flags). SpiralMonitor indexes fixed-size hash tables and token buffers on every byte.
#include "test_spiral_monitor_cpu.cpp"
