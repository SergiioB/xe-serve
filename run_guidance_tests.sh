#!/bin/bash
set -e

# Install GoogleTest and build dependencies
echo "Installing GoogleTest..."
sudo apt-get update
sudo apt-get install -y libgtest-dev cmake

# Build project
echo "Building xe-serve with tests..."
cd "$(dirname "$0")"
mkdir -p build && cd build
cmake ..
make -j$(nproc)

# Run tests
echo "Running guidance tests..."
./test_guidance --gtest_output=xml:guidance_tests.xml

echo "Tests complete. Results in guidance_tests.xml"