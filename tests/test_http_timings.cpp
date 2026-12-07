// GPU-free regression for the shared JSON/SSE timings serializer.
// g++ -std=c++20 -O1 -Wall -Wextra -ffunction-sections -fdata-sections -Isrc tests/test_http_timings.cpp -Wl,--gc-sections -lpthread -o build/test_http_timings
#include "../src/http_server.cpp"
#include <cassert>

int main() {
    GenerateStats stats;
    stats.prompt_tokens = 10;
    stats.prefill_ms = 20;
    stats.completion_tokens = 4;
    stats.decode_ms = 125;
    for (int drafted : {0, 4}) {
        stats.spec_drafted = drafted;
        const auto result = JsonParser::parse(build_timings_json(stats));
        assert(result.at("predicted_n").as_int() == 4); // Usage remains inclusive.
        assert(result.at("predicted_per_second").num == 24.0); // Three decode tokens.
    }
    for (int count : {0, 1}) {
        stats.completion_tokens = count;
        stats.decode_ms = 0.001; // Empty-loop timer overhead is not token generation.
        assert(JsonParser::parse(build_timings_json(stats)).at("predicted_per_second").num == 0.0);
    }
    stats.completion_tokens = 4;
    stats.decode_ms = 0;
    assert(JsonParser::parse(build_timings_json(stats)).at("predicted_per_second").num == 0.0);
}
