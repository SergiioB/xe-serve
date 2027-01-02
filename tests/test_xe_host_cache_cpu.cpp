// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU check for the shared host-cache helper: tmpfs rejection, size cap,
// unlink-after-create scratch files, and no leftover /dev/shm objects.

#include "../src/xe_host_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using namespace xe2;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main() {
    const auto disk = std::filesystem::temp_directory_path() /
                      ("xe-host-cache-" + std::to_string(
#if defined(_WIN32)
                                                 0
#else
                                                 (long long)::getpid()
#endif
                                                 ));
    std::filesystem::create_directories(disk);
    CHECK(!xe_path_is_ram_backed(disk.string()));
    CHECK(xe_ensure_disk_dir((disk / "ok").string()));

    {
        std::ofstream a(disk / "a.bin", std::ios::binary);
        a << std::string(80, 'a');
        std::ofstream b(disk / "b.bin", std::ios::binary);
        b << std::string(80, 'b');
    }
    CHECK(xe_dir_bytes(disk.string()) >= 160);
    xe_enforce_dir_cap(disk.string(), 100);
    CHECK(xe_dir_bytes(disk.string()) <= 100);

    bool threw = false;
    try {
        xe_require_disk_dir(disk.string(), "disk");
    } catch (...) {
        threw = true;
    }
    CHECK(!threw);

#if !defined(_WIN32)
    if (std::filesystem::exists("/dev/shm")) {
        CHECK(xe_path_is_ram_backed("/dev/shm"));
        threw = false;
        try {
            xe_require_disk_dir("/dev/shm", "shm");
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(xe_warn_disable_ram_cache("/dev/shm", "optional-cache"));
        CHECK(!xe_warn_disable_ram_cache(disk.string(), "optional-cache"));
        CHECK(!xe_ensure_disk_dir("/dev/shm/xe-host-cache-should-not-exist"));

        std::string err;
        const int fd = xe_scratch_fd(disk.string(), err);
        CHECK(fd >= 0);
        if (fd >= 0) {
            CHECK(::write(fd, "xyz", 3) == 3);
            ::close(fd);
        }
        bool leftover = false;
        for (const auto& ent : std::filesystem::directory_iterator(disk)) {
            if (ent.path().filename().string().rfind("xe-scratch-", 0) == 0) leftover = true;
        }
        CHECK(!leftover);

        const std::string shm_name = "/xe-hc-" + std::to_string((long long)::getpid()) + "-t";
        XeShmMapping mapped;
        CHECK(xe_shm_create_map(shm_name, 4096, mapped, err));
        xe_shm_unlink(shm_name);
        const std::string shm_file = "/dev/shm" + shm_name;
        CHECK(!std::filesystem::exists(shm_file));
        mapped.reset();
        CHECK(!std::filesystem::exists(shm_file));
    }
#endif

    {
        const auto prec = disk / "prec";
        const auto override_dir = prec / "override-root";
        const auto xdg_dir = prec / "xdg-home";
        const auto home_dir = prec / "home";
        std::filesystem::create_directories(override_dir);
        std::filesystem::create_directories(xdg_dir);
        std::filesystem::create_directories(home_dir);
        CHECK(!xe_path_is_ram_backed(prec.string()));

        auto save = [](const char* name) -> std::string {
            const char* v = std::getenv(name);
            return v ? std::string(v) : std::string();
        };
        auto restore = [](const char* name, const std::string& saved) {
            if (saved.empty()) {
#if defined(_WIN32)
                _putenv_s(name, "");
#else
                ::unsetenv(name);
#endif
            } else {
#if defined(_WIN32)
                _putenv_s(name, saved.c_str());
#else
                ::setenv(name, saved.c_str(), 1);
#endif
            }
        };
        auto setv = [](const char* name, const std::string& value) {
#if defined(_WIN32)
            _putenv_s(name, value.c_str());
#else
            ::setenv(name, value.c_str(), 1);
#endif
        };

        const std::string saved_home = save("HOME");
        const std::string saved_xdg = save("XDG_CACHE_HOME");
        const std::string saved_override = save("XE_SERVE_CACHE_DIR");

        setv("HOME", home_dir.string());
        setv("XDG_CACHE_HOME", xdg_dir.string());
        setv("XE_SERVE_CACHE_DIR", override_dir.string());
        CHECK(xe_user_cache_root() == override_dir.string());

        setv("XE_SERVE_CACHE_DIR", "");
        CHECK(xe_user_cache_root() == (xdg_dir / "xe-serve").string());

        setv("XDG_CACHE_HOME", "");
        CHECK(xe_user_cache_root() == (home_dir / ".cache" / "xe-serve").string());

        CHECK(xe_nc_pack_dir() == (home_dir / ".cache" / "xe-serve" / "exl3-packed").string());
        setv("XE_SERVE_CACHE_DIR", override_dir.string());
        CHECK(xe_nc_pack_dir() == (override_dir / "exl3-packed").string());

#if !defined(_WIN32)
        if (std::filesystem::exists("/dev/shm")) {
            setv("XE_SERVE_CACHE_DIR", "/dev/shm/xe-serve-cache-override");
            setv("XDG_CACHE_HOME", xdg_dir.string());
            CHECK(xe_user_cache_root() == (xdg_dir / "xe-serve").string());
            setv("XDG_CACHE_HOME", "/dev/shm/xe-serve-xdg");
            CHECK(xe_user_cache_root() == (home_dir / ".cache" / "xe-serve").string());
        }
#endif

        const auto fake_checkout = prec / "checkout";
        std::filesystem::create_directories(fake_checkout / ".git");
        CHECK(xe_path_inside_git_checkout((fake_checkout / ".cache" / "xe-serve").string()));
        CHECK(!xe_path_inside_git_checkout(override_dir.string()));

        restore("HOME", saved_home);
        restore("XDG_CACHE_HOME", saved_xdg);
        restore("XE_SERVE_CACHE_DIR", saved_override);
        std::error_code rec;
        std::filesystem::remove_all(prec, rec);
    }

    std::error_code ec;
    std::filesystem::remove_all(disk, ec);
    if (g_fail) {
        std::fprintf(stderr, "%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("test_xe_host_cache_cpu: PASS\n");
    return 0;
}
