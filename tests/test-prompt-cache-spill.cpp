// Round-trip coverage for the on-disk prompt-cache spill files (--cache-disk, mode fork).
//
// The spill path bypasses the OS file cache, so every transfer is block-aligned and the logical
// payload sizes live in the file header. These tests drive server_prompt_cache directly - no model
// is involved - over payload sizes that are deliberately awkward for an aligned layout (empty,
// one byte, exactly one block, one below a block, one block past the direct-transfer threshold),
// plus the cold-start adoption, signature mismatch, legacy names and truncation paths.

#include "server-task.h"
#include "server-slot-sched.h" // server_prompt_cache moved out of server-task.h
#include "fork/server-context-fork.h"
#include "common.h"
#include "file-lock.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   ifndef WIN32_LEAN_AND_MEAN
#       define WIN32_LEAN_AND_MEAN
#   endif
#   include <windows.h>
#endif

#undef NDEBUG
#include <cassert>

static const uint64_t SIG = 0xabcdef0123456789ull;

// the spill directory arrives from the CLI as UTF-8; on Windows a narrow filesystem path is read in
// the ANSI codepage instead, so both the server and this test have to convert explicitly. The test
// directories carry a non-ASCII suffix ("-cyrillic" in UTF-8 bytes) to exercise that conversion.
static const char * DIR_SUFFIX = "-\xd0\xbf\xd1\x83\xd1\x82\xd1\x8c";

static std::filesystem::path fs_path(const std::string & utf8) {
#if defined(_WIN32)
    if (utf8.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), (int) utf8.size(), nullptr, 0);
    assert(n > 0);
    std::wstring wide((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), (int) utf8.size(), &wide[0], n);
    return std::filesystem::path(wide);
#else
    return std::filesystem::path(utf8);
#endif
}

static std::string fs_utf8(const std::filesystem::path & path) {
#if defined(_WIN32)
    const std::wstring wide = path.wstring();
    if (wide.empty()) {
        return {};
    }
    const int n = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), (int) wide.size(), nullptr, 0, nullptr, nullptr);
    assert(n > 0);
    std::string utf8((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), (int) wide.size(), &utf8[0], n, nullptr, nullptr);
    return utf8;
#else
    return path.string();
#endif
}

static server_state_buf make_blob(size_t n, uint32_t seed) {
    server_state_buf v(n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; ++i) {
        v[i] = (uint8_t) (rng() & 0xff);
    }
    return v;
}

static llama_tokens make_tokens(size_t n, int32_t base) {
    llama_tokens t(n);
    for (size_t i = 0; i < n; ++i) {
        t[i] = base + (int32_t) i;
    }
    return t;
}

static server_prompt_cache_state make_state(size_t n_tokens, int32_t base, size_t n_main, size_t n_drft) {
    server_prompt_cache_state st;
    st.prompt.tokens = server_tokens(make_tokens(n_tokens, base), false);
    st.prompt.n_used = (uint32_t) base;
    st.data.main     = make_blob(n_main, (uint32_t) base + 1);
    st.data.drft     = make_blob(n_drft, (uint32_t) base + 2);
    return st;
}

// a state no request restored yet: that is what the disk minimum of --cache-min-tokens is for
static server_prompt_cache_state make_state_unused(size_t n_tokens, int32_t base, size_t n_main, size_t n_drft) {
    server_prompt_cache_state st = make_state(n_tokens, base, n_main, n_drft);
    st.prompt.n_used = 0;
    return st;
}

struct spill_case {
    size_t  n_tokens;
    int32_t base;
    size_t  n_main;
    size_t  n_drft;
};

// sizes chosen around the 4096-byte block boundary, plus one payload past the 16 MiB point where
// the spill stops using its bounce buffer and hands the blob to the device directly
static const spill_case CASES[] = {
    {  16, 100,             1,        0 },
    {   0, 200,          4096,        7 },
    { 333, 300,       1234567,       89 },
    {   5, 400,             0,     4095 },
    {   7, 500, 16*1024*1024 + 4095, 16*1024*1024 },
};

static void fill(server_prompt_cache & cache) {
    for (const spill_case & c : CASES) {
        cache.states.push_back(make_state(c.n_tokens, c.base, c.n_main, c.n_drft));
    }
}

static bool dir_empty(const std::string & dir) {
    for (const auto & entry : std::filesystem::directory_iterator(fs_path(dir))) {
        if (entry.path().filename() != ".prompt-cache.lock") {
            return false;
        }
    }
    return true;
}

// the cache never drops a state without erasing its file first, so a test must not either
static void clear_cache(server_prompt_cache & cache) {
    for (const auto & st : cache.states) {
        cache.erase_spill(st);
    }
    cache.states.clear();
}

// a state whose front is already on disk waits until it grows a full minimum past it, and the
// rewrite then takes the shorter file with it
static void test_rewrite_step(const std::string & dir) {
    server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
    cache.min_tokens = 64;

    // turn 1: nothing on disk yet, so the state goes out (it holds the minimum)
    cache.states.push_back(make_state(100, 1, 40960, 0));
    assert(cache.write_behind(nullptr, true) == 1);

    const uint64_t uid_100 = cache.states.front().uid;

    cache.evict_state(cache.states.front()); // what alloc() does to a prefix of the next prompt

    // turn 2: 32 tokens past the prefix is not worth moving the blob again
    cache.states.push_back(make_state(132, 1, 40960, 0));
    assert(cache.write_behind(nullptr, true) == 0);
    assert(!cache.states.back().on_disk);
    assert(std::filesystem::exists(cache.spill_path(uid_100)));

    // turn 3: a full minimum past the prefix, so it is written and the prefix file is now redundant
    cache.states.push_back(make_state(164, 1, 40960, 0));
    assert(cache.write_behind(nullptr, true) == 1);
    assert(cache.states.back().is_clean());
    assert(!std::filesystem::exists(cache.spill_path(uid_100)));
    assert(cache.states.size() == 2);

    // without a minimum nothing is held back
    cache.min_tokens = 0;
    assert(cache.write_behind(nullptr, true) == 1);
    for (const auto & st : cache.states) {
        assert(st.is_clean());
    }

    clear_cache(cache);
    assert(dir_empty(dir));
}

// the copy on disk ends with the answer it generated, which the next prompt renders again, often otherwise: the step
// counts the prefix they share, when the copy keeps at least a quarter of itself in it (a slot restores it then)
static void test_rewrite_step_shared(const std::string & dir) {
    server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
    cache.min_tokens = 64;

    cache.states.push_back(make_state(100, 1, 40960, 0));
    assert(cache.write_behind(nullptr, true) == 1);
    const uint64_t uid_100 = cache.states.front().uid;
    cache.evict_state(cache.states.front());

    // the first 96 tokens of it, then 30 of its own: no whole prefix, 30 past the shared one
    const auto grown = [](size_t n_own) {
        llama_tokens t = make_tokens(96, 1);
        const llama_tokens own = make_tokens(n_own, 5000);
        t.insert(t.end(), own.begin(), own.end());
        server_prompt_cache_state st;
        st.prompt.tokens = server_tokens(t, false);
        st.data.main     = make_blob(40960, 7);
        return st;
    };
    cache.states.push_back(grown(30));
    assert(cache.below_step(cache.states.back()));
    assert(cache.write_behind(nullptr, true) == 0);

    // 64 past the shared prefix: written. the copy it grew from is no whole prefix of it, so that file stays
    cache.states.push_back(grown(64));
    assert(!cache.below_step(cache.states.back()));
    assert(cache.write_behind(nullptr, true) == 1);
    assert(std::filesystem::exists(cache.spill_path(uid_100)));

    // another conversation that shares only the start of a long copy: a slot would not restore that copy for it
    server_prompt_cache_state other;
    llama_tokens t = make_tokens(20, 1);
    const llama_tokens own = make_tokens(80, 9000);
    t.insert(t.end(), own.begin(), own.end());
    other.prompt.tokens = server_tokens(t, false);
    other.data.main     = make_blob(40960, 8);
    cache.states.push_back(std::move(other));
    assert(!cache.below_step(cache.states.back()));

    clear_cache(cache);
    assert(dir_empty(dir));
}

// by default the idle round writes only what the RAM limit pushes out (write_behind(..., false)), the oldest first,
// and a state below the step leaves RAM without a write
static void test_ram_limit_only(const std::string & dir) {
    server_prompt_cache cache(1, 0, 0, dir, 0, SIG); // 1 MiB
    cache.min_tokens = 64;

    for (int32_t base : { 1, 1000, 2000 }) {
        cache.states.push_back(make_state(100, base, 512*1024, 0));
    }
    // 1.5 MiB in a limit of 1: the oldest goes out with a write, the other two stay in RAM, not written
    assert(cache.write_behind(nullptr, false) == 1);
    auto it = cache.states.begin();
    assert(it->on_disk && it->data.size() == 0);
    const uint64_t uid_first = it->uid;
    for (++it; it != cache.states.end(); ++it) {
        assert(!it->on_disk && it->data.size() > 0);
    }
    assert(cache.write_behind(nullptr, false) == 0); // within the limit: nothing more

    const auto n_files = [&]() {
        size_t n = 0;
        for (const auto & entry : std::filesystem::directory_iterator(fs_path(dir))) {
            n += entry.path().extension() == ".bin";
        }
        return n;
    };

    // the oldest in RAM is the first one grown 30 past its copy on disk: it leaves RAM without a write, in the idle
    // round and when a write may run (a task launch) - the younger states in RAM are not written in its place
    for (int round = 0; round < 2; ++round) {
        server_prompt_cache_state grown = make_state(130, 1, 512*1024, 0);
        cache.states.insert(std::next(cache.states.begin()), std::move(grown));
        assert(cache.below_step(*std::next(cache.states.begin())));
        const size_t n_before = n_files();
        if (round == 0) {
            assert(cache.write_behind(nullptr, false) == 0);
        } else {
            cache.update(true);
        }
        assert(n_files() == n_before);
        assert(cache.states.size() == 3);
        for (const auto & st : cache.states) {
            assert(st.prompt.tokens.size() == 100);
        }
        assert(std::filesystem::exists(cache.spill_path(uid_first)));
    }

    clear_cache(cache);
    assert(dir_empty(dir));
}

// spill -> unspill within one run
static void test_roundtrip(const std::string & dir) {
    server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
    assert(cache.states.empty());

    fill(cache);

    std::vector<server_prompt_data> ref;
    for (const auto & st : cache.states) {
        ref.push_back(st.data);
    }

    for (auto & st : cache.states) {
        assert(cache.spill_state(st));
        assert(st.on_disk);
        assert(st.data.main.empty() && st.data.drft.empty());

        const uintmax_t n_file = std::filesystem::file_size(cache.spill_path(st.uid));
        assert(n_file % 4096 == 0);        // unbuffered I/O writes whole blocks only
        assert(n_file == st.disk_bytes);   // the disk budget must see the padded size
    }

    size_t i = 0;
    for (auto & st : cache.states) {
        assert(cache.unspill_state(st));
        assert(st.is_clean());               // read back, and the file stays for the next cold start
        assert(st.data.main == ref[i].main);
        assert(st.data.drft == ref[i].drft);
        assert(std::filesystem::file_size(cache.spill_path(st.uid)) == st.disk_bytes);
        ++i;
    }
    assert(i == ref.size());

    clear_cache(cache);
    assert(dir_empty(dir));
}

// write-behind: the copy reaches the disk while the blobs stay in RAM
static void test_write_behind(const std::string & dir) {
    server_prompt_cache cache(0, 0, 0, dir, 0, SIG);

    fill(cache);

    std::vector<server_prompt_data> ref;
    for (const auto & st : cache.states) {
        ref.push_back(st.data);
    }

    assert(cache.write_behind(nullptr, true) == ref.size());
    assert(cache.write_behind(nullptr, true) == 0); // nothing is dirty any more

    size_t i = 0;
    for (auto & st : cache.states) {
        assert(st.is_clean());
        assert(st.data.main == ref[i].main); // the blobs are left untouched
        assert(st.data.drft == ref[i].drft);
        assert(std::filesystem::file_size(cache.spill_path(st.uid)) == st.disk_bytes);
        ++i;
    }

    // a hit on a clean state needs no read, and it does not cost the file either
    auto & first = cache.states.front();
    assert(cache.unspill_state(first));
    assert(first.is_clean());
    assert(first.data.main == ref[0].main);
    assert(std::filesystem::exists(cache.spill_path(first.uid)));

    // dropping the RAM of the rest costs no I/O and they still read back byte for byte
    i = 1;
    for (auto it = std::next(cache.states.begin()); it != cache.states.end(); ++it, ++i) {
        cache.evict_state(*it);
        assert(it->on_disk && it->data.size() == 0);

        assert(cache.unspill_state(*it));
        assert(it->is_clean());
        assert(it->data.main == ref[i].main);
        assert(it->data.drft == ref[i].drft);
    }

    clear_cache(cache);
    assert(dir_empty(dir));
}

// a write stopped part way through leaves nothing behind and the state stays in RAM
static void test_write_behind_cancel(const std::string & dir) {
    server_prompt_cache cache(0, 0, 0, dir, 0, SIG);

    // big enough to take the direct path, where the cancel is polled every 16 MiB
    cache.states.push_back(make_state(7, 700, 16*1024*1024 + 4095, 0));

    const server_state_buf ref = cache.states.front().data.main;

    // false on the first poll (so the write starts), true on every one after
    int n_polls = 0;
    const std::function<bool()> stop_after_start = [&n_polls]() { return ++n_polls > 1; };

    assert(cache.write_behind(stop_after_start, true) == 0);
    assert(n_polls > 1);                       // the write was stopped, not skipped
    assert(!cache.states.front().on_disk);
    assert(cache.states.front().data.main == ref);
    assert(dir_empty(dir));                    // no half-written file

    // and the next idle writes it out for real
    assert(cache.write_behind(nullptr, true) == 1);
    assert(cache.states.front().is_clean());

    clear_cache(cache);
    assert(dir_empty(dir));
}

// the minimum prompt length keeps short prompts out of the cache
// --cache-ram-min-tokens keeps a short prompt out of RAM; --cache-min-tokens only off the disk: such a state stays in
// RAM and is not written
static void test_min_tokens(const std::string & dir) {
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        cache.ram_min_tokens = 64;

        server_prompt prompt;

        prompt.tokens = server_tokens(make_tokens(63, 1), false);
        assert(cache.alloc(prompt, 1024, 0) == nullptr);
        assert(cache.states.empty());

        prompt.tokens = server_tokens(make_tokens(64, 1), false);
        assert(cache.alloc(prompt, 1024, 0) != nullptr);
        assert(cache.states.size() == 1);

        cache.states.clear();
        assert(dir_empty(dir));
    }
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        cache.min_tokens = 64;

        server_prompt prompt;
        prompt.tokens = server_tokens(make_tokens(63, 1), false);
        server_prompt_cache_state * st = cache.alloc(prompt, 1024, 0);
        assert(st != nullptr && cache.states.size() == 1);
        assert(!cache.write_state(*st));
        assert(dir_empty(dir));

        cache.states.clear();
    }
}

// a state a request already restored pays for its file at any size: it is the front that other prompts share
static void test_min_tokens_reused(const std::string & dir) {
    server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
    cache.min_tokens = 64;

    server_prompt prompt;
    prompt.tokens = server_tokens(make_tokens(32, 1), false);
    prompt.n_used = 1;

    server_prompt_cache_state * st = cache.alloc(prompt, 1024, 0);
    assert(st != nullptr && cache.states.size() == 1);
    assert(!cache.below_step(*st));
    assert(cache.write_state(*st));
    assert(st->on_disk);
    assert(!dir_empty(dir));

    // the same prompt, no request restored it: back to the minimum, no file
    cache.erase_spill(*st);
    st->prompt.n_used = 0;
    st->on_disk       = false;
    assert(cache.below_step(*st));
    assert(!cache.write_state(*st));
    assert(dir_empty(dir));

    cache.states.clear();
}

// the premise of both prune tests is that the file nobody restored is the newer of the two. Two writes of a test fall
// within one update of the file time on Windows (a fresh run agreed with the older one to the second), so the order is
// set here rather than watched for: the budget ranks a file by its restore count first and reads mtime only inside a
// group, so the shift cannot bring about the eviction the tests are checking
static void make_older(const std::filesystem::path & older, const std::filesystem::path & newer) {
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(newer, ec);
    assert(!ec);
    // a minute back, as the other tests of this file set the age of a file
    std::filesystem::last_write_time(older, t - std::chrono::minutes(1), ec);
    assert(!ec);
}

// the disk budget drops a file nobody restored first, even when it is the newest one there
static void test_prune_unused_first(const std::string & dir) {
    server_prompt_cache cache(0, 0, 0, dir, 0, SIG);

    cache.states.push_back(make_state(100, 5, 512*1024, 0)); // restored 5 times, on disk first
    assert(cache.write_behind(nullptr, true) == 1);
    const uint64_t uid_used = cache.states.front().uid;

    cache.states.push_back(make_state_unused(120, 7, 512*1024, 0)); // never restored, on disk later
    assert(cache.write_behind(nullptr, true) == 1);
    const uint64_t uid_new = cache.states.back().uid;
    // the file nobody restored is the newer of the two, so a plain LRU would drop the one that paid off
    make_older(cache.spill_path(uid_used), cache.spill_path(uid_new));
    assert(std::filesystem::last_write_time(cache.spill_path(uid_new)) >
           std::filesystem::last_write_time(cache.spill_path(uid_used)));

    cache.spill_limit = std::filesystem::file_size(cache.spill_path(uid_used)) + 1024; // room for one of them
    cache.enforce_disk_limit();

    assert(!std::filesystem::exists(cache.spill_path(uid_new)));
    assert(std::filesystem::exists(cache.spill_path(uid_used)));

    clear_cache(cache);
    assert(dir_empty(dir));
}

// a file written before the first restore of its state, then restored: the count of the record goes into the header of
// the file (spill_note_used, as server_prompt_cache::load does it after a hit), so the disk budget does not take it for a
// file nobody restored, and a cache that picks the directory up again reads the same count
static void test_prune_hit_from_disk(const std::string & dir) {
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);

        cache.states.push_back(make_state_unused(100, 5, 512*1024, 0));
        assert(cache.write_behind(nullptr, true) == 1);
        const uint64_t uid_hit = cache.states.front().uid;

        // the hit: the state back in RAM, the counter of the record raised, the count into the file
        assert(cache.unspill_state(cache.states.front()));
        for (int i = 0; i < 3; ++i) {
            cache.states.front().prompt.n_used++;
            cache.spill_note_used(cache.states.front());
        }
        // the file is the same one: nothing was written again
        assert(cache.write_behind(nullptr, true) == 0);
        assert(cache.states.front().uid == uid_hit);

        cache.states.push_back(make_state_unused(120, 7, 512*1024, 0)); // never restored, on disk later
        assert(cache.write_behind(nullptr, true) == 1);
        const uint64_t uid_new = cache.states.back().uid;
        make_older(cache.spill_path(uid_hit), cache.spill_path(uid_new));
        assert(std::filesystem::last_write_time(cache.spill_path(uid_new)) >
               std::filesystem::last_write_time(cache.spill_path(uid_hit)));

        cache.spill_limit = std::filesystem::file_size(cache.spill_path(uid_hit)) + 1024; // room for one of them
        cache.enforce_disk_limit();

        assert(std::filesystem::exists(cache.spill_path(uid_hit)));
        assert(!std::filesystem::exists(cache.spill_path(uid_new)));

        // the blobs of the file are the ones written, the count did not touch them
        cache.evict_state(cache.states.front());
        assert(cache.unspill_state(cache.states.front()));
        assert(cache.states.front().data.main == make_blob(512*1024, 5 + 1));

        cache.states.clear(); // the file stays for the cache below
    }
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        assert(cache.states.size() == 1);
        assert(cache.states.front().prompt.n_used == 3);
        clear_cache(cache);
    }
    assert(dir_empty(dir));
}

// where the header of a spill file keeps its restore count: magic[8], version, then n_used. spill_header in
// tools/server/fork/server-task-fork.cpp asserts this offset
static constexpr size_t SPILL_N_USED_AT = 12;

static std::string read_all(const std::filesystem::path & path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// the restore count goes only into the file of the state. models share the directory, so what stands at the name of
// the file may be a link to a file of someone else, or another file: a link is not followed, and a file that is not
// this state by its header is left alone
static void test_note_used_only_its_file(const std::string & dir) {
    server_prompt_cache cache(0, 0, 0, dir, 0, SIG);

    cache.states.push_back(make_state_unused(100, 5, 64*1024, 0));
    cache.states.push_back(make_state_unused(120, 7, 64*1024, 0));
    assert(cache.write_behind(nullptr, true) == 2);
    server_prompt_cache_state & st = cache.states.front();
    const auto        path       = cache.spill_path(st.uid);
    const auto        path_other = cache.spill_path(cache.states.back().uid);
    const std::string other      = read_all(path_other);

    // its own file: the 4 bytes of the count, one restore more, and nothing else
    std::string own = read_all(path);
    st.prompt.n_used = 1;
    cache.spill_note_used(st);
    const uint32_t n_used = 1;
    memcpy(&own[SPILL_N_USED_AT], &n_used, sizeof(n_used));
    assert(read_all(path) == own);

    const auto aside  = fs_path(dir) / "aside.bin";
    const auto victim = fs_path(dir) / "victim.bin";
    std::filesystem::rename(path, aside);
    const std::string foreign(4096, '\xab');
    {
        std::ofstream f(victim, std::ios::binary);
        f.write(foreign.data(), (std::streamsize) foreign.size());
    }
    st.prompt.n_used = 2;

    std::error_code ec;
    std::filesystem::create_symlink(victim, path, ec);
    if (!ec) {
        // a link to a file of someone else
        cache.spill_note_used(st);
        assert(read_all(victim) == foreign);
        std::filesystem::remove(path);

        // a link to a file that does carry the header of the state (its own file, moved aside): a link all the same
        std::filesystem::create_symlink(aside, path, ec);
        assert(!ec);
        cache.spill_note_used(st);
        assert(read_all(aside) == own);
        std::filesystem::remove(path);
    } else {
        printf("  no symbolic links here (%s), the link cases are skipped\n", ec.message().c_str());
    }

    // a regular file at the name that is no state at all
    std::filesystem::copy_file(victim, path);
    cache.spill_note_used(st);
    assert(read_all(path) == foreign);
    std::filesystem::remove(path);

    // the file of another state at the name: a header of this cache, another uid
    std::filesystem::copy_file(path_other, path);
    cache.spill_note_used(st);
    assert(read_all(path) == other);
    std::filesystem::remove(path);

    std::filesystem::rename(aside, path);
    std::filesystem::remove(victim);
    clear_cache(cache);
    assert(dir_empty(dir));
}

static uint32_t header_n_used(const std::filesystem::path & path) {
    uint32_t n_used = 0;
    const std::string bytes = read_all(path);
    assert(bytes.size() >= SPILL_N_USED_AT + sizeof(n_used));
    memcpy(&n_used, bytes.data() + SPILL_N_USED_AT, sizeof(n_used));
    return n_used;
}

// the restores go into the file under the directory lock, the one the budget prunes under. While another model holds
// the directory nothing is written past the lock and the restores wait; they are in the file before this cache
// prunes, from the budget check (BUDGET) or to make room for a state it writes (WRITE), and with no budget at all
// (NO_LIMIT, no --cache-disk-max-size) as well: the write behind and the shutdown come through the same check
static void test_note_used_busy_dir(const std::string & dir) {
    enum mode { BUDGET, WRITE, NO_LIMIT };
    for (const mode m : { BUDGET, WRITE, NO_LIMIT }) {
        uint64_t uid_hit = 0;
        {
            server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
            assert(cache.spill_limit == 0);

            cache.states.push_back(make_state_unused(100, 5, 512*1024, 0)); // the older file: the one a plain LRU drops
            assert(cache.write_behind(nullptr, true) == 1);
            cache.states.push_back(make_state_unused(120, 7, 512*1024, 0));
            assert(cache.write_behind(nullptr, true) == 1);
            server_prompt_cache_state & hit = cache.states.front();
            uid_hit = hit.uid;
            const auto path_hit   = cache.spill_path(hit.uid);
            const auto path_other = cache.spill_path(cache.states.back().uid);
            const std::string unused = read_all(path_hit);
            const size_t n_file = (size_t) std::max(std::filesystem::file_size(path_hit), std::filesystem::file_size(path_other));

            {
                common_file_lock lock(fs_path(dir) / ".prompt-cache.lock");
                assert(lock.acquire());
                for (int i = 0; i < 2; ++i) { // two restores while the directory is busy
                    hit.prompt.n_used++;
                    cache.spill_note_used(hit);
                }
                assert(read_all(path_hit) == unused);
                assert(hit.used_unsaved == 2);
            }

            if (m == WRITE) {
                // room for two files, a third one comes: one of the two on disk has to go. the write itself, as the
                // paths that free RAM call it: write_behind checks the budget first, which puts the count in before
                cache.spill_limit = 2*n_file + 1024;
                cache.states.push_back(make_state_unused(110, 9, 512*1024, 0));
                assert(cache.write_state(cache.states.back()));
            } else if (m == BUDGET) {
                cache.spill_limit = n_file + 1024; // room for one of them
                cache.enforce_disk_limit();
            }
            if (m == NO_LIMIT) {
                // nothing to prune and nothing asked of the cache: the file still has the old count
                assert(read_all(path_hit) == unused);
            } else {
                assert(std::filesystem::exists(path_hit));
                assert(!std::filesystem::exists(path_other));
                assert(cache.states.front().used_unsaved == 0);
                assert(header_n_used(path_hit) == 2);
                // put in once: another hold of the lock adds nothing
                cache.enforce_disk_limit();
                assert(header_n_used(path_hit) == 2);
            }
            // the shutdown of this cache comes here, with its states: the files stay for the cache below
        }
        {
            server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
            bool found = false;
            for (const auto & st : cache.states) {
                if (st.uid == uid_hit) {
                    found = true;
                    assert(st.prompt.n_used == 2);
                }
            }
            assert(found);
            clear_cache(cache);
        }
        assert(dir_empty(dir));
    }
}

// servers of one model share the files of a directory, and each counts the restores it made itself: the file takes
// the restores of all of them. the count of one server written over the file took away those of the other (two
// restores in one and one in the other left 1)
static void test_note_used_shared_file(const std::string & dir) {
    server_prompt_cache a(0, 0, 0, dir, 0, SIG);
    a.states.push_back(make_state_unused(100, 5, 64*1024, 0));
    assert(a.write_behind(nullptr, true) == 1);
    const auto path = a.spill_path(a.states.front().uid);

    server_prompt_cache b(0, 0, 0, dir, 0, SIG); // adopts the file, nobody restored it yet
    assert(b.states.size() == 1 && b.states.front().uid == a.states.front().uid);
    assert(b.states.front().prompt.n_used == 0);

    for (int i = 0; i < 2; ++i) {
        a.states.front().prompt.n_used++;
        a.spill_note_used(a.states.front());
    }
    assert(header_n_used(path) == 2);

    b.states.front().prompt.n_used++; // its first restore
    b.spill_note_used(b.states.front());
    assert(header_n_used(path) == 3);

    a.states.front().prompt.n_used++;
    a.spill_note_used(a.states.front());
    assert(header_n_used(path) == 4);

    b.states.clear(); // one file, erased once
    clear_cache(a);
    assert(dir_empty(dir));
}

// --cache-ram -1 (no size limit): the host RAM reserve bounds the states in RAM, the token limit (n_ctx) does not; it
// still bounds the states that are on disk alone when no disk budget does
static void test_no_size_limit(const std::string & /*dir*/) {
    // no spill dir: the destructor writes nothing, the states on disk alone are only flagged so
    {
        server_prompt_cache cache(0, 100, 0, "", 0, SIG);
        for (int i = 0; i < 3; ++i) {
            cache.states.push_back(make_state(100, 1000*(i + 1), 4096, 0));
        }
        cache.update(true);
        assert(cache.states.size() == 3);
    }
    {
        server_prompt_cache cache(0, 100, 0, "", 0, SIG);
        for (int i = 0; i < 3; ++i) {
            auto st = make_state(100, 1000*(i + 1), 0, 0);
            st.on_disk    = true;
            st.disk_bytes = 4096;
            cache.states.push_back(std::move(st));
        }
        cache.update(true);
        assert(cache.states.size() == 1);
        cache.states.clear();
    }
}

// fork: the RAM limit counts the RAM the server holds outside the cache (ram_outside: the states of slots paused for
// room). the cache gives way: with no disk write while one may not happen (a decode would wait for it), the dirty
// states then wait above the limit; with one when it may; and with none for the states write_behind put on disk
static void test_ram_outside(const std::string & dir) {
    server_prompt_cache cache(1, 0, 0, dir, 0, SIG);
    cache.states.push_back(make_state(16, 100, 300*1024, 0));
    cache.states.push_back(make_state(16, 200, 300*1024, 0));

    size_t outside = 0;
    cache.ram_outside = [&]() { return outside; };

    cache.update(true);
    assert(cache.states.size() == 2 && dir_empty(dir));

    // 600 KiB of the cache and 600 KiB outside it: over the limit of 1 MiB
    outside = 600*1024;
    cache.update(false);
    assert(cache.states.size() == 2 && dir_empty(dir));
    for (const auto & st : cache.states) {
        assert(!st.on_disk && st.data.size() > 0);
    }

    cache.update(true);
    assert(cache.states.front().on_disk && cache.states.front().data.size() == 0);
    assert(cache.size() + outside <= cache.limit_size);

    // the rest written out while idle: update(false) frees its RAM, with no write
    outside = 1024*1024;
    assert(cache.write_behind(nullptr, true) == 1);
    cache.update(false);
    for (const auto & st : cache.states) {
        assert(st.on_disk && st.data.size() == 0);
    }

    clear_cache(cache);
    assert(dir_empty(dir));
}

// fork: alloc() makes room for the new state under the same limit, ram_outside counted: with no disk write while the
// writes are deferred (the new state then comes above the limit), and with one when they are not
static void test_ram_outside_alloc(const std::string & dir) {
    server_prompt_cache cache(1, 0, 0, dir, 0, SIG);
    cache.states.push_back(make_state(16, 100, 300*1024, 0));

    const size_t outside = 600*1024;
    cache.ram_outside = [&]() { return outside; };

    server_prompt prompt;

    // 300 KiB of the cache, 600 KiB outside it and 300 KiB new: over the limit of 1 MiB
    cache.defer_writes = true;
    prompt.tokens = server_tokens(make_tokens(16, 200), false);
    assert(cache.alloc(prompt, 300*1024, 0) != nullptr);
    assert(cache.states.size() == 2 && dir_empty(dir));

    cache.defer_writes = false;
    prompt.tokens = server_tokens(make_tokens(16, 300), false);
    assert(cache.alloc(prompt, 300*1024, 0) != nullptr);
    assert(cache.states.size() == 3);
    assert(cache.size() + outside <= cache.limit_size);

    clear_cache(cache);
    assert(dir_empty(dir));
}

// fork: host RAM below the reserve while the writes are deferred (may_write = false: other slots run). 07.11: a long
// state goes to disk even then - with requests in the queue other slots always run, the deferred write never came, and
// the state was dropped for good; a state below the --cache-min-tokens step leaves RAM with no write, as before. the
// cache says whether that covered the deficit
static void test_reserve_no_write(const std::string & dir) {
    if (common_host_mem_available() == 0) {
        return; // the reserve does nothing where the free host RAM is unknown
    }

    // a reserve no host has: the states are written out and give up their RAM, the deficit stays
    {
        server_prompt_cache cache(0, 0, SIZE_MAX / 4, dir, 0, SIG);
        cache.states.push_back(make_state(16, 100, 4096, 0));
        cache.states.push_back(make_state(16, 200, 4096, 0));

        assert(!cache.evict_for_reserve(0, false));
        assert(cache.states.size() == 2);
        for (const auto & st : cache.states) {
            assert(st.on_disk && st.data.size() == 0);
        }
        server_prompt prompt;
        prompt.tokens = server_tokens(make_tokens(16, 300), false);
        assert(cache.alloc(prompt, 4096, 0) == nullptr);

        // the states on disk are read back
        for (auto & st : cache.states) {
            assert(cache.unspill_state(st));
            assert(st.data.main == make_blob(4096, (uint32_t) st.prompt.n_used + 1));
        }
        clear_cache(cache);
        assert(dir_empty(dir));
    }
    // below the step and never restored: dropped with no write
    {
        server_prompt_cache cache(0, 0, SIZE_MAX / 4, dir, 0, SIG);
        cache.min_tokens = 64;
        cache.states.push_back(make_state_unused(16, 100, 4096, 0));
        cache.states.push_back(make_state_unused(16, 200, 4096, 0));

        assert(!cache.evict_for_reserve(0, false));
        assert(cache.states.empty());
        assert(dir_empty(dir));
    }
    // no spill dir: dropped, there is nowhere to write
    {
        server_prompt_cache cache(0, 0, SIZE_MAX / 4, "", 0, SIG);
        cache.states.push_back(make_state(16, 100, 4096, 0));

        assert(!cache.evict_for_reserve(0, false));
        assert(cache.states.empty());
    }
}

// fork: room in host RAM for a state from another node (07.11): enough free RAM moves nothing; a reserve no host has
// sends the long states to disk, writes allowed whatever runs, and says the room was not made
static void test_make_room(const std::string & dir) {
    if (common_host_mem_available() == 0) {
        return; // the reserve does nothing where the free host RAM is unknown
    }
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        cache.states.push_back(make_state(16, 100, 4096, 0));
        assert(cache.make_room(4096));
        assert(!cache.states.front().on_disk && cache.states.front().data.size() > 0);
        clear_cache(cache);
    }
    {
        server_prompt_cache cache(0, 0, SIZE_MAX / 4, dir, 0, SIG);
        cache.states.push_back(make_state(16, 100, 4096, 0));
        cache.states.push_back(make_state(16, 200, 4096, 0));
        cache.defer_writes = true; // a slot runs: the room is made anyway, a transfer waits for it
        assert(!cache.make_room(4096));
        assert(cache.states.size() == 2);
        for (const auto & st : cache.states) {
            assert(st.on_disk && st.data.size() == 0);
        }
        clear_cache(cache);
        assert(dir_empty(dir));
    }
}

// shutdown -> restart: the files are adopted by a run with the same signature
static void test_cold_start(const std::string & dir) {
    std::vector<server_prompt_data> ref;
    std::vector<llama_tokens>       ref_tokens;

    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        fill(cache);
        for (const auto & st : cache.states) {
            ref.push_back(st.data);
            ref_tokens.push_back(st.prompt.tokens.get_text_tokens());
        }
    } // the destructor persists everything

    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        assert(cache.states.size() == ref.size());

        size_t i = 0;
        for (auto & st : cache.states) {
            assert(st.on_disk);
            assert(st.prompt.tokens.get_text_tokens() == ref_tokens[i]);
            assert(st.prompt.n_used == (uint32_t) CASES[i].base); // the use counter survives a restart

            assert(cache.unspill_state(st));
            assert(st.data.main == ref[i].main);
            assert(st.data.drft == ref[i].drft);
            ++i;
        }

        clear_cache(cache);
    }

    assert(dir_empty(dir));
}

// a run of the same model with another KV layout cannot restore the files, so it removes them.
// A run of another model spilling into the same directory leaves them alone
static void test_signature_mismatch(const std::string & dir) {
    const uint64_t owner_a = 0x1111111111111111ull;
    const uint64_t owner_b = 0x2222222222222222ull;

    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG, owner_a);
        fill(cache);
    }
    assert(!dir_empty(dir));

    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG, owner_b);
        assert(cache.states.empty());
    }
    assert(!dir_empty(dir));

    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG ^ 1ull, owner_a);
        assert(cache.states.empty());
    }
    assert(dir_empty(dir));
}

// files named before the owner was added: this configuration's ones are renamed and kept, the
// others cannot be told apart by model any more and are removed
static void test_legacy_names(const std::string & dir) {
    const uint64_t owner = 0x3333333333333333ull;

    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG, owner);
        fill(cache);
    }

    // the uids are given when the files are written, so take the names from the directory
    const std::filesystem::path root = fs_path(dir);
    const std::string           pre  = "state-3333333333333333-";

    std::vector<std::filesystem::path> files;
    for (const auto & entry : std::filesystem::directory_iterator(root)) {
        if (entry.path().filename() != ".prompt-cache.lock") {
            files.push_back(entry.path());
        }
    }
    assert(files.size() == sizeof(CASES)/sizeof(CASES[0]));
    for (const auto & path : files) {
        const std::string n = fs_utf8(path.filename());
        assert(n.compare(0, pre.size(), pre) == 0);
        std::filesystem::rename(path, root / fs_path("state-" + n.substr(pre.size())));
    }

    char name[96];

    // through the path, not fopen of its UTF-8 bytes: Windows reads a narrow name in the ANSI codepage
    const auto touch = [&](const char * n) {
        std::ofstream f(root / n, std::ios::binary);
        assert(f);
        f << "x";
    };

    snprintf(name, sizeof(name), "state-%016llx-7.bin", (unsigned long long) (SIG ^ 1ull));
    const std::string legacy_other = name;
    snprintf(name, sizeof(name), "state-%016llx-8.bin.tmp", (unsigned long long) SIG);
    const std::string legacy_tmp = name;
    snprintf(name, sizeof(name), "state-4444444444444444-%016llx-9.bin", (unsigned long long) SIG);
    const std::string other_owner = name;

    touch(legacy_other.c_str());
    touch(legacy_tmp.c_str());
    touch(other_owner.c_str());
    touch("notes.txt");

    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG, owner);
        assert(cache.states.size() == files.size());
        for (auto & st : cache.states) {
            assert(std::filesystem::exists(cache.spill_path(st.uid)));
            assert(cache.unspill_state(st));
        }
        clear_cache(cache);
    }

    assert(!std::filesystem::exists(root / legacy_other));
    assert(!std::filesystem::exists(root / legacy_tmp));
    assert( std::filesystem::exists(root / other_owner));
    assert( std::filesystem::exists(root / "notes.txt"));

    std::filesystem::remove(root / other_owner);
    std::filesystem::remove(root / "notes.txt");
    assert(dir_empty(dir));
}

// a short file must be rejected before anything is allocated from its header
static void test_truncated(const std::string & dir) {
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        cache.states.push_back(make_state(8, 600, 100000, 0));
    }

    for (const auto & entry : std::filesystem::directory_iterator(fs_path(dir))) {
        if (entry.path().filename() == ".prompt-cache.lock") {
            continue;
        }
        const uintmax_t n_file = std::filesystem::file_size(entry.path());
        assert(n_file > 4096);
        std::filesystem::resize_file(entry.path(), n_file - 4096);
    }

    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        assert(cache.states.empty());
    }
    assert(dir_empty(dir));
}

// a file whose header has another uid than its name (a copied or edited directory) is removed at the start: adopted
// under the uid of its header, a hit of its entry would open, and drop, the file of that uid
static void test_name_uid(const std::string & dir) {
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        fill(cache);
    }
    std::vector<uint64_t> uids;
    std::filesystem::path from;
    std::filesystem::path to;
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        for (const auto & st : cache.states) {
            uids.push_back(st.uid);
        }
        assert(uids.size() >= 2);
        from = cache.spill_path(uids[0]);
        to   = cache.spill_path(uids[1]);
    }
    std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing);
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        assert(cache.states.size() == uids.size() - 1);
        for (auto & st : cache.states) {
            assert(st.uid != uids[1]);
            assert(cache.unspill_state(st));
        }
        assert(!std::filesystem::exists(to));
        clear_cache(cache);
    }
    assert(dir_empty(dir));
}

// a byte that changed on disk (or in a copy) is caught by the sums of the sections (SPILL_VERSION 5): the hit drops the
// state and its file instead of loading wrong blobs; the other files stay
static void test_damaged(const std::string & dir) {
    // one state with a byte of its main blob changed, one with a byte of a checkpoint changed, one intact
    std::vector<uint64_t> uids;
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        for (int i = 0; i < 3; ++i) {
            server_prompt_cache_state st = make_state(16, 700 + 10*i, 100000, 5000);
            common_prompt_checkpoint cp;
            cp.n_tokens = 8;
            cp.pos_min  = 0;
            cp.pos_max  = 7;
            const server_state_buf blob = make_blob(8192, 900 + i); // whole blocks: the file ends with it, no padding
            cp.data_tgt.assign(blob.begin(), blob.end());
            st.prompt.checkpoints.push_back(std::make_shared<common_prompt_checkpoint>(std::move(cp)));
            cache.states.push_back(std::move(st));
        }
        for (auto & st : cache.states) {
            assert(cache.spill_state(st));
            uids.push_back(st.uid);
        }
    }
    const auto flip = [](const std::filesystem::path & path, uint64_t off) {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        assert(f.good());
        f.seekg((std::streamoff) off);
        char c = 0;
        f.read(&c, 1);
        c ^= 0x10;
        f.seekp((std::streamoff) off);
        f.write(&c, 1);
        assert(f.good());
    };
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        assert(cache.states.size() == 3);
        // the header block, the prompt block (16 tokens), then the main blob
        flip(cache.spill_path(uids[0]), 2*4096 + 500);
        flip(cache.spill_path(uids[1]), std::filesystem::file_size(cache.spill_path(uids[1])) - 100);
        size_t n_ok = 0;
        for (auto & st : cache.states) {
            const bool damaged = st.uid == uids[0] || st.uid == uids[1];
            assert(cache.unspill_state(st) == !damaged);
            assert(std::filesystem::exists(cache.spill_path(st.uid)) == !damaged);
            if (!damaged) {
                assert(st.data.main == make_blob(100000, 700 + 20 + 1));
                assert(st.prompt.checkpoints.size() == 1 && st.prompt.checkpoints.front()->data_tgt.size() == 8192);
                ++n_ok;
            }
        }
        assert(n_ok == 1);
        clear_cache(cache);
    }
    assert(dir_empty(dir));
}

static void test_shared_budget(const std::string & dir) {
    server_prompt_cache a(0, 0, 0, dir, 60000, SIG, 1);
    server_prompt_cache b(0, 0, 0, dir, 60000, SIG ^ 1, 2);
    a.states.push_back(make_state(100, 1, 40960, 0));
    const auto ref = a.states.front().data;
    assert(a.write_behind(nullptr, true) == 1);
    const auto old = a.spill_path(a.states.front().uid);
    auto orphan = old;
    orphan += ".tmp";
    std::filesystem::copy_file(old, orphan);
    std::filesystem::last_write_time(old, std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
    const auto unrelated = fs_path(dir) / "notes.bin";
    { std::ofstream f(unrelated); f << "keep"; }
    b.states.push_back(make_state(100, 2, 40960, 0));
    assert(b.write_behind(nullptr, true) == 1);
    assert(a.disk_size() <= 60000 && b.disk_size() == a.disk_size());
    assert(!std::filesystem::exists(old));
    assert(!std::filesystem::exists(orphan));
    assert(std::filesystem::exists(unrelated));
    // Eviction by another model must not discard the remaining RAM copy.
    a.evict_state(a.states.front());
    assert(!a.states.front().on_disk && a.states.front().data.main == ref.main);
    assert(a.unspill_state(a.states.front()));
    b.evict_state(b.states.front());
    const auto b_path = b.spill_path(b.states.front().uid);
    std::filesystem::last_write_time(b_path, std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
    assert(a.write_behind(nullptr, true) == 1);
    assert(!std::filesystem::exists(b_path));
    assert(!b.unspill_state(b.states.front()));
    b.enforce_disk_limit();
    assert(b.states.empty());
    clear_cache(a);
    std::filesystem::remove(unrelated);
    assert(dir_empty(dir));
}

static void test_shared_writers(const std::string & dir) {
    server_prompt_cache a(0, 0, 0, dir, 0, SIG, 1);
    server_prompt_cache b(0, 0, 0, dir, 0, SIG, 1);
    a.states.push_back(make_state(100, 1, 40960, 0));
    b.states.push_back(make_state(100, 2, 40960, 0));
    {
        common_file_lock lock(fs_path(dir) / ".prompt-cache.lock");
        assert(lock.acquire());
        assert(a.write_behind(nullptr, true) == 0);
        assert(!a.states.front().on_disk);
    }
    assert(a.write_behind(nullptr, true) == 1);
    assert(b.write_behind(nullptr, true) == 1);
    assert(a.states.front().uid != b.states.front().uid);
    a.evict_state(a.states.front());
    assert(a.unspill_state(a.states.front()));
    assert(a.states.front().data.main == make_blob(40960, 2));
    clear_cache(a);
    clear_cache(b);
    assert(dir_empty(dir));
}

static void test_shared_lru(const std::string & dir) {
    server_prompt_cache a(0, 0, 0, dir, 100000, SIG, 1);
    server_prompt_cache b(0, 0, 0, dir, 100000, SIG ^ 1, 2);
    a.states.push_back(make_state(100, 1, 40960, 0));
    b.states.push_back(make_state(100, 2, 40960, 0));
    assert(a.write_behind(nullptr, true) == 1);
    assert(b.write_behind(nullptr, true) == 1);
    const auto old_a = a.spill_path(a.states.front().uid);
    const auto old_b = b.spill_path(b.states.front().uid);
    const auto now = std::filesystem::file_time_type::clock::now();
    std::filesystem::last_write_time(old_a, now - std::chrono::hours(2));
    std::filesystem::last_write_time(old_b, now - std::chrono::hours(1));
    assert(a.unspill_state(a.states.front()));
    b.states.push_back(make_state(100, 3, 40960, 0));
    assert(b.write_behind(nullptr, true) == 1);
    assert(std::filesystem::exists(old_a));
    assert(!std::filesystem::exists(old_b));
    assert(a.disk_size() <= 100000);
    clear_cache(a);
    clear_cache(b);
    assert(dir_empty(dir));
}

static void test_no_rewrite_after_eviction(const std::string & dir) {
    server_prompt_cache a(0, 0, 0, dir, 60000, SIG, 1);
    server_prompt_cache b(0, 0, 0, dir, 60000, SIG ^ 1, 2);
    a.states.push_back(make_state(100, 1, 40960, 0));
    b.states.push_back(make_state(100, 2, 40960, 0));
    assert(a.write_behind(nullptr, true) == 1);
    const auto old = a.spill_path(a.states.front().uid);
    std::filesystem::last_write_time(old, std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
    assert(b.write_behind(nullptr, true) == 1);
    const auto keep = b.spill_path(b.states.front().uid);
    for (int i = 0; i < 4; ++i) {
        assert(a.write_behind(nullptr, true) == 0);
        assert(b.write_behind(nullptr, true) == 0);
        assert(std::filesystem::exists(keep));
    }
    a.persist();
    assert(std::filesystem::exists(keep));
    assert(!a.states.front().data.main.empty());
    // Reusing the RAM copy makes it eligible for persistence again.
    assert(a.unspill_state(a.states.front()));
    assert(a.write_behind(nullptr, true) == 1);
    clear_cache(a);
    clear_cache(b);
    assert(dir_empty(dir));
}

// a conversation that came from another node (--pool) is an ordinary resident state once the request that brought it is
// over. With no file, a restart computes it again from token 0 and a RAM pressure drop leaves no copy
static void test_pool_import_gets_a_copy(const std::string & dir) {
    const std::string dir_other = dir + "-other"; // the directory of the node that receives it

    server_prompt_cache here(0, 0, 0, dir, 0, SIG, 1);
    here.signature_portable = SIG;
    here.states.push_back(make_state(100, 1, 40960, 0));

    server_pool_plan_fork plan;
    std::string error;
    assert(here.pool_export(here.states.begin(), {}, 100, 150, false, 0, 0, plan, error));

    server_pool_inbox_fork inbox;
    uint64_t off = 0;
    for (const auto & piece : plan.pieces) {
        assert(!piece.data.empty()); // a state only in RAM goes as a copy of its blobs, not as a file
        assert(inbox.write(off, piece.data.data(), piece.data.size(), 0, error));
        off += piece.data.size();
    }

    server_prompt_cache there(0, 0, 0, dir_other, 0, SIG, 2);
    there.signature_portable = SIG;
    size_t n_tokens = 0;
    assert(there.pool_import(inbox, SIG, n_tokens, error));
    assert(n_tokens == 100);
    assert(there.states.size() == 1);

    // the request is done and the node stops: the conversation must survive it
    there.write_behind(nullptr, true);
    there.persist();

    server_prompt_cache restarted(0, 0, 0, dir_other, 0, SIG, 2);
    assert(restarted.states.size() == 1);
    assert(restarted.unspill_state(restarted.states.front()));
    assert(restarted.states.front().data.main == make_blob(40960, 2));

    clear_cache(here);
    clear_cache(there);
    clear_cache(restarted);
    assert(dir_empty(dir));
    assert(dir_empty(dir_other));
}

static void test_ram_limit_spill_failure(const std::string & dir) {
    server_prompt_cache cache(1, 262144, 0, dir, 65536, SIG);
    cache.defer_writes = true;
    for (int base : {100, 200}) {
        server_prompt prompt;
        prompt.tokens = server_tokens(make_tokens(100, base), false);
        assert(cache.alloc(prompt, 700*1024, 0));
    }
    assert(cache.size() > cache.limit_size);
    cache.defer_writes = false;
    cache.update(true);
    assert(cache.size() <= cache.limit_size);
    assert(cache.states.size() == 1);
    assert(cache.states.front().prompt.tokens[0] == 200);
    clear_cache(cache);

    // A busy directory is also a spill failure, even when the file fits its budget.
    cache.spill_limit = 0;
    cache.defer_writes = true;
    for (int base : {300, 400}) {
        server_prompt prompt;
        prompt.tokens = server_tokens(make_tokens(100, base), false);
        assert(cache.alloc(prompt, 700*1024, 0));
    }
    cache.defer_writes = false;
    {
        common_file_lock lock(fs_path(dir) / ".prompt-cache.lock");
        assert(lock.acquire());
        cache.update(true);
        assert(cache.size() <= cache.limit_size);
    }
    assert(cache.states.size() == 1);
    assert(cache.states.front().prompt.tokens[0] == 400);
    clear_cache(cache);
    cache.spill_limit = 65536;
    for (int base : {500, 600}) {
        server_prompt prompt;
        prompt.tokens = server_tokens(make_tokens(100, base), false);
        assert(cache.alloc(prompt, 700*1024, 0));
        assert(cache.size() <= cache.limit_size);
    }
    assert(cache.states.size() == 1);
    assert(cache.states.front().prompt.tokens[0] == 600);
    clear_cache(cache);
    cache.defer_writes = true;
    for (int base : {700, 800}) {
        server_prompt prompt;
        prompt.tokens = server_tokens(make_tokens(100, base), false);
        assert(cache.alloc(prompt, 700*1024, 0));
    }
    cache.defer_writes = false;
    assert(cache.write_behind(nullptr, true) == 0);
    assert(cache.size() <= cache.limit_size);
    assert(cache.states.size() == 1);
    assert(cache.states.front().prompt.tokens[0] == 800);
    clear_cache(cache);
    assert(dir_empty(dir));
}

// a conversation: the first n_head tokens of a shared history, then n_tail tokens of its own
static server_tokens make_conv(size_t n_head, int32_t tail_base, size_t n_tail) {
    llama_tokens t = make_tokens(n_head, 100000);
    const llama_tokens tail = make_tokens(n_tail, tail_base);
    t.insert(t.end(), tail.begin(), tail.end());
    return server_tokens(t, false);
}

// a checkpoint of a recurrent memory after n_tokens text tokens
static void add_ckpt(server_prompt & prompt, int64_t n_tokens) {
    common_prompt_checkpoint cp;
    cp.n_tokens = n_tokens;
    cp.pos_min  = (llama_pos) n_tokens - 1;
    cp.pos_max  = (llama_pos) n_tokens - 1;
    const server_state_buf blob = make_blob(4096, (uint32_t) n_tokens);
    cp.data_tgt.assign(blob.begin(), blob.end());
    prompt.checkpoints.push_back(std::make_shared<common_prompt_checkpoint>(std::move(cp)));
}

static server_prompt_cache_state make_conv_state(size_t n_head, int32_t tail_base, size_t n_tail, std::initializer_list<int64_t> ckpts) {
    server_prompt_cache_state st;
    st.prompt.tokens = make_conv(n_head, tail_base, n_tail);
    st.data.main     = make_blob(20000, (uint32_t) tail_base);
    for (int64_t n : ckpts) {
        add_ckpt(st.prompt, n);
    }
    return st;
}

// find_best_fork: the state a request goes on from the furthest
static void test_find_best(const std::string & dir) {
    const server_tokens request = make_conv(1000, 5000, 60);
    const server_prompt slot_other; // a slot that holds nothing of the request

    // a rewritten tail: the older state keeps more of itself (it lost a short tail), the newer one shares more with the
    // request and holds a checkpoint further on
    {
        server_prompt_cache cache(0, 0);
        cache.need_ckpt = true;
        cache.states.push_back(make_conv_state(900, 6000,  40, {100, 880}));
        cache.states.push_back(make_conv_state(960, 7000, 200, {100, 940}));
        const auto it = cache.find_best_fork(slot_other, request, {});
        assert(it != cache.states.end() && it->prompt.tokens.size() == 1160);

        // the slot holds the conversation with a checkpoint further on than both: nothing to load
        server_prompt slot;
        slot.tokens = make_conv(980, 8000, 30);
        add_ckpt(slot, 970);
        assert(cache.find_best_fork(slot, request, {}) == cache.states.end());
        // not with a checkpoint before theirs
        slot.checkpoints.clear();
        add_ckpt(slot, 500);
        assert(cache.find_best_fork(slot, request, {}) != cache.states.end());

        // a memory that rolls back by itself goes on from the shared prefix, no checkpoint needed
        cache.need_ckpt = false;
        assert(cache.find_best_fork(slot_other, request, {})->prompt.tokens.size() == 1160);
        assert(cache.find_best_fork(slot, request, {}) == cache.states.end());
        clear_cache(cache);
    }

    // the checkpoint decides, not the shared prefix: a state that shares 980 tokens goes back to token 100, one that
    // shares 700 goes on from 690
    {
        server_prompt_cache cache(0, 0);
        cache.need_ckpt = true;
        cache.states.push_back(make_conv_state(980, 6000, 10, {100}));
        cache.states.push_back(make_conv_state(700, 7000, 10, {100, 690}));
        assert(cache.find_best_fork(slot_other, request, {})->prompt.tokens.size() == 710);
        // a checkpoint past the shared prefix is of no use
        cache.states.push_back(make_conv_state(600, 8000, 300, {100, 800}));
        assert(cache.find_best_fork(slot_other, request, {})->prompt.tokens.size() == 710);
        clear_cache(cache);
    }

    // two states the request continues in full: the longer one, whichever comes first
    for (int order = 0; order < 2; ++order) {
        server_prompt_cache cache(0, 0);
        cache.need_ckpt = true;
        cache.states.push_back(make_conv_state(order == 0 ? 500 : 800, 0, 0, {}));
        cache.states.push_back(make_conv_state(order == 0 ? 800 : 500, 0, 0, {}));
        assert(cache.find_best_fork(slot_other, request, {})->prompt.tokens.size() == 800);
        clear_cache(cache);
    }

    // a state that would lose more than three quarters of itself stays out, however far the request gets with it
    {
        server_prompt_cache cache(0, 0);
        cache.need_ckpt = true;
        cache.states.push_back(make_conv_state(900, 6000, 4000, {890}));
        cache.states.push_back(make_conv_state(300, 7000,   10, {290}));
        assert(cache.find_best_fork(slot_other, request, {})->prompt.tokens.size() == 310);
        clear_cache(cache);
    }

    // a state on disk without its list in RAM: the marks of its file say where its checkpoints stand, after a restart
    // too. equal ground: the state in RAM
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        cache.need_ckpt = true;
        cache.states.push_back(make_conv_state(960, 7000, 200, {100, 940}));
        cache.states.push_back(make_conv_state(900, 6000,  40, {100, 880}));
        server_prompt_cache_state & on_disk = cache.states.front();
        assert(cache.spill_state(on_disk));
        on_disk.prompt.checkpoints.clear(); // as after a load that left a record of the file
        assert(on_disk.data.size() == 0 && on_disk.ckpt_marks.size() == 2);
        assert(cache.find_best_fork(slot_other, request, {})->prompt.tokens.size() == 1160);

        cache.states.push_back(make_conv_state(950, 9000, 10, {940}));
        assert(cache.find_best_fork(slot_other, request, {})->prompt.tokens.size() == 960);
        cache.states.pop_back();

        cache.persist();
    }
    {
        server_prompt_cache cache(0, 0, 0, dir, 0, SIG);
        cache.need_ckpt = true;
        assert(cache.restore_spilled() == 2);
        const auto it = cache.find_best_fork(slot_other, request, {});
        assert(it != cache.states.end() && it->prompt.tokens.size() == 1160 && it->ckpt_marks.size() == 2);
        clear_cache(cache);
    }
}

static void test_cache_compatibility(const char * model_path) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(model_path, mp));
    assert(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 2;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    assert(ctx);
    common_params params;
    params.model.path = model_path;
    const auto signature = [&](const common_params & p) { return server_prompt_cache_signature(p, model.get(), ctx.get(), nullptr); };
    const uint64_t base = signature(params);
    auto changed = params;
    changed.rope_freq_scale = 0.5f;
    assert(signature(changed) != base);
    changed = params;
    changed.yarn_attn_factor = 1.0f;
    const auto yarn = signature(changed);
    changed.yarn_attn_factor = 1.0000001f;
    assert(signature(changed) != yarn);
    const auto file = std::filesystem::temp_directory_path() / "llama-cache-identity-test.bin";
    { std::ofstream f(file); f << "weights"; }
    changed.model.path = fs_utf8(file);
    const auto original_time = std::filesystem::last_write_time(file);
    const auto first = signature(changed);
    std::filesystem::last_write_time(file, original_time - std::chrono::seconds(10));
    assert(signature(changed) != first);
    auto draft_signature = [&](const common_params & p) { return server_prompt_cache_signature(p, model.get(), ctx.get(), ctx.get()); };
    changed.speculative.draft.mparams.path = changed.model.path;
    const auto draft = draft_signature(changed);
    changed.speculative.draft.cache_type_k = GGML_TYPE_Q8_0;
    assert(draft_signature(changed) != draft);
    changed = params;
    changed.mmproj.path = fs_utf8(file);
    assert(signature(changed) != base);
    const auto media = signature(changed);
    changed.image_max_tokens = 4096;
    assert(signature(changed) != media);
    std::filesystem::remove(file);
    ctx.reset();
    model.reset();
    llama_backend_free();
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "-m") {
        test_cache_compatibility(argv[2]);
        return 0;
    }
    // write_behind times itself: on Windows ggml_time_us divides by the counter frequency that ggml_time_init
    // sets, and no model load does it here (0xc0000094 on the 395, 22.10)
    ggml_time_init();

    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / "llama-spill-test";

    std::filesystem::remove_all(root);

    const struct {
        const char * name;
        void (*fn)(const std::string &);
    } tests[] = {
        { "roundtrip",          test_roundtrip          },
        { "write-behind",       test_write_behind       },
        { "write-behind-cancel", test_write_behind_cancel },
        { "min-tokens",         test_min_tokens         },
        { "min-tokens-reused",  test_min_tokens_reused  },
        { "prune-unused-first", test_prune_unused_first },
        { "prune-hit-from-disk", test_prune_hit_from_disk },
        { "note-used-only-its-file", test_note_used_only_its_file },
        { "note-used-busy-dir",      test_note_used_busy_dir      },
        { "note-used-shared-file",   test_note_used_shared_file   },
        { "no-size-limit",      test_no_size_limit      },
        { "ram-outside",        test_ram_outside        },
        { "ram-outside-alloc",  test_ram_outside_alloc  },
        { "reserve-no-write",   test_reserve_no_write   },
        { "make-room",          test_make_room          },
        { "rewrite-step",       test_rewrite_step       },
        { "rewrite-step-shared", test_rewrite_step_shared },
        { "ram-limit-only",     test_ram_limit_only     },
        { "cold-start",         test_cold_start         },
        { "signature-mismatch", test_signature_mismatch },
        { "legacy-names",       test_legacy_names       },
        { "truncated",          test_truncated          },
        { "name-uid",           test_name_uid           },
        { "damaged",            test_damaged            },
        { "shared-budget",      test_shared_budget      },
        { "shared-writers",     test_shared_writers     },
        { "shared-lru",         test_shared_lru         },
        { "no-rewrite-evicted", test_no_rewrite_after_eviction },
        { "pool-import-gets-a-copy", test_pool_import_gets_a_copy },
        { "ram-spill-failure",  test_ram_limit_spill_failure },
        { "find-best",          test_find_best          },
    };

    for (const auto & t : tests) {
        // no create_directories here: the cache must create the directory from the UTF-8 name itself
        const std::string dir = fs_utf8(root / fs_path(std::string(t.name) + DIR_SUFFIX));
        t.fn(dir);
        printf("%s: ok\n", t.name);
    }

    std::filesystem::remove_all(root);

    printf("all tests passed\n");

    return 0;
}
