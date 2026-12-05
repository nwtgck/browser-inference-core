// Native bounded-reader tests. Does not validate a browser or a trained model.
#include "file-backed-rows.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <fcntl.h>
#include <iostream>
#include <future>
#include <memory>
#include <string>

// Inject optional cache-allocation failures by allocation size, on this thread
// only. Production allocation and test setup remain untouched outside the scope.
static thread_local size_t fail_allocation_bytes = 0;
static thread_local size_t allocation_failures = 0;
void * operator new(size_t size) {
    if (size && size == fail_allocation_bytes) {
        ++allocation_failures;
        throw std::bad_alloc();
    }
    if (void * result = std::malloc(size ? size : 1))
        return result;
    throw std::bad_alloc();
}
void operator delete(void * pointer) noexcept {
    std::free(pointer);
}
void operator delete(void * pointer, size_t) noexcept {
    std::free(pointer);
}
struct allocation_fault {
    explicit allocation_fault(size_t bytes) {
        fail_allocation_bytes = bytes;
        allocation_failures = 0;
    }
    ~allocation_fault() {
        fail_allocation_bytes = 0;
    }
};

// The wrapper can force partial reads, interruptions and a later hard failure.
// Its lifetime is scoped to one synchronous test; production code is unchanged.
struct pread_faults {
    size_t calls = 0;
    size_t max_bytes = std::numeric_limits<size_t>::max();
    size_t interruptions = 0;
    size_t fail_call = 0;
    bool eof = false;
    static pread_faults * active;
    pread_faults() {
        if (active)
            throw std::runtime_error("nested pread fixture");
        active = this;
    }
    ~pread_faults() {
        active = nullptr;
    }
    pread_faults(const pread_faults &) = delete;
    pread_faults & operator=(const pread_faults &) = delete;
};
pread_faults * pread_faults::active = nullptr;
extern "C" ssize_t __real_pread(int fd, void * buffer, size_t count, off_t offset);
extern "C" ssize_t __wrap_pread(int fd, void * buffer, size_t count, off_t offset) {
    if (auto * faults = pread_faults::active) {
        ++faults->calls;
        if (faults->interruptions) {
            --faults->interruptions;
            errno = EINTR;
            return -1;
        }
        if (faults->calls == faults->fail_call) {
            errno = EIO;
            return faults->eof ? 0 : -1;
        }
        count = std::min(count, faults->max_bytes);
    }
    return __real_pread(fd, buffer, count, offset);
}

static void check(bool condition, const char * message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class F> static void rejects(F && f) {
    bool failed = false;
    try {
        f();
    } catch (const std::runtime_error &) {
        failed = true;
    }
    check(failed, "expected reader rejection");
}
struct temporary_file {
    FILE * value = std::tmpfile();
    temporary_file() {
        check(value != nullptr, "tmpfile");
    }
    ~temporary_file() {
        if (value)
            std::fclose(value);
    }
    int fd() const {
        return fileno(value);
    }
};
static void write_at(int fd, uint64_t offset, const void * bytes, size_t count) {
    check(pwrite(fd, bytes, count, off_t(offset)) == ssize_t(count), "pwrite");
}
static void compare_rows(ggml_type type, int64_t columns, uint64_t offset) {
    constexpr int64_t rows = 5;
    const size_t row_bytes = ggml_row_size(type, columns);
    const auto * traits = ggml_get_type_traits(type);
    std::vector<float> input(columns * rows);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = std::sin(float(i) * 0.37f) * 2;
    std::vector<uint64_t> packed((row_bytes * rows + 7) / 8);
    if (type == GGML_TYPE_F32)
        std::memcpy(packed.data(), input.data(), input.size() * sizeof(float));
    else {
        check(traits->from_float_ref != nullptr, "reference quantizer");
        traits->from_float_ref(input.data(), packed.data(), columns * rows);
    }
    temporary_file file;
    const uint64_t size = offset + row_bytes * rows;
    check(ftruncate(file.fd(), off_t(size)) == 0, "sparse truncate");
    write_at(file.fd(), offset, packed.data(), row_bytes * rows);
    lcb_file_backed_rows reader(file.fd(), size, offset, type, columns, rows);
    check(reader.can_upload_iq4_nl() == (type == GGML_TYPE_IQ4_NL && columns == 128), "IQ4_NL upload geometry");
    rejects([&] { reader.shard(); });
    reader.resolve_shard({}, file.fd());
    check(reader.shard() == 0, "single descriptor source identity");
    rejects([&] { reader.resolve_shard({}, file.fd()); });
    std::array<int32_t, 7> ids{4, 0, 4, 1, 3, 0, 2};
    std::vector<float> actual;
    // The original loader FILE and its cursor can be closed without invalidating
    // the retained descriptor. Reads must not be implemented using seek+read.
    check(lseek(file.fd(), 13, SEEK_SET) == 13, "set shared cursor");
    reader.gather(ids.data(), ids.size(), actual);
    check(lseek(file.fd(), 0, SEEK_CUR) == 13, "pread changed cursor");
    std::fclose(file.value);
    file.value = nullptr;
    std::vector<uint8_t> upload(2 * row_bytes);
    check(reader.read_packed_rows(3, upload.data(), upload.size()), "read exact final packed rows");
    check(std::memcmp(upload.data(), reinterpret_cast<const uint8_t *>(packed.data()) + 3 * row_bytes, upload.size()) ==
              0,
          "packed upload differs");
    check(!reader.read_packed_rows(4, upload.data(), upload.size()), "packed read crosses final row");
    check(!reader.read_packed_rows(UINT64_MAX, upload.data(), row_bytes), "packed read crosses file offset");
    check(!reader.read_packed_rows(0, upload.data(), row_bytes - 1), "packed read of partial row");
    check(!reader.read_packed_rows(0, nullptr, row_bytes), "packed read without destination");
    std::vector<float> again;
    reader.gather(ids.data(), ids.size(), again);
    check(actual == again, "descriptor lifetime");

    // Compare against a real CPU ggml_get_rows graph, not a mocked gather.
    auto ctx =
        std::unique_ptr<ggml_context, decltype(&ggml_free)>(ggml_init({2 * 1024 * 1024, nullptr, false}), ggml_free);
    check(bool(ctx), "ggml context");
    auto * tensor = ggml_new_tensor_2d(ctx.get(), type, columns, rows);
    std::memcpy(tensor->data, packed.data(), row_bytes * rows);
    auto * indices = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, ids.size());
    std::memcpy(indices->data, ids.data(), sizeof(ids));
    auto * output = ggml_get_rows(ctx.get(), tensor, indices);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    check(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS, "get_rows compute");
    check(ggml_nbytes(output) == actual.size() * sizeof(float), "output layout");
    check(std::memcmp(output->data, actual.data(), ggml_nbytes(output)) == 0, "get_rows differs");
    const int32_t negative = -1, beyond = rows;
    rejects([&] { reader.gather(&negative, 1, actual); });
    rejects([&] { reader.gather(&beyond, 1, actual); });
    rejects([&] { reader.gather(nullptr, 1, actual); });
    rejects([&] { reader.elements(lcb_file_backed_rows::max_gather_rows + 1); });
    rejects([&] { reader.elements(lcb_file_backed_rows::max_staging_bytes / 4 / size_t(columns) + 1); });
    reader.gather(nullptr, 0, actual);
    check(actual.empty(), "empty gather");
}
static void positioned_read_failures() {
    constexpr size_t columns = 160, rows = 3;
    const uint64_t offset = (uint64_t(1) << 32) + 83;
    std::array<float, columns * rows> data{};
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = float(i) * 0.125f;
    temporary_file file;
    const uint64_t bytes = offset + sizeof(data);
    check(ftruncate(file.fd(), off_t(bytes)) == 0, "truncate fault fixture");
    write_at(file.fd(), offset, data.data(), sizeof(data));
    lcb_file_backed_rows reader(file.fd(), bytes, offset, GGML_TYPE_F32, columns, rows, 0);
    const std::array<int32_t, 5> indices{2, 0, 2, 1, 0};
    std::vector<float> expected, output;
    reader.gather(indices.data(), indices.size(), expected);
    {
        pread_faults faults;
        reader.gather(indices.data(), indices.size(), output);
        check(faults.calls == rows, "duplicate rows caused redundant reads");
        check(output == expected, "sorted reads changed caller order");
    }
    {
        pread_faults faults;
        faults.max_bytes = 17;
        faults.interruptions = 2;
        check(lseek(file.fd(), 23, SEEK_SET) == 23, "set fault-test cursor");
        reader.gather(indices.data(), indices.size(), output);
        check(faults.calls == 2 + rows * ((columns * sizeof(float) + 16) / 17), "partial-read loop");
        check(output == expected, "interrupted/partial reads changed rows");
        check(lseek(file.fd(), 0, SEEK_CUR) == 23, "fault path changed file cursor");
    }
    for (bool eof : {false, true}) {
        {
            pread_faults faults;
            faults.fail_call = 2;
            faults.eof = eof;
            rejects([&] { reader.gather(indices.data(), indices.size(), output); });
            check(faults.calls == 2, "continued reading after a hard failure");
        }
        reader.gather(indices.data(), indices.size(), output);
        check(output == expected, "a later successful gather reused incomplete data");
    }
    {
        pread_faults faults;
        const std::array<int32_t, 2> invalid{0, int32_t(rows)};
        rejects([&] { reader.gather(invalid.data(), invalid.size(), output); });
        check(faults.calls == 0, "invalid batch started I/O before validating all indices");
        reader.gather(nullptr, 0, output);
        check(faults.calls == 0 && output.empty(), "empty gather performed I/O");
    }
}
static void persistent_cache() {
    constexpr int64_t columns = 160, rows = 32;
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_IQ4_NL}) {
        const size_t row_bytes = ggml_row_size(type, columns);
        const auto * traits = ggml_get_type_traits(type);
        std::vector<float> floats(columns * rows);
        for (size_t i = 0; i < floats.size(); ++i)
            floats[i] = std::sin(float(i) * .15f);
        std::vector<uint64_t> packed((row_bytes * rows + 7) / 8);
        if (type == GGML_TYPE_F32)
            std::memcpy(packed.data(), floats.data(), floats.size() * sizeof(float));
        else
            traits->from_float_ref(floats.data(), packed.data(), floats.size());
        const uint64_t offset = (uint64_t(1) << 32) + 83;
        temporary_file file;
        const uint64_t bytes = offset + row_bytes * rows;
        check(ftruncate(file.fd(), off_t(bytes)) == 0, "truncate cache fixture");
        write_at(file.fd(), offset, packed.data(), row_bytes * rows);
        lcb_file_backed_rows baseline(file.fd(), bytes, offset, type, columns, rows, 0);
        // Exactly one four-way set, independent of the format's row stride.
        const size_t budget = 4 * (((row_bytes + 7) / 8) * 8 + 8);
        lcb_file_backed_rows cached(file.fd(), bytes, offset, type, columns, rows, budget);
        check(cached.cache_bytes() == 0, "empty cache was allocated eagerly");
        const std::array<int32_t, 5> indices{2, 0, 2, 1, 0};
        std::vector<float> expected, output;
        baseline.gather(indices.data(), indices.size(), expected);
        {
            pread_faults faults;
            cached.gather(indices.data(), indices.size(), output);
            check(faults.calls == 3, "cold cache must read each distinct row exactly once");
            check(output == expected, "cold cache changed dequantization/order");
            cached.gather(indices.data(), indices.size(), output);
            check(faults.calls == 3, "a later gather reread warm rows");
            check(output == expected && cached.cache_bytes() <= budget, "cache budget/output");
            {
                allocation_fault fault(((row_bytes + 7) / 8) * 8);
                cached.gather(indices.data(), indices.size(), output);
                check(allocation_failures == 0 && output == expected, "warm gather allocated packed scratch");
            }
            const int32_t other = 3;
            cached.gather(&other, 1, output);
            check(faults.calls == 4, "a new row must not alias a cached row");
            // Touch 0, then replace the least-recently-used row (1) with 4.
            const int32_t recent = 0, inserted = 4, evicted = 1;
            cached.gather(&recent, 1, output);
            cached.gather(&inserted, 1, output);
            const auto before = faults.calls;
            cached.gather(&recent, 1, output);
            check(faults.calls == before, "recently used row was evicted");
            cached.gather(&evicted, 1, output);
            check(faults.calls == before + 1, "cache did not evict the old row");
        }
        // A partial miss cannot corrupt the victim row or create a false hit.
        for (const bool eof : {false, true}) {
            const int32_t miss = eof ? 7 : 6;
            {
                pread_faults faults;
                faults.max_bytes = 17;
                faults.fail_call = 2;
                faults.eof = eof;
                rejects([&] { cached.gather(&miss, 1, output); });
                check(faults.calls == 2, "failed miss continued reading");
            }
            std::vector<float> correct;
            baseline.gather(&miss, 1, correct);
            {
                pread_faults faults;
                cached.gather(&miss, 1, output);
                check(faults.calls == 1 && output == correct, "failed miss was published into cache");
                cached.gather(&miss, 1, output);
                check(faults.calls == 1 && output == correct, "retried row was not cached");
            }
        }
        // A different model/descriptor has a different cache even for equal IDs.
        lcb_file_backed_rows independent(file.fd(), bytes, offset, type, columns, rows, budget);
        {
            pread_faults faults;
            independent.gather(indices.data(), indices.size(), output);
            check(faults.calls == 3 && output == expected, "model caches shared identities");
            const std::array<int32_t, 2> invalid{0, int32_t(rows)};
            const auto before = faults.calls;
            rejects([&] { independent.gather(invalid.data(), invalid.size(), output); });
            check(faults.calls == before, "invalid gather entered the cache/reader");
        }
        check(baseline.cache_bytes() == 0, "disabled cache allocated storage");
        // Two native contexts may use the same immutable model concurrently.
        std::array<std::future<bool>, 4> tasks;
        for (auto & task : tasks)
            task = std::async(std::launch::async, [&] {
                std::vector<float> concurrent;
                for (int i = 0; i < 100; ++i) {
                    cached.gather(indices.data(), indices.size(), concurrent);
                    if (concurrent != expected)
                        return false;
                }
                return true;
            });
        for (auto & task : tasks)
            check(task.get(), "concurrent gathers changed row bytes");
        check(cached.cache_bytes() <= budget, "cache grew after eviction/concurrency");
    }
}

static void cache_resource_bounds() {
    constexpr int64_t columns = 160, rows = 320001536;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_IQ4_NL, columns);
    temporary_file file;
    const uint64_t bytes = uint64_t(rows) * row_bytes;
    check(ftruncate(file.fd(), off_t(bytes)) == 0, "sparse full-size cache fixture");
    const std::array<int32_t, 2> indices{0, int32_t(rows - 1)};
    std::vector<float> expected, output;
    lcb_file_backed_rows baseline(file.fd(), bytes, 0, GGML_TYPE_IQ4_NL, columns, rows, 0);
    baseline.gather(indices.data(), indices.size(), expected);
    lcb_file_backed_rows cached(file.fd(), bytes, 0, GGML_TYPE_IQ4_NL, columns, rows,
                                std::numeric_limits<size_t>::max());
    cached.gather(indices.data(), indices.size(), output);
    // 90 packed bytes round to 96, plus 8 metadata bytes, 65,536 slots.
    check(output == expected && cached.cache_bytes() == 65536 * 104, "full geometry cache budget");
    check(cached.cache_bytes() <= lcb_file_backed_rows::max_cache_bytes, "untrusted budget escaped cap");
    check(ftruncate(file.fd(), off_t(bytes - 1)) == 0, "truncate a warm cache");
    rejects([&] { cached.gather(indices.data(), indices.size(), output); });
    check(ftruncate(file.fd(), off_t(bytes)) == 0, "restore file after truncation");
    {
        pread_faults faults;
        cached.gather(indices.data(), indices.size(), output);
        check(faults.calls == 2 && output == expected, "stale cached entries survived size failure");
    }
    {
        lcb_file_backed_rows huge_row(file.fd(), bytes, 0, GGML_TYPE_F32,
                                      lcb_file_backed_rows::max_staging_bytes / sizeof(float), 1);
        allocation_fault fault(lcb_file_backed_rows::max_staging_bytes);
        huge_row.gather(nullptr, 0, output);
        check(allocation_failures == 0 && output.empty() && huge_row.cache_bytes() == 0,
              "empty gather allocated row scratch or cache");
    }
    // A budget too small for one four-way set must keep the uncached path.
    lcb_file_backed_rows tiny(file.fd(), bytes, 0, GGML_TYPE_IQ4_NL, columns, rows, 415);
    {
        pread_faults faults;
        tiny.gather(indices.data(), indices.size(), output);
        tiny.gather(indices.data(), indices.size(), output);
        check(faults.calls == 4 && tiny.cache_bytes() == 0 && output == expected, "tiny cache budget");
    }
    // Fail either metadata or packed-payload allocation. A complete gather
    // must still succeed, with no partial cache and no recurring retry storm.
    for (size_t allocation : {size_t(32), size_t(384)}) {
        lcb_file_backed_rows fallback(file.fd(), bytes, 0, GGML_TYPE_IQ4_NL, columns, rows, 416);
        std::vector<float> one;
        baseline.gather(indices.data(), 1, one);
        allocation_fault fault(allocation);
        pread_faults reads;
        fallback.gather(indices.data(), 1, output);
        fallback.gather(indices.data(), 1, output);
        check(allocation_failures == 1, "optional allocation was not attempted exactly once");
        check(reads.calls == 2 && output == one && fallback.cache_bytes() == 0, "allocation fallback");
    }
}

int main() {
    try {
        for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_IQ4_NL}) {
            compare_rows(type, 160, 0);
            compare_rows(type, 160, (uint64_t(1) << 32) + 71);
        }
        compare_rows(GGML_TYPE_IQ4_NL, 128, (uint64_t(1) << 32) + 71);
        positioned_read_failures();
        persistent_cache();
        cache_resource_bounds();
        temporary_file f;
        check(ftruncate(f.fd(), 4096) == 0, "truncate fixture");
        rejects([&] { lcb_file_backed_rows r(-1, 4096, 0, GGML_TYPE_F32, 32, 1); });
        rejects([&] { lcb_file_backed_rows r(f.fd(), 4096, 0, GGML_TYPE_F32, 0, 1); });
        rejects([&] { lcb_file_backed_rows r(f.fd(), 4096, 0, GGML_TYPE_F32, 1, -1); });
        rejects([&] { lcb_file_backed_rows r(f.fd(), 4096, 0, GGML_TYPE_COUNT, 32, 1); });
        rejects([&] { lcb_file_backed_rows r(f.fd(), 4096, 0, GGML_TYPE_IQ4_NL, 33, 1); });
        rejects([&] { lcb_file_backed_rows r(f.fd(), 4096, 0, GGML_TYPE_I32, 32, 1); });
        rejects([&] { lcb_file_backed_rows r(f.fd(), 4096, 4097, GGML_TYPE_F32, 32, 1); });
        rejects([&] { lcb_file_backed_rows r(f.fd(), 4096, 4096, GGML_TYPE_F32, 32, 1); });
        rejects([&] { lcb_file_backed_rows r(f.fd(), UINT64_MAX, 0, GGML_TYPE_F32, 32, 1); });
        rejects([&] {
            lcb_file_backed_rows r(f.fd(), 4096, 0, GGML_TYPE_F32, 32, 1);
            r.resolve_shard({});
        });
        rejects([&] { lcb_file_backed_rows r(f.fd(), UINT64_MAX / 2, 0, GGML_TYPE_F32, INT64_MAX, 1); });
        // A backing file truncated after successful load must fail during gather.
        lcb_file_backed_rows reader(f.fd(), 4096, 0, GGML_TYPE_F32, 32, 32);
        check(ftruncate(f.fd(), 7) == 0, "truncate after load");
        int32_t index = 0;
        std::vector<float> output;
        rejects([&] { reader.gather(&index, 1, output); });
        std::cout
            << "PASS bounded positioned reads, lifetime, quantization/get_rows equivalence, >4GiB, invalid inputs, truncation, partial reads, EINTR, hard failures, deduplication, bounded persistent cache, LRU eviction and concurrent contexts\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
