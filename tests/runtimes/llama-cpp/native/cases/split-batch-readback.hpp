#pragma once
#include "ggml-backend-tensor-get-batch.h"

namespace split_batch_cases {
using namespace transfer_cases;

enum class Weight { host, gpu, resident, other_gpu, oversized };
enum class Offer { absent, accepts, declines, map_failure };

struct Fixture;
static Fixture * observed;

struct Counters {
    unsigned maps;
    unsigned copies;
    unsigned queue_waits;
    unsigned host_syncs;
};

struct Fixture {
    Backend gpu{BackendKind::webgpu}, other_gpu{BackendKind::webgpu}, cpu{BackendKind::host};
    Memory memory{ggml_init({1024 * 1024, nullptr, true}), ggml_free};
    Buffer gpu_leaves{nullptr, ggml_backend_buffer_free}, weights{nullptr, ggml_backend_buffer_free};
    Buffer cpu_ranking{nullptr, ggml_backend_buffer_free};
    Scheduler schedule{nullptr, ggml_backend_sched_free};
    ggml_tensor * act;
    ggml_tensor * ranking;
    ggml_tensor * route;
    ggml_tensor * weight;
    ggml_tensor * projection;
    ggml_tensor * result;
    ggml_cgraph * graph;
    Offer offer;
    int32_t seed = 0;
    bool abort_cpu = false;
    unsigned cpu_calls = 0, resumed_gpu = 0, lookups = 0;
    std::vector<std::vector<const ggml_tensor *>> attempts;
    std::vector<uint8_t> activation_bytes, ranking_bytes, weight_bytes;
    Counters at_cpu{};

    Fixture(Weight placement, Offer offered, int n_tokens = 16, bool prefetch = false, bool host_route = false)
        : offer(offered) {
        BICORE_CHECK(memory && !observed);
        observed = this;
        if (!prefetch) {
            // Allow three ordinary GPU inputs even if the first is an already
            // available COMPUTE buffer. Test prefetch separately.
            gpu.backend.iface.get_tensor_async = nullptr;
        }
        for (auto * device : {&gpu, &other_gpu, &cpu}) {
            device->type.iface.get_max_size = [](ggml_backend_buffer_type_t) -> size_t { return 32 * 1024 * 1024; };
        }
        for (auto * device : {&gpu, &other_gpu}) {
            auto & limits = device->context->global_ctx->capabilities.limits;
            limits.maxBufferSize = limits.maxStorageBufferBindingSize = 32 * 1024 * 1024;
        }
        gpu.registry.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (observed->offer == Offer::absent || std::strcmp(name, GGML_BACKEND_TENSOR_GET_SPLIT_BATCH_V1) != 0) {
                return nullptr;
            }
            ++observed->lookups;
            const auto batch = +[](ggml_backend_t source, const ggml_backend_tensor_get_request_v1 * requests,
                                   size_t count) -> bool { return observed->try_batch(source, requests, count); };
            return reinterpret_cast<void *>(batch);
        };

        constexpr int k = 640, top = 10;
        const int experts = placement == Weight::oversized ? 64 : 16;
        const int m = placement == Weight::oversized ? 384 : 640;
        const int rank_width = experts == 16 ? 512 : 128;
        auto * act_root = ggml_new_tensor_3d(memory.get(), GGML_TYPE_F32, k, top, n_tokens);
        auto * rank_root = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, rank_width, n_tokens);
        act = ggml_scale(memory.get(), act_root, 1.0f);
        ranking = host_route ? ggml_new_tensor_2d(memory.get(), GGML_TYPE_I32, rank_width, n_tokens)
                             : ggml_argsort(memory.get(), rank_root, GGML_SORT_ORDER_DESC);
        route = ggml_view_2d(memory.get(), ranking, top, n_tokens, ranking->nb[1], sizeof(int32_t));
        weight = ggml_new_tensor_3d(memory.get(), GGML_TYPE_Q2_0, k, m, experts);
        projection = ggml_mul_mat_id(memory.get(), weight, act, route);
        result = ggml_scale(memory.get(), projection, 2.0f);
        ggml_set_output(result);
        graph = ggml_new_graph_custom(memory.get(), 128, false);
        ggml_build_forward_expand(graph, result);
        const auto next = (ggml_nbytes(act_root) + 255) & ~size_t(255);
        gpu_leaves.reset(ggml_backend_buft_alloc_buffer(&gpu.type, next + ggml_nbytes(rank_root)));
        BICORE_CHECK(gpu_leaves);
        ggml_backend_buffer_set_usage(gpu_leaves.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        auto * const base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(gpu_leaves.get()));
        BICORE_CHECK(ggml_backend_tensor_alloc(gpu_leaves.get(), act_root, base) == GGML_STATUS_SUCCESS);
        if (host_route) {
            cpu_ranking.reset(ggml_backend_buft_alloc_buffer(&cpu.type, ggml_nbytes(ranking)));
            BICORE_CHECK(cpu_ranking);
            BICORE_CHECK(ggml_backend_tensor_alloc(cpu_ranking.get(), ranking,
                                                   ggml_backend_buffer_get_base(cpu_ranking.get())) ==
                         GGML_STATUS_SUCCESS);
        } else {
            BICORE_CHECK(ggml_backend_tensor_alloc(gpu_leaves.get(), rank_root, base + next) == GGML_STATUS_SUCCESS);
        }

        auto & weight_device = placement == Weight::host ? cpu : placement == Weight::other_gpu ? other_gpu : gpu;
        weights.reset(ggml_backend_buft_alloc_buffer(&weight_device.type, ggml_nbytes(weight)));
        BICORE_CHECK(weights);
        ggml_backend_buffer_set_usage(weights.get(), placement == Weight::host || placement == Weight::resident
                                                         ? GGML_BACKEND_BUFFER_USAGE_WEIGHTS
                                                         : GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        BICORE_CHECK(ggml_backend_tensor_alloc(weights.get(), weight, ggml_backend_buffer_get_base(weights.get())) ==
                     GGML_STATUS_SUCCESS);
        ggml_backend_t backends[] = {&gpu.backend, &other_gpu.backend, &cpu.backend};
        ggml_backend_buffer_type_t types[] = {&gpu.type, &other_gpu.type, &cpu.type};
        schedule.reset(ggml_backend_sched_new(backends, types, 3, 128, false, false));
        BICORE_CHECK(schedule);
        for (auto * value : {act_root, act, result}) {
            ggml_backend_sched_set_tensor_backend(schedule.get(), value, &gpu.backend);
        }
        for (auto * value : {ranking, route}) {
            ggml_backend_sched_set_tensor_backend(schedule.get(), value, host_route ? &cpu.backend : &gpu.backend);
        }
        if (!host_route) {
            ggml_backend_sched_set_tensor_backend(schedule.get(), rank_root, &gpu.backend);
        }
        ggml_backend_sched_set_tensor_backend(schedule.get(), weight, &weight_device.backend);
        ggml_backend_sched_set_tensor_backend(schedule.get(), projection, &cpu.backend);
        BICORE_CHECK(ggml_backend_sched_alloc_graph(schedule.get(), graph));
        BICORE_CHECK(ggml_backend_sched_get_n_splits(schedule.get()) == 3);
        cpu.host_compute = [&](ggml_cgraph * current) { return consume(current); };
        gpu.before_graph = [&](ggml_cgraph * current) { produce_or_resume(current); };
    }
    ~Fixture() {
        observed = nullptr;
    }

    static void fill(std::vector<uint8_t> & bytes, size_t count, unsigned value) {
        bytes.resize(count);
        for (size_t i = 0; i < count; ++i) {
            bytes[i] = uint8_t(19 * i + value);
        }
    }

    bool try_batch(ggml_backend_t source, const ggml_backend_tensor_get_request_v1 * requests, size_t count) {
        BICORE_CHECK(source == &gpu.backend && count >= 1 && count <= 3);
        auto & tensors = attempts.emplace_back();
        size_t copy_bytes = 0;
        for (size_t index = 0; index < count; ++index) {
            const auto & request = requests[index];
            const auto * tensor = request.tensor;
            BICORE_CHECK(tensor == act || tensor == route || tensor == weight);
            BICORE_CHECK(request.offset == 0 && request.size == ggml_nbytes(tensor));
            const size_t operand = tensor == weight ? 0 : tensor == act ? 1 : 2;
            BICORE_CHECK(request.data == projection->src[operand]->data);
            auto * allocation = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
            const auto * storage = static_cast<ggml_backend_webgpu_buffer_context *>(allocation->context);
            BICORE_CHECK(storage->global_ctx == gpu.context->global_ctx);
            copy_bytes = ((copy_bytes + 7) & ~size_t(7)) + request.size;
            tensors.push_back(tensor);
        }
        BICORE_CHECK(copy_bytes <= GGML_BACKEND_TENSOR_GET_BATCH_V1_MAX_BYTES);
        if (offer == Offer::declines) {
            return false;
        }
        if (offer == Offer::map_failure) {
            readback.map_status = WGPUMapAsyncStatus_Error;
        }
        const bool accepted = ggml_backend_webgpu_try_tensor_get_split_batch_v1(source, requests, count);
        BICORE_CHECK(accepted);
        return accepted;
    }

    void produce_or_resume(ggml_cgraph * current) {
        if (current->n_nodes == 1 && current->nodes[0] == result) {
            ++resumed_gpu;
            auto * input = result->src[0];
            auto buffer = ggml_webgpu_tensor_buf(input);
            const auto offset = ggml_webgpu_tensor_offset(input);
            const auto count = ggml_nbytes(input);
            const auto byte = uint8_t(seed + 93);
            gpu.context->global_ctx->queue.Get()->pending.push_back([buffer, offset, count, byte] {
                const auto start = buffer.Get()->bytes.begin() + offset;
                BICORE_CHECK(std::all_of(start, start + count, [&](uint8_t got) { return got == byte; }));
            });
            return;
        }
        fill(activation_bytes, ggml_nbytes(act), seed);
        ggml_backend_tensor_set(act, activation_bytes.data(), 0, activation_bytes.size());
        if (!cpu_ranking) {
            ggml_backend_tensor_set(ranking, ranking_bytes.data(), 0, ranking_bytes.size());
        }
    }

    ggml_status consume(ggml_cgraph * current) {
        const int last = current->n_nodes - 1;
        BICORE_CHECK((last == 0 || (last == 1 && cpu_ranking && current->nodes[0] == route)) &&
                     current->nodes[last] == projection);
        const auto & src = projection->src;
        BICORE_CHECK(ggml_backend_buffer_is_host(src[0]->buffer) && ggml_backend_buffer_is_host(src[1]->buffer) &&
                     ggml_backend_buffer_is_host(src[2]->buffer));
        BICORE_CHECK(std::memcmp(src[0]->data, weight_bytes.data(), ggml_nbytes(src[0])) == 0);
        BICORE_CHECK(std::memcmp(src[1]->data, activation_bytes.data(), ggml_nbytes(src[1])) == 0);
        BICORE_CHECK(std::memcmp(src[2]->data, ranking_bytes.data() + route->view_offs, ggml_nbytes(src[2])) == 0);
        BICORE_CHECK(src[2]->nb[1] == route->nb[1]);
        ++cpu_calls;
        at_cpu = {commands.maps, commands.copies, commands.queue_waits, cpu.synchronizations};
        if (abort_cpu) {
            return GGML_STATUS_ABORTED;
        }
        std::memset(projection->data, uint8_t(seed + 93), ggml_nbytes(projection));
        return GGML_STATUS_SUCCESS;
    }

    ggml_status frame(int32_t next_seed, bool abort = false) {
        seed = next_seed;
        abort_cpu = abort;
        attempts.clear();
        commands = {};
        readback = {};
        cpu.synchronizations = 0;
        fill(ranking_bytes, ggml_nbytes(ranking), seed + 31);
        if (cpu_ranking) {
            ggml_backend_tensor_set(ranking, ranking_bytes.data(), 0, ranking_bytes.size());
        }
        fill(weight_bytes, ggml_nbytes(weight), seed + 71);
        ggml_backend_tensor_set(weight, weight_bytes.data(), 0, weight_bytes.size());
        return ggml_backend_sched_graph_compute_async(schedule.get(), graph);
    }
};

static constexpr unsigned profile_reads =
#ifdef GGML_WEBGPU_GPU_PROFILE
    1;
#else
    0;
#endif

static void verify_counts(const Fixture & f, unsigned scalar, unsigned groups, unsigned tensors,
                          unsigned destination_syncs) {
    if (f.at_cpu.maps != profile_reads + scalar + groups || f.at_cpu.queue_waits != scalar ||
        f.at_cpu.host_syncs != destination_syncs) {
        std::cerr << "split readback maps " << f.at_cpu.maps << ", scalar " << scalar << ", groups " << groups
                  << ", copies " << f.at_cpu.copies << ", queue waits " << f.at_cpu.queue_waits << ", host syncs "
                  << f.at_cpu.host_syncs << " (expected " << destination_syncs << ")\n";
    }
    BICORE_CHECK(f.at_cpu.maps == profile_reads + scalar + groups);
    BICORE_CHECK(f.at_cpu.copies == profile_reads + tensors);
    BICORE_CHECK(f.at_cpu.queue_waits == scalar);
    BICORE_CHECK(f.at_cpu.host_syncs == destination_syncs);
}

static void single_group(Weight placement, Offer offer, int tokens = 16) {
    Fixture f(placement, offer, tokens);
    const bool selected = offer == Offer::accepts;
    const bool attempted = offer != Offer::absent;
    BICORE_CHECK(f.lookups == unsigned(attempted));
    // The first CPU graph is cancelled after inspecting all inbound data. No
    // downstream GPU graph is issued. The same scheduler then runs new bytes.
    BICORE_CHECK(f.frame(17, true) == GGML_STATUS_ABORTED && f.resumed_gpu == 0);
    auto check_frame = [&] {
        const unsigned tensors = placement == Weight::host ? 2 : 3;
        const unsigned grouped = placement == Weight::gpu ? 3 : 2;
        if (attempted) {
            BICORE_CHECK(f.attempts.size() == 1 && f.attempts[0].size() == grouped);
            BICORE_CHECK(f.attempts[0][grouped - 2] == f.act && f.attempts[0].back() == f.route);
            if (grouped == 3) {
                BICORE_CHECK(f.attempts[0][0] == f.weight);
            }
        } else {
            BICORE_CHECK(f.attempts.empty());
        }
        // The second GPU still offers its own provider. Its input orders
        // independently on that queue and cannot join the main GPU run.
        const unsigned separate = placement == Weight::other_gpu;
        const unsigned scalar = tensors - (selected ? grouped : 0) - separate;
        // One wait for the CPU destination at the failed opt-in precedes the
        // ordinary per-input waits. Scalar GPU work is untouched by this probe.
        verify_counts(f, scalar, unsigned(selected) + separate, tensors, 2 * scalar + unsigned(attempted) + separate);
    };
    check_frame();
    ggml_backend_sched_synchronize(f.schedule.get());
    BICORE_CHECK(f.frame(88) == GGML_STATUS_SUCCESS);
    check_frame();
    BICORE_CHECK(f.cpu_calls == 2 && f.resumed_gpu == 1);
    ggml_backend_sched_synchronize(f.schedule.get());
    BICORE_CHECK(f.gpu.context->global_ctx->queue.Get()->pending.empty());
    BICORE_CHECK(f.other_gpu.context->global_ctx->queue.Get()->pending.empty());
    BICORE_CHECK(f.lookups == unsigned(attempted));
}

static void prefetch_preserved() {
    Fixture f(Weight::gpu, Offer::accepts, 16, true);
    BICORE_CHECK(f.frame(41) == GGML_STATUS_SUCCESS);
    BICORE_CHECK(f.cpu_calls == 1 && f.resumed_gpu == 1 && f.attempts.size() == 1);
    BICORE_CHECK(f.attempts[0] == (std::vector<const ggml_tensor *>{f.act, f.route}));
    BICORE_CHECK(f.at_cpu.maps == profile_reads + 2 && f.at_cpu.copies == profile_reads + 3);
    // One recorded source event for the prefetched input. The remaining
    // inputs share a map and do not need an explicit source wait.
    BICORE_CHECK(f.at_cpu.queue_waits == 1 && f.at_cpu.host_syncs == 1);
    ggml_backend_sched_synchronize(f.schedule.get());
}

static void single_input(Offer offer) {
    Fixture f(Weight::host, offer, 16, false, true);
    const bool selected = offer == Offer::accepts;
    const bool attempted = offer != Offer::absent;
    auto check_frame = [&] {
        BICORE_CHECK(f.attempts.size() == unsigned(attempted));
        if (attempted) {
            BICORE_CHECK(f.attempts[0] == (std::vector<const ggml_tensor *>{f.act}));
        }
        const unsigned scalar = !selected;
        verify_counts(f, scalar, unsigned(selected), 1, 2 * scalar + unsigned(attempted));
    };
    BICORE_CHECK(f.frame(17, true) == GGML_STATUS_ABORTED && f.resumed_gpu == 0);
    check_frame();
    ggml_backend_sched_synchronize(f.schedule.get());
    BICORE_CHECK(f.frame(88) == GGML_STATUS_SUCCESS && f.resumed_gpu == 1);
    check_frame();
    ggml_backend_sched_synchronize(f.schedule.get());
}

static void operational_failure() {
    Fixture f(Weight::host, Offer::map_failure);
    bool failed = false;
    try {
        f.frame(27);
    } catch (const std::runtime_error & error) {
        failed = std::string(error.what()).find("Buffer map failed") != std::string::npos;
    }
    BICORE_CHECK(failed && f.attempts.size() == 1);
    BICORE_CHECK(f.cpu_calls == 0 && f.resumed_gpu == 0);
    BICORE_CHECK(commands.maps == profile_reads + 1 && commands.copies == profile_reads + 2);
    BICORE_CHECK(commands.queue_waits == 0);
    readback = {};
    // The test intercepts the backend's terminal error. No graph retry is
    // allowed after this failure, and no mapped destination remains live.
    ggml_backend_sched_synchronize(f.schedule.get());
}

static void source_queue_ownership() {
    Fixture f(Weight::other_gpu, Offer::accepts);
    auto get = reinterpret_cast<ggml_backend_try_tensor_get_split_batch_v1_t>(
        ggml_backend_webgpu_reg_get_proc_address(nullptr, GGML_BACKEND_TENSOR_GET_SPLIT_BATCH_V1));
    BICORE_CHECK(get == ggml_backend_webgpu_try_tensor_get_split_batch_v1);
    std::array<uint8_t, 24> output, initial;
    output.fill(0xcd);
    initial = output;
    const std::array<ggml_backend_tensor_get_request_v1, 2> requests{{
        {f.weight, output.data() + 4, 0, 8},
        {f.weight, output.data() + 12, 12, 8},
    }};
    Fixture::fill(f.weight_bytes, ggml_nbytes(f.weight), 99);
    ggml_backend_tensor_set(f.weight, f.weight_bytes.data(), 0, f.weight_bytes.size());
    commands = {};
    BICORE_CHECK(!get(&f.gpu.backend, requests.data(), requests.size()));
    BICORE_CHECK(output == initial && commands.maps == 0 && commands.copies == 0 && commands.submissions == 0 &&
                 commands.queue_waits == 0 && commands.buffers_created == 0);
    BICORE_CHECK(get(&f.other_gpu.backend, requests.data(), requests.size()));
    auto expected = initial;
    std::memcpy(expected.data() + 4, f.weight_bytes.data(), 8);
    std::memcpy(expected.data() + 12, f.weight_bytes.data() + 12, 8);
    BICORE_CHECK(output == expected && commands.maps == 1 && commands.unmaps == 1 && commands.copies == 2 &&
                 commands.submissions == 1 && commands.queue_waits == 0);
}

static void all() {
    single_input(Offer::accepts);
    single_input(Offer::absent);
    single_input(Offer::declines);
    single_group(Weight::host, Offer::accepts, 128);
    single_group(Weight::gpu, Offer::accepts);
    single_group(Weight::resident, Offer::accepts);
    single_group(Weight::other_gpu, Offer::accepts);
    single_group(Weight::oversized, Offer::accepts);
    single_group(Weight::host, Offer::absent);
    single_group(Weight::host, Offer::declines);
    single_group(Weight::gpu, Offer::declines);

    operational_failure();
    prefetch_preserved();
    source_queue_ownership();
}
} // namespace split_batch_cases
