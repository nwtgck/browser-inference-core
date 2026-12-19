#pragma once

namespace transfer_cases {
static Scheduler scheduler(Backend & gpu, Backend & cpu, bool parallel = false) {
    ggml_backend_t backends[]{&gpu.backend, &cpu.backend};
    ggml_backend_buffer_type_t types[]{&gpu.type, &cpu.type};
    return Scheduler(ggml_backend_sched_new(backends, types, 2, 64, parallel, false), ggml_backend_sched_free);
}

static void discovery() {
    BICORE_CHECK(ggml_backend_webgpu_reg_get_proc_address(nullptr, GGML_BACKEND_HOST_INPUT_SNAPSHOT_V1) ==
                 reinterpret_cast<void *>(ggml_backend_webgpu_copy_host_input_snapshot_v1));
    BICORE_CHECK(ggml_backend_webgpu_reg_get_proc_address(nullptr, GGML_BACKEND_TENSOR_GET_SPLIT_BATCH_V1) ==
                 reinterpret_cast<void *>(ggml_backend_webgpu_try_tensor_get_split_batch_v1));
    BICORE_CHECK(ggml_backend_webgpu_reg_get_proc_address(nullptr, GGML_BACKEND_CAN_DEFER_SPLIT_READBACK_V1) ==
                 reinterpret_cast<void *>(ggml_backend_webgpu_can_defer_split_readback_v1));
    BICORE_CHECK(ggml_backend_webgpu_reg_get_proc_address(nullptr, nullptr) == nullptr);
    BICORE_CHECK(ggml_backend_webgpu_reg_get_proc_address(nullptr, "ggml_backend_copy_host_input_snapshot_v2") ==
                 nullptr);
    for (const bool offer : {false, true}) {
        Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
        gpu.offer_snapshot = offer;
        auto sched = scheduler(gpu, cpu);
        BICORE_CHECK(sched && gpu.lookups == 2 + unsigned(offer) && cpu.lookups == 2);
        std::vector<std::string> expected{GGML_BACKEND_HOST_INPUT_SNAPSHOT_V1, GGML_BACKEND_TENSOR_GET_SPLIT_BATCH_V1};
        if (offer) {
            expected.emplace_back(GGML_BACKEND_CAN_DEFER_SPLIT_READBACK_V1);
        }
        BICORE_CHECK(gpu.lookup_names == expected);
        BICORE_CHECK((sched->host_input_snapshot[0] != nullptr) == offer && sched->host_input_snapshot[1] == nullptr);
        const auto cached = sched->host_input_snapshot[0];
        gpu.offer_snapshot = !offer;
        BICORE_CHECK(sched->host_input_snapshot[0] == cached);
    }
    {
        Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
        auto sched = scheduler(gpu, cpu, true);
        BICORE_CHECK(sched && ggml_backend_sched_get_n_copies(sched.get()) == GGML_SCHED_MAX_COPIES);
        BICORE_CHECK(gpu.lookups == 0 && cpu.lookups == 0);
        BICORE_CHECK(!sched->host_input_snapshot[0] && !sched->host_input_snapshot[1]);
        for (int copy = 0; copy < GGML_SCHED_MAX_COPIES; ++copy)
            BICORE_CHECK(sched->events[0][copy] != nullptr && sched->events[1][copy] == nullptr);
    }
    for (const bool no_registry : {false, true}) {
        Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
        if (no_registry)
            gpu.device.reg = nullptr;
        else
            gpu.registry.iface.get_proc_address = nullptr;
        auto sched = scheduler(gpu, cpu);
        BICORE_CHECK(sched && gpu.lookups == 0 && sched->host_input_snapshot[0] == nullptr);
    }
}

static void public_graph(bool offered, bool user_input, bool first_required = true, bool second_required = true) {
    Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
    gpu.offer_snapshot = offered;
    const auto memory = Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * left = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    auto * right = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    auto * output = ggml_add(memory.get(), left, right);
    if (user_input) {
        ggml_set_input(left);
        ggml_set_input(right);
    }
    auto * graph = ggml_new_graph_custom(memory.get(), 64, false);
    ggml_build_forward_expand(graph, output);
    auto input = Buffer(ggml_backend_buft_alloc_buffer(&cpu.type, 512), ggml_backend_buffer_free);
    BICORE_CHECK(input);
    auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(input.get()));
    BICORE_CHECK(ggml_backend_tensor_alloc(input.get(), left, base) == GGML_STATUS_SUCCESS);
    BICORE_CHECK(ggml_backend_tensor_alloc(input.get(), right, base + 256) == GGML_STATUS_SUCCESS);
    auto sched = scheduler(gpu, cpu);
    BICORE_CHECK(sched);
    ggml_backend_sched_set_tensor_backend(sched.get(), left, &cpu.backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), right, &cpu.backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), output, &gpu.backend);
    BICORE_CHECK(ggml_backend_sched_alloc_graph(sched.get(), graph));
    BICORE_CHECK(ggml_backend_sched_get_n_splits(sched.get()) == 1);
    // The allocated real scheduler also permits a focused guard test for an
    // already-resident input. No constructor/hash/copy body is substituted.
    sched->hv_tensor_requires_copy[hash_id(left)] = first_required;
    sched->hv_tensor_requires_copy[hash_id(right)] = second_required;
    std::array<uint8_t, 16> resident;
    resident.fill(9);
    ggml_backend_tensor_set(tensor_copy(left, 0, 0), resident.data(), 0, resident.size());
    resident.fill(10);
    ggml_backend_tensor_set(tensor_copy(right, 0, 0), resident.data(), 0, resident.size());
    ggml_backend_synchronize(&gpu.backend);
    std::array<std::array<uint8_t, 2>, 3> observed{};
    size_t observed_count = 0;
    gpu.before_graph = [&](ggml_cgraph * current) {
        BICORE_CHECK(current->n_nodes == 1 && current->nodes[0]->op == GGML_OP_ADD);
        const auto * node = current->nodes[0];
        BICORE_CHECK(node->src[0]->buffer->iface.get_base == ggml_backend_webgpu_buffer_get_base &&
                     node->src[1]->buffer->iface.get_base == ggml_backend_webgpu_buffer_get_base);
        const auto first = ggml_webgpu_tensor_buf(node->src[0]), second = ggml_webgpu_tensor_buf(node->src[1]);
        const auto first_offset = ggml_webgpu_tensor_offset(node->src[0]),
                   second_offset = ggml_webgpu_tensor_offset(node->src[1]);
        gpu.context->global_ctx->queue.Get()->pending.push_back([&, first, second, first_offset, second_offset] {
            BICORE_CHECK(observed_count < observed.size());
            observed[observed_count++] = {first.Get()->bytes.at(first_offset), second.Get()->bytes.at(second_offset)};
        });
    };
    commands = {};
    readback = {};
    const auto cpu_syncs = cpu.synchronizations;
    size_t first_pending = 0;
    const std::array<uint8_t, 3> seeds{17, 42, 79};
    // The constructor caches both presence and absence for backend lifetime.
    gpu.offer_snapshot = !offered;
    for (const auto seed : seeds) {
        const auto produce = [&, seed] {
            std::memset(left->data, seed, ggml_nbytes(left));
            std::memset(right->data, seed + 1, ggml_nbytes(right));
        };
        if (user_input)
            produce();
        else {
            std::memset(left->data, 0xcc, ggml_nbytes(left));
            std::memset(right->data, 0xcc, ggml_nbytes(right));
            cpu.complete = produce;
        }
        BICORE_CHECK(ggml_backend_sched_graph_compute_async(sched.get(), graph) == GGML_STATUS_SUCCESS);
        std::memset(left->data, 0xee, ggml_nbytes(left));
        std::memset(right->data, 0xee, ggml_nbytes(right));
        const auto pending = gpu.context->global_ctx->queue.Get()->pending.size();
        if (!first_pending)
            first_pending = pending;
        if (first_required || second_required)
            BICORE_CHECK(pending <= first_pending);
    }
    const bool snapshot = offered && first_required && second_required;
    BICORE_CHECK(gpu.snapshots == (snapshot ? seeds.size() : 0));
    BICORE_CHECK(gpu.lookups == 2 + unsigned(offered) && cpu.lookups == 2);
    const auto transfers = unsigned(first_required) + unsigned(second_required);
    BICORE_CHECK(commands.queue_waits == seeds.size() * (transfers - unsigned(snapshot)));
    BICORE_CHECK(cpu.synchronizations - cpu_syncs == seeds.size() * (user_input ? unsigned(snapshot) : transfers));
    size_t input_writes = 0;
    for (const auto & write : commands.writes)
        input_writes += write.buffer != gpu.context->param_arena.buffer.Get();
    BICORE_CHECK(input_writes == seeds.size() * transfers);
    // External caller storage is no longer needed once each copy returned.
    cpu.complete = {};
    input.reset();
    ggml_backend_sched_synchronize(sched.get());
    BICORE_CHECK(observed_count == seeds.size());
    for (size_t index = 0; index < seeds.size(); ++index)
        BICORE_CHECK(
            (observed[index] == std::array<uint8_t, 2>{first_required ? seeds[index] : uint8_t(9),
                                                       second_required ? uint8_t(seeds[index] + 1) : uint8_t(10)}));
    BICORE_CHECK(gpu.context->global_ctx->queue.Get()->pending.empty());
}

static void first_required_input_anchor(bool active_first, bool provider_offered, bool fail_after_upload) {
    constexpr unsigned iterations = 64;
    Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
    gpu.offer_snapshot = provider_offered;
    const Memory memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * inactive_input = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    auto * first_required = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    auto * later_required = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    ggml_set_input(inactive_input);
    ggml_set_input(first_required);
    // The later input comes from a CPU producer with its own completion hook.
    auto * inactive_branch = ggml_dup(memory.get(), inactive_input);
    auto * active_branch = ggml_add(memory.get(), first_required, later_required);
    auto * graph = ggml_new_graph_custom(memory.get(), 64, false);
    ggml_tensor * branches[]{inactive_branch, active_branch};
    ggml_build_forward_select(graph, branches, 2, 1);
    if (active_first) {
        ggml_build_forward_expand(graph, inactive_branch);
    }

    auto input = Buffer(ggml_backend_buft_alloc_buffer(&cpu.type, 768), ggml_backend_buffer_free);
    BICORE_CHECK(input);
    auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(input.get()));
    auto sched = scheduler(gpu, cpu);
    const std::array<ggml_tensor *, 3> sources{inactive_input, first_required, later_required};
    for (size_t i = 0; i < sources.size(); ++i) {
        BICORE_CHECK(ggml_backend_tensor_alloc(input.get(), sources[i], base + 256 * i) == GGML_STATUS_SUCCESS);
        ggml_backend_sched_set_tensor_backend(sched.get(), sources[i], &cpu.backend);
    }
    for (auto * node : branches) {
        ggml_backend_sched_set_tensor_backend(sched.get(), node, &gpu.backend);
    }
    BICORE_CHECK(ggml_backend_sched_alloc_graph(sched.get(), graph));
    BICORE_CHECK(sched->n_splits == 1 && sched->n_copies == 1);
    auto & split = sched->splits[0];
    BICORE_CHECK(split.backend_id == 0 && split.n_inputs == 3 && split.graph.n_nodes == 2);
    for (int i = 0; i < split.n_inputs; ++i) {
        BICORE_CHECK(split.inputs[i].tensor == sources[i]);
        BICORE_CHECK(ggml_backend_sched_split_input_requires_copy(sched.get(), &split.inputs[i]) ==
                     (i != 0 || active_first));
    }

    const std::array<size_t, 3> offsets{
        ggml_webgpu_tensor_offset(tensor_copy(inactive_input, 0, 0)),
        ggml_webgpu_tensor_offset(tensor_copy(first_required, 0, 0)),
        ggml_webgpu_tensor_offset(tensor_copy(later_required, 0, 0)),
    };
    auto * gpu_queue = gpu.context->global_ctx->queue.Get();
    drain_queue(gpu_queue);
    commands = {};
    readback = {};
    unsigned gpu_reads = 0;
    bool fail_this_graph = fail_after_upload;
    unsigned current_seed = 0;
    gpu.before_graph = [&](ggml_cgraph * current) {
        BICORE_CHECK(current->nodes[0] == inactive_branch && current->nodes[1] == active_branch);
        if (fail_this_graph) {
            fail_this_graph = false;
            throw std::runtime_error("fail after host copy phase");
        }
        const auto first = ggml_webgpu_tensor_buf(tensor_copy(first_required, 0, 0));
        const auto later = ggml_webgpu_tensor_buf(tensor_copy(later_required, 0, 0));
        gpu_queue->pending.push_back([&, first, later, seed = current_seed] {
            BICORE_CHECK(first.Get()->bytes.at(offsets[1]) == seed);
            BICORE_CHECK(later.Get()->bytes.at(offsets[2]) == seed + 64);
            ++gpu_reads;
        });
    };

    auto run = [&](unsigned seed) {
        current_seed = seed;
        std::memset(inactive_input->data, 254, ggml_nbytes(inactive_input));
        std::memset(first_required->data, seed, ggml_nbytes(first_required));
        std::memset(later_required->data, 252, ggml_nbytes(later_required));
        cpu.complete = [&, seed] { std::memset(later_required->data, seed + 64, ggml_nbytes(later_required)); };
        BICORE_CHECK(ggml_backend_sched_graph_compute_async(sched.get(), graph) == GGML_STATUS_SUCCESS);
    };

    if (fail_after_upload) {
        try {
            run(100);
            BICORE_CHECK(false);
        } catch (const std::runtime_error & error) {
            BICORE_CHECK(std::string(error.what()) == "fail after host copy phase");
        }
    }

    size_t peak_pending = 0;
    for (unsigned i = 0; i < iterations; ++i) {
        run(i + 1);
        cpu.complete = {};
        std::memset(base, 255, 768); // Caller consumes or overwrites all input storage after return.
        peak_pending = std::max(peak_pending, gpu_queue->pending.size());
#ifdef GGML_WEBGPU_GPU_PROFILE
        // Timestamp readback already completes the current graph in this profile.
        BICORE_CHECK(gpu_reads == i + 1);
#else
        BICORE_CHECK(gpu_reads == i);
#endif
    }

    const size_t completed_input_phases = iterations + unsigned(fail_after_upload);
    const size_t active_copies = 2 + unsigned(active_first);
    const size_t snapshots_per_input_phase = provider_offered ? active_copies - 1 : 0;
    BICORE_CHECK(gpu.snapshots == completed_input_phases * snapshots_per_input_phase);
    BICORE_CHECK(commands.queue_waits == completed_input_phases * (active_copies - snapshots_per_input_phase));
    size_t uploads = 0;
    for (const auto & write : commands.writes) {
        if (write.buffer != gpu.context->param_arena.buffer.Get()) {
            BICORE_CHECK(write.bytes.size() == 16);
            ++uploads;
        }
    }
    BICORE_CHECK(uploads == completed_input_phases * active_copies);
    BICORE_CHECK(commands.dispatches.size() == iterations * (1 + unsigned(active_first)));
    BICORE_CHECK(peak_pending <= 6);
    input.reset();
    ggml_backend_sched_synchronize(sched.get());
    BICORE_CHECK(gpu_reads == iterations && gpu_queue->pending.empty());
}

enum class EmptyViewCase { anchored, leading, only, async_cpu, foreign_source, foreign_destination, nonempty };

struct EmptyViewTrace {
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> writes;
    std::vector<char> order;
    unsigned submissions, maps;
    bool operator==(const EmptyViewTrace &) const = default;
};

static EmptyViewTrace empty_cpu_view(EmptyViewCase shape, bool offered, unsigned waits_per_input_phase) {
    constexpr unsigned iterations = 64;
    const bool regular = shape != EmptyViewCase::only;
    const bool leading = shape == EmptyViewCase::leading;
    const bool nonempty = shape == EmptyViewCase::nonempty;
    const bool retry = shape == EmptyViewCase::anchored;
    Backend gpu(BackendKind::webgpu), cpu(BackendKind::host), foreign(BackendKind::webgpu);
    Backend & producer = shape == EmptyViewCase::foreign_source ? foreign : cpu;
    if (shape != EmptyViewCase::async_cpu) {
        cpu.backend.iface.synchronize = nullptr;
    }
    gpu.offer_snapshot = offered;

    const Memory memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * input = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 16);
    auto * table = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 16, 4);
    auto * parent = ggml_new_tensor_1d(memory.get(), GGML_TYPE_I32, 4);
    auto * index = ggml_view_1d(memory.get(), parent, nonempty ? 1 : 0, sizeof(int32_t));
    // Even when the view is the only copied input, exercise a real allocation
    // and a submission by scaling an already resident tensor.
    auto * scale = ggml_scale(memory.get(), regular ? input : table, 2);
    auto * rows = ggml_get_rows(memory.get(), table, index);
    BICORE_CHECK(ggml_is_empty(index) == !nonempty && ggml_is_empty(rows) == !nonempty);
    ggml_set_input(input);
    auto * graph = ggml_new_graph_custom(memory.get(), 64, false);
    ggml_build_forward_expand(graph, leading ? rows : scale);
    ggml_build_forward_expand(graph, leading ? scale : rows);

    const auto allocate = [](Backend & backend, ggml_tensor * tensor) {
        auto buffer = Buffer(ggml_backend_buft_alloc_buffer(&backend.type, 256), ggml_backend_buffer_free);
        BICORE_CHECK(buffer &&
                     ggml_backend_tensor_alloc(buffer.get(), tensor, ggml_backend_buffer_get_base(buffer.get())) ==
                         GGML_STATUS_SUCCESS);
        return buffer;
    };
    const auto input_buffer = allocate(cpu, input);
    const auto table_buffer = allocate(gpu, table);
    const auto parent_buffer = allocate(producer, parent);
    BICORE_CHECK(ggml_backend_view_init(index) == GGML_STATUS_SUCCESS);
    const auto foreign_buffer =
        shape == EmptyViewCase::foreign_destination
            ? Buffer(ggml_backend_buft_alloc_buffer(&foreign.type, 256), ggml_backend_buffer_free)
            : Buffer(nullptr, ggml_backend_buffer_free);
    auto sched = scheduler(gpu, cpu);
    if (&producer == &foreign) {
        ggml_backend_t backends[]{&gpu.backend, &foreign.backend, &cpu.backend};
        ggml_backend_buffer_type_t types[]{&gpu.type, &foreign.type, &cpu.type};
        sched.reset(ggml_backend_sched_new(backends, types, 3, 64, false, false));
    }
    for (auto * tensor : {table, scale, rows}) {
        ggml_backend_sched_set_tensor_backend(sched.get(), tensor, &gpu.backend);
    }
    for (auto * tensor : {parent, index}) {
        ggml_backend_sched_set_tensor_backend(sched.get(), tensor, &producer.backend);
    }
    ggml_backend_sched_set_tensor_backend(sched.get(), input, &cpu.backend);
    BICORE_CHECK(ggml_backend_sched_alloc_graph(sched.get(), graph));
    BICORE_CHECK(sched->n_splits == 1 && sched->n_copies == 1);
    const auto & split = sched->splits[0];
    BICORE_CHECK(split.backend_id == 0 && split.n_inputs == 1 + unsigned(regular));
    BICORE_CHECK(split.inputs[0].tensor == (leading || !regular ? index : input));
    BICORE_CHECK(!regular || split.inputs[1].tensor == (leading ? input : index));
    BICORE_CHECK(sched->hv_tensor_requires_copy[hash_id(index)]);
    if (foreign_buffer) {
        // Preserve a real WebGPU buffer interface while changing its queue ownership.
        // The empty GET_ROWS never encodes a binding for this allocation.
        auto * copy = tensor_copy(index, 0, 0);
        copy->buffer = foreign_buffer.get();
        copy->data = ggml_backend_buffer_get_base(foreign_buffer.get());
    }
    if (!nonempty) {
        BICORE_CHECK(
            !ggml_backend_webgpu_cpy_tensor_async(&producer.backend, &gpu.backend, index, tensor_copy(index, 0, 0)));
    }

    unsigned observed = 0;
    unsigned seed = 0;
    auto * queue = gpu.context->global_ctx->queue.Get();
    gpu.before_graph = [&](ggml_cgraph * current) {
        if (retry && seed == 0) {
            throw std::runtime_error("fail after empty view copy phase");
        }
        BICORE_CHECK(current->n_nodes == 3); // view, get_rows, scale
        if (regular) {
            const auto buffer = ggml_webgpu_tensor_buf(scale->src[0]);
            const auto offset = ggml_webgpu_tensor_offset(scale->src[0]);
            queue->pending.push_back([&, buffer, offset, expected = seed] {
                BICORE_CHECK(std::all_of(buffer.Get()->bytes.begin() + offset,
                                         buffer.Get()->bytes.begin() + offset + ggml_nbytes(input),
                                         [=](uint8_t byte) { return byte == expected; }));
                ++observed;
            });
        }
    };
    commands = {};
    readback = {};
    const auto cpu_syncs = cpu.synchronizations;
    if (retry) {
        std::memset(input->data, 0, ggml_nbytes(input));
        try {
            ggml_backend_sched_graph_compute_async(sched.get(), graph);
            BICORE_CHECK(false);
        } catch (const std::runtime_error & error) {
            BICORE_CHECK(std::string(error.what()) == "fail after empty view copy phase");
        }
    }
    for (seed = 1; seed <= iterations; ++seed) {
        std::memset(input->data, seed, ggml_nbytes(input));
        if (&producer == &cpu) {
            std::memset(parent->data, nonempty ? 0 : seed, ggml_nbytes(parent));
        }
        BICORE_CHECK(ggml_backend_sched_graph_compute_async(sched.get(), graph) == GGML_STATUS_SUCCESS);
        std::memset(input->data, 255, ggml_nbytes(input));
        BICORE_CHECK(queue->pending.size() <= 8);
    }
    BICORE_CHECK(commands.queue_waits == (iterations + unsigned(retry)) * waits_per_input_phase);
    BICORE_CHECK(cpu.synchronizations - cpu_syncs == (shape == EmptyViewCase::async_cpu ? iterations : 0));
    BICORE_CHECK(commands.dispatches.size() == iterations * (1 + unsigned(nonempty)));
    const auto input_uploads = std::count_if(commands.writes.begin(), commands.writes.end(), [&](const auto & write) {
        return write.buffer != gpu.context->param_arena.buffer.Get();
    });
    BICORE_CHECK(input_uploads == iterations * (unsigned(regular) + unsigned(nonempty)) + unsigned(retry));
    const auto submissions = commands.submissions;
    const auto maps = commands.maps;
    ggml_backend_sched_synchronize(sched.get());
    BICORE_CHECK(queue->pending.empty() && observed == iterations * unsigned(regular));
    BICORE_CHECK(commands.submissions == submissions && commands.maps == maps);
    EmptyViewTrace trace{{}, commands.order, submissions, maps};
    for (const auto & write : commands.writes) {
        trace.writes.emplace_back(write.offset, write.bytes);
    }
    return trace;
}

static void empty_cpu_view_after_wait() {
    // With one ordinary input before the view, removing the capability takes
    // precisely the legacy route. Compare its traffic to the new acknowledgement.
    const auto baseline = empty_cpu_view(EmptyViewCase::anchored, false, 3);
    BICORE_CHECK(baseline == empty_cpu_view(EmptyViewCase::anchored, true, 1));
    empty_cpu_view(EmptyViewCase::leading, true, 2);
    empty_cpu_view(EmptyViewCase::only, true, 2);
    empty_cpu_view(EmptyViewCase::async_cpu, true, 3);
    empty_cpu_view(EmptyViewCase::foreign_source, true, 4);
    empty_cpu_view(EmptyViewCase::foreign_destination, true, 3);
    empty_cpu_view(EmptyViewCase::nonempty, true, 1);
}

static void event_prefix() {
    Backend gpu(BackendKind::webgpu);
    auto * queue = gpu.context->global_ctx->queue.Get();
    unsigned progress = 0;
    queue->pending.push_back([&] { progress = 1; });
    const auto event = std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)>(
        ggml_backend_event_new(&gpu.device), ggml_backend_event_free);
    BICORE_CHECK(event);
    ggml_backend_event_record(event.get(), &gpu.backend);
    queue->pending.push_back([&] { progress = 2; });
    ggml_backend_event_synchronize(event.get());
    BICORE_CHECK(progress == 1 && queue->pending.size() == 1);
    const auto completed_waits = waits;
    ggml_backend_event_synchronize(event.get());
    BICORE_CHECK(waits == completed_waits && progress == 1);
    drain_queue(queue);
    BICORE_CHECK(progress == 2);
    // An already-completed prefix must not execute later work either.
    ggml_backend_event_record(event.get(), &gpu.backend);
    queue->pending.push_back([&] { progress = 3; });
    ggml_backend_event_synchronize(event.get());
    BICORE_CHECK(progress == 2 && queue->pending.size() == 1);
    drain_queue(queue);
    BICORE_CHECK(progress == 3);
}

// A host weight has a distinct copy and a distinct copy requirement in each split.
// It can anchor the following host snapshot only in a split that will upload it.
static void repeated_host_weight(bool both_active) {
    Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
    const Memory memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * weight = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    auto weights = Buffer(ggml_backend_buft_alloc_buffer(&cpu.type, 256), ggml_backend_buffer_free);
    BICORE_CHECK(weights);
    ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    BICORE_CHECK(ggml_backend_tensor_alloc(weights.get(), weight, ggml_backend_buffer_get_base(weights.get())) ==
                 GGML_STATUS_SUCCESS);
    auto sched = scheduler(gpu, cpu);
    ggml_backend_sched_set_tensor_backend(sched.get(), weight, &cpu.backend);
    ggml_tensor * branches[2];
    for (auto & node : branches) {
        auto * input = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
        ggml_set_input(input);
        node = ggml_add(memory.get(), weight, input);
        ggml_backend_sched_set_tensor_backend(sched.get(), input, &cpu.backend);
        ggml_backend_sched_set_tensor_backend(sched.get(), node, &gpu.backend);
    }
    auto * graph = ggml_new_graph_custom(memory.get(), 64, false);
    ggml_build_forward_select(graph, branches, 2, 1);
    if (both_active) {
        ggml_build_forward_expand(graph, branches[0]);
    }
    BICORE_CHECK(ggml_backend_sched_alloc_graph(sched.get(), graph));
    BICORE_CHECK(sched->n_splits == 2 && branches[0]->src[0] != branches[1]->src[0]);
    std::vector<ggml_tensor *> copies;
    ggml_backend_sched_set_copy_callback(
        sched.get(),
        [](ggml_backend_t, const ggml_tensor * source, ggml_tensor * destination, ggml_cgraph * split, void * user) {
            BICORE_CHECK(split->n_nodes == 1 && split->nodes[0]->src[0] == destination);
            static_cast<std::vector<ggml_tensor *> *>(user)->push_back(destination);
            ggml_backend_tensor_set(destination, source->data, 0, ggml_nbytes(source));
            return true;
        },
        &copies);
    BICORE_CHECK(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    BICORE_CHECK(copies.size() == 1 + unsigned(both_active) && copies.back() == branches[1]->src[0]);
    BICORE_CHECK(gpu.snapshots == copies.size());
}

static void prefetch_order() {
    Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
    const auto memory = Memory(ggml_init({1024 * 1024, nullptr, true}), ggml_free);
    BICORE_CHECK(memory);
    auto * weight = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    auto * normal = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    auto * earlier = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
    auto * device_output = ggml_add(memory.get(), weight, normal);
    auto * host_output = ggml_scale(memory.get(), earlier, 2);
    auto * graph = ggml_new_graph_custom(memory.get(), 64, false);
    ggml_build_forward_expand(graph, device_output);
    ggml_build_forward_expand(graph, host_output);
    auto weights = Buffer(ggml_backend_buft_alloc_buffer(&cpu.type, 256), ggml_backend_buffer_free);
    auto previous = Buffer(ggml_backend_buft_alloc_buffer(&gpu.type, 256), ggml_backend_buffer_free);
    BICORE_CHECK(weights && previous);
    ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(previous.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    BICORE_CHECK(ggml_backend_tensor_alloc(weights.get(), weight, ggml_backend_buffer_get_base(weights.get())) ==
                 GGML_STATUS_SUCCESS);
    BICORE_CHECK(ggml_backend_tensor_alloc(previous.get(), earlier, ggml_backend_buffer_get_base(previous.get())) ==
                 GGML_STATUS_SUCCESS);
    std::array<uint8_t, 16> previous_bytes;
    previous_bytes.fill(42);
    ggml_backend_tensor_set(earlier, previous_bytes.data(), 0, previous_bytes.size());
    ggml_backend_synchronize(&gpu.backend);
    auto sched = scheduler(gpu, cpu);
    for (auto * tensor : {weight, normal, host_output})
        ggml_backend_sched_set_tensor_backend(sched.get(), tensor, &cpu.backend);
    for (auto * tensor : {earlier, device_output})
        ggml_backend_sched_set_tensor_backend(sched.get(), tensor, &gpu.backend);
    BICORE_CHECK(ggml_backend_sched_alloc_graph(sched.get(), graph));
    BICORE_CHECK(sched->n_splits == 2 && sched->splits[0].inputs[0].tensor == weight);
    auto * prefetched = tensor_copy(earlier, 1, 0);
    // Force the legal host-memory reuse hazard independently of allocator
    // placement choices, using the real allocated tensor and buffer types.
    prefetched->data = normal->data;
    prefetched->buffer = normal->buffer;
    std::memset(normal->data, 17, ggml_nbytes(normal));
    std::memset(weight->data, 24, ggml_nbytes(weight));
    std::vector<std::string> trace;
    std::pair callback_state{&trace, normal};
    unsigned attempt = 0;
    ggml_backend_sched_set_copy_callback(
        sched.get(),
        [](ggml_backend_t, const ggml_tensor * source, ggml_tensor * destination, ggml_cgraph *, void * data) {
            auto & state = *static_cast<std::pair<std::vector<std::string> *, ggml_tensor *> *>(data);
            BICORE_CHECK(*static_cast<uint8_t *>(state.second->data) == 42);
            state.first->push_back("weight-callback");
            ggml_backend_tensor_set(destination, source->data, 0, ggml_nbytes(source));
            return true;
        },
        &callback_state);
    gpu.before_graph = [&](ggml_cgraph *) {
        BICORE_CHECK(trace == std::vector<std::string>{"weight-callback"});
        BICORE_CHECK(sched->n_prefetched == 1 && gpu.snapshots == attempt + 1);
        const auto copied_normal = tensor_copy(normal, 0, 0);
        BICORE_CHECK(ggml_webgpu_tensor_buf(copied_normal).Get()->bytes.at(ggml_webgpu_tensor_offset(copied_normal)) ==
                     17);
        trace.push_back("gpu-encode");
        gpu.context->global_ctx->queue.Get()->pending.push_back([&] { trace.push_back("later-gpu-work"); });
    };
    cpu.host_compute = [&](ggml_cgraph * current) {
        BICORE_CHECK(current->n_nodes == 1 && current->nodes[0]->src[0]->data == normal->data);
        BICORE_CHECK(*static_cast<uint8_t *>(normal->data) == 42);
#ifdef GGML_WEBGPU_GPU_PROFILE
        BICORE_CHECK((trace == std::vector<std::string>{"weight-callback", "gpu-encode", "later-gpu-work"}));
#else
        BICORE_CHECK((trace == std::vector<std::string>{"weight-callback", "gpu-encode"}));
#endif
        trace.push_back("cpu-compute");
        return attempt == 0 ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS;
    };
    for (; attempt < 2; ++attempt) {
        commands = {};
        readback = {};
        trace.clear();
        std::memset(normal->data, 17, ggml_nbytes(normal));
        BICORE_CHECK(ggml_backend_sched_graph_compute_async(sched.get(), graph) ==
                     (attempt == 0 ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS));
        BICORE_CHECK(gpu.snapshots == attempt + 1 && sched->n_prefetched == 0);
        // The caller completes already-submitted work after an external
        // backend cancellation, then reuses the actual allocated scheduler.
        ggml_backend_sched_synchronize(sched.get());
        BICORE_CHECK(std::count(trace.begin(), trace.end(), "later-gpu-work") == 1 &&
                     gpu.context->global_ctx->queue.Get()->pending.empty());
    }
}

static void empty_q2_output() {
    Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
    auto & limits = gpu.context->global_ctx->capabilities.limits;
    limits.maxStorageBufferBindingSize = uint64_t{1} << 27;
    limits.maxBufferSize = uint64_t{1} << 29;
    const auto memory = Memory(ggml_init({65536, nullptr, true}), ggml_free);
    auto * weight = ggml_new_tensor_2d(memory.get(), GGML_TYPE_Q2_0, 5120, 248320);
    auto raw = wgpu::Buffer::Acquire(new WGPUBufferImpl);
    raw.Get()->logical_size = ggml_nbytes(weight);
    const auto storage = Buffer(ggml_backend_buffer_init(&gpu.type, ggml_backend_webgpu_buffer_interface,
                                                         new ggml_backend_webgpu_buffer_context(
                                                             raw, "resident weight", gpu.context->global_ctx),
                                                         ggml_nbytes(weight)),
                                ggml_backend_buffer_free);
    BICORE_CHECK(ggml_backend_tensor_alloc(storage.get(), weight, ggml_backend_buffer_get_base(storage.get())) ==
                 GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(storage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto sched = scheduler(gpu, cpu);
    // The model reserves a nonempty compute arena before the first microbatch.
    // An isolated all-empty graph otherwise gets an unrelated dummy buffer.
    auto * reserve_input = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, weight->ne[0], 1);
    auto * reserve = ggml_new_graph_custom(memory.get(), 16, false);
    ggml_build_forward_expand(reserve, ggml_mul_mat(memory.get(), weight, reserve_input));
    BICORE_CHECK(ggml_backend_sched_reserve(sched.get(), reserve));
    for (const int columns : {0, 1}) {
        ggml_backend_sched_reset(sched.get());
        auto * input = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, weight->ne[0], columns);
        auto * logits = ggml_mul_mat(memory.get(), weight, input);
        auto * graph = ggml_new_graph_custom(memory.get(), 16, false);
        ggml_build_forward_expand(graph, logits);
        BICORE_CHECK(ggml_backend_sched_alloc_graph(sched.get(), graph));
        BICORE_CHECK(ggml_backend_sched_get_tensor_backend(sched.get(), logits) == &gpu.backend);
        BICORE_CHECK(sched->n_splits == 1 && sched->splits[0].n_inputs == 0);
        commands = {};
        BICORE_CHECK(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        BICORE_CHECK(logits->src[0] == weight && commands.dispatches.size() == (columns == 0 ? 0u : 3u));
    }
}

static void qwen4_t1_request() {
    Backend gpu(BackendKind::webgpu), cpu(BackendKind::host);
    gpu.registry.iface.get_name = [](ggml_backend_reg_t) { return "WebGPU"; };
    const auto memory = Memory(ggml_init({128 * 1024, nullptr, true}), ggml_free);
    auto sched = scheduler(gpu, cpu);
    BICORE_CHECK(memory && sched);

    ggml_tensor * host_output = nullptr;
    ggml_tensor * host_middle = nullptr;
    ggml_tensor * gpu_first = nullptr;
    auto allocate = [&](bool fragmented = false) {
        auto * input = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4);
        host_output = ggml_dup(memory.get(), input);
        gpu_first = ggml_add(memory.get(), host_output, host_output);
        host_middle = fragmented ? ggml_dup(memory.get(), gpu_first) : nullptr;
        auto * gpu_input = fragmented ? host_middle : gpu_first;
        auto * result = ggml_add(memory.get(), gpu_input, gpu_input);
        ggml_set_output(result);
        auto * graph = ggml_new_graph_custom(memory.get(), 32, false);
        ggml_build_forward_expand(graph, result);
        ggml_backend_sched_set_tensor_backend(sched.get(), input, &cpu.backend);
        ggml_backend_sched_set_tensor_backend(sched.get(), host_output, &cpu.backend);
        ggml_backend_sched_set_tensor_backend(sched.get(), gpu_first, &gpu.backend);
        if (fragmented) {
            ggml_backend_sched_set_tensor_backend(sched.get(), host_middle, &cpu.backend);
        }
        ggml_backend_sched_set_tensor_backend(sched.get(), result, &gpu.backend);
        BICORE_CHECK(ggml_backend_sched_alloc_graph(sched.get(), graph));
        BICORE_CHECK(ggml_backend_sched_get_n_splits(sched.get()) == (fragmented ? 4 : 2));
        return graph;
    };
    auto * graph = allocate();
    std::vector<char> order;
    std::vector<uint64_t> gpu_generations;
    uint8_t payload = 0;
    size_t verified_copies = 0;
    cpu.host_compute = [&](ggml_cgraph * current) {
        BICORE_CHECK(current->n_nodes == 1);
        auto * output = current->nodes[0];
        BICORE_CHECK(output == host_output || output == host_middle);
        BICORE_CHECK(current->bicore_qwen4_t1_generation == 0);
        order.push_back('c');
        std::memset(output->data, payload, ggml_nbytes(output));
        return GGML_STATUS_SUCCESS;
    };
    gpu.before_graph = [&](ggml_cgraph * current) {
        order.push_back('g');
        gpu_generations.push_back(current->bicore_qwen4_t1_generation);
        if (current->nodes[0] == gpu_first || host_middle) {
            const auto * source = current->nodes[0]->src[0];
            const auto buffer = ggml_webgpu_tensor_buf(source);
            const auto offset = ggml_webgpu_tensor_offset(source);
            gpu.context->global_ctx->queue.Get()->pending.push_back([&, buffer, offset, expected = payload] {
                BICORE_CHECK(buffer.Get()->bytes.at(offset) == expected);
                ++verified_copies;
            });
        }
        if (current->bicore_qwen4_t1_generation != 0) {
            BICORE_CHECK(current->n_nodes == 2);
            const auto view = ggml_graph_view(current, 0, 1);
            BICORE_CHECK(view.bicore_qwen4_t1_generation == 0);
        }
    };
    auto execute = [&](bool requested, bool evaluation = false, ggml_status expected = GGML_STATUS_SUCCESS) {
        order.clear();
        gpu_generations.clear();
        ++payload;
        const auto previous_copies = verified_copies;
        const auto status = requested ? ggml_backend_sched_graph_compute_qwen4_t1_async(sched.get(), graph)
                                      : ggml_backend_sched_graph_compute_async(sched.get(), graph);
        BICORE_CHECK(status == expected);
        ggml_backend_sched_synchronize(sched.get());
        BICORE_CHECK(verified_copies == previous_copies + (host_middle ? 2 : 1));
        if (host_middle) {
            BICORE_CHECK((order == std::vector<char>{'c', 'g', 'c', 'g'}));
            BICORE_CHECK((gpu_generations == std::vector<uint64_t>{0, 0}));
        } else if (evaluation) {
            BICORE_CHECK((order == std::vector<char>{'c', 'g', 'g'}));
            BICORE_CHECK((gpu_generations == std::vector<uint64_t>{0, 0}));
        } else {
            BICORE_CHECK((order == std::vector<char>{'c', 'g'}));
            BICORE_CHECK(gpu_generations.size() == 1);
        }
        BICORE_CHECK(graph->bicore_qwen4_t1_generation == 0);
        return gpu_generations.front();
    };

    const auto initial = execute(true);
    BICORE_CHECK(initial != 0 && execute(true) == initial);
    BICORE_CHECK(execute(false) == 0);
    const auto after_generic = execute(true);
    BICORE_CHECK(after_generic != 0 && after_generic != initial);
    ggml_backend_sched_set_eval_callback(
        sched.get(), [](ggml_tensor *, bool, void *) { return true; }, nullptr);
    execute(true, true);
    ggml_backend_sched_set_eval_callback(sched.get(), nullptr, nullptr);
    const auto after_eval = execute(true);
    BICORE_CHECK(after_eval != 0 && after_eval != after_generic);

    // The failing backend still sees the whole tagged split once. Its status
    // returns to the caller and the next successful request gets a new tag.
    const auto compute = gpu.backend.iface.graph_compute;
    gpu.backend.iface.graph_compute = [](ggml_backend_t backend, ggml_cgraph * current) {
        Backend::owner(backend).before_graph(current);
        return GGML_STATUS_ABORTED;
    };
    BICORE_CHECK(execute(true, false, GGML_STATUS_ABORTED) == after_eval);
    gpu.backend.iface.graph_compute = compute;
    const auto after_failure = execute(true);
    BICORE_CHECK(after_failure != 0 && after_failure != after_eval);

    ggml_backend_sched_reset(sched.get());
    graph = allocate();
    const auto after_reset = execute(true);
    BICORE_CHECK(after_reset != 0 && after_reset != after_failure);

    // A child can grow the pool while the parent still has a cached split.
    // A stale T1 request must fail before it can touch any old inputs.
    {
        ggml_backend_t backends[]{&gpu.backend, &cpu.backend};
        ggml_backend_buffer_type_t types[]{&gpu.type, &cpu.type};
        const Scheduler child(ggml_backend_sched_new_child(sched.get(), backends, types, 2, 64, false, false),
                              ggml_backend_sched_free);
        auto * larger = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 4096);
        auto * reserve = ggml_new_graph_custom(memory.get(), 16, false);
        ggml_build_forward_expand(reserve, ggml_scale(memory.get(), larger, 2));
        BICORE_CHECK(ggml_backend_sched_can_reuse(sched.get()));
        BICORE_CHECK(ggml_backend_sched_reserve(child.get(), reserve));
        BICORE_CHECK(!ggml_backend_sched_can_reuse(sched.get()));
        order.clear();
        BICORE_CHECK(ggml_backend_sched_graph_compute_qwen4_t1_async(sched.get(), graph) == GGML_STATUS_FAILED);
        BICORE_CHECK(order.empty());
        ggml_backend_sched_reset(sched.get());
        graph = allocate();
        const auto after_growth = execute(true);
        BICORE_CHECK(after_growth != 0 && after_growth != after_reset);
    }

    gpu.registry.iface.get_name = [](ggml_backend_reg_t) { return "foreign-gpu"; };
    ggml_backend_sched_reset(sched.get());
    graph = allocate();
    BICORE_CHECK(execute(true) == 0);

    gpu.registry.iface.get_name = [](ggml_backend_reg_t) { return "WebGPU"; };
    ggml_backend_sched_reset(sched.get());
    graph = allocate(true);
    execute(true);
    execute(true);
}

static void all() {
    empty_cpu_view_after_wait();
    first_required_input_anchor(false, true, false);
    first_required_input_anchor(false, true, true);
    first_required_input_anchor(true, true, false);
    first_required_input_anchor(false, false, false);
    discovery();
    for (const bool offered : {false, true})
        for (const bool input : {false, true})
            public_graph(offered, input);
    public_graph(true, false, false, true);
    public_graph(true, true, false, true);
    public_graph(true, false, false, false);
    event_prefix();
    repeated_host_weight(false);
    repeated_host_weight(true);
    prefetch_order();
    empty_q2_output();
    qwen4_t1_request();
    BICORE_CHECK(futures.empty());
}
} // namespace transfer_cases
