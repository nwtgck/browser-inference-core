/** Two scalar updates make the order and number of saved states observable. */
export async function checkGatedDeltaSnapshots({ core }) {
  const { api } = core;
  const params = core.allocRecord('ggml_init_params');
  let ctx = 0n;
  try {
    core.setField('ggml_init_params', params, 'mem_size', 2n * 1024n * 1024n);
    core.setField('ggml_init_params', params, 'mem_buffer', 0n);
    core.setField('ggml_init_params', params, 'no_alloc', 0);
    ctx = await api.ggml_init(params);
    if (!ctx) {
      throw new Error('Cannot allocate the gated delta net graph');
    }
    const tensor = async values => {
      const t = await api.ggml_new_tensor_4d(ctx, core.constant('GGML_TYPE_F32'), 1n, 1n, BigInt(values.length), 1n);
      const data = new Float32Array(values);
      core.bytes(await api.ggml_get_data(t), data.byteLength).set(new Uint8Array(data.buffer));
      return t;
    };
    // Unit keys and beta replace the scalar state with each value. Unit
    // queries read that state directly. The log decay is zero.
    const q = await tensor([1, 1]);
    const k = await tensor([1, 1]);
    const v = await tensor([2, 5]);
    const g = await tensor([0, 0]);
    const beta = await tensor([1, 1]);
    const initial = await tensor([0]);
    const snapshots = await api.ggml_gated_delta_net(ctx, q, k, v, g, beta, initial, 2n);
    const latest = await api.ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, initial, 0n, 0n, 0n, 0n, 0);
    const graph = await api.ggml_new_graph(ctx);
    await api.ggml_build_forward_expand(graph, snapshots);
    await api.ggml_build_forward_expand(graph, latest);
    const status = await api.ggml_graph_compute_with_ctx(ctx, graph, 1);
    if (status !== core.constant('GGML_STATUS_SUCCESS')) {
      throw new Error(`Gated delta net graph failed with status ${status}`);
    }
    for (const [output, expected] of [[snapshots, [2, 5, 5, 2]], [latest, [2, 5, 5]]]) {
      const data = core.copyBytes(await api.ggml_get_data(output), await api.ggml_nbytes(output));
      const actual = new Float32Array(data.buffer);
      if (actual.length !== expected.length || expected.some((value, index) => actual[index] !== value)) {
        throw new Error(`Unexpected gated delta net output: ${actual.join(', ')}`);
      }
    }
  } finally {
    core.free(params);
    if (ctx) {
      await api.ggml_free(ctx);
    }
  }
}
