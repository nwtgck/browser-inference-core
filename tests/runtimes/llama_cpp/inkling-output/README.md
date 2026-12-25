# Inkling output selection contract

This Linux native test uses synthesized Inkling2 and Inkling2 Loop models from
the pinned upstream fixture producer. It compares the ordinary graph with the
full-token graph selected by an evaluation callback. Both runs check returned
logits, requested final-layer features, sequence state, and continuation after
restore. A 97-token input with a microbatch size of 64 tests an output-free
microbatch before and after a microbatch with a requested logit.

The same fixture constructs depth mixes without allocating tensor data. It
checks the outer-product placement probe, fallback operand order, and query
row layout on both sides of the WebGPU shape limits, including a single
output selected from a longer batch.

The ordinary native contracts in CI run this fixture against the prepared
llama.cpp source. To run it by itself, use these commands from the repository
root with the pinned llama.cpp source available. The
preparation step enables the WebGPU graph overlays. The fixture computes the
graphs on the native CPU and uses a GNU-compatible linker.

```sh
npm run tooling:build
test_root="$PWD/build/inkling-output-native"
node build/tooling/runtimes/llama-cpp/tools/cli.js prepare \
  --target native --compile-root "$PWD" \
  --upstream "$PWD/runtimes/llama-cpp/vendor/llama.cpp" \
  --output "$test_root/source" --webgpu ON
cmake -S tests/runtimes/llama_cpp/inkling-output -B "$test_root/test" \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  "-DLCB_PREPARED_SOURCE=$test_root/source/llama.cpp"
cmake --build "$test_root/test" --target inkling-output
ctest --test-dir "$test_root/test" --output-on-failure
```
