# Same-device WebGPU tensor copy

Ordinary WebGPU builds use the existing optional backend copy hook for eligible
same-device tensor copies. No extra workflow input or build option is required.
CPU profiles are unchanged; unsupported copies retain the generic fallback.

The upstream hook now submits copies on the device queue. The local patch
checks layout, byte ranges, resource identity and buffer usage in addition
to the upstream device and alignment checks. An exact alias requires no
transfer. Distinct regions of one GPU buffer use the generic fallback.
It does not change model/checkpoint policy or add a public capability API.

`runtimes/llama-cpp/tools/recipe.ts` composes this patch with parameter upload
batching in one private coherent source tree. Preparation records selected input,
patch and output identities; publication compares those facts with the actual
compiled inputs. The vendor checkout remains unchanged, and required patch
conflicts fail the updater preflight.

## Validation and maintenance

The complete-source native provider exercises the actual copy hook with a
recorded WebGPU C API, real ggml layout decisions and deferred queue operations.
It checks same-device admission, aliases, buffer ranges and cross-device fallback.
These observations do not establish target-browser GPU correctness, shader
execution, model performance or ON_DEVICE checkpoint capacity. Validate those
separately using the built runtime. See [verification](../../../docs/verification.md).

Unrelated upstream commits with identical reviewed inputs remain compatible.
Review upstream changes to backend fallback, queue order and buffer lifetime.
Remove the patch and preparation/provenance integration when the upstream hook
provides equivalent checks or the requirement is dropped.
