# Pipeline Layout Compatibility Grouping

This module adds pipeline layout compatibility checking and reuse advice to the
Vulkan-Samples framework. It addresses the problem that pipelines with different
pipeline layouts are incompatible at bind time: switching between them forces the
application to rebind every descriptor set and push constant state.

## What it does

- Builds a canonical **layout signature** for every `VkPipelineLayout`:
  - descriptor set coverage: set index → bindings (`binding`, `VkDescriptorType`,
    `VkShaderStageFlags`, descriptor count and binding flags);
  - push constant ranges (`stageFlags`, `offset`, `size`).
- Compares signatures by **set/binding coverage** and reports the relationship
  (`Equal`, `FirstCoversSecond`, `SecondCoversFirst`, `Different`) together with
  every missing/extra/mismatched set, binding or push constant range.
- Maintains the **pipeline – layout signature – compatibility group table**
  (`vkb::PipelineLayoutCompatibilityTable`): one row per pipeline, recording the
  pipeline id, layout instance id, signature digest and assigned group id.
- Groups pipelines **at creation time** through `vkb::ResourceCache` hooks in
  `request_pipeline_layout`, `request_graphics_pipeline` and
  `request_compute_pipeline`.
- Emits **reuse suggestions**:
  - `ReuseCompatibleLayout` – a distinct layout instance has a compatible
    signature; reuse the group's canonical layout;
  - `ReuseSharedLayoutInstance` – the same layout instance is shared by several
    pipelines (descriptor sets stay valid across them);
  - `CreateGroupAndLayout` – no compatible group existed;
  - `ReviewCoverageConsolidation` – two groups overlap by set/binding coverage
    without being identical (advisory consolidation);
  - `SplitOversizedGroup` – a group crossed the configured size guard.

## Compatibility rule

Two pipelines are assigned to the same compatibility group only when their
signatures are canonically identical, which includes push constant ranges.
Set/binding coverage is analyzed independently: identical set/binding coverage
but different push constant ranges yields `coverage == Equal` yet
`group_compatible == false`, so the pipelines land in different groups.

This is stricter than the minimum Vulkan bind compatibility and matches the
feature requirement: push constant layout differences must not be treated as
reusable.

## Boundary cases (covered by tests)

| Boundary | Expected behavior |
| --- | --- |
| Empty layout (no sets, no push ranges) | All empty signatures share one group and a canonical empty layout; they never group with layouts that cover resources. |
| Same set/binding signature, different push constant ranges | Different size/stage/offset all produce separate groups; the report flags `PushConstantRangeMismatch`. |
| Layout reused by multiple pipelines | Rows share one `layout_id` and one group; `reused_layout_references` counts extra consumers; re-registering the same pipeline id is idempotent. |
| Compatibility group too large | `CompatibilityGroupPolicy::max_group_pipelines` (default 64) flags the group `oversized` and emits one `SplitOversizedGroup` notice when the threshold is crossed; `0` disables the guard. |

## Performance gate

Group assignment is a hash-map lookup on the canonical key with linear work in
the total signature size. The headless benchmark registers 1000 pipelines with a
realistic mixed signature mix and asserts the grouping batch completes in
**less than 50 ms** (measured ~1–2 ms on the reference machine with `-O2`).

## Running the checks

No Vulkan device or headers are required for the core module and tests:

```bash
bash tests/pipeline_layout_compatibility/run_tests.sh
```

Or via CMake/CTest:

```bash
cmake -S tests/pipeline_layout_compatibility -B build-plc-tests
cmake --build build-plc-tests
ctest --test-dir build-plc-tests --output-on-failure
```

The test binary also supports `--bench` (performance gate only) and
`--print-demo` (prints a sample table and reuse suggestions).

In a full repository build, pass `-DVKB_BUILD_LAYOUT_COMPAT_TESTS=ON` to build the
same test target as part of the main CMake project. The framework library always
compiles the module and wires the table into `ResourceCache`; access the live
table with `device.get_resource_cache().get_pipeline_layout_compatibility_table()`
and render it with `format_table()` / `format_groups()`.

## Files

- `framework/core/pipeline_layout_compatibility.h` – signature model, coverage
  analysis, table/groups, policy and suggestions (STL-only core plus optional
  Vulkan conversion helpers).
- `framework/core/pipeline_layout_compatibility.cpp` – implementation.
- `framework/core/pipeline_layout.h` / `.cpp` –
  `PipelineLayout::get_compatibility_signature()` extraction.
- `framework/resource_cache.h` / `.cpp` – table ownership and creation-time
  grouping hooks.
- `tests/pipeline_layout_compatibility/` – tests, benchmark, script and CMake target.
