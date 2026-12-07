/* Copyright (c) 2026, Arm Limited and Contributors
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone unit tests and performance gate for the pipeline layout
 * compatibility grouping feature (framework/core/pipeline_layout_compatibility.h).
 *
 * Build and run with:
 *   bash tests/pipeline_layout_compatibility/run_tests.sh
 * or directly:
 *   g++ -std=c++17 -O2 -Wall -Wextra -Iframework \
 *       tests/pipeline_layout_compatibility/test_pipeline_layout_compatibility.cpp \
 *       framework/core/pipeline_layout_compatibility.cpp \
 *       -o /tmp/plc_tests && /tmp/plc_tests
 *
 * Exit code 0 means every boundary case and the 1000-pipeline / 50 ms
 * performance threshold passed.
 */

#include "core/pipeline_layout_compatibility.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace vkb;

namespace
{
int g_failures  = 0;
int g_checks    = 0;
int g_tests_run = 0;

void report_check_failure(const char *expression, const char *file, int line)
{
	++g_failures;
	std::cerr << "  CHECK FAILED: " << expression << " at " << file << ':' << line << '\n';
}

#define CHECK(condition)                                          \
	do                                                            \
	{                                                             \
		++g_checks;                                               \
		if (!(condition))                                         \
		{                                                         \
			report_check_failure(#condition, __FILE__, __LINE__); \
		}                                                         \
	} while (false)

#define CHECK_EQ(actual, expected)                                                                \
	do                                                                                            \
	{                                                                                             \
		auto &&_actual   = (actual);                                                              \
		auto &&_expected = (expected);                                                            \
		++g_checks;                                                                               \
		if (!(_actual == _expected))                                                              \
		{                                                                                         \
			++g_failures;                                                                         \
			std::cerr << "  CHECK_EQ FAILED: " << #actual << " (" << _actual << ") != "           \
			          << #expected << " (" << _expected << ") at " << __FILE__ << ':' << __LINE__ \
			          << '\n';                                                                    \
		}                                                                                         \
	} while (false)

#define CHECK_NE(actual, expected)                                                                \
	do                                                                                            \
	{                                                                                             \
		auto &&_actual   = (actual);                                                              \
		auto &&_expected = (expected);                                                            \
		++g_checks;                                                                               \
		if (!(_actual != _expected))                                                              \
		{                                                                                         \
			++g_failures;                                                                         \
			std::cerr << "  CHECK_NE FAILED: " << #actual << " (" << _actual << ") == "           \
			          << #expected << " (" << _expected << ") at " << __FILE__ << ':' << __LINE__ \
			          << '\n';                                                                    \
		}                                                                                         \
	} while (false)

// Vulkan enum numeric values, duplicated here so the test stays Vulkan-header free.
constexpr uint32_t VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER = 1;
constexpr uint32_t VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE          = 2;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_IMAGE          = 3;
constexpr uint32_t VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER         = 6;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER         = 7;
constexpr uint32_t VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT       = 10;

constexpr uint32_t VK_SHADER_STAGE_VERTEX_BIT   = 0x00000001u;
constexpr uint32_t VK_SHADER_STAGE_FRAGMENT_BIT = 0x00000010u;
constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT  = 0x00000020u;
constexpr uint32_t VK_SHADER_STAGE_ALL_GRAPHICS = 0x0000001Fu;

LayoutBindingSignature make_binding(uint32_t binding, uint32_t descriptor_type, uint32_t stage_flags,
                                    uint32_t descriptor_count = 1, uint32_t binding_flags = 0)
{
	return LayoutBindingSignature{binding, descriptor_type, stage_flags, descriptor_count, binding_flags};
}

PushConstantRangeSignature make_push_range(uint32_t stage_flags, uint32_t offset, uint32_t size)
{
	return PushConstantRangeSignature{stage_flags, offset, size};
}

PipelineLayoutSignature make_signature(
    std::vector<LayoutSetSignature>         sets,
    std::vector<PushConstantRangeSignature> push_ranges = {})
{
	PipelineLayoutSignature signature;
	signature.sets                 = std::move(sets);
	signature.push_constant_ranges = std::move(push_ranges);
	signature.normalize();
	return signature;
}

LayoutSetSignature make_set(uint32_t set_index, std::vector<LayoutBindingSignature> bindings)
{
	LayoutSetSignature set;
	set.set_index = set_index;
	set.bindings  = std::move(bindings);
	return set;
}

PipelineCreationRecord make_record(uint64_t pipeline_id, uint64_t layout_id, PipelineLayoutSignature signature,
                                   std::string pipeline_name = {}, std::string layout_name = {})
{
	PipelineCreationRecord record;
	record.pipeline_id   = pipeline_id;
	record.pipeline_name = std::move(pipeline_name);
	record.layout_id     = layout_id;
	record.layout_name   = std::move(layout_name);
	record.signature     = std::move(signature);
	return record;
}

struct TestCase
{
	const char           *name;
	const char           *description;
	std::function<void()> function;
};

void run_test(const TestCase &test_case)
{
	++g_tests_run;
	std::cout << "\n[TEST] " << test_case.name << " — " << test_case.description << '\n';
	try
	{
		test_case.function();
	}
	catch (const std::exception &exception)
	{
		++g_failures;
		std::cerr << "  TEST EXCEPTION: " << exception.what() << '\n';
	}
}

// ---------------------------------------------------------------------------
// Boundary 1: empty layout (no sets, no push constant ranges).
// ---------------------------------------------------------------------------
void test_empty_layout_boundary()
{
	PipelineLayoutCompatibilityTable table;

	const PipelineLayoutSignature empty_signature;
	CHECK(empty_signature.empty());
	CHECK_EQ(empty_signature.canonical_key().size(), 12u);        // version + set count + push count
	CHECK(are_layouts_compatible(PipelineLayoutSignature{}, PipelineLayoutSignature{}));

	const auto first  = table.register_pipeline(make_record(1, 101, PipelineLayoutSignature{}, "empty-pipe-a",
	                                                        "empty-layout-a"));
	const auto second = table.register_pipeline(
	    make_record(2, 102, PipelineLayoutSignature{}, "empty-pipe-b", "empty-layout-b"));
	const auto third = table.register_pipeline(
	    make_record(3, 103, PipelineLayoutSignature{}, "empty-pipe-c", "empty-layout-c"));

	CHECK_EQ(first.group_id, second.group_id);
	CHECK_EQ(second.group_id, third.group_id);
	CHECK_EQ(table.groups().size(), 1u);
	CHECK(table.groups()[0].signature.empty());
	CHECK_EQ(table.groups()[0].pipeline_ids.size(), 3u);
	CHECK_EQ(table.groups()[0].layout_ids.size(), 3u);
	CHECK_EQ(table.groups()[0].canonical_layout_id, 101u);

	// The first row creates the group; later distinct empty layout instances get
	// a reuse suggestion pointing at the canonical empty layout.
	CHECK(first.suggestion.action == ReuseAction::CreateGroupAndLayout);
	CHECK(second.suggestion.action == ReuseAction::ReuseCompatibleLayout);
	CHECK(third.suggestion.action == ReuseAction::ReuseCompatibleLayout);
	CHECK_EQ(second.suggestion.layout_id, 102u);
	CHECK_EQ(second.suggestion.group_id, first.group_id);

	// An empty layout must never group with a layout that covers resources.
	auto       with_buffer = make_signature({make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	                                                                   VK_SHADER_STAGE_VERTEX_BIT)})});
	const auto non_empty   = table.register_pipeline(make_record(4, 104, with_buffer, "ubo-pipe"));
	CHECK_NE(non_empty.group_id, first.group_id);
	CHECK_EQ(table.groups().size(), 2u);
	CHECK(!are_layouts_compatible(PipelineLayoutSignature{}, with_buffer));

	// Layout-instance registration of an empty signature joins the same group.
	const uint32_t layout_group = table.register_layout_instance(105, PipelineLayoutSignature{}, "empty-layout-d");
	CHECK_EQ(layout_group, first.group_id);
	CHECK_EQ(table.groups()[0].layout_ids.size(), 4u);

	CHECK(table.check_integrity().empty());
}

// ---------------------------------------------------------------------------
// Boundary 2: identical set/binding signature but different push constant
// ranges must NOT be considered compatible.
// ---------------------------------------------------------------------------
void test_same_set_binding_different_push_constants()
{
	const auto set_binding = [](uint32_t stage_flags) {
		return make_signature(
		    {make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, stage_flags, 1)})});
	};

	const PipelineLayoutSignature push_16_fragment =
	    make_signature({make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		                                          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)})},
		               {make_push_range(VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16)});
	const PipelineLayoutSignature push_32_fragment =
	    make_signature({make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		                                          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)})},
		               {make_push_range(VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32)});
	const PipelineLayoutSignature push_16_vertex =
	    make_signature({make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		                                          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)})},
		               {make_push_range(VK_SHADER_STAGE_VERTEX_BIT, 0, 16)});
	const PipelineLayoutSignature push_16_offset4 =
	    make_signature({make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		                                          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)})},
		               {make_push_range(VK_SHADER_STAGE_FRAGMENT_BIT, 4, 16)});
	const PipelineLayoutSignature push_16_fragment_duplicate = push_16_fragment;

	// Set/binding coverage alone is equal for all variants...
	const auto size_report = analyze_layout_compatibility(push_16_fragment, push_32_fragment);
	CHECK(size_report.set_binding_coverage_equal);
	CHECK(size_report.coverage == LayoutCoverage::Equal);
	CHECK(!size_report.push_constants_match);
	CHECK(!size_report.group_compatible);
	CHECK_EQ(static_cast<int>(size_report.differences.back().kind),
	         static_cast<int>(LayoutDifferenceKind::PushConstantRangeMismatch));

	const auto stage_report = analyze_layout_compatibility(push_16_fragment, push_16_vertex);
	CHECK(stage_report.set_binding_coverage_equal);
	CHECK(!stage_report.push_constants_match);
	CHECK(!stage_report.group_compatible);

	const auto offset_report = analyze_layout_compatibility(push_16_fragment, push_16_offset4);
	CHECK(!offset_report.push_constants_match);
	CHECK(!offset_report.group_compatible);

	// Identical signatures (including push ranges) are compatible even if built
	// through separate objects / unsorted insertion order.
	CHECK(are_layouts_compatible(push_16_fragment, push_16_fragment_duplicate));

	PipelineLayoutCompatibilityTable table;
	const auto                       p1 = table.register_pipeline(make_record(1, 201, push_16_fragment, "pc-frag16"));
	const auto                       p2 = table.register_pipeline(make_record(2, 202, push_32_fragment, "pc-frag32"));
	const auto                       p3 = table.register_pipeline(make_record(3, 203, push_16_vertex, "pc-vert16"));
	const auto                       p4 = table.register_pipeline(make_record(4, 204, push_16_offset4, "pc-off4"));
	const auto                       p5 = table.register_pipeline(make_record(5, 205, push_16_fragment_duplicate, "pc-frag16-copy"));

	CHECK_EQ(table.groups().size(), 4u);
	CHECK_EQ(p1.group_id, p5.group_id);        // exact signature joins the same group
	CHECK_NE(p1.group_id, p2.group_id);        // different push size
	CHECK_NE(p1.group_id, p3.group_id);        // different push stage
	CHECK_NE(p1.group_id, p4.group_id);        // different push offset

	CHECK(!table.check_pipelines(1, 2).group_compatible);
	CHECK(table.check_pipelines(1, 5).group_compatible);
	CHECK(table.check_integrity().empty());

	// The no-push variant shares set/binding coverage with the push variants but
	// forms its own group because push constants are part of the signature.
	const auto no_push = table.register_pipeline(make_record(6, 206, set_binding(VK_SHADER_STAGE_ALL_GRAPHICS)));
	CHECK_EQ(table.groups().size(), 5u);
	CHECK(!table.check_pipelines(1, 6).group_compatible);
}

// ---------------------------------------------------------------------------
// Boundary 3: one layout instance reused by multiple pipelines.
// ---------------------------------------------------------------------------
void test_layout_reuse_boundary()
{
	PipelineLayoutCompatibilityTable table;
	const auto                       shared_signature = make_signature(
	    {make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
		              make_binding(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)})},
	    {make_push_range(VK_SHADER_STAGE_VERTEX_BIT, 0, 128)});

	// The layout is created once and registered at creation time.
	const uint32_t layout_group = table.register_layout_instance(301, shared_signature, "shared-gui-layout");
	CHECK_EQ(layout_group, 1u);

	const auto pipe_a = table.register_pipeline(
	    make_record(10, 301, shared_signature, "gui-pipeline-a", "shared-gui-layout"));
	const auto pipe_b = table.register_pipeline(
	    make_record(11, 301, shared_signature, "gui-pipeline-b", "shared-gui-layout"));
	const auto pipe_c = table.register_pipeline(
	    make_record(12, 301, shared_signature, "gui-pipeline-c", "shared-gui-layout"));

	CHECK_EQ(pipe_a.group_id, layout_group);
	CHECK_EQ(pipe_b.group_id, layout_group);
	CHECK_EQ(pipe_c.group_id, layout_group);
	CHECK_EQ(table.groups().size(), 1u);
	CHECK_EQ(table.groups()[0].layout_ids.size(), 1u);
	CHECK_EQ(table.groups()[0].pipeline_ids.size(), 3u);
	CHECK_EQ(table.groups()[0].canonical_layout_id, 301u);

	CHECK(!pipe_a.reused_layout_instance);        // first pipeline consumer
	CHECK(pipe_b.reused_layout_instance);
	CHECK(pipe_c.reused_layout_instance);
	CHECK(pipe_b.suggestion.action == ReuseAction::ReuseSharedLayoutInstance);
	CHECK(pipe_c.suggestion.action == ReuseAction::ReuseSharedLayoutInstance);
	CHECK(pipe_b.suggestion.message.find("301") != std::string::npos);

	const auto stats = table.stats();
	CHECK_EQ(stats.pipeline_rows, 3u);
	CHECK_EQ(stats.distinct_layouts, 1u);
	CHECK_EQ(stats.compatibility_groups, 1u);
	CHECK_EQ(stats.reused_layout_references, 2u);        // two extra references beyond the first

	// Re-registering the same pipeline (cache replay / cache hit) is idempotent.
	const auto repeat = table.register_pipeline(
	    make_record(11, 301, shared_signature, "gui-pipeline-b", "shared-gui-layout"));
	CHECK_EQ(table.rows().size(), 3u);
	CHECK_EQ(repeat.group_id, pipe_b.group_id);
	CHECK_EQ(table.suggestions().size(), 3u);        // one suggestion per distinct pipeline

	// A second, distinct layout handle with the same signature gets reuse advice
	// pointing at the shared canonical layout instead of being treated as unrelated.
	const auto alternate_layout = table.register_pipeline(
	    make_record(13, 302, shared_signature, "gui-pipeline-d", "lookalike-layout"));
	CHECK_EQ(alternate_layout.group_id, layout_group);
	CHECK(alternate_layout.suggestion.action == ReuseAction::ReuseCompatibleLayout);
	CHECK_EQ(alternate_layout.suggestion.layout_id, 302u);
	CHECK_EQ(table.groups()[0].layout_ids.size(), 2u);
	CHECK(table.check_integrity().empty());
}

// ---------------------------------------------------------------------------
// Boundary 4: compatibility group grows too large and must be flagged.
// ---------------------------------------------------------------------------
void test_oversized_group_boundary()
{
	CompatibilityGroupPolicy policy;
	policy.max_group_pipelines = 4;
	PipelineLayoutCompatibilityTable table(policy);

	const auto signature = make_signature(
	    {make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)})});

	PipelineGroupingResult fifth;
	for (uint64_t pipeline_id = 1; pipeline_id <= 6; ++pipeline_id)
	{
		// Every pipeline shares the same layout instance: one big compatible group.
		auto result = table.register_pipeline(
		    make_record(pipeline_id, 401, signature, "compute-pipe-" + std::to_string(pipeline_id), "big-layout"));
		if (pipeline_id == 5)
		{
			fifth = result;
		}
	}

	CHECK_EQ(table.groups().size(), 1u);
	CHECK_EQ(table.groups()[0].pipeline_ids.size(), 6u);
	CHECK(table.groups()[0].oversized);
	CHECK_EQ(table.stats().oversized_groups, 1u);

	bool found_split_notice = false;
	for (const auto &notice : fifth.notices)
	{
		if (notice.action == ReuseAction::SplitOversizedGroup)
		{
			found_split_notice = true;
			CHECK_EQ(notice.group_id, table.groups()[0].id);
			CHECK_EQ(notice.group_pipeline_count, 5u);        // crossing happens at the 5th member
			CHECK_EQ(notice.max_group_pipelines, 4u);
			CHECK(notice.message.find("exceeding the configured guard") != std::string::npos);
		}
	}
	CHECK(found_split_notice);

	// The guard fires once per group, not on every subsequent registration.
	size_t split_suggestions = 0;
	for (const auto &suggestion : table.suggestions())
	{
		if (suggestion.action == ReuseAction::SplitOversizedGroup)
		{
			++split_suggestions;
		}
	}
	CHECK_EQ(split_suggestions, 1u);

	// A group exactly at the threshold is healthy; the next member crosses it.
	PipelineLayoutCompatibilityTable healthy(policy);
	for (uint64_t pipeline_id = 1; pipeline_id <= 4; ++pipeline_id)
	{
		healthy.register_pipeline(make_record(pipeline_id, 501, signature));
	}
	CHECK(!healthy.groups()[0].oversized);
	CHECK_EQ(healthy.stats().oversized_groups, 0u);

	// Disabling the guard (threshold 0) never flags a group.
	CompatibilityGroupPolicy disabled_policy;
	disabled_policy.max_group_pipelines = 0;
	PipelineLayoutCompatibilityTable unlimited(disabled_policy);
	for (uint64_t pipeline_id = 1; pipeline_id <= 200; ++pipeline_id)
	{
		unlimited.register_pipeline(make_record(pipeline_id, 601, signature));
	}
	CHECK(!unlimited.groups()[0].oversized);
	CHECK_EQ(unlimited.stats().oversized_groups, 0u);
	CHECK(unlimited.check_integrity().empty());
}

// ---------------------------------------------------------------------------
// Compatibility by set/binding coverage: the core relational check.
// ---------------------------------------------------------------------------
void test_set_binding_coverage_matrix()
{
	const auto base = make_signature({make_set(
	    0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
		    make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)})});

	// Same coverage, bindings supplied in reverse order -> still equal after normalize.
	const auto reordered = make_signature({make_set(
	    0, {make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
		    make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT)})});
	CHECK(are_layouts_compatible(base, reordered));
	CHECK_EQ(base.digest(), reordered.digest());

	// Extra binding in the second layout: first covers second? No: second has extra,
	// so the FIRST is covered BY the second (BCoversA when comparing base vs extra).
	const auto extra_binding = make_signature({make_set(
	    0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
		    make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
		    make_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)})});
	const auto extra_report  = analyze_layout_compatibility(base, extra_binding);
	CHECK(!extra_report.group_compatible);
	CHECK(extra_report.coverage == LayoutCoverage::BCoversA);
	CHECK(signature_covers(extra_binding, base));
	CHECK(!signature_covers(base, extra_binding));
	bool saw_extra_binding = false;
	for (const auto &difference : extra_report.differences)
	{
		if (difference.kind == LayoutDifferenceKind::ExtraBinding && difference.binding == 2)
		{
			saw_extra_binding = true;
		}
	}
	CHECK(saw_extra_binding);

	// Missing set index entirely.
	const auto extra_set = make_signature(
	    {make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT)}),
		 make_set(2, {make_binding(0, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, VK_SHADER_STAGE_FRAGMENT_BIT)})});
	const auto set_report = analyze_layout_compatibility(base, extra_set);
	CHECK(set_report.coverage == LayoutCoverage::Different);
	CHECK(!set_report.group_compatible);

	// Same set/binding numbers but different descriptor type -> mismatch, no coverage.
	const auto wrong_type  = make_signature({make_set(
	    0, {make_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT),
		    make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)})});
	const auto type_report = analyze_layout_compatibility(base, wrong_type);
	CHECK(type_report.coverage == LayoutCoverage::Different);
	CHECK(!type_report.group_compatible);
	bool saw_type_mismatch = false;
	for (const auto &difference : type_report.differences)
	{
		if (difference.kind == LayoutDifferenceKind::BindingDescriptorMismatch)
		{
			saw_type_mismatch = true;
		}
	}
	CHECK(saw_type_mismatch);

	// Same descriptor type but different stage flags -> mismatch.
	const auto wrong_stage = make_signature({make_set(
	    0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT),
		    make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)})});
	CHECK(!are_layouts_compatible(base, wrong_stage));

	// Array count and binding flags participate in the signature.
	const auto array_variant = make_signature({make_set(
	    0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT, 4),
		    make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)})});
	CHECK(!are_layouts_compatible(base, array_variant));

	const auto flags_variant = make_signature({make_set(
	    0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT, 1, 0x00000004u),
		    make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)})});
	CHECK(!are_layouts_compatible(base, flags_variant));
}

// ---------------------------------------------------------------------------
// Structural requirement: the pipeline-signature-group table exists and is
// populated at creation time with consistent ids.
// ---------------------------------------------------------------------------
void test_table_structure_and_demo_output()
{
	PipelineLayoutCompatibilityTable table;
	const auto                       sig_a = make_signature({make_set(
	    0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)})});
	const auto                       sig_b = make_signature({make_set(
	    0, {make_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)})});

	table.register_pipeline(make_record(1001, 9001, sig_a, "forward_opaque", "layout_a"));
	table.register_pipeline(make_record(1002, 9002, sig_a, "forward_transparent", "layout_a_variant"));
	table.register_pipeline(make_record(1003, 9003, sig_b, "compute_csm", "layout_b"));

	CHECK_EQ(table.rows().size(), 3u);
	CHECK_EQ(table.groups().size(), 2u);

	const auto *row = table.find_row(1002);
	CHECK(row != nullptr);
	CHECK_EQ(row->pipeline_name, "forward_transparent");
	CHECK(row->signature_digest == row->signature.digest());
	CHECK(table.find_group(row->group_id) != nullptr);
	CHECK_EQ(table.find_row(9999), nullptr);

	const auto report = table.check_pipelines(1001, 1002);
	CHECK(report.group_compatible);
	CHECK(table.check_pipelines(1001, 1003).coverage == LayoutCoverage::Different);

	const auto issues = table.check_integrity();
	CHECK(issues.empty());
	for (const auto &issue : issues)
	{
		std::cerr << "integrity issue: " << issue << '\n';
	}

	const std::string table_text = table.format_table();
	CHECK(table_text.find("Pipeline - Layout Signature - Compatibility Group table") != std::string::npos);
	CHECK(table_text.find("PIPELINE_ID") != std::string::npos);
	CHECK(table_text.find("SIGNATURE_DIGEST") != std::string::npos);
	CHECK(table_text.find("forward_opaque") != std::string::npos);
	CHECK(table_text.find("set0{") != std::string::npos);
	std::cout << '\n'
	          << table_text << '\n';
	std::cout << table.format_groups() << '\n';

	// Coverage consolidation advice for an overlapping-but-not-equal group pair.
	PipelineLayoutCompatibilityTable coverage_table;
	coverage_table.register_pipeline(make_record(1, 1, sig_a));
	coverage_table.register_pipeline(make_record(2, 2, make_signature({make_set(0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT), make_binding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT)})})));
	const auto advice = coverage_table.build_coverage_suggestions();
	CHECK(!advice.empty());
	CHECK(advice[0].action == ReuseAction::ReviewCoverageConsolidation);
}

// ---------------------------------------------------------------------------
// Performance gate: grouping 1000 pipelines must stay under 50 ms.
// ---------------------------------------------------------------------------
void test_performance_1000_pipelines()
{
	constexpr size_t kPipelineCount = 1000;
	constexpr double kMaxGroupingMs = 50.0;
	constexpr int    kTimedRuns     = 3;

	std::vector<PipelineCreationRecord> records;
	records.reserve(kPipelineCount);

	// A realistic mix: several signature families, each with a handful of sets
	// and bindings plus push constant ranges.
	for (size_t index = 0; index < kPipelineCount; ++index)
	{
		const uint32_t                  family = static_cast<uint32_t>(index % 8u);
		std::vector<LayoutSetSignature> sets;
		sets.push_back(make_set(0, {
		                               make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
									                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT),
		                               make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
									                VK_SHADER_STAGE_FRAGMENT_BIT),
		                           }));
		if (family % 2 == 0)
		{
			sets.push_back(make_set(1, {make_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			                                         VK_SHADER_STAGE_COMPUTE_BIT)}));
		}
		if (family >= 4)
		{
			sets[0].bindings.push_back(make_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
			                                        VK_SHADER_STAGE_COMPUTE_BIT));
		}
		std::vector<PushConstantRangeSignature> push;
		push.push_back(make_push_range(VK_SHADER_STAGE_VERTEX_BIT, 0, 64 + family * 16));
		if (family % 3 == 0)
		{
			push.push_back(make_push_range(VK_SHADER_STAGE_FRAGMENT_BIT, 64 + family * 16, 16));
		}

		records.push_back(make_record(static_cast<uint64_t>(index + 1),
		                              static_cast<uint64_t>(10000 + index % 250),        // some layout reuse
		                              make_signature(std::move(sets), std::move(push)),
		                              "perf-pipeline-" + std::to_string(index),
		                              "perf-layout-" + std::to_string(index % 250)));
	}

	double              best_ms = std::numeric_limits<double>::infinity();
	GroupingBatchReport report;
	for (int run = 0; run < kTimedRuns; ++run)
	{
		PipelineLayoutCompatibilityTable table;
		const auto                       start = std::chrono::steady_clock::now();
		report                                 = table.register_pipelines(records);
		const auto   end                       = std::chrono::steady_clock::now();
		const double elapsed_ms =
		    std::chrono::duration<double, std::milli>(end - start).count();
		best_ms          = std::min(best_ms, elapsed_ms);
		const auto stats = table.stats();
		CHECK(table.check_integrity().empty());
		std::cout << "  run " << (run + 1) << "/" << kTimedRuns << ": grouped " << report.pipelines
		          << " pipelines into " << stats.compatibility_groups << " groups in " << elapsed_ms
		          << " ms (new groups=" << report.new_groups << ", joined=" << report.joined_groups
		          << ", reuse advice=" << report.reuse_suggestions << ")\n";
		CHECK(elapsed_ms < kMaxGroupingMs);
	}

	std::cout << "  PERF GATE: best of " << kTimedRuns << " = " << best_ms
	          << " ms; limit = " << kMaxGroupingMs << " ms for " << kPipelineCount << " pipelines\n";
	CHECK(best_ms < kMaxGroupingMs);
	CHECK_EQ(report.pipelines, kPipelineCount);
	CHECK_EQ(report.group_ids.size(), kPipelineCount);
	CHECK(report.new_groups > 0u);
	CHECK(report.joined_groups > 0u);
}

void print_demo()
{
	PipelineLayoutCompatibilityTable table(CompatibilityGroupPolicy{/*max_group_pipelines=*/3});
	const auto                       common = make_signature({make_set(
	                                                             0, {make_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT),
																     make_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)})},
	                                                         {make_push_range(VK_SHADER_STAGE_VERTEX_BIT, 0, 64)});

	table.register_pipeline(make_record(1, 7001, common, "forward_lit", "layout_main"));
	table.register_pipeline(make_record(2, 7001, common, "forward_lit_shadow", "layout_main"));
	table.register_pipeline(make_record(3, 7002, common, "forward_lit_alt_layout", "layout_main_compatible_copy"));
	table.register_pipeline(make_record(4, 7003,
	                                    make_signature({make_set(0, {make_binding(
	                                                                    0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT)})}),
	                                    "compute_post", "layout_compute"));

	std::cout << table.format_table() << '\n';
	std::cout << table.format_groups() << '\n';
	for (const auto &suggestion : table.suggestions())
	{
		std::cout << "  SUGGESTION[action=" << static_cast<int>(suggestion.action) << "] " << suggestion.message
		          << '\n';
	}
}
}        // namespace

int main(int argc, char **argv)
{
	bool bench_only = false;
	for (int index = 1; index < argc; ++index)
	{
		const std::string argument = argv[index];
		if (argument == "--bench")
		{
			bench_only = true;
		}
		else if (argument == "--print-demo")
		{
			print_demo();
			return 0;
		}
		else if (argument == "--help" || argument == "-h")
		{
			std::cout << "Usage: plc_tests [--bench] [--print-demo]\n";
			return 0;
		}
	}

	const std::vector<TestCase> tests = {
	    {"empty_layout", "边界1 布局为空: empty signatures group together and stay separate from resource layouts",
		 test_empty_layout_boundary},
	    {"push_constant_mismatch", "边界2 签名相同但 push constant 范围不同: must split into different groups",
		 test_same_set_binding_different_push_constants},
	    {"layout_reuse", "边界3 布局被复用: shared layout instance across pipelines and idempotent re-registration",
		 test_layout_reuse_boundary},
	    {"oversized_group", "边界4 兼容组过大: threshold guard flags and emits split advice",
		 test_oversized_group_boundary},
	    {"coverage_matrix", "set/binding coverage relationship: equal, extra, missing and mismatch cases",
		 test_set_binding_coverage_matrix},
	    {"table_structure", "pipeline-signature-group table structure, integrity and text rendering",
		 test_table_structure_and_demo_output},
	    {"performance_1000", "performance gate: grouping 1000 pipelines under 50 ms",
		 test_performance_1000_pipelines},
	};

	if (bench_only)
	{
		run_test(tests.back());
	}
	else
	{
		for (const auto &test_case : tests)
		{
			run_test(test_case);
		}
	}

	std::cout << "\n============================================================\n";
	std::cout << "Tests run: " << g_tests_run << ", checks: " << g_checks << ", failures: " << g_failures << '\n';
	if (g_failures == 0)
	{
		std::cout << "[  PASSED  ] all pipeline layout compatibility checks, boundary cases and the "
		             "1000-pipeline / 50 ms performance gate\n";
		std::cout << "ALL PIPELINE LAYOUT COMPATIBILITY CHECKS PASSED\n";
		return 0;
	}
	std::cout << "PIPELINE LAYOUT COMPATIBILITY CHECKS FAILED\n";
	return 1;
}
