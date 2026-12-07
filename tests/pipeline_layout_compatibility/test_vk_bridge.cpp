/* Copyright (c) 2026, Arm Limited and Contributors
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Compile-time/runtime check for the Vulkan conversion bridge in
 * pipeline_layout_compatibility.h (enabled when <vulkan/vulkan.h> is reachable).
 * Not built by run_tests.sh by default; build with a Vulkan-Headers include path:
 *
 *   g++ -std=c++17 -O2 -Wall -Wextra -Iframework -I/path/to/Vulkan-Headers/include \
 *       tests/pipeline_layout_compatibility/test_vk_bridge.cpp \
 *       framework/core/pipeline_layout_compatibility.cpp -o /tmp/plc_vk_bridge && /tmp/plc_vk_bridge
 */

#include "core/pipeline_layout_compatibility.h"

#include <iostream>
#include <string>

#if !defined(VKB_PLC_VULKAN_AVAILABLE)
#	error "Vulkan bridge was not enabled: <vulkan/vulkan.h> not found on the include path"
#endif

using namespace vkb;

namespace
{
int g_failures = 0;

void check(bool condition, const std::string &message)
{
	if (!condition)
	{
		++g_failures;
		std::cerr << "VK BRIDGE CHECK FAILED: " << message << '\n';
	}
}
}        // namespace

int main()
{
	VkDescriptorSetLayoutBinding uniform_binding{};
	uniform_binding.binding         = 0;
	uniform_binding.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	uniform_binding.stageFlags      = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	uniform_binding.descriptorCount = 1;

	VkDescriptorSetLayoutBinding sampler_binding{};
	sampler_binding.binding         = 1;
	sampler_binding.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	sampler_binding.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
	sampler_binding.descriptorCount = 2;

	const VkDescriptorBindingFlags sampler_flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;

	LayoutSetSignature set_signature;
	set_signature.set_index = 0;
	set_signature.bindings.push_back(make_layout_binding_signature(uniform_binding));
	set_signature.bindings.push_back(make_layout_binding_signature(sampler_binding, sampler_flags));

	const VkPushConstantRange push_range{VK_SHADER_STAGE_VERTEX_BIT, 0, 64};

	PipelineLayoutSignature signature;
	signature.sets.push_back(set_signature);
	signature.push_constant_ranges.push_back(make_push_constant_range_signature(push_range));
	signature.normalize();

	std::cout << "VK bridge signature: " << signature.describe() << '\n';

	check(signature.sets.size() == 1, "one set");
	check(signature.sets[0].bindings.size() == 2, "two bindings");
	check(signature.sets[0].bindings[0].descriptor_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	      "uniform descriptor type round-trips");
	check(signature.sets[0].bindings[1].descriptor_count == 2, "descriptor count round-trips");
	check(signature.sets[0].bindings[1].binding_flags == VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
	      "binding flags round-trip");
	check(signature.push_constant_ranges[0].size == 64, "push constant size round-trips");

	// A second signature built from raw values with identical content must group.
	PipelineLayoutSignature equivalent;
	LayoutSetSignature equivalent_set;
	equivalent_set.set_index = 0;
	equivalent_set.bindings.push_back(
	    LayoutBindingSignature{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT, 2,
	                           VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT});
	equivalent_set.bindings.push_back(
	    LayoutBindingSignature{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 1, 0});
	equivalent.sets.push_back(equivalent_set);
	equivalent.push_constant_ranges.push_back(
	    PushConstantRangeSignature{VK_SHADER_STAGE_VERTEX_BIT, 0, 64});

	check(are_layouts_compatible(signature, equivalent), "equivalent VK-derived signatures are compatible");
	check(signature.digest() == equivalent.digest(), "digests match for equivalent signatures");

	PipelineLayoutCompatibilityTable table;
	const auto result = table.register_pipeline(
	    PipelineCreationRecord{1, "vk-bridge-pipeline", 0xDEADBEEFULL, "vk-layout", equivalent});
	check(result.group_id == 1, "first pipeline gets group 1");
	check(table.check_integrity().empty(), "table integrity");
	std::cout << table.format_table() << '\n';

	if (g_failures == 0)
	{
		std::cout << "VK BRIDGE CHECKS PASSED\n";
		return 0;
	}
	std::cerr << "VK BRIDGE CHECKS FAILED (" << g_failures << ")\n";
	return 1;
}
