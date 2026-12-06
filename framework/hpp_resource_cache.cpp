/* Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 the "License";
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "hpp_resource_cache.h"
#include "common/hpp_resource_caching.h"
#include "core/device.h"
#include "core/hpp_descriptor_set.h"
#include "core/hpp_image_view.h"
#include "core/hpp_pipeline.h"
#include "core/hpp_pipeline_layout.h"

#include <type_traits>

namespace vkb
{
namespace
{
template <typename T>
uint64_t pipeline_id(T pipeline)
{
	if constexpr (std::is_pointer_v<T>)
	{
		return reinterpret_cast<uint64_t>(pipeline);
	}
	else
	{
		return static_cast<uint64_t>(pipeline);
	}
}

template <class T, class... A>
T &request_resource(
    vkb::core::DeviceCpp &device, vkb::HPPResourceRecord &recorder, std::mutex &resource_mutex, std::unordered_map<std::size_t, T> &resources, A &...args)
{
	std::lock_guard<std::mutex> guard(resource_mutex);

	auto &res = vkb::common::request_resource(device, &recorder, resources, args...);

	return res;
}
}        // namespace

HPPResourceCache::HPPResourceCache(vkb::core::DeviceCpp &device) :
    device{device}
{
	auto driver_version = device.get_gpu().get_driver_version();
	material_variant_cache = MaterialVariantCache{
	    MaterialDriverVersion{driver_version.major, driver_version.minor, driver_version.patch}};
}

void HPPResourceCache::clear()
{
	state.shader_modules.clear();
	state.pipeline_layouts.clear();
	state.descriptor_sets.clear();
	state.descriptor_set_layouts.clear();
	state.render_passes.clear();
	clear_pipelines();
	clear_framebuffers();
}

void HPPResourceCache::clear_framebuffers()
{
	state.framebuffers.clear();
}

void HPPResourceCache::clear_pipelines()
{
	std::lock_guard<std::mutex> variant_guard(material_variant_mutex);
	material_variant_cache.invalidate_all();
	state.graphics_pipelines.clear();
	state.compute_pipelines.clear();
}

const HPPResourceCacheState &HPPResourceCache::get_internal_state() const
{
	return state;
}

vkb::core::HPPComputePipeline &HPPResourceCache::request_compute_pipeline(vkb::rendering::PipelineStateCpp &pipeline_state)
{
	std::lock_guard<std::mutex> variant_guard(material_variant_mutex);

	auto key = material_variant_cache.make_key(pipeline_state.get_material_macros(),
	                                          std::hash<vkb::rendering::PipelineStateCpp>{}(pipeline_state));

	auto cached = material_variant_cache.lookup(key);
	if (cached)
	{
		auto resource_it = state.compute_pipelines.find(cached.entry->resource_key);
		if (resource_it != state.compute_pipelines.end() &&
		    pipeline_id(static_cast<VkPipeline>(resource_it->second.get_handle())) == cached.entry->pipeline)
		{
			return resource_it->second;
		}

		material_variant_cache.invalidate(key);
	}

	std::size_t resource_key = 0U;
	hash_param(resource_key, pipeline_cache, pipeline_state);

	auto &pipeline = request_resource(device, recorder, compute_pipeline_mutex, state.compute_pipelines,
	                                  pipeline_cache, pipeline_state);

	material_variant_cache.store(key,
	                             pipeline_id(static_cast<VkPipeline>(pipeline.get_handle())),
	                             MaterialVariantCache::Clock::now(),
	                             resource_key);

	return pipeline;
}

vkb::core::HPPDescriptorSet &HPPResourceCache::request_descriptor_set(vkb::core::HPPDescriptorSetLayout          &descriptor_set_layout,
                                                                      const BindingMap<vk::DescriptorBufferInfo> &buffer_infos,
                                                                      const BindingMap<vk::DescriptorImageInfo>  &image_infos)
{
	auto &descriptor_pool = request_resource(device, recorder, descriptor_set_mutex, state.descriptor_pools, descriptor_set_layout);
	return request_resource(device, recorder, descriptor_set_mutex, state.descriptor_sets, descriptor_set_layout, descriptor_pool, buffer_infos, image_infos);
}

vkb::core::HPPDescriptorSetLayout &HPPResourceCache::request_descriptor_set_layout(const uint32_t                                   set_index,
                                                                                   const std::vector<vkb::core::ShaderModuleCpp *> &shader_modules,
                                                                                   const std::vector<vkb::core::ShaderResourceCpp> &set_resources)
{
	return request_resource(device, recorder, descriptor_set_layout_mutex, state.descriptor_set_layouts, set_index, shader_modules, set_resources);
}

vkb::core::HPPFramebuffer &HPPResourceCache::request_framebuffer(const vkb::rendering::RenderTargetCpp &render_target,
                                                                 const vkb::core::HPPRenderPass        &render_pass)
{
	return request_resource(device, recorder, framebuffer_mutex, state.framebuffers, render_target, render_pass);
}

vkb::core::HPPGraphicsPipeline &HPPResourceCache::request_graphics_pipeline(vkb::rendering::PipelineStateCpp &pipeline_state)
{
	std::lock_guard<std::mutex> variant_guard(material_variant_mutex);

	auto key = material_variant_cache.make_key(pipeline_state.get_material_macros(),
	                                          std::hash<vkb::rendering::PipelineStateCpp>{}(pipeline_state));

	auto cached = material_variant_cache.lookup(key);
	if (cached)
	{
		auto resource_it = state.graphics_pipelines.find(cached.entry->resource_key);
		if (resource_it != state.graphics_pipelines.end() &&
		    pipeline_id(static_cast<VkPipeline>(resource_it->second.get_handle())) == cached.entry->pipeline)
		{
			return resource_it->second;
		}

		material_variant_cache.invalidate(key);
	}

	std::size_t resource_key = 0U;
	hash_param(resource_key, pipeline_cache, pipeline_state);

	auto &pipeline = request_resource(device, recorder, graphics_pipeline_mutex, state.graphics_pipelines,
	                                  pipeline_cache, pipeline_state);

	material_variant_cache.store(key,
	                             pipeline_id(static_cast<VkPipeline>(pipeline.get_handle())),
	                             MaterialVariantCache::Clock::now(),
	                             resource_key);

	return pipeline;
}

vkb::MaterialVariantCache &HPPResourceCache::get_material_variant_cache()
{
	return material_variant_cache;
}

const vkb::MaterialVariantCache &HPPResourceCache::get_material_variant_cache() const
{
	return material_variant_cache;
}

std::size_t HPPResourceCache::update_driver_version(vkb::MaterialDriverVersion driver_version)
{
	std::lock_guard<std::mutex> variant_guard(material_variant_mutex);

	auto previous = material_variant_cache.get_driver_version();
	auto removed  = material_variant_cache.update_driver_version(driver_version);

	if (previous != driver_version)
	{
		state.graphics_pipelines.clear();
		state.compute_pipelines.clear();
	}

	return removed;
}

vkb::core::HPPPipelineLayout &HPPResourceCache::request_pipeline_layout(const std::vector<vkb::core::ShaderModuleCpp *> &shader_modules)
{
	return request_resource(device, recorder, pipeline_layout_mutex, state.pipeline_layouts, shader_modules);
}

vkb::core::HPPRenderPass &HPPResourceCache::request_render_pass(const std::vector<vkb::rendering::AttachmentCpp> &attachments,
                                                                const std::vector<vkb::common::HPPLoadStoreInfo> &load_store_infos,
                                                                const std::vector<vkb::core::HPPSubpassInfo>     &subpasses)
{
	return request_resource(device, recorder, render_pass_mutex, state.render_passes, attachments, load_store_infos, subpasses);
}

vkb::core::ShaderModuleCpp &HPPResourceCache::request_shader_module(vk::ShaderStageFlagBits         stage,
                                                                    const vkb::core::ShaderSource  &glsl_source,
                                                                    const vkb::core::ShaderVariant &shader_variant)
{
	std::string entry_point{"main"};
	return request_resource(device, recorder, shader_module_mutex, state.shader_modules, stage, glsl_source, entry_point, shader_variant);
}

std::vector<uint8_t> HPPResourceCache::serialize()
{
	return recorder.get_data();
}

void HPPResourceCache::set_pipeline_cache(vk::PipelineCache new_pipeline_cache)
{
	pipeline_cache = new_pipeline_cache;
}

void HPPResourceCache::update_descriptor_sets(const std::vector<vkb::core::HPPImageView> &old_views, const std::vector<vkb::core::HPPImageView> &new_views)
{
	// Find descriptor sets referring to the old image view
	std::vector<vk::WriteDescriptorSet> set_updates;
	std::set<size_t>                    matches;

	for (size_t i = 0; i < old_views.size(); ++i)
	{
		auto &old_view = old_views[i];
		auto &new_view = new_views[i];

		for (auto &kd_pair : state.descriptor_sets)
		{
			auto &key            = kd_pair.first;
			auto &descriptor_set = kd_pair.second;

			auto &image_infos = descriptor_set.get_image_infos();

			for (auto &ba_pair : image_infos)
			{
				auto &binding = ba_pair.first;
				auto &array   = ba_pair.second;

				for (auto &ai_pair : array)
				{
					auto &array_element = ai_pair.first;
					auto &image_info    = ai_pair.second;

					if (image_info.imageView == old_view.get_handle())
					{
						// Save key to remove old descriptor set
						matches.insert(key);

						// Update image info with new view
						image_info.imageView = new_view.get_handle();

						// Save struct for writing the update later
						if (auto binding_info = descriptor_set.get_layout().get_layout_binding(binding))
						{
							vk::WriteDescriptorSet write_descriptor_set{.dstSet          = descriptor_set.get_handle(),
							                                            .dstBinding      = binding,
							                                            .dstArrayElement = array_element,
							                                            .descriptorCount = 1,
							                                            .descriptorType  = binding_info->descriptorType,
							                                            .pImageInfo      = &image_info};
							set_updates.push_back(write_descriptor_set);
						}
						else
						{
							LOGE("Shader layout set does not use image binding at #{}", binding);
						}
					}
				}
			}
		}
	}

	if (!set_updates.empty())
	{
		device.get_handle().updateDescriptorSets(set_updates, {});
	}

	// Delete old entries (moved out descriptor sets)
	for (auto &match : matches)
	{
		// Move out of the map
		auto it             = state.descriptor_sets.find(match);
		auto descriptor_set = std::move(it->second);
		state.descriptor_sets.erase(match);

		// Generate new key
		size_t new_key = std::hash<vkb::core::HPPDescriptorSet>()(descriptor_set);

		// Add (key, resource) to the cache
		state.descriptor_sets.emplace(new_key, std::move(descriptor_set));
	}
}

void HPPResourceCache::warmup(const std::vector<uint8_t> &data)
{
	recorder.set_data(data);

	replayer.play(*this, recorder);
}
}        // namespace vkb
