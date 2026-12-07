/* Copyright (c) 2026, Arm Limited and Contributors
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

#include "core/pipeline_layout_compatibility.h"

#include <algorithm>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace vkb
{
namespace
{
void append_u32(std::string &out, uint32_t value)
{
	out.push_back(static_cast<char>(value & 0xFFu));
	out.push_back(static_cast<char>((value >> 8) & 0xFFu));
	out.push_back(static_cast<char>((value >> 16) & 0xFFu));
	out.push_back(static_cast<char>((value >> 24) & 0xFFu));
}

uint64_t fnv1a_64(const std::string &bytes)
{
	uint64_t hash = 14695981039346656037ULL;
	for (unsigned char byte : bytes)
	{
		hash ^= static_cast<uint64_t>(byte);
		hash *= 1099511628211ULL;
	}
	return hash;
}

std::string descriptor_type_name(uint32_t descriptor_type)
{
	// Numeric values match the VkDescriptorType enumeration; the core module does
	// not include <vulkan/vulkan.h>.
	switch (descriptor_type)
	{
		case 0:
			return "SAMPLER";
		case 1:
			return "COMBINED_IMAGE_SAMPLER";
		case 2:
			return "SAMPLED_IMAGE";
		case 3:
			return "STORAGE_IMAGE";
		case 4:
			return "UNIFORM_TEXEL_BUFFER";
		case 5:
			return "STORAGE_TEXEL_BUFFER";
		case 6:
			return "UNIFORM_BUFFER";
		case 7:
			return "STORAGE_BUFFER";
		case 8:
			return "UNIFORM_BUFFER_DYNAMIC";
		case 9:
			return "STORAGE_BUFFER_DYNAMIC";
		case 10:
			return "INPUT_ATTACHMENT";
		default:
		{
			std::ostringstream stream;
			stream << "DESCRIPTOR_TYPE_" << descriptor_type;
			return stream.str();
		}
	}
}

std::string stage_flags_name(uint32_t stage_flags)
{
	if (stage_flags == 0)
	{
		return "NONE";
	}
	if (stage_flags == 0x7FFFFFFFu)
	{
		return "ALL_STAGES";
	}
	if (stage_flags == 0x1Fu)
	{
		return "ALL_GRAPHICS";
	}

	std::vector<std::string> stages;
	if ((stage_flags & 0x1u) != 0)
	{
		stages.emplace_back("VERTEX");
	}
	if ((stage_flags & 0x2u) != 0)
	{
		stages.emplace_back("TESSELLATION_CONTROL");
	}
	if ((stage_flags & 0x4u) != 0)
	{
		stages.emplace_back("TESSELLATION_EVALUATION");
	}
	if ((stage_flags & 0x8u) != 0)
	{
		stages.emplace_back("GEOMETRY");
	}
	if ((stage_flags & 0x10u) != 0)
	{
		stages.emplace_back("FRAGMENT");
	}
	if ((stage_flags & 0x20u) != 0)
	{
		stages.emplace_back("COMPUTE");
	}
	if (stages.empty())
	{
		std::ostringstream stream;
		stream << "STAGE_FLAGS_0x" << std::hex << stage_flags;
		return stream.str();
	}

	std::string result;
	for (size_t index = 0; index < stages.size(); ++index)
	{
		if (index != 0)
		{
			result += "|";
		}
		result += stages[index];
	}
	return result;
}

bool binding_matches(const LayoutBindingSignature &first, const LayoutBindingSignature &second)
{
	return first.binding == second.binding && first.descriptor_type == second.descriptor_type &&
	       first.stage_flags == second.stage_flags && first.descriptor_count == second.descriptor_count &&
	       first.binding_flags == second.binding_flags;
}

std::string binding_short_description(const LayoutBindingSignature &binding)
{
	std::ostringstream stream;
	stream << "b" << binding.binding << ":" << descriptor_type_name(binding.descriptor_type) << "["
	       << stage_flags_name(binding.stage_flags) << "]";
	if (binding.descriptor_count > 1)
	{
		stream << "x" << binding.descriptor_count;
	}
	if (binding.binding_flags != 0)
	{
		stream << "{flags=0x" << std::hex << binding.binding_flags << std::dec << "}";
	}
	return stream.str();
}

std::string push_range_short_description(const PushConstantRangeSignature &range)
{
	std::ostringstream stream;
	stream << stage_flags_name(range.stage_flags) << "@" << range.offset << "+" << range.size;
	return stream.str();
}

std::string decimal_id(uint64_t id)
{
	return std::to_string(id);
}

std::string hex_digest(uint64_t digest)
{
	std::ostringstream stream;
	stream << "0x" << std::hex << std::setw(16) << std::setfill('0') << digest << std::dec;
	return stream.str();
}

std::string pad_right(const std::string &text, size_t width)
{
	if (text.size() >= width)
	{
		return text;
	}
	return text + std::string(width - text.size(), ' ');
}
}        // namespace

bool LayoutBindingSignature::operator==(const LayoutBindingSignature &other) const
{
	return std::tie(binding, descriptor_type, stage_flags, descriptor_count, binding_flags) ==
	       std::tie(
	           other.binding, other.descriptor_type, other.stage_flags, other.descriptor_count, other.binding_flags);
}

bool LayoutBindingSignature::operator!=(const LayoutBindingSignature &other) const
{
	return !(*this == other);
}

bool LayoutSetSignature::operator==(const LayoutSetSignature &other) const
{
	return set_index == other.set_index && bindings == other.bindings;
}

bool PushConstantRangeSignature::operator==(const PushConstantRangeSignature &other) const
{
	return std::tie(stage_flags, offset, size) == std::tie(other.stage_flags, other.offset, other.size);
}

bool PushConstantRangeSignature::operator<(const PushConstantRangeSignature &other) const
{
	return std::tie(stage_flags, offset, size) < std::tie(other.stage_flags, other.offset, other.size);
}

void PipelineLayoutSignature::normalize()
{
	std::sort(sets.begin(), sets.end(), [](const LayoutSetSignature &first, const LayoutSetSignature &second) {
		return first.set_index < second.set_index;
	});

	for (auto &set : sets)
	{
		std::sort(set.bindings.begin(),
		          set.bindings.end(),
		          [](const LayoutBindingSignature &first, const LayoutBindingSignature &second) {
			          if (first.binding != second.binding)
			          {
				          return first.binding < second.binding;
			          }
			          return first.descriptor_type < second.descriptor_type;
		          });
	}

	std::sort(push_constant_ranges.begin(), push_constant_ranges.end());
}

bool PipelineLayoutSignature::empty() const
{
	return sets.empty() && push_constant_ranges.empty();
}

std::string PipelineLayoutSignature::canonical_key() const
{
	// Encode a canonical ordering even if the caller built the signature with
	// bindings/sets in arbitrary order; digests must be insertion-order independent.
	PipelineLayoutSignature canonical = *this;
	canonical.normalize();

	std::string key;
	key.reserve(32 + canonical.sets.size() * 16 + canonical.push_constant_ranges.size() * 12);

	append_u32(key, 1u);        // signature format version
	append_u32(key, static_cast<uint32_t>(canonical.sets.size()));

	for (const auto &set : canonical.sets)
	{
		append_u32(key, set.set_index);
		append_u32(key, static_cast<uint32_t>(set.bindings.size()));
		for (const auto &binding : set.bindings)
		{
			append_u32(key, binding.binding);
			append_u32(key, binding.descriptor_type);
			append_u32(key, binding.stage_flags);
			append_u32(key, binding.descriptor_count);
			append_u32(key, binding.binding_flags);
		}
	}

	append_u32(key, static_cast<uint32_t>(canonical.push_constant_ranges.size()));
	for (const auto &range : canonical.push_constant_ranges)
	{
		append_u32(key, range.stage_flags);
		append_u32(key, range.offset);
		append_u32(key, range.size);
	}

	return key;
}

uint64_t PipelineLayoutSignature::digest() const
{
	return fnv1a_64(canonical_key());
}

std::string PipelineLayoutSignature::describe() const
{
	std::ostringstream stream;
	if (sets.empty() && push_constant_ranges.empty())
	{
		stream << "<empty-layout>";
		return stream.str();
	}

	for (size_t set_index = 0; set_index < sets.size(); ++set_index)
	{
		const auto &set = sets[set_index];
		if (set_index != 0)
		{
			stream << " ";
		}
		stream << "set" << set.set_index << "{";
		for (size_t binding_index = 0; binding_index < set.bindings.size(); ++binding_index)
		{
			if (binding_index != 0)
			{
				stream << ",";
			}
			stream << binding_short_description(set.bindings[binding_index]);
		}
		stream << "}";
	}

	if (!push_constant_ranges.empty())
	{
		stream << " push[";
		for (size_t index = 0; index < push_constant_ranges.size(); ++index)
		{
			if (index != 0)
			{
				stream << ",";
			}
			stream << push_range_short_description(push_constant_ranges[index]);
		}
		stream << "]";
	}

	return stream.str();
}

LayoutCompatibilityReport analyze_layout_compatibility(const PipelineLayoutSignature &first_input,
                                                       const PipelineLayoutSignature &second_input)
{
	PipelineLayoutSignature first  = first_input;
	PipelineLayoutSignature second = second_input;
	first.normalize();
	second.normalize();

	LayoutCompatibilityReport report;
	report.push_constants_match = (first.push_constant_ranges == second.push_constant_ranges);

	std::map<uint32_t, const LayoutSetSignature *> first_sets;
	std::map<uint32_t, const LayoutSetSignature *> second_sets;
	for (const auto &set : first.sets)
	{
		first_sets.emplace(set.set_index, &set);
	}
	for (const auto &set : second.sets)
	{
		second_sets.emplace(set.set_index, &set);
	}

	std::set<uint32_t> set_indices;
	for (const auto &entry : first_sets)
	{
		set_indices.insert(entry.first);
	}
	for (const auto &entry : second_sets)
	{
		set_indices.insert(entry.first);
	}

	bool coverage_equal      = true;
	bool first_covers_second = true;
	bool second_covers_first = true;

	for (uint32_t set_index : set_indices)
	{
		const LayoutSetSignature *first_set  = nullptr;
		const LayoutSetSignature *second_set = nullptr;
		if (auto it = first_sets.find(set_index); it != first_sets.end())
		{
			first_set = it->second;
		}
		if (auto it = second_sets.find(set_index); it != second_sets.end())
		{
			second_set = it->second;
		}

		if (first_set == nullptr)
		{
			coverage_equal      = false;
			first_covers_second = false;
			report.differences.push_back(
			    {LayoutDifferenceKind::ExtraSet,
				 set_index,
				 0,
				 "set " + std::to_string(set_index) + " is covered only by the second layout"});
			continue;
		}
		if (second_set == nullptr)
		{
			coverage_equal      = false;
			second_covers_first = false;
			report.differences.push_back({LayoutDifferenceKind::ExtraSet,
			                              set_index,
			                              0,
			                              "set " + std::to_string(set_index) + " is covered only by the first layout"});
			continue;
		}

		std::map<uint32_t, const LayoutBindingSignature *> first_bindings;
		std::map<uint32_t, const LayoutBindingSignature *> second_bindings;
		for (const auto &binding : first_set->bindings)
		{
			first_bindings.emplace(binding.binding, &binding);
		}
		for (const auto &binding : second_set->bindings)
		{
			second_bindings.emplace(binding.binding, &binding);
		}

		std::set<uint32_t> binding_indices;
		for (const auto &entry : first_bindings)
		{
			binding_indices.insert(entry.first);
		}
		for (const auto &entry : second_bindings)
		{
			binding_indices.insert(entry.first);
		}

		for (uint32_t binding_index : binding_indices)
		{
			const LayoutBindingSignature *first_binding  = nullptr;
			const LayoutBindingSignature *second_binding = nullptr;
			if (auto it = first_bindings.find(binding_index); it != first_bindings.end())
			{
				first_binding = it->second;
			}
			if (auto it = second_bindings.find(binding_index); it != second_bindings.end())
			{
				second_binding = it->second;
			}

			if (first_binding == nullptr)
			{
				coverage_equal      = false;
				first_covers_second = false;
				report.differences.push_back(
				    {LayoutDifferenceKind::ExtraBinding,
					 set_index,
					 binding_index,
					 "set " + std::to_string(set_index) + " binding " + std::to_string(binding_index) +
					     " is covered only by the second layout (" + binding_short_description(*second_binding) + ")"});
				continue;
			}
			if (second_binding == nullptr)
			{
				coverage_equal      = false;
				second_covers_first = false;
				report.differences.push_back(
				    {LayoutDifferenceKind::ExtraBinding,
					 set_index,
					 binding_index,
					 "set " + std::to_string(set_index) + " binding " + std::to_string(binding_index) +
					     " is covered only by the first layout (" + binding_short_description(*first_binding) + ")"});
				continue;
			}

			if (!binding_matches(*first_binding, *second_binding))
			{
				coverage_equal      = false;
				first_covers_second = false;
				second_covers_first = false;
				std::ostringstream message;
				message << "set " << set_index << " binding " << binding_index << " descriptor mismatch: first ["
				        << binding_short_description(*first_binding) << "] vs second ["
				        << binding_short_description(*second_binding) << "]";
				report.differences.push_back(
				    {LayoutDifferenceKind::BindingDescriptorMismatch, set_index, binding_index, message.str()});
			}
		}
	}

	if (!report.push_constants_match)
	{
		report.differences.push_back(
		    {LayoutDifferenceKind::PushConstantRangeMismatch,
			 0,
			 0,
			 "push constant ranges differ: first [" + first.describe() + "] vs second [" + second.describe() + "]"});
	}

	report.set_binding_coverage_equal = coverage_equal;
	if (coverage_equal)
	{
		report.coverage = LayoutCoverage::Equal;
	}
	else if (first_covers_second)
	{
		report.coverage = LayoutCoverage::ACoversB;
	}
	else if (second_covers_first)
	{
		report.coverage = LayoutCoverage::BCoversA;
	}
	else
	{
		report.coverage = LayoutCoverage::Different;
	}

	report.group_compatible = coverage_equal && report.push_constants_match;
	return report;
}

bool are_layouts_compatible(const PipelineLayoutSignature &first, const PipelineLayoutSignature &second)
{
	return analyze_layout_compatibility(first, second).group_compatible;
}

bool signature_covers(const PipelineLayoutSignature &covering, const PipelineLayoutSignature &covered)
{
	const auto report = analyze_layout_compatibility(covering, covered);
	return report.set_binding_coverage_equal || report.coverage == LayoutCoverage::ACoversB;
}

std::string LayoutCompatibilityReport::describe() const
{
	std::ostringstream stream;
	stream << "compatible=" << (group_compatible ? "yes" : "no") << ", coverage=" << static_cast<int>(coverage)
	       << ", set/binding-equal=" << (set_binding_coverage_equal ? "yes" : "no")
	       << ", push-constants-match=" << (push_constants_match ? "yes" : "no");
	for (const auto &difference : differences)
	{
		stream << "\n  - " << difference.message;
	}
	return stream.str();
}

PipelineLayoutCompatibilityTable::PipelineLayoutCompatibilityTable(CompatibilityGroupPolicy policy) : policy_{policy}
{}

void PipelineLayoutCompatibilityTable::refresh_groups_view()
{
	groups_view_.clear();
	groups_view_.reserve(group_states_.size());
	for (const auto &state : group_states_)
	{
		groups_view_.push_back(state.info);
	}
}

PipelineLayoutCompatibilityTable::GroupState &PipelineLayoutCompatibilityTable::ensure_group(
    const PipelineLayoutSignature &signature, const std::string &key, uint64_t digest)
{
	if (auto key_it = key_to_group_id_.find(key); key_it != key_to_group_id_.end())
	{
		const size_t index = group_id_index_.at(key_it->second);
		return group_states_[index];
	}

	GroupState state;
	state.info.id               = next_group_id_++;
	state.info.signature_digest = digest;
	state.info.signature        = signature;
	const uint32_t group_id     = state.info.id;

	group_states_.push_back(std::move(state));
	const size_t index = group_states_.size() - 1;
	key_to_group_id_.emplace(key, group_id);
	group_id_index_.emplace(group_id, index);
	return group_states_[index];
}

ReuseSuggestion PipelineLayoutCompatibilityTable::make_suggestion(ReuseAction       action,
                                                                  uint32_t          group_id,
                                                                  uint64_t          pipeline_id,
                                                                  uint64_t          layout_id,
                                                                  const GroupState &group,
                                                                  std::string       message) const
{
	ReuseSuggestion suggestion;
	suggestion.action               = action;
	suggestion.group_id             = group_id;
	suggestion.pipeline_id          = pipeline_id;
	suggestion.layout_id            = layout_id;
	suggestion.group_pipeline_count = static_cast<uint32_t>(group.info.pipeline_ids.size());
	suggestion.max_group_pipelines  = policy_.max_group_pipelines;
	suggestion.message              = std::move(message);
	return suggestion;
}

void PipelineLayoutCompatibilityTable::append_suggestion(const ReuseSuggestion &suggestion)
{
	suggestions_.push_back(suggestion);
}

void PipelineLayoutCompatibilityTable::evaluate_oversize(GroupState &group, PipelineGroupingResult &result)
{
	if (policy_.max_group_pipelines == 0)
	{
		return;
	}
	if (group.info.pipeline_ids.size() <= policy_.max_group_pipelines || group.oversize_notice_emitted)
	{
		return;
	}

	group.info.oversized          = true;
	group.oversize_notice_emitted = true;

	std::ostringstream message;
	message << "Compatibility group #" << group.info.id << " now holds " << group.info.pipeline_ids.size()
	        << " pipelines, exceeding the configured guard of " << policy_.max_group_pipelines
	        << ". Confirm the signatures were not over-merged and consider splitting the group by usage; "
	           "very large groups are harder to audit and the reuse benefit no longer grows with size.";

	ReuseSuggestion notice = make_suggestion(ReuseAction::SplitOversizedGroup,
	                                         group.info.id,
	                                         result.row.pipeline_id,
	                                         result.row.layout_id,
	                                         group,
	                                         message.str());
	result.notices.push_back(notice);
	append_suggestion(notice);
}

PipelineGroupingResult PipelineLayoutCompatibilityTable::register_pipeline(const PipelineCreationRecord &record)
{
	std::lock_guard<std::mutex> lock(mutex_);

	PipelineGroupingResult result;
	result.row.pipeline_id   = record.pipeline_id;
	result.row.pipeline_name = record.pipeline_name;
	result.row.layout_id     = record.layout_id;
	result.row.layout_name   = record.layout_name;

	// Re-registration of the same pipeline object (e.g. cache replay or a cache hit)
	// must not create duplicate table rows or suggestions.
	if (auto existing_it = pipeline_row_index_.find(record.pipeline_id); existing_it != pipeline_row_index_.end())
	{
		result.row      = rows_[existing_it->second];
		result.group_id = result.row.group_id;
		return result;
	}

	PipelineLayoutSignature signature = record.signature;
	signature.normalize();
	const std::string key           = signature.canonical_key();
	const uint64_t    digest        = signature.digest();
	const bool        created_group = key_to_group_id_.find(key) == key_to_group_id_.end();

	GroupState    &group    = ensure_group(signature, key, digest);
	const uint32_t group_id = group.info.id;

	result.group_id             = group_id;
	result.created_group        = created_group;
	result.row.signature        = signature;
	result.row.signature_digest = digest;
	result.row.group_id         = group_id;
	result.row.sequence         = ++sequence_;

	const size_t layout_pipeline_count_before = record.layout_id != 0 ? layout_pipeline_counts_[record.layout_id] : 0;
	result.reused_layout_instance             = layout_pipeline_count_before > 0;

	if (record.layout_id != 0)
	{
		if (group.layout_id_set.insert(record.layout_id).second)
		{
			group.info.layout_ids.push_back(record.layout_id);
		}
		known_layout_ids_.insert(record.layout_id);
		layout_group_id_[record.layout_id] = group_id;
		if (group.info.canonical_layout_id == 0)
		{
			group.info.canonical_layout_id   = record.layout_id;
			group.info.canonical_layout_name = record.layout_name;
		}
	}

	group.pipeline_id_set.insert(record.pipeline_id);
	group.info.pipeline_ids.push_back(record.pipeline_id);

	rows_.push_back(result.row);
	pipeline_row_index_.emplace(record.pipeline_id, rows_.size() - 1);
	if (record.layout_id != 0)
	{
		++layout_pipeline_counts_[record.layout_id];
	}

	ReuseAction action;
	std::string message;
	if (created_group)
	{
		action = ReuseAction::CreateGroupAndLayout;
		std::ostringstream stream;
		stream << "Created compatibility group #" << group_id << " for pipeline " << record.pipeline_id;
		if (!record.pipeline_name.empty())
		{
			stream << " (" << record.pipeline_name << ")";
		}
		stream << " with signature digest " << hex_digest(digest) << ". Layout instance " << record.layout_id
		       << (record.layout_name.empty() ? "" : " (" + record.layout_name + ")")
		       << " is the canonical reuse target for this group.";
		message = stream.str();
	}
	else if (layout_pipeline_count_before > 0)
	{
		action = ReuseAction::ReuseSharedLayoutInstance;
		std::ostringstream stream;
		stream << "Pipeline " << record.pipeline_id;
		if (!record.pipeline_name.empty())
		{
			stream << " (" << record.pipeline_name << ")";
		}
		stream << " reuses layout instance " << record.layout_id << ", already used by " << layout_pipeline_count_before
		       << " earlier pipeline(s) in compatibility group #" << group_id
		       << "; descriptor sets bound against this layout stay valid.";
		message = stream.str();
	}
	else if (record.layout_id != 0 && group.info.canonical_layout_id != 0 &&
	         record.layout_id != group.info.canonical_layout_id)
	{
		action = ReuseAction::ReuseCompatibleLayout;
		std::ostringstream stream;
		stream << "Pipeline " << record.pipeline_id;
		if (!record.pipeline_name.empty())
		{
			stream << " (" << record.pipeline_name << ")";
		}
		stream << " uses a distinct layout instance " << record.layout_id
		       << " whose signature matches compatibility group #" << group_id << " (digest " << hex_digest(digest)
		       << "); reuse the canonical layout instance " << group.info.canonical_layout_id
		       << " instead so descriptor bindings and resource sets can be shared without rebinding.";
		message = stream.str();
	}
	else
	{
		action = ReuseAction::ReuseSharedLayoutInstance;
		std::ostringstream stream;
		stream << "Pipeline " << record.pipeline_id;
		if (!record.pipeline_name.empty())
		{
			stream << " (" << record.pipeline_name << ")";
		}
		stream << " references the canonical layout instance " << group.info.canonical_layout_id
		       << " of compatibility group #" << group_id
		       << "; every pipeline with this signature should share that layout and its bound descriptor sets.";
		message = stream.str();
	}

	result.suggestion =
	    make_suggestion(action, group_id, record.pipeline_id, record.layout_id, group, std::move(message));
	append_suggestion(result.suggestion);

	evaluate_oversize(group, result);
	refresh_groups_view();
	return result;
}

GroupingBatchReport
    PipelineLayoutCompatibilityTable::register_pipelines(const std::vector<PipelineCreationRecord> &records)
{
	GroupingBatchReport report;
	report.pipelines = records.size();
	report.group_ids.reserve(records.size());

	for (const auto &record : records)
	{
		const PipelineGroupingResult result = register_pipeline(record);
		report.group_ids.push_back(result.group_id);
		if (result.created_group)
		{
			++report.new_groups;
		}
		else
		{
			++report.joined_groups;
		}
		if (result.suggestion.action == ReuseAction::ReuseCompatibleLayout ||
		    result.suggestion.action == ReuseAction::ReuseSharedLayoutInstance)
		{
			++report.reuse_suggestions;
		}
		for (const auto &notice : result.notices)
		{
			if (notice.action == ReuseAction::SplitOversizedGroup)
			{
				++report.oversized_groups;
			}
		}
	}

	return report;
}

uint32_t PipelineLayoutCompatibilityTable::register_layout_instance(uint64_t                       layout_id,
                                                                    const PipelineLayoutSignature &signature_input,
                                                                    const std::string             &layout_name)
{
	std::lock_guard<std::mutex> lock(mutex_);

	if (layout_id != 0)
	{
		if (auto it = layout_group_id_.find(layout_id); it != layout_group_id_.end())
		{
			return it->second;
		}
	}

	PipelineLayoutSignature signature = signature_input;
	signature.normalize();
	const std::string key      = signature.canonical_key();
	const uint64_t    digest   = signature.digest();
	GroupState       &group    = ensure_group(signature, key, digest);
	const uint32_t    group_id = group.info.id;

	if (layout_id != 0)
	{
		group.layout_id_set.insert(layout_id);
		group.info.layout_ids.push_back(layout_id);
		known_layout_ids_.insert(layout_id);
		layout_group_id_[layout_id] = group_id;
		if (group.info.canonical_layout_id == 0)
		{
			group.info.canonical_layout_id   = layout_id;
			group.info.canonical_layout_name = layout_name;
		}
	}

	refresh_groups_view();
	return group_id;
}

const CompatibilityGroup *PipelineLayoutCompatibilityTable::find_group(uint32_t group_id) const
{
	for (const auto &group : groups_view_)
	{
		if (group.id == group_id)
		{
			return &group;
		}
	}
	return nullptr;
}

const PipelineLayoutTableRow *PipelineLayoutCompatibilityTable::find_row(uint64_t pipeline_id) const
{
	auto it = pipeline_row_index_.find(pipeline_id);
	if (it == pipeline_row_index_.end())
	{
		return nullptr;
	}
	return &rows_[it->second];
}

LayoutCompatibilityReport PipelineLayoutCompatibilityTable::check_pipelines(uint64_t first_pipeline,
                                                                            uint64_t second_pipeline) const
{
	std::lock_guard<std::mutex> lock(mutex_);
	auto                        first_it  = pipeline_row_index_.find(first_pipeline);
	auto                        second_it = pipeline_row_index_.find(second_pipeline);
	if (first_it == pipeline_row_index_.end() || second_it == pipeline_row_index_.end())
	{
		throw std::out_of_range("PipelineLayoutCompatibilityTable::check_pipelines: unknown pipeline id");
	}
	return analyze_layout_compatibility(rows_[first_it->second].signature, rows_[second_it->second].signature);
}

LayoutCompatibilityReport PipelineLayoutCompatibilityTable::check_layouts(uint64_t first_layout,
                                                                          uint64_t second_layout) const
{
	std::lock_guard<std::mutex> lock(mutex_);
	auto                        first_it  = layout_group_id_.find(first_layout);
	auto                        second_it = layout_group_id_.find(second_layout);
	if (first_it == layout_group_id_.end() || second_it == layout_group_id_.end())
	{
		throw std::out_of_range("PipelineLayoutCompatibilityTable::check_layouts: unknown layout id");
	}
	const GroupState &first_group  = group_states_[group_id_index_.at(first_it->second)];
	const GroupState &second_group = group_states_[group_id_index_.at(second_it->second)];
	return analyze_layout_compatibility(first_group.info.signature, second_group.info.signature);
}

std::vector<ReuseSuggestion> PipelineLayoutCompatibilityTable::build_coverage_suggestions() const
{
	std::lock_guard<std::mutex>  lock(mutex_);
	std::vector<ReuseSuggestion> advice;

	for (size_t first = 0; first < group_states_.size(); ++first)
	{
		for (size_t second = first + 1; second < group_states_.size(); ++second)
		{
			const GroupState &first_group  = group_states_[first];
			const GroupState &second_group = group_states_[second];
			const auto report = analyze_layout_compatibility(first_group.info.signature, second_group.info.signature);

			const GroupState *covering_group = nullptr;
			const GroupState *covered_group  = nullptr;
			if (report.coverage == LayoutCoverage::ACoversB)
			{
				covering_group = &first_group;
				covered_group  = &second_group;
			}
			else if (report.coverage == LayoutCoverage::BCoversA)
			{
				covering_group = &second_group;
				covered_group  = &first_group;
			}
			else
			{
				continue;
			}

			std::ostringstream message;
			message << "Group #" << covering_group->info.id << " coverage-covers group #" << covered_group->info.id
			        << " by set/binding (" << report.differences.size() << " coverage difference(s)); push constants "
			        << (report.push_constants_match ? "match" : "differ")
			        << ". Review whether the smaller signature can be consolidated into the covering one or "
			           "whether the extra bindings are genuinely unused.";

			ReuseSuggestion suggestion;
			suggestion.action               = ReuseAction::ReviewCoverageConsolidation;
			suggestion.group_id             = covering_group->info.id;
			suggestion.layout_id            = covering_group->info.canonical_layout_id;
			suggestion.group_pipeline_count = static_cast<uint32_t>(covering_group->info.pipeline_ids.size());
			suggestion.max_group_pipelines  = policy_.max_group_pipelines;
			suggestion.message              = message.str();
			advice.push_back(std::move(suggestion));
		}
	}

	return advice;
}

std::vector<std::string> PipelineLayoutCompatibilityTable::check_integrity() const
{
	std::lock_guard<std::mutex> lock(mutex_);
	std::vector<std::string>    issues;

	for (const auto &row : rows_)
	{
		if (group_id_index_.find(row.group_id) == group_id_index_.end())
		{
			issues.push_back("row pipeline " + decimal_id(row.pipeline_id) + " references missing group " +
			                 std::to_string(row.group_id));
			continue;
		}
		if (row.signature.digest() != row.signature_digest)
		{
			issues.push_back("row pipeline " + decimal_id(row.pipeline_id) + " has a signature digest mismatch");
		}
		const GroupState &group = group_states_[group_id_index_.at(row.group_id)];
		if (group.info.signature_digest != row.signature_digest)
		{
			issues.push_back("row pipeline " + decimal_id(row.pipeline_id) + " digest does not match group " +
			                 std::to_string(row.group_id));
		}
	}

	for (const auto &[key, group_id] : key_to_group_id_)
	{
		if (group_id_index_.find(group_id) == group_id_index_.end())
		{
			issues.push_back("canonical key maps to missing group " + std::to_string(group_id));
		}
		(void) key;
	}

	for (const auto &group : group_states_)
	{
		if (group.info.pipeline_ids.size() != group.pipeline_id_set.size())
		{
			issues.push_back("group " + std::to_string(group.info.id) + " pipeline id list/set size mismatch");
		}
		if (group.info.layout_ids.size() != group.layout_id_set.size())
		{
			issues.push_back("group " + std::to_string(group.info.id) + " layout id list/set size mismatch");
		}
		for (uint64_t pipeline_id : group.info.pipeline_ids)
		{
			auto row_it = pipeline_row_index_.find(pipeline_id);
			if (row_it == pipeline_row_index_.end())
			{
				issues.push_back("group " + std::to_string(group.info.id) + " lists unknown pipeline " +
				                 decimal_id(pipeline_id));
			}
			else if (rows_[row_it->second].group_id != group.info.id)
			{
				issues.push_back("pipeline " + decimal_id(pipeline_id) + " membership disagrees with its row");
			}
		}
	}

	return issues;
}

CompatibilityTableStats PipelineLayoutCompatibilityTable::stats() const
{
	std::lock_guard<std::mutex> lock(mutex_);
	CompatibilityTableStats     result;
	result.pipeline_rows        = rows_.size();
	result.distinct_layouts     = known_layout_ids_.size();
	result.compatibility_groups = group_states_.size();
	result.oversized_groups     = 0;

	std::unordered_map<uint64_t, size_t> layout_reference_counts;
	for (const auto &row : rows_)
	{
		if (row.layout_id != 0)
		{
			++layout_reference_counts[row.layout_id];
		}
	}
	for (const auto &[layout_id, count] : layout_reference_counts)
	{
		(void) layout_id;
		if (count > 1)
		{
			result.reused_layout_references += count - 1;
		}
	}

	for (const auto &group : group_states_)
	{
		if (group.info.oversized)
		{
			++result.oversized_groups;
		}
	}
	return result;
}

std::string PipelineLayoutCompatibilityTable::format_table() const
{
	std::lock_guard<std::mutex> lock(mutex_);

	const std::string header_sequence  = "SEQ";
	const std::string header_pipeline  = "PIPELINE_ID";
	const std::string header_name      = "PIPELINE_NAME";
	const std::string header_layout    = "LAYOUT_ID";
	const std::string header_group     = "GROUP";
	const std::string header_digest    = "SIGNATURE_DIGEST";
	const std::string header_signature = "LAYOUT_SIGNATURE (sets/bindings + push constants)";

	size_t width_sequence  = header_sequence.size();
	size_t width_pipeline  = header_pipeline.size();
	size_t width_name      = header_name.size();
	size_t width_layout    = header_layout.size();
	size_t width_group     = header_group.size();
	size_t width_digest    = header_digest.size();
	size_t width_signature = header_signature.size();

	struct FormattedRow
	{
		std::string sequence;
		std::string pipeline;
		std::string name;
		std::string layout;
		std::string group;
		std::string digest;
		std::string signature;
	};

	std::vector<FormattedRow> formatted;
	formatted.reserve(rows_.size());
	for (const auto &row : rows_)
	{
		FormattedRow entry;
		entry.sequence  = std::to_string(row.sequence);
		entry.pipeline  = decimal_id(row.pipeline_id);
		entry.name      = row.pipeline_name;
		entry.layout    = decimal_id(row.layout_id);
		entry.group     = std::to_string(row.group_id);
		entry.digest    = hex_digest(row.signature_digest);
		entry.signature = row.signature.describe();
		width_sequence  = std::max(width_sequence, entry.sequence.size());
		width_pipeline  = std::max(width_pipeline, entry.pipeline.size());
		width_name      = std::max(width_name, entry.name.size());
		width_layout    = std::max(width_layout, entry.layout.size());
		width_group     = std::max(width_group, entry.group.size());
		width_digest    = std::max(width_digest, entry.digest.size());
		width_signature = std::max(width_signature, entry.signature.size());
		formatted.push_back(std::move(entry));
	}

	std::ostringstream output;
	output << "Pipeline - Layout Signature - Compatibility Group table (" << rows_.size() << " rows, "
	       << group_states_.size() << " groups)\n";
	output << pad_right(header_sequence, width_sequence) << "  " << pad_right(header_pipeline, width_pipeline) << "  "
	       << pad_right(header_name, width_name) << "  " << pad_right(header_layout, width_layout) << "  "
	       << pad_right(header_group, width_group) << "  " << pad_right(header_digest, width_digest) << "  "
	       << header_signature << '\n';

	const size_t total_width =
	    width_sequence + width_pipeline + width_name + width_layout + width_group + width_digest + 12 + width_signature;
	output << std::string(total_width, '-') << '\n';

	for (const auto &entry : formatted)
	{
		output << pad_right(entry.sequence, width_sequence) << "  " << pad_right(entry.pipeline, width_pipeline) << "  "
		       << pad_right(entry.name, width_name) << "  " << pad_right(entry.layout, width_layout) << "  "
		       << pad_right(entry.group, width_group) << "  " << pad_right(entry.digest, width_digest) << "  "
		       << entry.signature << '\n';
	}

	return output.str();
}

std::string PipelineLayoutCompatibilityTable::format_groups() const
{
	std::lock_guard<std::mutex> lock(mutex_);
	std::ostringstream          output;
	output << "Compatibility groups (" << group_states_.size() << ")\n";
	for (const auto &state : group_states_)
	{
		const auto &group = state.info;
		output << "Group #" << group.id << " digest=" << hex_digest(group.signature_digest)
		       << " pipelines=" << group.pipeline_ids.size() << " layouts=" << group.layout_ids.size()
		       << " canonical_layout=" << group.canonical_layout_id << (group.oversized ? " OVERSIZED" : "") << '\n';
		output << "  signature: " << group.signature.describe() << '\n';
		output << "  pipeline ids:";
		for (uint64_t id : group.pipeline_ids)
		{
			output << ' ' << id;
		}
		output << '\n';
		output << "  layout ids:";
		for (uint64_t id : group.layout_ids)
		{
			output << ' ' << id;
		}
		output << '\n';
	}
	return output.str();
}

void PipelineLayoutCompatibilityTable::set_policy(const CompatibilityGroupPolicy &policy)
{
	std::lock_guard<std::mutex> lock(mutex_);
	policy_ = policy;
}

void PipelineLayoutCompatibilityTable::clear()
{
	std::lock_guard<std::mutex> lock(mutex_);
	rows_.clear();
	group_states_.clear();
	groups_view_.clear();
	key_to_group_id_.clear();
	group_id_index_.clear();
	pipeline_row_index_.clear();
	layout_group_id_.clear();
	known_layout_ids_.clear();
	layout_pipeline_counts_.clear();
	suggestions_.clear();
	sequence_      = 0;
	next_group_id_ = 1;
}
}        // namespace vkb
