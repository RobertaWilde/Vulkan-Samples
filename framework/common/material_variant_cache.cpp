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

#include "common/material_variant_cache.h"

#include <algorithm>
#include <utility>

namespace vkb
{
namespace
{
constexpr uint32_t cache_magic   = 0x4D564341;        // "MVCA"
constexpr uint32_t cache_version = 1U;

constexpr std::size_t header_size   = sizeof(uint32_t) * 5U;        // magic, version, major, minor, patch
constexpr std::size_t checksum_size = sizeof(uint64_t);
constexpr std::size_t entry_min_size =
    sizeof(uint32_t) +        // name length
    sizeof(uint32_t) +        // macro count
    sizeof(uint64_t) +        // pipeline state hash
    sizeof(uint64_t) +        // pipeline
    sizeof(int64_t) +         // compile time
    sizeof(uint32_t) * 3U +   // row driver version
    sizeof(uint64_t);         // resource key

uint64_t checksum(const uint8_t *data, std::size_t size)
{
	uint64_t result = 0xCBF29CE484222325ULL;
	for (std::size_t i = 0; i < size; ++i)
	{
		result ^= data[i];
		result *= 0x100000001B3ULL;
	}
	return result;
}

void append_u32(std::vector<uint8_t> &out, uint32_t value)
{
	for (std::size_t i = 0; i < sizeof(value); ++i)
	{
		out.push_back(static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU));
	}
}

void append_u64(std::vector<uint8_t> &out, uint64_t value)
{
	for (std::size_t i = 0; i < sizeof(value); ++i)
	{
		out.push_back(static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU));
	}
}

void append_i64(std::vector<uint8_t> &out, int64_t value)
{
	append_u64(out, static_cast<uint64_t>(value));
}

void append_string(std::vector<uint8_t> &out, const std::string &value)
{
	append_u32(out, static_cast<uint32_t>(value.size()));
	out.insert(out.end(), value.begin(), value.end());
}

bool read_u32(const std::vector<uint8_t> &data, std::size_t &offset, uint32_t &value)
{
	if (offset > data.size() || data.size() - offset < sizeof(uint32_t))
	{
		return false;
	}

	value = 0;
	for (std::size_t i = 0; i < sizeof(value); ++i)
	{
		value |= static_cast<uint32_t>(data[offset + i]) << (i * 8U);
	}
	offset += sizeof(value);
	return true;
}

bool read_u64(const std::vector<uint8_t> &data, std::size_t &offset, uint64_t &value)
{
	if (offset > data.size() || data.size() - offset < sizeof(uint64_t))
	{
		return false;
	}

	value = 0;
	for (std::size_t i = 0; i < sizeof(value); ++i)
	{
		value |= static_cast<uint64_t>(data[offset + i]) << (i * 8U);
	}
	offset += sizeof(value);
	return true;
}

bool read_i64(const std::vector<uint8_t> &data, std::size_t &offset, int64_t &value)
{
	uint64_t raw = 0;
	if (!read_u64(data, offset, raw))
	{
		return false;
	}
	value = static_cast<int64_t>(raw);
	return true;
}

bool read_string(const std::vector<uint8_t> &data, std::size_t &offset, std::string &value)
{
	uint32_t size = 0;
	if (!read_u32(data, offset, size))
	{
		return false;
	}
	if (offset > data.size() || data.size() - offset < size)
	{
		return false;
	}

	value.assign(data.begin() + static_cast<std::ptrdiff_t>(offset),
	             data.begin() + static_cast<std::ptrdiff_t>(offset + size));
	offset += size;
	return true;
}

uint64_t combine_u64(uint64_t seed, uint64_t value)
{
	value += 0x9E3779B97F4A7C15ULL;
	value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
	value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
	value ^= value >> 31U;

	seed ^= value + 0x9E3779B97F4A7C15ULL + (seed << 6U) + (seed >> 2U);
	return seed;
}
}        // namespace

MaterialVariantKey MaterialVariantKey::make(MaterialMacroMap      macros,
                                            uint64_t              pipeline_state_hash,
                                            MaterialDriverVersion driver_version,
                                            std::string           name)
{
	MaterialVariantKey key;
	key.name                = std::move(name);
	key.macros              = std::move(macros);
	key.pipeline_state_hash = pipeline_state_hash;
	key.driver_version      = driver_version;
	return key;
}

uint64_t MaterialVariantKey::hash() const
{
	uint64_t result = 0;
	result = combine_u64(result, static_cast<uint64_t>(name.size()));
	for (const auto &c : name)
	{
		result = combine_u64(result, static_cast<uint64_t>(static_cast<unsigned char>(c)));
	}

	result = combine_u64(result, static_cast<uint64_t>(macros.size()));
	for (const auto &[macro_name, macro_value] : macros)
	{
		result = combine_u64(result, static_cast<uint64_t>(macro_name.size()));
		for (const auto &c : macro_name)
		{
			result = combine_u64(result, static_cast<uint64_t>(static_cast<unsigned char>(c)));
		}
		result = combine_u64(result, static_cast<uint64_t>(macro_value.size()));
		for (const auto &c : macro_value)
		{
			result = combine_u64(result, static_cast<uint64_t>(static_cast<unsigned char>(c)));
		}
	}

	result = combine_u64(result, pipeline_state_hash);
	result = combine_u64(result, driver_version.pack());
	return result;
}

MaterialVariantCache::MaterialVariantCache(MaterialDriverVersion driver_version) :
    driver_version_{driver_version}
{
	table_.reserve(1024);
}

MaterialVariantLookupResult MaterialVariantCache::lookup(const MaterialVariantKey &key) const
{
	MaterialVariantLookupResult result;

	auto bucket_it = table_.find(key.hash());
	if (bucket_it == table_.end())
	{
		++stats_.misses;
		return result;
	}

	for (const auto &entry : bucket_it->second)
	{
		if (entry.key == key)
		{
			if (entry_is_valid(entry))
			{
				++stats_.hits;
				result.status = MaterialVariantLookupStatus::hit;
				result.entry  = &entry;
			}
			else
			{
				++stats_.invalid_entries;
				result.status = MaterialVariantLookupStatus::invalid;
				result.entry  = &entry;
			}
			return result;
		}
	}

	++stats_.misses;
	return result;
}

const MaterialVariantCacheEntry *MaterialVariantCache::find(const MaterialVariantKey &key) const
{
	auto result = lookup(key);
	return result.status == MaterialVariantLookupStatus::hit ? result.entry : nullptr;
}

MaterialVariantStoreStatus MaterialVariantCache::store(const MaterialVariantKey &key,
                                                       uint64_t                  pipeline,
                                                       TimePoint                 compile_time,
                                                       std::size_t               resource_key)
{
	if (pipeline == 0)
	{
		set_error("Cannot store a material variant with a null pipeline");
		return MaterialVariantStoreStatus::conflict;
	}

	if (key.driver_version != driver_version_)
	{
		set_error("Cannot store a material variant compiled by a different driver");
		return MaterialVariantStoreStatus::conflict;
	}

	auto &bucket = table_[key.hash()];

	for (auto &entry : bucket)
	{
		if (entry.key == key)
		{
			bool conflict = entry.pipeline != pipeline;
			if (conflict)
			{
				++stats_.conflicts;
			}

			entry.pipeline       = pipeline;
			entry.compile_time   = compile_time;
			entry.driver_version = driver_version_;
			entry.resource_key   = resource_key;

			return conflict ? MaterialVariantStoreStatus::conflict : MaterialVariantStoreStatus::updated;
		}
	}

	if (!bucket.empty())
	{
		// The hash put two different keys in the same bucket. Both are kept and
		// disambiguated by exact key comparison on lookup.
		++stats_.hash_bucket_collisions;
	}

	bucket.push_back(MaterialVariantCacheEntry{
	    .key            = key,
	    .pipeline       = pipeline,
	    .compile_time   = compile_time,
	    .driver_version = driver_version_,
	    .resource_key   = resource_key,
	});

	return MaterialVariantStoreStatus::inserted;
}

std::size_t MaterialVariantCache::invalidate(const MaterialVariantKey &key)
{
	auto bucket_it = table_.find(key.hash());
	if (bucket_it == table_.end())
	{
		return 0;
	}

	auto &bucket = bucket_it->second;
	auto  old_size = bucket.size();
	bucket.erase(std::remove_if(bucket.begin(), bucket.end(),
	                            [&key](const MaterialVariantCacheEntry &entry) { return entry.key == key; }),
	             bucket.end());

	std::size_t removed = old_size - bucket.size();
	if (bucket.empty())
	{
		table_.erase(bucket_it);
	}

	stats_.invalidations += removed;
	return removed;
}

std::size_t MaterialVariantCache::invalidate_all()
{
	std::size_t removed = size();
	table_.clear();
	stats_.invalidations += removed;
	return removed;
}

std::size_t MaterialVariantCache::update_driver_version(MaterialDriverVersion new_driver_version)
{
	if (new_driver_version == driver_version_)
	{
		return 0;
	}

	// A pipeline compiled by one driver must never be reused by another.
	std::size_t removed = size();
	table_.clear();
	driver_version_ = new_driver_version;
	stats_.invalidations += removed;
	return removed;
}

MaterialDriverVersion MaterialVariantCache::get_driver_version() const
{
	return driver_version_;
}

MaterialVariantKey MaterialVariantCache::make_key(MaterialMacroMap macros,
                                                  uint64_t         pipeline_state_hash,
                                                  std::string      name) const
{
	return MaterialVariantKey::make(std::move(macros), pipeline_state_hash, driver_version_, std::move(name));
}

std::size_t MaterialVariantCache::validate()
{
	std::size_t removed = 0;

	for (auto it = table_.begin(); it != table_.end();)
	{
		auto &bucket = it->second;
		auto  old_size = bucket.size();
		bucket.erase(std::remove_if(bucket.begin(), bucket.end(),
		                            [this](const MaterialVariantCacheEntry &entry) {
			                            return !entry_is_valid(entry);
		                            }),
		             bucket.end());

		removed += old_size - bucket.size();

		if (bucket.empty())
		{
			it = table_.erase(it);
		}
		else
		{
			++it;
		}
	}

	stats_.invalid_entries += removed;
	stats_.invalidations += removed;
	return removed;
}

void MaterialVariantCache::clear()
{
	table_.clear();
}

bool MaterialVariantCache::empty() const
{
	return table_.empty();
}

std::size_t MaterialVariantCache::size() const
{
	std::size_t total = 0;
	for (const auto &bucket : table_)
	{
		total += bucket.second.size();
	}
	return total;
}

std::size_t MaterialVariantCache::bucket_count() const
{
	return table_.size();
}

const MaterialVariantCacheStats &MaterialVariantCache::get_stats() const
{
	return stats_;
}

const std::string &MaterialVariantCache::get_last_error() const
{
	return last_error_;
}

const MaterialVariantTable &MaterialVariantCache::get_table() const
{
	return table_;
}

bool MaterialVariantCache::entry_is_valid(const MaterialVariantCacheEntry &entry) const
{
	return entry.pipeline != 0 &&
	       entry.key.driver_version == driver_version_ &&
	       entry.driver_version == driver_version_;
}

void MaterialVariantCache::set_error(std::string error) const
{
	last_error_ = std::move(error);
}

std::vector<uint8_t> MaterialVariantCache::serialize() const
{
	std::vector<uint8_t> out;
	out.reserve(header_size + size() * 64U + checksum_size);

	append_u32(out, cache_magic);
	append_u32(out, cache_version);
	append_u32(out, driver_version_.major);
	append_u32(out, driver_version_.minor);
	append_u32(out, driver_version_.patch);
	append_u32(out, static_cast<uint32_t>(size()));

	for (const auto &bucket : table_)
	{
		for (const auto &entry : bucket.second)
		{
			append_string(out, entry.key.name);
			append_u32(out, static_cast<uint32_t>(entry.key.macros.size()));
			for (const auto &[name, value] : entry.key.macros)
			{
				append_string(out, name);
				append_string(out, value);
			}

			append_u64(out, entry.key.pipeline_state_hash);
			append_u64(out, entry.pipeline);
			append_i64(out, static_cast<int64_t>(
			                   std::chrono::duration_cast<std::chrono::nanoseconds>(
			                       entry.compile_time.time_since_epoch())
			                       .count()));
			append_u32(out, entry.driver_version.major);
			append_u32(out, entry.driver_version.minor);
			append_u32(out, entry.driver_version.patch);
			append_u64(out, static_cast<uint64_t>(entry.resource_key));
		}
	}

	append_u64(out, checksum(out.data(), out.size()));
	return out;
}

bool MaterialVariantCache::deserialize(const std::vector<uint8_t> &data)
{
	MaterialVariantTable restored;
	std::string          error;

	if (!decode(data, restored, error))
	{
		++stats_.corruption_rejections;
		set_error(error);
		return false;
	}

	table_ = std::move(restored);
	last_error_.clear();
	return true;
}

bool MaterialVariantCache::decode(const std::vector<uint8_t> &data,
                                  MaterialVariantTable &table,
                                  std::string &error) const
{
	if (data.size() < header_size + checksum_size)
	{
		error = "Material variant cache is truncated";
		return false;
	}

	std::size_t checksum_offset = data.size() - checksum_size;
	uint64_t    stored_checksum = 0;
	{
		std::size_t offset = checksum_offset;
		if (!read_u64(data, offset, stored_checksum))
		{
			error = "Material variant cache checksum is missing";
			return false;
		}
	}

	if (checksum(data.data(), checksum_offset) != stored_checksum)
	{
		error = "Material variant cache checksum mismatch";
		return false;
	}

	std::size_t offset = 0;
	uint32_t magic     = 0;
	uint32_t version   = 0;
	uint32_t major     = 0;
	uint32_t minor     = 0;
	uint32_t patch     = 0;
	uint32_t count     = 0;

	if (!read_u32(data, offset, magic) || !read_u32(data, offset, version) ||
	    !read_u32(data, offset, major) || !read_u32(data, offset, minor) ||
	    !read_u32(data, offset, patch) || !read_u32(data, offset, count))
	{
		error = "Material variant cache header is malformed";
		return false;
	}

	if (magic != cache_magic)
	{
		error = "Material variant cache magic mismatch";
		return false;
	}

	if (version != cache_version)
	{
		error = "Material variant cache version mismatch";
		return false;
	}

	MaterialDriverVersion stored_driver;
	stored_driver.major = static_cast<uint16_t>(major);
	stored_driver.minor = static_cast<uint16_t>(minor);
	stored_driver.patch = static_cast<uint16_t>(patch);

	if (stored_driver != driver_version_)
	{
		error = "Material variant cache driver version mismatch";
		return false;
	}

	if (count > (checksum_offset - offset) / entry_min_size)
	{
		error = "Material variant cache entry count exceeds payload size";
		return false;
	}

	auto payload_remaining = [&]() -> std::size_t {
		return offset <= checksum_offset ? checksum_offset - offset : 0U;
	};

	table.reserve(std::max<std::size_t>(count, 1U));

	for (uint32_t i = 0; i < count; ++i)
	{
		MaterialVariantCacheEntry entry;

		if (!read_string(data, offset, entry.key.name))
		{
			error = "Material variant cache entry name is truncated";
			return false;
		}
		if (offset > checksum_offset)
		{
			error = "Material variant cache entry name exceeds payload";
			return false;
		}

		uint32_t macro_count = 0;
		if (!read_u32(data, offset, macro_count))
		{
			error = "Material variant cache macro count is missing";
			return false;
		}

		// Every macro needs at least two string lengths.
		if (macro_count > payload_remaining() / (sizeof(uint32_t) * 2U))
		{
			error = "Material variant cache macro count exceeds payload size";
			return false;
		}

		for (uint32_t macro_index = 0; macro_index < macro_count; ++macro_index)
		{
			std::string name;
			std::string value;
			if (!read_string(data, offset, name) || !read_string(data, offset, value))
			{
				error = "Material variant cache macro is truncated";
				return false;
			}
			if (offset > checksum_offset)
			{
				error = "Material variant cache macro exceeds payload";
				return false;
			}

			auto insert_result = entry.key.macros.emplace(std::move(name), std::move(value));
			if (!insert_result.second)
			{
				error = "Material variant cache contains a duplicate macro";
				return false;
			}
		}

		if (!read_u64(data, offset, entry.key.pipeline_state_hash) ||
		    !read_u64(data, offset, entry.pipeline))
		{
			error = "Material variant cache entry payload is truncated";
			return false;
		}

		int64_t compile_time_ns = 0;
		if (!read_i64(data, offset, compile_time_ns))
		{
			error = "Material variant cache compile time is missing";
			return false;
		}
		entry.compile_time = TimePoint{
		    std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds{compile_time_ns})};

		uint32_t row_major = 0;
		uint32_t row_minor = 0;
		uint32_t row_patch = 0;
		if (!read_u32(data, offset, row_major) ||
		    !read_u32(data, offset, row_minor) ||
		    !read_u32(data, offset, row_patch))
		{
			error = "Material variant cache row driver version is truncated";
			return false;
		}

		entry.driver_version.major = static_cast<uint16_t>(row_major);
		entry.driver_version.minor = static_cast<uint16_t>(row_minor);
		entry.driver_version.patch = static_cast<uint16_t>(row_patch);

		uint64_t resource_key = 0;
		if (!read_u64(data, offset, resource_key))
		{
			error = "Material variant cache row resource key is missing";
			return false;
		}
		entry.resource_key = static_cast<std::size_t>(resource_key);
		entry.key.driver_version = stored_driver;

		if (entry.pipeline == 0)
		{
			error = "Material variant cache row contains a null pipeline";
			return false;
		}
		if (entry.driver_version != stored_driver)
		{
			error = "Material variant cache row driver version mismatch";
			return false;
		}

		auto &bucket = table[entry.key.hash()];
		bucket.push_back(std::move(entry));
	}

	if (offset != checksum_offset)
	{
		error = "Material variant cache has trailing bytes";
		return false;
	}

	return true;
}
}        // namespace vkb
