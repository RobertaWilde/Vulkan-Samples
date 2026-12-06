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

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace vkb
{
/**
 * @brief Driver version as used by the material variant cache.
 *
 * It intentionally only contains the version fields that can invalidate a
 * compiled pipeline. The value is persisted alongside every cache entry so a
 * driver upgrade can be detected without trusting the key alone.
 */
struct MaterialDriverVersion
{
	uint16_t major{0};
	uint16_t minor{0};
	uint16_t patch{0};

	uint64_t pack() const
	{
		return (static_cast<uint64_t>(major) << 32) |
		       (static_cast<uint64_t>(minor) << 16) |
		       static_cast<uint64_t>(patch);
	}
};

inline bool operator==(const MaterialDriverVersion &lhs, const MaterialDriverVersion &rhs)
{
	return lhs.major == rhs.major && lhs.minor == rhs.minor && lhs.patch == rhs.patch;
}

inline bool operator!=(const MaterialDriverVersion &lhs, const MaterialDriverVersion &rhs)
{
	return !(lhs == rhs);
}

/// Ordered macro name/value pairs. Ordering makes the key canonical.
using MaterialMacroMap = std::map<std::string, std::string>;

/**
 * @brief Complete identity of a compiled material variant.
 *
 * A variant is only reusable when the macro combination, the complete pipeline
 * state fingerprint and the driver version all match. The key is used as an
 * exact key: entries that happen to share a hash are kept in the same bucket
 * but are still compared field by field.
 */
struct MaterialVariantKey
{
	std::string           name{};
	MaterialMacroMap      macros{};
	uint64_t              pipeline_state_hash{0};
	MaterialDriverVersion driver_version{};

	static MaterialVariantKey make(MaterialMacroMap      macros,
	                               uint64_t              pipeline_state_hash,
	                               MaterialDriverVersion driver_version,
	                               std::string           name = {});

	uint64_t hash() const;
};

inline bool operator==(const MaterialVariantKey &lhs, const MaterialVariantKey &rhs)
{
	return lhs.name == rhs.name &&
	       lhs.macros == rhs.macros &&
	       lhs.pipeline_state_hash == rhs.pipeline_state_hash &&
	       lhs.driver_version == rhs.driver_version;
}

inline bool operator!=(const MaterialVariantKey &lhs, const MaterialVariantKey &rhs)
{
	return !(lhs == rhs);
}

/**
 * @brief One row of the variant-key -> pipeline -> compile-time -> driver table.
 */
struct MaterialVariantCacheEntry
{
	MaterialVariantKey                    key{};
	uint64_t                              pipeline{0};
	std::chrono::system_clock::time_point compile_time{};
	MaterialDriverVersion                 driver_version{};
	/// Opaque value used by ResourceCache to find its owning cached object.
	std::size_t                           resource_key{0};
};

enum class MaterialVariantLookupStatus
{
	miss,
	hit,
	invalid
};

struct MaterialVariantLookupResult
{
	MaterialVariantLookupStatus status{MaterialVariantLookupStatus::miss};
	const MaterialVariantCacheEntry *entry{nullptr};

	explicit operator bool() const
	{
		return status == MaterialVariantLookupStatus::hit;
	}
};

enum class MaterialVariantStoreStatus
{
	inserted,
	updated,
	conflict
};

struct MaterialVariantCacheStats
{
	uint64_t hits{0};
	uint64_t misses{0};
	uint64_t invalid_entries{0};
	uint64_t invalidations{0};
	uint64_t conflicts{0};
	uint64_t hash_bucket_collisions{0};
	uint64_t corruption_rejections{0};
};

/// Bucketed table: hash -> exact variant keys sharing that hash.
using MaterialVariantTable = std::unordered_map<uint64_t, std::vector<MaterialVariantCacheEntry>>;

/**
 * @brief Compile cache for material variants.
 *
 * The cache must be queried before a material variant is compiled:
 *
 *   auto hit = cache.lookup(key);
 *   if (hit) { bind(hit.entry->pipeline); }
 *   else    { compile(); cache.store(key, pipeline_handle); }
 *
 * Invalidation rules:
 * - a different macro combination, pipeline state or variant name is a miss;
 * - changing the driver version invalidates and removes every existing row;
 * - entries whose pipeline is null, whose key/row driver disagrees with the
 *   current driver, or that fail deserialization checks are treated as invalid;
 * - storing the same key with a different pipeline replaces the old row and is
 *   reported as a conflict instead of returning a stale pipeline.
 */
class MaterialVariantCache
{
  public:
	using Clock = std::chrono::system_clock;
	using TimePoint = Clock::time_point;

	MaterialVariantCache() = default;
	explicit MaterialVariantCache(MaterialDriverVersion driver_version);

	MaterialVariantLookupResult lookup(const MaterialVariantKey &key) const;
	const MaterialVariantCacheEntry *find(const MaterialVariantKey &key) const;

	MaterialVariantStoreStatus store(const MaterialVariantKey &key,
	                                 uint64_t                  pipeline,
	                                 TimePoint                 compile_time = Clock::now(),
	                                 std::size_t               resource_key = 0);

	std::size_t invalidate(const MaterialVariantKey &key);
	std::size_t invalidate_all();

	/**
	 * @brief Install a new driver version.
	 *
	 * Every row was compiled by the previous driver and is therefore removed.
	 * @return Number of invalidated rows.
	 */
	std::size_t update_driver_version(MaterialDriverVersion new_driver_version);

	MaterialDriverVersion get_driver_version() const;
	MaterialVariantKey    make_key(MaterialMacroMap macros,
	                              uint64_t         pipeline_state_hash,
	                              std::string      name = {}) const;

	/// Remove rows that fail integrity checks. Returns the number removed.
	std::size_t validate();

	void clear();
	bool empty() const;
	std::size_t size() const;
	std::size_t bucket_count() const;

	const MaterialVariantCacheStats &get_stats() const;
	const std::string               &get_last_error() const;
	const MaterialVariantTable      &get_table() const;

	/**
	 * @brief Serialize the table with a header and a trailing checksum.
	 */
	std::vector<uint8_t> serialize() const;

	/**
	 * @brief Restore a serialized table.
	 *
	 * Loading is transactional: on any header, driver, entry or checksum error
	 * the current table is left untouched and false is returned. A truncated or
	 * corrupted cache therefore cannot inject entries into the live table.
	 */
	bool deserialize(const std::vector<uint8_t> &data);

  private:
	bool entry_is_valid(const MaterialVariantCacheEntry &entry) const;
	bool decode(const std::vector<uint8_t> &data,
	            MaterialVariantTable &table,
	            std::string &error) const;
	void set_error(std::string error) const;

	using Bucket = std::vector<MaterialVariantCacheEntry>;

	MaterialDriverVersion driver_version_{};
	MaterialVariantTable table_{};
	mutable MaterialVariantCacheStats stats_{};
	mutable std::string last_error_{};
};
}        // namespace vkb

namespace std
{
template <>
struct hash<vkb::MaterialDriverVersion>
{
	std::size_t operator()(const vkb::MaterialDriverVersion &version) const
	{
		return static_cast<std::size_t>(version.pack());
	}
};

template <>
struct hash<vkb::MaterialVariantKey>
{
	std::size_t operator()(const vkb::MaterialVariantKey &key) const
	{
		return static_cast<std::size_t>(key.hash());
	}
};
}        // namespace std
