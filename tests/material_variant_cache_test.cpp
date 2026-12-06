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

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

namespace
{
#define CHECK(condition)                                                                                       \
	if (!(condition))                                                                                          \
	{                                                                                                          \
		std::cerr << "check failed at " << __FILE__ << ":" << __LINE__ << ": " #condition << std::endl;       \
		std::abort();                                                                                          \
	}

vkb::MaterialDriverVersion driver(uint16_t major, uint16_t minor = 0, uint16_t patch = 0)
{
	return {major, minor, patch};
}

vkb::MaterialMacroMap macros(std::string name, std::string value = "1")
{
	return {{std::move(name), std::move(value)}};
}

vkb::MaterialVariantKey key(const vkb::MaterialMacroMap &macros,
                            uint64_t                     state,
                            const vkb::MaterialDriverVersion &version)
{
	return vkb::MaterialVariantKey::make(macros, state, version);
}

void test_lookup_miss_then_hit()
{
	vkb::MaterialVariantCache cache{driver(1, 2, 3)};
	auto variant = key(macros("HAS_BASE_COLOR_TEX", "1"), 0xA, driver(1, 2, 3));

	auto miss = cache.lookup(variant);
	CHECK(miss.status == vkb::MaterialVariantLookupStatus::miss);
	CHECK(cache.get_stats().misses == 1);

	cache.store(variant, 11);
	auto hit = cache.lookup(variant);
	CHECK(hit.status == vkb::MaterialVariantLookupStatus::hit);
	CHECK(hit.entry != nullptr && hit.entry->pipeline == 11);
	CHECK(cache.get_stats().hits == 1);
}

void test_same_macros_different_pipeline_state()
{
	vkb::MaterialVariantCache cache{driver(1)};
	const auto              macro_set = macros("HAS_NORMAL_TEX", "1");

	auto state_a = key(macro_set, 0x100, driver(1));
	auto state_b = key(macro_set, 0x200, driver(1));

	cache.store(state_a, 101);
	cache.store(state_b, 202);

	CHECK(cache.lookup(state_a).entry->pipeline == 101);
	CHECK(cache.lookup(state_b).entry->pipeline == 202);
	CHECK(cache.size() == 2);
}

void test_driver_upgrade_invalidates_everything()
{
	vkb::MaterialVariantCache cache{driver(1, 0, 0)};

	for (uint64_t i = 0; i < 1000; ++i)
	{
		auto variant = key(macros("VARIANT_" + std::to_string(i)), i, driver(1, 0, 0));
		cache.store(variant, i + 1);
	}

	CHECK(cache.size() == 1000);
	CHECK(cache.update_driver_version(driver(2, 0, 0)) == 1000);
	CHECK(cache.empty());
	CHECK(cache.get_stats().invalidations == 1000);

	auto old_variant = key(macros("VARIANT_0"), 0, driver(1, 0, 0));
	CHECK(cache.lookup(old_variant).status == vkb::MaterialVariantLookupStatus::miss);

	auto new_variant = key(macros("VARIANT_0"), 0, driver(2, 0, 0));
	CHECK(cache.lookup(new_variant).status == vkb::MaterialVariantLookupStatus::miss);
}

void test_driver_mismatch_in_serialized_cache_is_rejected()
{
	vkb::MaterialVariantCache old_cache{driver(1, 0, 0)};
	auto variant = key(macros("HAS_ALPHA"), 0x55, driver(1, 0, 0));
	old_cache.store(variant, 77);

	auto bytes = old_cache.serialize();
	vkb::MaterialVariantCache new_cache{driver(2, 0, 0)};
	auto new_variant = key(macros("HAS_ALPHA"), 0x55, driver(2, 0, 0));
	new_cache.store(new_variant, 88);

	CHECK(!new_cache.deserialize(bytes));
	CHECK(new_cache.size() == 1);
	CHECK(new_cache.lookup(new_variant).entry->pipeline == 88);
	CHECK(new_cache.get_stats().corruption_rejections == 1);
}

void test_cache_corruption_is_rejected_transactionally()
{
	vkb::MaterialVariantCache cache{driver(3)};
	auto variant = key(macros("HAS_EMISSIVE"), 0x10, driver(3));
	cache.store(variant, 33);

	auto bytes = cache.serialize();
	CHECK(bytes.size() > 20);

	auto corrupt = bytes;
	corrupt[16] ^= 0x5A;

	vkb::MaterialVariantCache restored{driver(3)};
	CHECK(!restored.deserialize(corrupt));
	CHECK(restored.empty());

	auto truncated = bytes;
	truncated.resize(truncated.size() / 2);
	CHECK(!restored.deserialize(truncated));
	CHECK(restored.empty());

	auto bad_magic = bytes;
	bad_magic[0] ^= 0xFF;
	CHECK(!restored.deserialize(bad_magic));
	CHECK(restored.empty());
}

void test_cache_round_trip()
{
	vkb::MaterialVariantCache cache{driver(4, 5, 6)};
	auto                   variant = key(macros("HAS_CLEARCOAT", "0"), 0xABC, driver(4, 5, 6));
	cache.store(variant, 0xDEADBEEF, vkb::MaterialVariantCache::Clock::now(), 42);

	auto bytes = cache.serialize();
	vkb::MaterialVariantCache restored{driver(4, 5, 6)};
	CHECK(restored.deserialize(bytes));
	CHECK(restored.size() == 1);

	auto hit = restored.lookup(variant);
	CHECK(hit.status == vkb::MaterialVariantLookupStatus::hit);
	CHECK(hit.entry->pipeline == 0xDEADBEEF);
	CHECK(hit.entry->resource_key == 42);
}

void test_table_has_required_columns()
{
	vkb::MaterialVariantCache cache{driver(8, 1, 2)};
	auto                   variant = key(macros("HAS_SPECULAR_GLOSSINESS"), 0x321, driver(8, 1, 2));
	auto                   compile_time = vkb::MaterialVariantCache::Clock::now();
	cache.store(variant, 55, compile_time, 7);

	const auto &table = cache.get_table();
	CHECK(table.size() == 1);

	const auto &row = table.at(variant.hash()).front();
	CHECK(row.key == variant);
	CHECK(row.pipeline == 55);
	CHECK(row.compile_time == compile_time);
	CHECK(row.driver_version == driver(8, 1, 2));
	CHECK(row.resource_key == 7);
}

void test_variant_key_conflict_replaces_stale_pipeline()
{
	vkb::MaterialVariantCache cache{driver(5)};
	auto                   variant = key(macros("HAS_ANISOTROPY"), 0x900, driver(5));

	CHECK(cache.store(variant, 1) == vkb::MaterialVariantStoreStatus::inserted);
	auto conflict = cache.store(variant, 2);
	CHECK(conflict == vkb::MaterialVariantStoreStatus::conflict);
	CHECK(cache.get_stats().conflicts == 1);

	auto hit = cache.lookup(variant);
	CHECK(hit.status == vkb::MaterialVariantLookupStatus::hit);
	CHECK(hit.entry->pipeline == 2);
}

void test_invalid_row_is_not_a_hit()
{
	vkb::MaterialVariantCache cache{driver(6)};
	auto                   variant = key(macros("HAS_NORMAL_MAP"), 0x1234, driver(6));

	// A zero pipeline cannot represent a valid compiled object.
	CHECK(cache.store(variant, 0) == vkb::MaterialVariantStoreStatus::conflict);
	CHECK(cache.empty());

	CHECK(cache.store(variant, 9) == vkb::MaterialVariantStoreStatus::inserted);
	CHECK(cache.lookup(variant).status == vkb::MaterialVariantLookupStatus::hit);
}

void test_thousand_variant_lookup_performance()
{
	vkb::MaterialVariantCache cache{driver(7)};

	std::vector<vkb::MaterialVariantKey> variants;
	variants.reserve(1000);

	for (uint64_t i = 0; i < 1000; ++i)
	{
		auto variant = key(macros("MATERIAL_FEATURE_" + std::to_string(i), std::to_string(i)),
		                   i * 0x9E3779B97F4A7C15ULL,
		                   driver(7));
		variants.push_back(variant);
		cache.store(variant, i + 1);
	}

	auto start = std::chrono::steady_clock::now();
	std::size_t hits = 0;
	for (const auto &variant : variants)
	{
		hits += cache.lookup(variant).status == vkb::MaterialVariantLookupStatus::hit ? 1U : 0U;
	}
	auto elapsed = std::chrono::steady_clock::now() - start;

	auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
	std::cout << "1000 variant lookups: " << elapsed_ms << " ms\n";
	CHECK(hits == 1000);
	CHECK(elapsed_ms < 20);
}
}        // namespace

int main()
{
	test_lookup_miss_then_hit();
	test_same_macros_different_pipeline_state();
	test_driver_upgrade_invalidates_everything();
	test_driver_mismatch_in_serialized_cache_is_rejected();
	test_cache_corruption_is_rejected_transactionally();
	test_cache_round_trip();
	test_table_has_required_columns();
	test_variant_key_conflict_replaces_stale_pipeline();
	test_invalid_row_is_not_a_hit();
	test_thousand_variant_lookup_performance();

	std::cout << "material_variant_cache_test: all tests passed\n";
	return 0;
}
