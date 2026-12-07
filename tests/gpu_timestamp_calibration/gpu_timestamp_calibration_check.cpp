// Device-free acceptance checks for vkb::gpu_timing::GpuTimestampCalibrator.
//
// Covers the required 「查询-帧-起止时刻-校准值」 ledger, per-frame settlement,
// query-pool reuse and exhaustion, unavailable timestamps, cross-frame queries,
// timestamp regression/wrap, driver-overhead calibration, deviation evaluation
// and the 64-queries-per-frame settlement budget (<= 0.1 ms).

#include "gpu_timestamp_calibrator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace vkb::gpu_timing;

namespace
{

int g_check_failures = 0;
int g_check_count    = 0;

#define CHECK(condition)                                                                          \
	do                                                                                            \
	{                                                                                             \
		++g_check_count;                                                                          \
		if (!(condition))                                                                         \
		{                                                                                         \
			++g_check_failures;                                                                   \
			std::printf("CHECK failed: %s at %s:%d\n", #condition, __FILE__, __LINE__);         \
			return false;                                                                         \
		}                                                                                         \
	} while (false)

#define CHECK_NEAR(actual, expected, tolerance)                                                   \
	do                                                                                            \
	{                                                                                             \
		++g_check_count;                                                                          \
		const double actual_value    = static_cast<double>(actual);                                \
		const double expected_value  = static_cast<double>(expected);                              \
		if (!std::isfinite(actual_value) ||                                                       \
		    std::abs(actual_value - expected_value) > static_cast<double>(tolerance))            \
		{                                                                                         \
			++g_check_failures;                                                                   \
			std::printf("CHECK_NEAR failed: %s=%.6f != %s=%.6f (tol %.6g) at %s:%d\n", #actual,  \
			            actual_value, #expected, expected_value, static_cast<double>(tolerance), \
			            __FILE__, __LINE__);                                                      \
			return false;                                                                         \
		}                                                                                         \
	} while (false)

bool contains(const std::string &haystack, const std::string &needle)
{
	return haystack.find(needle) != std::string::npos;
}

CalibrationConfig fast_config()
{
	CalibrationConfig config;
	config.timestamp_period_ns    = 1.0;
	config.timestamp_valid_bits   = 64;
	config.deduct_driver_overhead = false;
	config.primary_pool_slots     = 256;
	return config;
}

bool test_table_structure_and_csv()
{
	GpuTimestampCalibrator cal(fast_config());

	cal.begin_frame(1);
	const uint64_t query_0 = cal.begin_query(1);
	const uint64_t query_1 = cal.begin_query(1);
	cal.begin_frame(2);
	const uint64_t query_2 = cal.begin_query(2);

	CHECK(query_0 == 0);
	CHECK(query_1 == 1);
	CHECK(query_2 == 2);

	const RawTimestampQuery frame_one_batch[] = {
	    {query_0, 1, 1000, 21000, true, true, -1.0},
	    {query_1, 1, 100000, 150000, true, true, -1.0},
	};
	const FrameSettlement frame_one = cal.settle_frame(1, frame_one_batch);
	CHECK(frame_one.processed == 2);
	CHECK(frame_one.settled == 2);

	const RawTimestampQuery frame_two_batch[] = {
	    {query_2, 2, 200000, 212345, true, true, -1.0},
	};
	const FrameSettlement frame_two = cal.settle_frame(2, frame_two_batch);
	CHECK(frame_two.settled == 1);

	const std::vector<TimestampTableRow> &rows = cal.table();
	CHECK(rows.size() == 3);

	// The mandated table columns: 查询 / 帧 / 起止时刻 / 校准值.
	CHECK(rows[0].query_id == 0);
	CHECK(rows[0].frame_id == 1);
	CHECK(rows[0].start_timestamp == 1000);
	CHECK(rows[0].end_timestamp == 21000);
	CHECK_NEAR(rows[0].calibrated_value_ns, 20000.0, 1e-6);
	CHECK(rows[0].state == RowState::Settled);

	CHECK(rows[1].query_id == 1);
	CHECK(rows[1].frame_id == 1);
	CHECK_NEAR(rows[1].calibrated_value_ns, 50000.0, 1e-6);

	CHECK(rows[2].frame_id == 2);
	CHECK(rows[2].start_timestamp == 200000);
	CHECK(rows[2].end_timestamp == 212345);
	CHECK_NEAR(rows[2].calibrated_value_ns, 12345.0, 1e-6);

	const std::vector<TimestampTableRow> frame_one_rows = cal.rows_for_frame(1);
	CHECK(frame_one_rows.size() == 2);

	const std::string csv = cal.to_csv();
	CHECK(csv.rfind(GpuTimestampCalibrator::csv_header(), 0) == 0);
	CHECK(contains(csv, "query_id,frame_id,start_timestamp,end_timestamp,calibrated_value_ns"));
	CHECK(contains(csv, "0,1,1000,21000,20000.000"));
	CHECK(contains(csv, ",settled,"));

	std::printf("---- query-frame-start-end-calibrated table (CSV) ----\n");
	std::printf("%s", csv.c_str());
	std::printf("------------------------------------------------------\n");
	return true;
}

// Reproduces the reported "measured time is half the real time" failure:
// ignoring timestampPeriod makes a 2 ns/tick counter report half of the true
// duration. The deviation evaluator must flag the ~-50% scale bias, while the
// period-calibrated path recovers the reference exactly.
bool test_half_measurement_scale_and_deviation()
{
	constexpr double true_period_ns = 2.0;
	constexpr double expected_ns     = 100000.0;
	const uint64_t tick_duration    = static_cast<uint64_t>(expected_ns / true_period_ns);
	CHECK(tick_duration == 50000);

	DeviationEvaluator naive_evaluator;
	naive_evaluator.add(static_cast<double>(tick_duration) * 1.0, expected_ns);
	const DeviationReport naive_report = naive_evaluator.report(0.05);
	CHECK(naive_report.compared == 1);
	CHECK(naive_report.scale_error);
	CHECK_NEAR(naive_report.relative_bias, -0.5, 1e-9);
	CHECK_NEAR(naive_report.bias_ns, -50000.0, 1e-6);

	CalibrationConfig wrong_period_config = fast_config();
	wrong_period_config.timestamp_period_ns = 1.0;
	GpuTimestampCalibrator wrong_period_cal(wrong_period_config);
	const uint64_t wrong_query = wrong_period_cal.begin_query(1);
	const RawTimestampQuery wrong_batch[] = {
	    {wrong_query, 1, 0, tick_duration, true, true, expected_ns},
	};
	wrong_period_cal.settle_frame(1, wrong_batch);
	const DeviationReport wrong_report = wrong_period_cal.deviation_report();
	CHECK(wrong_report.scale_error);
	CHECK_NEAR(wrong_report.relative_bias, -0.5, 1e-9);
	CHECK_NEAR(wrong_period_cal.table()[wrong_query].calibrated_value_ns, 50000.0, 1e-6);

	CalibrationConfig correct_config = fast_config();
	correct_config.timestamp_period_ns = true_period_ns;
	GpuTimestampCalibrator correct_cal(correct_config);
	const uint64_t correct_query = correct_cal.begin_query(1);
	const RawTimestampQuery correct_batch[] = {
	    {correct_query, 1, 1000000, 1000000 + tick_duration, true, true, expected_ns},
	};
	correct_cal.settle_frame(1, correct_batch);
	const TimestampTableRow &correct_row = correct_cal.table()[correct_query];
	CHECK(correct_row.state == RowState::Settled);
	CHECK_NEAR(correct_row.calibrated_value_ns, expected_ns, 1e-6);
	const DeviationReport correct_report = correct_cal.deviation_report();
	CHECK(correct_report.compared == 1);
	CHECK(!correct_report.scale_error);
	CHECK_NEAR(correct_report.relative_bias, 0.0, 1e-9);
	CHECK_NEAR(correct_report.rmse_ns, 0.0, 1e-6);

	std::printf("[DEVIATION] naive period=1.0: bias=%.1f ns rel=%.3f scale_error=%d; "
	            "calibrated period=%.1f: rel=%.3f\n",
	            naive_report.bias_ns, naive_report.relative_bias,
	            static_cast<int>(naive_report.scale_error), true_period_ns,
	            correct_report.relative_bias);
	return true;
}

bool test_driver_overhead_calibration_and_deduction()
{
	CalibrationConfig config = fast_config();
	config.timestamp_period_ns = 2.0;
		config.deduct_driver_overhead = true;

	GpuTimestampCalibrator cal(config);

	// Empty start/end pairs: most measure 800 ns (400 ticks @ 2 ns/tick),
	// with two outliers (760 ns and 880 ns). The median is the robust overhead.
	cal.add_overhead_sample(0, 380);
	for (uint32_t i = 0; i < 21; ++i)
	{
		cal.add_overhead_sample(1000 + i, 1000 + i + 400);
	}
	cal.add_overhead_sample(0, 440);

	const OverheadCalibration overhead = cal.calibrate_driver_overhead();
	CHECK(overhead.valid);
	CHECK(overhead.samples == 23);
	CHECK_NEAR(overhead.median_ns, 800.0, 1e-9);
	CHECK_NEAR(overhead.minimum_ns, 760.0, 1e-9);
	CHECK(cal.effective_driver_overhead_ns() == 800.0);

	// Workload raw duration = 10000 ns of GPU work + 800 ns driver overhead.
	const uint64_t query = cal.begin_query(1);
	const RawTimestampQuery workload[] = {
	    {query, 1, 1000000, 1000000 + 5400, true, true, 10000.0},
	};
	const FrameSettlement settlement = cal.settle_frame(1, workload);
	CHECK(settlement.settled == 1);
	CHECK(settlement.overhead_deducted == 1);

	const TimestampTableRow &row = cal.table()[query];
	CHECK(row.state == RowState::Settled);
	CHECK_NEAR(row.raw_duration_ns, 10800.0, 1e-6);
	CHECK_NEAR(row.overhead_deducted_ns, 800.0, 1e-6);
	CHECK_NEAR(row.calibrated_value_ns, 10000.0, 1e-6);
	CHECK(row_has_flag(row.flags, kRowFlagOverheadDeducted));

	const DeviationReport report = cal.deviation_report();
	CHECK(report.compared == 1);
	CHECK(!report.scale_error);
	CHECK_NEAR(report.bias_ns, 0.0, 1e-6);

	// A region shorter than the overhead clamps to zero instead of going negative.
	const uint64_t tiny_query = cal.begin_query(1);
	const RawTimestampQuery tiny_batch[] = {
	    {tiny_query, 1, 2'000'000, 2'000'050, true, true, -1.0},
	};
	cal.settle_frame(1, tiny_batch);
	const TimestampTableRow &tiny_row = cal.table()[tiny_query];
	CHECK_NEAR(tiny_row.raw_duration_ns, 100.0, 1e-6);
	CHECK_NEAR(tiny_row.calibrated_value_ns, 0.0, 1e-9);
	CHECK(row_has_flag(tiny_row.flags, kRowFlagClampedToZero));

	std::printf("[CALIBRATION] driver overhead median=%.1f ns (min=%.1f mean=%.1f sd=%.2f)\n",
	            overhead.median_ns, overhead.minimum_ns, overhead.mean_ns, overhead.stddev_ns);
	return true;
}

bool test_query_pool_reuse()
{
	QueryPoolReuseAllocator allocator(4, 4, ExhaustionPolicy::FailRow);

	const QuerySlot slot_a = allocator.acquire_slot();
	const QuerySlot slot_b = allocator.acquire_slot();
	const QuerySlot slot_c = allocator.acquire_slot();
	const QuerySlot slot_d = allocator.acquire_slot();
	CHECK(slot_a.valid() && slot_b.valid() && slot_c.valid() && slot_d.valid());
	CHECK(allocator.pool_count() == 1);
	CHECK(allocator.free_slot_count() == 0);

	// All slots occupied: exhaustion is reported and FailRow returns invalid.
	CHECK(!allocator.acquire_slot().valid());
	CHECK(allocator.exhaustion_event_count() == 1);

	// Settlement recycles slots; the free list hands them back out (LIFO reuse).
	allocator.recycle(slot_a);
	allocator.recycle(slot_b);
	const QuerySlot reused_b = allocator.acquire_slot();
	const QuerySlot reused_a = allocator.acquire_slot();
	CHECK(reused_b.valid() && reused_a.valid());
	CHECK(reused_b.pool == 0 && reused_a.pool == 0);
	CHECK(reused_b.slot == slot_b.slot);
	CHECK(reused_a.slot == slot_a.slot);
	CHECK(allocator.free_slot_count() == 0);

	// Frame-level reuse: 10 frames x 4 rows (8 slots) exactly fit an 8-slot pool;
	// every frame settles and recycles, so no overflow/exhaustion ever occurs.
	CalibrationConfig config = fast_config();
	config.primary_pool_slots = 8;
	GpuTimestampCalibrator cal(config);

	uint64_t tick_cursor = 1000;
	for (uint64_t frame = 1; frame <= 10; ++frame)
	{
		cal.begin_frame(frame);
		std::vector<uint64_t> ids;
		std::vector<RawTimestampQuery> batch;
		for (uint32_t i = 0; i < 4; ++i)
		{
			const uint64_t id  = cal.begin_query(frame);
			ids.push_back(id);
			const uint64_t start = tick_cursor;
			const uint64_t end   = start + 50;
			tick_cursor          = end + 100;
			batch.push_back(RawTimestampQuery{id, frame, start, end, true, true, -1.0});
		}
		const FrameSettlement settlement = cal.settle_frame(frame, batch);
		CHECK(settlement.settled == 4);
	}

	CHECK(cal.table().size() == 40);
	CHECK(cal.allocator().pool_count() == 1);
	CHECK(cal.allocator().exhaustion_event_count() == 0);
	CHECK(cal.allocator().overflow_pool_count() == 0);
	CHECK(cal.allocator().free_slot_count() == 8);
	return true;
}

bool test_query_pool_exhaustion_boundary()
{
	// Policy = FailRow with a tiny primary pool: overflow queries become
	// Exhausted table rows instead of corrupting the pool.
	CalibrationConfig fail_config = fast_config();
	fail_config.primary_pool_slots = 4;   // 2 rows fit (2 slots each)
	fail_config.exhaustion_policy  = ExhaustionPolicy::FailRow;
	GpuTimestampCalibrator fail_cal(fail_config);

	const uint64_t q0 = fail_cal.begin_query(1);
	const uint64_t q1 = fail_cal.begin_query(1);
	const uint64_t q2 = fail_cal.begin_query(1);
	const uint64_t q3 = fail_cal.begin_query(1);

	CHECK(fail_cal.table()[q0].state == RowState::Pending);
	CHECK(fail_cal.table()[q1].state == RowState::Pending);
	CHECK(fail_cal.table()[q2].state == RowState::Exhausted);
	CHECK(fail_cal.table()[q3].state == RowState::Exhausted);
	CHECK(row_has_flag(fail_cal.table()[q2].flags, kRowFlagExhausted));
	CHECK(fail_cal.allocator().exhaustion_event_count() == 2);
	CHECK(fail_cal.allocator().pool_count() == 1);

	const RawTimestampQuery batch[] = {
	    {q0, 1, 10, 110, true, true, -1.0},
	    {q1, 1, 200, 300, true, true, -1.0},
	    {q2, 1, 999, 1000, true, true, -1.0},
	    {q3, 1, 999, 1001, true, true, -1.0},
	};
	const FrameSettlement settlement = fail_cal.settle_frame(1, batch);
	CHECK(settlement.settled == 2);
	CHECK(settlement.exhausted == 2);
	CHECK(fail_cal.counters().exhausted == 2);
	CHECK(fail_cal.table()[q0].state == RowState::Settled);
	CHECK(fail_cal.table()[q1].state == RowState::Settled);

	// Recycled slots make room again: a new query is accepted on the same pool.
	const uint64_t q4 = fail_cal.begin_query(2);
	CHECK(fail_cal.table()[q4].state == RowState::Pending);
	CHECK(fail_cal.allocator().pool_count() == 1);

	// Policy = GrowOverflowPool: exhaustion transparently creates overflow pools
	// and the extra rows settle normally.
	CalibrationConfig grow_config = fast_config();
	grow_config.primary_pool_slots  = 2;
	grow_config.overflow_pool_slots = 4;
	grow_config.exhaustion_policy   = ExhaustionPolicy::GrowOverflowPool;
	GpuTimestampCalibrator grow_cal(grow_config);

	const uint64_t g0 = grow_cal.begin_query(1);
	const uint64_t g1 = grow_cal.begin_query(1);
	CHECK(grow_cal.allocator().pool_count() == 2);
	CHECK(grow_cal.allocator().overflow_pool_count() == 1);
	CHECK(grow_cal.table()[g0].pool_index == 0);
	CHECK(grow_cal.table()[g1].pool_index == 1);
	CHECK(grow_cal.table()[g1].end_pool == 1);

	const RawTimestampQuery grow_batch[] = {
	    {g0, 1, 1000, 2000, true, true, -1.0},
	    {g1, 1, 3000, 5000, true, true, -1.0},
	};
	const FrameSettlement grow_settlement = grow_cal.settle_frame(1, grow_batch);
	CHECK(grow_settlement.settled == 2);
	CHECK(grow_cal.counters().exhausted == 0);
	CHECK_NEAR(grow_cal.table()[g1].calibrated_value_ns, 2000.0, 1e-6);

	// Allocator-level growth keeps adding overflow pools while demand exceeds capacity.
	QueryPoolReuseAllocator growing(1, 2, ExhaustionPolicy::GrowOverflowPool);
	for (uint32_t i = 0; i < 5; ++i)
	{
		CHECK(growing.acquire_slot().valid());
	}
	CHECK(growing.pool_count() == 3);   // primary(1) + overflow(2) + overflow(1)
	CHECK(growing.overflow_pool_count() == 2);
	CHECK(growing.exhaustion_event_count() == 2);

	std::printf("[BOUNDARY] pool exhaustion: FailRow rejected 2 rows and recovered after "
	            "recycle; Grow created %llu overflow pool(s)\n",
	            static_cast<unsigned long long>(grow_cal.allocator().overflow_pool_count()));
	return true;
}

bool test_timestamp_unavailable_boundary()
{
	// Device does not support timestamp queries at all (timestampValidBits == 0 /
	// timestampComputeAndGraphics == false): the capability gate marks rows
	// Unavailable without touching the conversion math.
	GpuTimestampCalibrator unsupported(fast_config());
	unsupported.set_timestamp_available(false);
	const uint64_t q0 = unsupported.begin_query(1);
	const RawTimestampQuery batch[] = {
	    {q0, 1, 100, 200, true, true, 500.0},
	};
	const FrameSettlement settlement = unsupported.settle_frame(1, batch);
	CHECK(settlement.unavailable == 1);
	CHECK(unsupported.table()[q0].state == RowState::Unavailable);
	CHECK(row_has_flag(unsupported.table()[q0].flags, kRowFlagUnavailable));
	CHECK(unsupported.table()[q0].calibrated_value_ns == 0.0);
	CHECK(unsupported.deviation_report().compared == 0);
	CHECK(contains(unsupported.to_csv(), ",unavailable,"));

	// Per-query invalid data (driver returned an error / zeroed results).
	GpuTimestampCalibrator invalid_data(fast_config());
	const uint64_t q1 = invalid_data.begin_query(1);
	const RawTimestampQuery invalid_batch[] = {
	    {q1, 1, 0, 0, true, false, -1.0},
	};
	CHECK(invalid_data.settle_frame(1, invalid_batch).unavailable == 1);
	CHECK(invalid_data.table()[q1].state == RowState::Unavailable);

	// VK_NOT_READY on the first poll: the row stays Pending; a later poll settles it.
	GpuTimestampCalibrator not_ready(fast_config());
	const uint64_t q2 = not_ready.begin_query(1);
	const RawTimestampQuery poll_pending[] = {
	    {q2, 1, 0, 0, false, true, -1.0},
	};
	const FrameSettlement pending_settlement = not_ready.settle_frame(1, poll_pending);
	CHECK(pending_settlement.still_pending == 1);
	CHECK(not_ready.table()[q2].state == RowState::Pending);
	CHECK(not_ready.allocator().free_slot_count() == 254);   // 2 slots still held

	const RawTimestampQuery poll_ready[] = {
	    {q2, 1, 1000, 2500, true, true, -1.0},
	};
	const FrameSettlement ready_settlement = not_ready.settle_frame(2, poll_ready);
	CHECK(ready_settlement.settled == 1);
	CHECK(not_ready.table()[q2].state == RowState::Settled);
	CHECK_NEAR(not_ready.table()[q2].calibrated_value_ns, 1500.0, 1e-6);
	CHECK(not_ready.allocator().free_slot_count() == 256);   // recycled
	return true;
}

bool test_cross_frame_queries()
{
	GpuTimestampCalibrator cal(fast_config());

	cal.begin_frame(1);
	std::vector<uint64_t> frame_one_ids;
	for (uint32_t i = 0; i < 4; ++i)
	{
		frame_one_ids.push_back(cal.begin_query(1));
	}

	cal.begin_frame(2);
	std::vector<uint64_t> frame_two_ids;
	for (uint32_t i = 0; i < 2; ++i)
	{
		frame_two_ids.push_back(cal.begin_query(2));
	}

	// Frame 1 settlement poll: GPU has not finished the frame-1 queries yet.
	std::vector<RawTimestampQuery> frame_one_poll;
	for (uint64_t id : frame_one_ids)
	{
		frame_one_poll.push_back(RawTimestampQuery{id, 1, 0, 0, false, true, -1.0});
	}
	const FrameSettlement first_poll = cal.settle_frame(1, frame_one_poll);
	CHECK(first_poll.still_pending == 4);
	CHECK(cal.allocator().free_slot_count() == 256 - 12);   // 6 rows x 2 slots held

	// Frame 2 poll resolves the late frame-1 results together with frame-2 work.
	std::vector<RawTimestampQuery> frame_two_poll;
	uint64_t tick_cursor = 1'000'000;
	for (uint32_t i = 0; i < frame_one_ids.size(); ++i)
	{
		const uint64_t start = tick_cursor;
		const uint64_t end   = start + 1000 + i * 10;
		tick_cursor          = end + 5000;
		frame_two_poll.push_back(RawTimestampQuery{frame_one_ids[i], 1, start, end, true, true, -1.0});
	}
	for (uint32_t i = 0; i < frame_two_ids.size(); ++i)
	{
		const uint64_t start = tick_cursor;
		const uint64_t end   = start + 500;
		tick_cursor          = end + 5000;
		frame_two_poll.push_back(RawTimestampQuery{frame_two_ids[i], 2, start, end, true, true, -1.0});
	}

	const FrameSettlement second_poll = cal.settle_frame(2, frame_two_poll);
	CHECK(second_poll.processed == 6);
	CHECK(second_poll.settled == 6);
	CHECK(second_poll.cross_frame == 4);

	// Alignment invariant: rows keep their submission frame; only settled_frame moves.
	for (uint64_t id : frame_one_ids)
	{
		const TimestampTableRow &row = cal.table()[id];
		CHECK(row.state == RowState::Settled);
		CHECK(row.frame_id == 1);
		CHECK(row.settled_frame_id == 2);
		CHECK(row_has_flag(row.flags, kRowFlagCrossFrame));
	}
	for (uint64_t id : frame_two_ids)
	{
		const TimestampTableRow &row = cal.table()[id];
		CHECK(row.state == RowState::Settled);
		CHECK(row.frame_id == 2);
		CHECK(row.settled_frame_id == 2);
		CHECK(!row_has_flag(row.flags, kRowFlagCrossFrame));
	}

	// All slots were recycled once the cross-frame results were consumed.
	CHECK(cal.allocator().free_slot_count() == 256);
	CHECK(cal.counters().cross_frame == 4);

	std::printf("[FRAME ALIGN] 4 frame-1 queries settled in frame 2; table keeps frame_id=1 "
	            "and records settled_frame_id=2\n");
	return true;
}

bool test_timestamp_regression_and_wrap()
{
	// Genuine timestamp rollback on a 64-bit counter (mid-range backwards jump
	// cannot be a valid-bit wrap): the row is flagged Regressed and excluded from
	// calibration / deviation statistics.
	CalibrationConfig regression_config = fast_config();
	regression_config.timestamp_valid_bits    = 64;
	regression_config.max_plausible_region_ns = 2'000'000'000.0;
	GpuTimestampCalibrator regression_cal(regression_config);
	const uint64_t regression_query = regression_cal.begin_query(1);
	const RawTimestampQuery regression_batch[] = {
	    {regression_query, 1, 5'000'000, 4'000'000, true, true, 123.0},
	};
	const FrameSettlement regression_settlement = regression_cal.settle_frame(1, regression_batch);
	CHECK(regression_settlement.regressed == 1);
	const TimestampTableRow &regression_row = regression_cal.table()[regression_query];
	CHECK(regression_row.state == RowState::Regressed);
	CHECK(row_has_flag(regression_row.flags, kRowFlagRegression));
	CHECK(regression_row.calibrated_value_ns == 0.0);
	CHECK(regression_cal.deviation_report().compared == 0);

	// Legitimate wrap of a 32-bit timestamp counter near its boundary.
	CalibrationConfig wrap_config = fast_config();
	wrap_config.timestamp_valid_bits = 32;
	GpuTimestampCalibrator wrap_cal(wrap_config);
	const uint64_t wrap_query = wrap_cal.begin_query(1);
	const RawTimestampQuery wrap_batch[] = {
	    {wrap_query, 1, 0xFFFFFFF0u, 0x10u, true, true, -1.0},
	};
	const FrameSettlement wrap_settlement = wrap_cal.settle_frame(1, wrap_batch);
	CHECK(wrap_settlement.wrapped == 1);
	const TimestampTableRow &wrap_row = wrap_cal.table()[wrap_query];
	CHECK(wrap_row.state == RowState::Settled);
	CHECK(row_has_flag(wrap_row.flags, kRowFlagWrapAround));
	CHECK_NEAR(wrap_row.calibrated_value_ns, 32.0, 1e-9);

	// Stateless classifier cases.
	uint64_t delta = 0;
	CHECK(classify_timestamp_pair(10, 20, 64, 1.0, 2e9, &delta) == TimestampVerdict::Forward);
	CHECK(delta == 10);
	CHECK(classify_timestamp_pair(0xFFFFFFF0u, 0x10u, 32, 1.0, 2e9, &delta) ==
	      TimestampVerdict::Wrapped);
	CHECK(delta == 32);
	CHECK(classify_timestamp_pair(5'000'000, 4'000'000, 64, 1.0, 2e9, &delta) ==
	      TimestampVerdict::Regressed);
	CHECK(classify_timestamp_pair(1, 2, 0, 1.0, 2e9, &delta) == TimestampVerdict::Invalid);

	// Sequence-level monotonic guard.
	TimestampMonotonicGuard guard(64, 1.0, 2e9);
	CHECK(guard.observe(100) == TimestampVerdict::Forward);
	CHECK(guard.observe(200) == TimestampVerdict::Forward);
	CHECK(guard.observe(150) == TimestampVerdict::Regressed);
	CHECK(guard.regression_count() == 1);

	TimestampMonotonicGuard wrap_guard(32, 1.0, 2e9);
	CHECK(wrap_guard.observe(0xFFFFFFF0u) == TimestampVerdict::Forward);
	CHECK(wrap_guard.observe(0x10u) == TimestampVerdict::Wrapped);
	CHECK(wrap_guard.regression_count() == 0);

	std::printf("[BOUNDARY] regression row rejected from stats; 32-bit wrap decoded as 32 ticks\n");
	return true;
}

// Performance gate: settling 64 queries (table rows with start/end moments)
// for one frame must cost at most 0.1 ms of CPU time. The timed region covers
// exactly GpuTimestampCalibrator::settle_frame, the per-frame settlement path.
bool test_per_frame_settlement_performance_gate()
{
	constexpr uint32_t kQueryCount       = 64;
	constexpr double kGateNs             = 100'000.0;   // 0.1 ms
	constexpr int kWarmupIterations     = 20;
	constexpr int kMeasuredIterations   = 300;

	GpuTimestampCalibrator cal(fast_config());

	std::vector<double> settlement_ns;
	settlement_ns.reserve(kMeasuredIterations);

	uint64_t tick_cursor = 1'000'000;
	double sink          = 0.0;

	for (int iteration = -kWarmupIterations; iteration < kMeasuredIterations; ++iteration)
	{
		const uint64_t frame_id = static_cast<uint64_t>(iteration + 1000);
		std::vector<uint64_t> ids(kQueryCount);
		std::vector<RawTimestampQuery> batch(kQueryCount);

		for (uint32_t i = 0; i < kQueryCount; ++i)
		{
			ids[i]                = cal.begin_query(frame_id);
			const uint64_t start  = tick_cursor;
			const uint64_t end    = start + 1000 + static_cast<uint64_t>(i);
			tick_cursor           = end + 1000;
			batch[i].query_id     = ids[i];
			batch[i].frame_id     = frame_id;
			batch[i].start_tick   = start;
			batch[i].end_tick     = end;
			batch[i].results_ready = true;
		}

		if (iteration < 0)
		{
			const FrameSettlement warmup = cal.settle_frame(frame_id, batch);
			CHECK(warmup.settled == kQueryCount);
			continue;
		}

		const auto begin = std::chrono::steady_clock::now();
		const FrameSettlement settlement = cal.settle_frame(frame_id, batch);
		const auto end                   = std::chrono::steady_clock::now();
		const double elapsed_ns = std::chrono::duration<double, std::nano>(end - begin).count();
		settlement_ns.push_back(elapsed_ns);

		CHECK(settlement.settled == kQueryCount);
		for (uint32_t i = 0; i < kQueryCount; ++i)
		{
			sink += cal.table()[ids[i]].calibrated_value_ns;
		}
	}

	std::sort(settlement_ns.begin(), settlement_ns.end());
	const double best_ns    = settlement_ns.front();
	const double worst_ns   = settlement_ns.back();
	const double median_ns  = settlement_ns[settlement_ns.size() / 2];
	const size_t p95_index  = static_cast<size_t>(0.95 * static_cast<double>(settlement_ns.size() - 1));
	const double p95_ns     = settlement_ns[p95_index];

	std::printf("[BENCHMARK] settle %u queries/frame: best=%.3f us median=%.3f us "
	            "p95=%.3f us worst=%.3f us (gate <= 100 us) sink=%.1f\n",
	            kQueryCount, best_ns / 1000.0, median_ns / 1000.0, p95_ns / 1000.0,
	            worst_ns / 1000.0, sink);

	CHECK(best_ns <= kGateNs);
	CHECK(median_ns <= kGateNs);
	return true;
}

struct TestCase
{
	const char *name;
	bool (*function)();
};

}        // namespace

int main()
{
	const TestCase tests[] = {
	    {"query-frame-start-end-calibrated table structure and CSV", test_table_structure_and_csv},
	    {"half-measurement scale bug and deviation evaluation", test_half_measurement_scale_and_deviation},
	    {"driver overhead calibration and deduction", test_driver_overhead_calibration_and_deduction},
	    {"query pool reuse across frames", test_query_pool_reuse},
	    {"boundary: query pool exhaustion (FailRow and Grow)", test_query_pool_exhaustion_boundary},
	    {"boundary: timestamp unavailable and not-ready", test_timestamp_unavailable_boundary},
	    {"boundary: cross-frame query alignment", test_cross_frame_queries},
	    {"boundary: timestamp regression and counter wrap", test_timestamp_regression_and_wrap},
	    {"performance gate: 64 queries settled per frame <= 0.1 ms",
	     test_per_frame_settlement_performance_gate},
	};

	for (const TestCase &test : tests)
	{
		std::printf("[ RUN      ] %s\n", test.name);
		const bool passed = test.function();
		if (passed)
		{
			std::printf("[       OK ] %s\n", test.name);
		}
		else
		{
			std::printf("[  FAILED  ] %s\n", test.name);
		}
	}

	if (g_check_failures != 0)
	{
		std::printf("[  FAILED  ] %d/%d checks failed\n", g_check_failures, g_check_count);
		return 1;
	}
	std::printf("[  PASSED  ] all GPU timestamp calibration checks and the 64-query/0.1 ms gate "
	            "(%d assertions)\n",
	            g_check_count);
	return 0;
}
