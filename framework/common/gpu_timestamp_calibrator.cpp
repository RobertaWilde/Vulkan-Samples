#include "gpu_timestamp_calibrator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <utility>

namespace vkb::gpu_timing
{

const char *row_state_name(RowState state)
{
	switch (state)
	{
		case RowState::Pending:
			return "pending";
		case RowState::Settled:
			return "settled";
		case RowState::Unavailable:
			return "unavailable";
		case RowState::Exhausted:
			return "exhausted";
		case RowState::Regressed:
			return "regressed";
	}
	return "unknown";
}

uint64_t timestamp_wrap_mask(uint32_t valid_bits)
{
	if (valid_bits == 0 || valid_bits >= kMaxTimestampValidBits)
	{
		return ~uint64_t{0};
	}
	return (uint64_t{1} << valid_bits) - uint64_t{1};
}

uint64_t elapsed_timestamp_ticks(uint64_t start_tick, uint64_t end_tick, uint32_t valid_bits)
{
	// Unsigned subtraction already wraps modulo 2^64; masking the low
	// timestampValidBits makes the same math work for narrower counters.
	return (end_tick - start_tick) & timestamp_wrap_mask(valid_bits);
}

double timestamp_ticks_to_ns(uint64_t ticks, double period_ns)
{
	return static_cast<double>(ticks) * period_ns;
}

TimestampVerdict classify_timestamp_pair(uint64_t start_tick, uint64_t end_tick, uint32_t valid_bits,
                                         double period_ns, double max_plausible_region_ns,
                                         uint64_t *delta_ticks_out)
{
	if (delta_ticks_out != nullptr)
	{
		*delta_ticks_out = 0;
	}
	if (valid_bits == 0 || valid_bits > kMaxTimestampValidBits || !(period_ns > 0.0) ||
	    !std::isfinite(period_ns))
	{
		return TimestampVerdict::Invalid;
	}

	const uint64_t delta_ticks = elapsed_timestamp_ticks(start_tick, end_tick, valid_bits);
	if (delta_ticks_out != nullptr)
	{
		*delta_ticks_out = delta_ticks;
	}

	if (end_tick >= start_tick)
	{
		return TimestampVerdict::Forward;
	}

	// Raw order is backwards. A single valid-bit counter wrap produces a small,
	// plausible elapsed duration; a real clock regression produces an absurd one.
	const double wrapped_duration_ns = timestamp_ticks_to_ns(delta_ticks, period_ns);
	if (std::isfinite(wrapped_duration_ns) && wrapped_duration_ns <= max_plausible_region_ns)
	{
		return TimestampVerdict::Wrapped;
	}
	return TimestampVerdict::Regressed;
}

TimestampMonotonicGuard::TimestampMonotonicGuard(uint32_t valid_bits, double period_ns,
                                                 double max_plausible_region_ns) :
    valid_bits_{valid_bits},
    period_ns_{period_ns},
    max_plausible_region_ns_{max_plausible_region_ns}
{}

TimestampVerdict TimestampMonotonicGuard::observe(uint64_t tick)
{
	if (!has_last_)
	{
		last_tick_ = tick;
		has_last_  = true;
		return TimestampVerdict::Forward;
	}

	const TimestampVerdict verdict = classify_timestamp_pair(
	    last_tick_, tick, valid_bits_, period_ns_, max_plausible_region_ns_, nullptr);
	if (verdict == TimestampVerdict::Regressed)
	{
		++regressions_;
	}
	last_tick_ = tick;
	return verdict;
}

void TimestampMonotonicGuard::reset()
{
	last_tick_      = 0;
	has_last_       = false;
	regressions_    = 0;
}

uint64_t TimestampMonotonicGuard::regression_count() const
{
	return regressions_;
}

DriverOverheadCalibrator::DriverOverheadCalibrator(double period_ns, uint32_t valid_bits) :
    period_ns_{period_ns},
    valid_bits_{valid_bits}
{}

void DriverOverheadCalibrator::configure(double period_ns, uint32_t valid_bits)
{
	period_ns_  = period_ns;
	valid_bits_ = valid_bits;
}

void DriverOverheadCalibrator::add_tick_pair(uint64_t start_tick, uint64_t end_tick)
{
	samples_ns_.push_back(timestamp_ticks_to_ns(
	    elapsed_timestamp_ticks(start_tick, end_tick, valid_bits_), period_ns_));
}

void DriverOverheadCalibrator::add_duration_ns(double duration_ns)
{
	if (duration_ns >= 0.0 && std::isfinite(duration_ns))
	{
		samples_ns_.push_back(duration_ns);
	}
}

OverheadCalibration DriverOverheadCalibrator::result() const
{
	OverheadCalibration calibration;
	calibration.samples = samples_ns_.size();
	if (samples_ns_.empty())
	{
		return calibration;
	}

	std::vector<double> sorted = samples_ns_;
	std::sort(sorted.begin(), sorted.end());

	const size_t count = sorted.size();
	calibration.minimum_ns = sorted.front();
	calibration.median_ns  = (count % 2 != 0)
	                             ? sorted[count / 2]
	                             : 0.5 * (sorted[count / 2 - 1] + sorted[count / 2]);

	double sum = 0.0;
	for (double value : samples_ns_)
	{
		sum += value;
	}
	calibration.mean_ns = sum / static_cast<double>(count);

	double squared_deviation = 0.0;
	for (double value : samples_ns_)
	{
		const double deviation = value - calibration.mean_ns;
		squared_deviation += deviation * deviation;
	}
	calibration.stddev_ns = std::sqrt(squared_deviation / static_cast<double>(count));
	calibration.valid     = true;
	return calibration;
}

void DriverOverheadCalibrator::clear()
{
	samples_ns_.clear();
}

void DeviationEvaluator::add(double calibrated_ns, double reference_ns)
{
	++count_;
	sum_calibrated_    += calibrated_ns;
	sum_reference_     += reference_ns;
	const double error  = calibrated_ns - reference_ns;
	sum_squared_error_ += error * error;
	max_abs_error_      = std::max(max_abs_error_, std::abs(error));
}

DeviationReport DeviationEvaluator::report(double warn_relative) const
{
	DeviationReport report;
	report.compared = count_;
	if (count_ == 0)
	{
		return report;
	}

	const double count_value = static_cast<double>(count_);
	report.mean_calibrated_ns = sum_calibrated_ / count_value;
	report.mean_reference_ns  = sum_reference_ / count_value;
	report.bias_ns            = report.mean_calibrated_ns - report.mean_reference_ns;
	report.relative_bias      = (report.mean_reference_ns != 0.0)
	                                ? report.bias_ns / report.mean_reference_ns
	                                : 0.0;
	report.max_abs_error_ns = max_abs_error_;
	report.rmse_ns          = std::sqrt(sum_squared_error_ / count_value);
	report.scale_error      = std::abs(report.relative_bias) > warn_relative;
	return report;
}

void DeviationEvaluator::reset()
{
	*this = DeviationEvaluator{};
}

QueryPoolReuseAllocator::QueryPoolReuseAllocator(uint32_t primary_capacity, uint32_t overflow_capacity,
                                                 ExhaustionPolicy policy) :
    overflow_capacity_{overflow_capacity != 0 ? overflow_capacity : 1u},
    policy_{policy}
{
	Pool primary;
	primary.capacity = primary_capacity != 0 ? primary_capacity : 1u;
	primary.in_use.assign(primary.capacity, uint8_t{0});
	primary.free_slots.resize(primary.capacity);
	std::iota(primary.free_slots.begin(), primary.free_slots.end(), uint32_t{0});
	pools_.push_back(std::move(primary));
}

QuerySlot QueryPoolReuseAllocator::acquire_from_pool(uint32_t pool_index)
{
	Pool &pool = pools_[pool_index];
	if (pool.free_slots.empty())
	{
		return QuerySlot{};
	}
	const uint32_t slot = pool.free_slots.back();
	pool.free_slots.pop_back();
	pool.in_use[slot] = uint8_t{1};
	++acquired_slots_;
	return QuerySlot{pool_index, slot};
}

QueryPoolReuseAllocator::Pool &QueryPoolReuseAllocator::add_overflow_pool()
{
	++overflow_pools_created_;
	Pool pool;
	pool.capacity = overflow_capacity_;
	pool.in_use.assign(pool.capacity, uint8_t{0});
	pool.free_slots.resize(pool.capacity);
	std::iota(pool.free_slots.begin(), pool.free_slots.end(), uint32_t{0});
	pools_.push_back(std::move(pool));
	return pools_.back();
}

QuerySlot QueryPoolReuseAllocator::acquire_slot()
{
	for (uint32_t pool_index = 0; pool_index < pools_.size(); ++pool_index)
	{
		if (!pools_[pool_index].free_slots.empty())
		{
			return acquire_from_pool(pool_index);
		}
	}

	++exhaustion_events_;
	if (policy_ == ExhaustionPolicy::FailRow)
	{
		return QuerySlot{};
	}

	add_overflow_pool();
	return acquire_from_pool(static_cast<uint32_t>(pools_.size() - 1));
}

QuerySlotPair QueryPoolReuseAllocator::acquire_pair()
{
	QuerySlotPair pair;
	pair.start = acquire_slot();
	if (!pair.start.valid())
	{
		return pair;
	}
	pair.end = acquire_slot();
	if (!pair.end.valid())
	{
		recycle(pair.start);
		pair.start = QuerySlot{};
	}
	return pair;
}

void QueryPoolReuseAllocator::recycle(QuerySlot slot)
{
	if (!slot.valid() || slot.pool >= pools_.size())
	{
		return;
	}
	Pool &pool = pools_[slot.pool];
	if (slot.slot >= pool.capacity || pool.in_use[slot.slot] == 0)
	{
		return;
	}
	pool.in_use[slot.slot] = uint8_t{0};
	pool.free_slots.push_back(slot.slot);
}

void QueryPoolReuseAllocator::recycle_pair(const QuerySlotPair &pair)
{
	recycle(pair.start);
	recycle(pair.end);
}

void QueryPoolReuseAllocator::recycle_pool(uint32_t pool_index)
{
	if (pool_index >= pools_.size())
	{
		return;
	}
	Pool &pool = pools_[pool_index];
	for (uint32_t slot = 0; slot < pool.capacity; ++slot)
	{
		if (pool.in_use[slot] != 0)
		{
			pool.in_use[slot] = uint8_t{0};
			pool.free_slots.push_back(slot);
		}
	}
}

uint32_t QueryPoolReuseAllocator::pool_count() const
{
	return static_cast<uint32_t>(pools_.size());
}

uint32_t QueryPoolReuseAllocator::pool_capacity(uint32_t pool_index) const
{
	return pool_index < pools_.size() ? pools_[pool_index].capacity : 0u;
}

uint32_t QueryPoolReuseAllocator::free_slot_count() const
{
	uint32_t total = 0;
	for (const Pool &pool : pools_)
	{
		total += static_cast<uint32_t>(pool.free_slots.size());
	}
	return total;
}

uint64_t QueryPoolReuseAllocator::acquired_slot_count() const
{
	return acquired_slots_;
}

uint64_t QueryPoolReuseAllocator::exhaustion_event_count() const
{
	return exhaustion_events_;
}

uint64_t QueryPoolReuseAllocator::overflow_pool_count() const
{
	return overflow_pools_created_;
}

ExhaustionPolicy QueryPoolReuseAllocator::policy() const
{
	return policy_;
}

GpuTimestampCalibrator::GpuTimestampCalibrator(CalibrationConfig config) :
    config_{config},
    timestamp_available_{config.timestamp_period_ns > 0.0 && std::isfinite(config.timestamp_period_ns) &&
                         config.timestamp_valid_bits > 0 &&
                         config.timestamp_valid_bits <= kMaxTimestampValidBits},
    allocator_{config.primary_pool_slots, config.overflow_pool_slots, config.exhaustion_policy},
    overhead_calibrator_{config.timestamp_period_ns, config.timestamp_valid_bits},
    monotonic_guard_{config.timestamp_valid_bits, config.timestamp_period_ns,
                     config.max_plausible_region_ns}
{}

const CalibrationConfig &GpuTimestampCalibrator::config() const
{
	return config_;
}

void GpuTimestampCalibrator::set_timestamp_available(bool available)
{
	timestamp_available_ = available;
}

bool GpuTimestampCalibrator::timestamp_available() const
{
	return timestamp_available_;
}

void GpuTimestampCalibrator::begin_frame(uint64_t frame_id)
{
	current_frame_ = frame_id;
	++frames_begun_;
}

uint64_t GpuTimestampCalibrator::current_frame() const
{
	return current_frame_;
}

uint64_t GpuTimestampCalibrator::frames_begun() const
{
	return frames_begun_;
}

uint64_t GpuTimestampCalibrator::begin_query(uint64_t frame_id)
{
	TimestampTableRow row;
	row.query_id = static_cast<uint64_t>(rows_.size());
	row.frame_id = frame_id;
	row.state    = RowState::Pending;

	const QuerySlot start = allocator_.acquire_slot();
	const QuerySlot end   = start.valid() ? allocator_.acquire_slot() : QuerySlot{};

	if (!start.valid() || !end.valid())
	{
		if (start.valid())
		{
			allocator_.recycle(start);
		}
		row.state = RowState::Exhausted;
		row.flags |= kRowFlagExhausted;
		++counters_.total_rows;
		rows_.push_back(row);
		sync_allocator_counters();
		return row.query_id;
	}

	row.pool_index  = start.pool;
	row.start_slot  = start.slot;
	row.end_pool    = end.pool;
	row.end_slot    = end.slot;
	++counters_.total_rows;
	counters_.query_slots_acquired += 2;
	rows_.push_back(std::move(row));
	sync_allocator_counters();
	return rows_.back().query_id;
}

TimestampTableRow *GpuTimestampCalibrator::find_row(uint64_t query_id)
{
	if (query_id >= rows_.size())
	{
		return nullptr;
	}
	TimestampTableRow &row = rows_[static_cast<size_t>(query_id)];
	return row.query_id == query_id ? &row : nullptr;
}

const TimestampTableRow *GpuTimestampCalibrator::find_row(uint64_t query_id) const
{
	if (query_id >= rows_.size())
	{
		return nullptr;
	}
	const TimestampTableRow &row = rows_[static_cast<size_t>(query_id)];
	return row.query_id == query_id ? &row : nullptr;
}

const std::vector<TimestampTableRow> &GpuTimestampCalibrator::table() const
{
	return rows_;
}

std::vector<TimestampTableRow> GpuTimestampCalibrator::rows_for_frame(uint64_t frame_id) const
{
	std::vector<TimestampTableRow> result;
	for (const TimestampTableRow &row : rows_)
	{
		if (row.frame_id == frame_id)
		{
			result.push_back(row);
		}
	}
	return result;
}

const char *GpuTimestampCalibrator::csv_header()
{
	return "query_id,frame_id,start_timestamp,end_timestamp,calibrated_value_ns,"
	       "raw_duration_ns,overhead_deducted_ns,settled_frame_id,pool_index,end_pool,"
	       "start_slot,end_slot,state,flags";
}

std::string GpuTimestampCalibrator::to_csv() const
{
	std::string csv = csv_header();
	csv.push_back('\n');

	char buffer[160];
	for (const TimestampTableRow &row : rows_)
	{
		std::snprintf(buffer, sizeof(buffer),
		              "%llu,%llu,%llu,%llu,%.3f,%.3f,%.3f,%llu,%u,%u,%u,%u,%s,%u\n",
		              static_cast<unsigned long long>(row.query_id),
		              static_cast<unsigned long long>(row.frame_id),
		              static_cast<unsigned long long>(row.start_timestamp),
		              static_cast<unsigned long long>(row.end_timestamp),
		              row.calibrated_value_ns, row.raw_duration_ns, row.overhead_deducted_ns,
		              static_cast<unsigned long long>(row.settled_frame_id),
		              static_cast<unsigned>(row.pool_index), static_cast<unsigned>(row.end_pool),
		              static_cast<unsigned>(row.start_slot), static_cast<unsigned>(row.end_slot),
		              row_state_name(row.state), static_cast<unsigned>(row.flags));
		csv += buffer;
	}
	return csv;
}

void GpuTimestampCalibrator::add_overhead_sample(uint64_t start_tick, uint64_t end_tick)
{
	overhead_calibrator_.add_tick_pair(start_tick, end_tick);
}

OverheadCalibration GpuTimestampCalibrator::calibrate_driver_overhead()
{
	overhead_result_ = overhead_calibrator_.result();
	return overhead_result_;
}

const OverheadCalibration &GpuTimestampCalibrator::overhead_calibration() const
{
	return overhead_result_;
}

double GpuTimestampCalibrator::effective_driver_overhead_ns() const
{
	if (config_.driver_overhead_ns > 0.0 && std::isfinite(config_.driver_overhead_ns))
	{
		return config_.driver_overhead_ns;
	}
	if (overhead_result_.valid)
	{
		return overhead_result_.median_ns;
	}
	return 0.0;
}

FrameSettlement GpuTimestampCalibrator::settle_frame(uint64_t settled_frame,
                                                     std::span<const RawTimestampQuery> batch)
{
	FrameSettlement settlement;
	settlement.frame_id = settled_frame;
	for (const RawTimestampQuery &query : batch)
	{
		settle_one(query, settled_frame, settlement);
	}
	sync_allocator_counters();
	return settlement;
}

const SettlementCounters &GpuTimestampCalibrator::counters() const
{
	return counters_;
}

DeviationReport GpuTimestampCalibrator::deviation_report() const
{
	return deviation_.report(config_.deviation_warn_relative);
}

DeviationEvaluator &GpuTimestampCalibrator::deviation_evaluator()
{
	return deviation_;
}

const DeviationEvaluator &GpuTimestampCalibrator::deviation_evaluator() const
{
	return deviation_;
}

QueryPoolReuseAllocator &GpuTimestampCalibrator::allocator()
{
	return allocator_;
}

const QueryPoolReuseAllocator &GpuTimestampCalibrator::allocator() const
{
	return allocator_;
}

void GpuTimestampCalibrator::reset()
{
	rows_.clear();
	counters_            = SettlementCounters{};
	overhead_calibrator_.clear();
	overhead_result_     = OverheadCalibration{};
	deviation_.reset();
	monotonic_guard_.reset();
	current_frame_       = 0;
	frames_begun_        = 0;
	allocator_ = QueryPoolReuseAllocator(config_.primary_pool_slots, config_.overflow_pool_slots,
	                                     config_.exhaustion_policy);
}

void GpuTimestampCalibrator::sync_allocator_counters()
{
	counters_.pool_exhaustion_events = allocator_.exhaustion_event_count();
	counters_.overflow_pools_created  = allocator_.overflow_pool_count();
}

void GpuTimestampCalibrator::release_row_slots(const TimestampTableRow &row)
{
	if (row.start_slot != kInvalidSlot)
	{
		allocator_.recycle(QuerySlot{row.pool_index, row.start_slot});
	}
	if (row.end_slot != kInvalidSlot && row.end_pool != kInvalidSlot)
	{
		allocator_.recycle(QuerySlot{row.end_pool, row.end_slot});
	}
}

void GpuTimestampCalibrator::settle_one(const RawTimestampQuery &query, uint64_t settled_frame,
                                       FrameSettlement &settlement)
{
	++settlement.processed;

	TimestampTableRow *row = find_row(query.query_id);
	if (row == nullptr)
	{
		// Adopt a query that was not pre-registered (e.g. a pool-range read).
		TimestampTableRow adopted;
		adopted.query_id = query.query_id;
		adopted.frame_id  = query.frame_id;
		rows_.push_back(adopted);
		row              = &rows_.back();
		++counters_.total_rows;
	}

	if (row->state == RowState::Exhausted)
	{
		++settlement.exhausted;
		++counters_.exhausted;
		return;
	}

	if (!query.results_ready)
	{
		// VK_NOT_READY: keep the row pending and its slots allocated until the
		// results arrive in a later frame (cross-frame query lifecycle).
		++settlement.still_pending;
		++counters_.pending;
		return;
	}

	row->settled_frame_id = settled_frame;

	if (!timestamp_available_ || !query.timestamps_valid)
	{
		row->state = RowState::Unavailable;
		row->flags |= kRowFlagUnavailable;
		release_row_slots(*row);
		++settlement.unavailable;
		++counters_.unavailable;
		return;
	}

	row->start_timestamp = query.start_tick;
	row->end_timestamp   = query.end_tick;

	// Frame alignment: the row is owned by the frame that submitted the GPU work;
	// settling in a later frame is recorded but does not move the row's frame.
	if (row->frame_id != settled_frame)
	{
		row->flags |= kRowFlagCrossFrame;
		++settlement.cross_frame;
		++counters_.cross_frame;
	}

	uint64_t delta_ticks           = 0;
	const TimestampVerdict verdict = classify_timestamp_pair(
	    query.start_tick, query.end_tick, config_.timestamp_valid_bits, config_.timestamp_period_ns,
	    config_.max_plausible_region_ns, &delta_ticks);

	// Sequence-level monotonic guard corroborates the per-pair classification.
	const TimestampVerdict guard_start = monotonic_guard_.observe(query.start_tick);
	const TimestampVerdict guard_end   = monotonic_guard_.observe(query.end_tick);
	const bool guard_reports_regression =
	    guard_start == TimestampVerdict::Regressed || guard_end == TimestampVerdict::Regressed;

	if (verdict == TimestampVerdict::Regressed || guard_reports_regression)
	{
		row->state             = RowState::Regressed;
		row->flags            |= kRowFlagRegression;
		row->raw_duration_ns   = timestamp_ticks_to_ns(delta_ticks, config_.timestamp_period_ns);
		row->calibrated_value_ns = 0.0;
		release_row_slots(*row);
		++settlement.regressed;
		++counters_.regressed;
		return;
	}

	const double raw_duration_ns = timestamp_ticks_to_ns(delta_ticks, config_.timestamp_period_ns);
	row->raw_duration_ns        = raw_duration_ns;

	if (verdict == TimestampVerdict::Wrapped)
	{
		row->flags |= kRowFlagWrapAround;
		++settlement.wrapped;
		++counters_.wrapped;
	}

	double calibrated_ns = raw_duration_ns;
	if (config_.deduct_driver_overhead)
	{
		const double overhead_ns = effective_driver_overhead_ns();
		if (overhead_ns > 0.0)
		{
			row->overhead_deducted_ns = std::min(raw_duration_ns, overhead_ns);
			calibrated_ns              = raw_duration_ns - overhead_ns;
			if (calibrated_ns < 0.0)
			{
				calibrated_ns = 0.0;
				row->flags |= kRowFlagClampedToZero;
			}
			row->flags |= kRowFlagOverheadDeducted;
			++settlement.overhead_deducted;
			++counters_.overhead_deducted;
		}
	}

	row->calibrated_value_ns = calibrated_ns;
	row->state                = RowState::Settled;
	++settlement.settled;
	++counters_.settled;

	if (query.reference_ns >= 0.0)
	{
		deviation_.add(calibrated_ns, query.reference_ns);
	}

	release_row_slots(*row);
}

}        // namespace vkb::gpu_timing
