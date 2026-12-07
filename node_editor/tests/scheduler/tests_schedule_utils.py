"""
Schedule parsing and next-run computation.

Everything the beat worker does hangs off these two answers: is this schedule
valid, and when does it next fire. The timezone cases matter most — a cron of
"every day at 09:00" has to mean 09:00 where the user lives, which is a
different UTC instant in summer than in winter, and the stored value is always
UTC.
"""
from datetime import datetime, timedelta, timezone as dt_timezone
from zoneinfo import ZoneInfo

from django.test import SimpleTestCase

from node_editor.scheduler.schedule_utils import (
    DEFAULT_TIMEZONE,
    MIN_INTERVAL_SECONDS,
    compute_next_run_at,
    isoformat_utc,
    normalize_schedule_form,
    parse_interval_seconds,
    parse_iso_datetime,
    pick,
    resolve_tz,
    truthy,
    validate_cron,
)


class PickTestCase(SimpleTestCase):
    def test_first_present_key_wins(self):
        self.assertEqual(pick({'a': 1, 'b': 2}, 'a', 'b'), 1)
        self.assertEqual(pick({'b': 2}, 'a', 'b'), 2)

    def test_none_is_treated_as_absent(self):
        self.assertEqual(pick({'a': None, 'b': 2}, 'a', 'b'), 2)

    def test_falsy_values_are_still_values(self):
        """interval_seconds=0 must reach validation, not silently default."""
        self.assertEqual(pick({'a': 0}, 'a', default=99), 0)
        self.assertEqual(pick({'a': False}, 'a', default=99), False)

    def test_default_when_nothing_matches(self):
        self.assertEqual(pick({}, 'a', default='fallback'), 'fallback')


class TruthyTestCase(SimpleTestCase):
    def test_booleans(self):
        self.assertTrue(truthy(True))
        self.assertFalse(truthy(False))

    def test_the_strings_a_checkbox_can_send(self):
        for value in ('1', 'true', 'TRUE', ' yes ', 'on'):
            self.assertTrue(truthy(value), msg=value)
        for value in ('0', 'false', 'no', 'off', '', '   '):
            self.assertFalse(truthy(value), msg=value)

    def test_numbers(self):
        self.assertTrue(truthy(1))
        self.assertFalse(truthy(0))

    def test_none_is_false(self):
        self.assertFalse(truthy(None))


class ResolveTzTestCase(SimpleTestCase):
    def test_a_named_zone_resolves(self):
        self.assertEqual(resolve_tz('Africa/Harare'), ZoneInfo('Africa/Harare'))

    def test_blank_and_missing_fall_back_to_utc(self):
        self.assertEqual(resolve_tz(None), ZoneInfo(DEFAULT_TIMEZONE))
        self.assertEqual(resolve_tz('   '), ZoneInfo(DEFAULT_TIMEZONE))

    def test_an_unknown_zone_is_rejected_by_name(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_tz('Mars/Olympus')
        self.assertIn('Mars/Olympus', str(ctx.exception))


class ParseIntervalSecondsTestCase(SimpleTestCase):
    def test_valid_intervals(self):
        self.assertEqual(parse_interval_seconds(60), 60)
        self.assertEqual(parse_interval_seconds('3600'), 3600)

    def test_a_sub_minute_interval_is_refused(self):
        """Anything faster than the beat tick would just pile up runs."""
        with self.assertRaises(ValueError) as ctx:
            parse_interval_seconds(30)
        self.assertIn(str(MIN_INTERVAL_SECONDS), str(ctx.exception))

    def test_zero_and_negative_are_refused(self):
        for bad in (0, -60):
            with self.assertRaises(ValueError):
                parse_interval_seconds(bad)

    def test_non_numeric_is_refused(self):
        for bad in ('hourly', None, ''):
            with self.assertRaises(ValueError):
                parse_interval_seconds(bad)


class ValidateCronTestCase(SimpleTestCase):
    def setUp(self):
        self.tz = ZoneInfo('UTC')

    def test_common_expressions_pass(self):
        for expr in ('0 9 * * *', '*/15 * * * *', '0 0 1 * *', '30 6 * * 1-5'):
            self.assertEqual(validate_cron(expr, self.tz), expr)

    def test_surrounding_whitespace_is_trimmed(self):
        self.assertEqual(validate_cron('  0 9 * * *  ', self.tz), '0 9 * * *')

    def test_an_empty_expression_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            validate_cron('', self.tz)
        self.assertIn('required', str(ctx.exception))

    def test_a_malformed_expression_is_refused_with_the_text(self):
        with self.assertRaises(ValueError) as ctx:
            validate_cron('not a cron', self.tz)
        self.assertIn('not a cron', str(ctx.exception))

    def test_out_of_range_fields_are_refused(self):
        with self.assertRaises(ValueError):
            validate_cron('99 * * * *', self.tz)


class NormalizeScheduleFormTestCase(SimpleTestCase):
    def test_an_interval_schedule(self):
        form = normalize_schedule_form({
            'enabled': True, 'schedule_type': 'interval', 'interval_seconds': 900,
            'timezone_name': 'Africa/Harare',
        })
        self.assertEqual(form, {
            'enabled': True,
            'schedule_type': 'interval',
            'interval_seconds': 900,
            'cron': '',
            'timezone_name': 'Africa/Harare',
        })

    def test_a_cron_schedule_carries_no_interval(self):
        form = normalize_schedule_form({
            'enabled': True, 'schedule_type': 'cron', 'cron': '0 9 * * *',
        })
        self.assertEqual(form['cron'], '0 9 * * *')
        self.assertIsNone(form['interval_seconds'])

    def test_camel_case_field_names_are_accepted(self):
        form = normalize_schedule_form({
            'enabled': 'true', 'scheduleType': 'interval', 'intervalSeconds': 300,
            'timezoneName': 'UTC',
        })
        self.assertEqual(form['schedule_type'], 'interval')
        self.assertEqual(form['interval_seconds'], 300)

    def test_defaults_for_an_empty_body(self):
        form = normalize_schedule_form({})
        self.assertFalse(form['enabled'])
        self.assertEqual(form['schedule_type'], 'interval')
        self.assertEqual(form['interval_seconds'], MIN_INTERVAL_SECONDS)
        self.assertEqual(form['timezone_name'], DEFAULT_TIMEZONE)

    def test_a_non_dict_body_is_treated_as_empty(self):
        self.assertEqual(normalize_schedule_form(None)['schedule_type'], 'interval')
        self.assertEqual(normalize_schedule_form('nonsense')['enabled'], False)

    def test_an_unknown_schedule_type_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            normalize_schedule_form({'schedule_type': 'yearly'})
        self.assertIn("'interval' or 'cron'", str(ctx.exception))

    def test_schedule_type_is_case_insensitive(self):
        self.assertEqual(normalize_schedule_form({'schedule_type': 'CRON', 'cron': '0 9 * * *'})
                         ['schedule_type'], 'cron')

    def test_a_cron_schedule_without_an_expression_is_refused(self):
        with self.assertRaises(ValueError):
            normalize_schedule_form({'schedule_type': 'cron'})

    def test_an_invalid_timezone_is_refused_before_anything_is_stored(self):
        with self.assertRaises(ValueError):
            normalize_schedule_form({'schedule_type': 'interval', 'timezone_name': 'Mars/Olympus'})

    def test_a_disabled_schedule_is_still_validated(self):
        """Saving a disabled-but-broken cron would fail later, in the worker."""
        with self.assertRaises(ValueError):
            normalize_schedule_form({'enabled': False, 'schedule_type': 'cron', 'cron': 'bad'})


class ComputeNextRunAtTestCase(SimpleTestCase):
    def test_a_disabled_schedule_never_fires(self):
        self.assertIsNone(compute_next_run_at({
            'enabled': False, 'schedule_type': 'interval', 'interval_seconds': 60,
        }))

    def test_a_non_dict_never_fires(self):
        self.assertIsNone(compute_next_run_at(None))

    def test_an_unknown_schedule_type_never_fires(self):
        self.assertIsNone(compute_next_run_at({'enabled': True, 'schedule_type': 'weekly'}))

    def test_an_interval_fires_that_many_seconds_later(self):
        base = datetime(2026, 6, 1, 12, 0, tzinfo=dt_timezone.utc)
        result = compute_next_run_at(
            {'enabled': True, 'schedule_type': 'interval', 'interval_seconds': 900},
            from_dt=base,
        )
        self.assertEqual(result, base + timedelta(seconds=900))

    def test_the_result_is_always_utc(self):
        base = datetime(2026, 6, 1, 12, 0, tzinfo=dt_timezone.utc)
        result = compute_next_run_at(
            {
                'enabled': True, 'schedule_type': 'interval',
                'interval_seconds': 60, 'timezone_name': 'Africa/Harare',
            },
            from_dt=base,
        )
        self.assertEqual(result.utcoffset(), timedelta(0))

    def test_a_naive_base_time_is_read_as_utc(self):
        naive = datetime(2026, 6, 1, 12, 0)
        result = compute_next_run_at(
            {'enabled': True, 'schedule_type': 'interval', 'interval_seconds': 60},
            from_dt=naive,
        )
        self.assertEqual(result, datetime(2026, 6, 1, 12, 1, tzinfo=dt_timezone.utc))

    def test_a_daily_cron_fires_at_that_local_hour(self):
        """09:00 in Harare (UTC+2) is 07:00 UTC — the stored value is the UTC one."""
        base = datetime(2026, 6, 1, 0, 0, tzinfo=dt_timezone.utc)
        result = compute_next_run_at(
            {
                'enabled': True, 'schedule_type': 'cron',
                'cron': '0 9 * * *', 'timezone_name': 'Africa/Harare',
            },
            from_dt=base,
        )
        self.assertEqual(result, datetime(2026, 6, 1, 7, 0, tzinfo=dt_timezone.utc))

    def test_the_same_cron_in_utc_fires_at_a_different_instant(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=dt_timezone.utc)
        result = compute_next_run_at(
            {
                'enabled': True, 'schedule_type': 'cron',
                'cron': '0 9 * * *', 'timezone_name': 'UTC',
            },
            from_dt=base,
        )
        self.assertEqual(result, datetime(2026, 6, 1, 9, 0, tzinfo=dt_timezone.utc))

    def test_a_daylight_saving_zone_shifts_between_summer_and_winter(self):
        """Same local 09:00; different UTC instant either side of the DST change."""
        cfg = {
            'enabled': True, 'schedule_type': 'cron',
            'cron': '0 9 * * *', 'timezone_name': 'Europe/London',
        }
        winter = compute_next_run_at(
            cfg, from_dt=datetime(2026, 1, 10, 0, 0, tzinfo=dt_timezone.utc),
        )
        summer = compute_next_run_at(
            cfg, from_dt=datetime(2026, 7, 10, 0, 0, tzinfo=dt_timezone.utc),
        )
        self.assertEqual(winter.hour, 9)
        self.assertEqual(summer.hour, 8)

    def test_the_next_fire_is_in_the_future_not_the_one_just_missed(self):
        base = datetime(2026, 6, 1, 9, 30, tzinfo=dt_timezone.utc)
        result = compute_next_run_at(
            {
                'enabled': True, 'schedule_type': 'cron',
                'cron': '0 9 * * *', 'timezone_name': 'UTC',
            },
            from_dt=base,
        )
        self.assertEqual(result, datetime(2026, 6, 2, 9, 0, tzinfo=dt_timezone.utc))

    def test_a_broken_stored_cron_raises_rather_than_firing_wrongly(self):
        with self.assertRaises(ValueError):
            compute_next_run_at({
                'enabled': True, 'schedule_type': 'cron', 'cron': 'nonsense',
            })

    def test_a_missing_interval_falls_back_to_the_minimum(self):
        base = datetime(2026, 6, 1, 12, 0, tzinfo=dt_timezone.utc)
        result = compute_next_run_at(
            {'enabled': True, 'schedule_type': 'interval'}, from_dt=base,
        )
        self.assertEqual(result, base + timedelta(seconds=MIN_INTERVAL_SECONDS))


class IsoformatUtcTestCase(SimpleTestCase):
    def test_utc_datetimes_end_in_z(self):
        dt = datetime(2026, 6, 1, 7, 0, tzinfo=dt_timezone.utc)
        self.assertEqual(isoformat_utc(dt), '2026-06-01T07:00:00Z')

    def test_other_zones_are_converted(self):
        dt = datetime(2026, 6, 1, 9, 0, tzinfo=ZoneInfo('Africa/Harare'))
        self.assertEqual(isoformat_utc(dt), '2026-06-01T07:00:00Z')

    def test_a_naive_datetime_is_read_as_utc(self):
        self.assertEqual(isoformat_utc(datetime(2026, 6, 1, 7, 0)), '2026-06-01T07:00:00Z')

    def test_none_stays_none(self):
        self.assertIsNone(isoformat_utc(None))


class ParseIsoDatetimeTestCase(SimpleTestCase):
    def test_a_z_suffixed_string_round_trips(self):
        self.assertEqual(
            parse_iso_datetime('2026-06-01T07:00:00Z'),
            datetime(2026, 6, 1, 7, 0, tzinfo=dt_timezone.utc),
        )

    def test_an_offset_string_is_converted_to_utc(self):
        self.assertEqual(
            parse_iso_datetime('2026-06-01T09:00:00+02:00'),
            datetime(2026, 6, 1, 7, 0, tzinfo=dt_timezone.utc),
        )

    def test_a_naive_string_is_read_as_utc(self):
        self.assertEqual(
            parse_iso_datetime('2026-06-01T07:00:00'),
            datetime(2026, 6, 1, 7, 0, tzinfo=dt_timezone.utc),
        )

    def test_a_datetime_is_passed_through_as_utc(self):
        dt = datetime(2026, 6, 1, 9, 0, tzinfo=ZoneInfo('Africa/Harare'))
        self.assertEqual(
            parse_iso_datetime(dt), datetime(2026, 6, 1, 7, 0, tzinfo=dt_timezone.utc),
        )

    def test_unparseable_and_empty_values_give_none(self):
        for bad in (None, '', 'yesterday', '2026-13-45'):
            self.assertIsNone(parse_iso_datetime(bad), msg=repr(bad))

    def test_it_round_trips_with_isoformat_utc(self):
        dt = datetime(2026, 6, 1, 7, 0, tzinfo=dt_timezone.utc)
        self.assertEqual(parse_iso_datetime(isoformat_utc(dt)), dt)
