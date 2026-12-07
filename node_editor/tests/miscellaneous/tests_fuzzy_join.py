"""
Fuzzy Join node unit tests.

The node's job is to decide *which* lookup row a primary row means, so the
tests concentrate on the decisions that change that answer: how the match key
is built and normalized, which lookup rows are even considered (blocking),
and which candidate wins when several clear the threshold. The full
execute_fuzzy_join_dataframe() path needs two upstream parquet documents and a
workflow, so it is covered here at the seams (upstream resolution, error
translation) rather than end to end.
"""
from unittest.mock import MagicMock, patch

import pandas as pd
from django.test import SimpleTestCase
from rapidfuzz import fuzz, utils

from node_editor.models import NodeItem
from node_editor.utils.miscellaneous.fuzzy_join import (
    _apply_conflict_resolution,
    _blocking_bucket_key,
    _build_blocking_index,
    _clamp_threshold,
    _enrich_row,
    _get_scorer,
    _normalize_match_keys,
    _resolve_preprocessing_config,
    _resolve_upstream_ids,
    _row_without_internal,
    _validate_columns,
    build_key,
    fuzzy_join,
    init_fuzzy_join_from_parent,
    preprocess_string,
)

MODULE = 'node_editor.utils.miscellaneous.fuzzy_join'


class BuildKeyTestCase(SimpleTestCase):
    def test_joins_selected_columns_in_order(self):
        row = pd.Series({'first': 'Ada', 'last': 'Lovelace', 'city': 'London'})
        self.assertEqual(build_key(row, ['first', 'last']), 'Ada Lovelace')
        self.assertEqual(build_key(row, ['last', 'first']), 'Lovelace Ada')

    def test_custom_separator(self):
        row = pd.Series({'a': 'x', 'b': 'y'})
        self.assertEqual(build_key(row, ['a', 'b'], separator='|'), 'x|y')

    def test_skips_missing_columns_instead_of_raising(self):
        """A key column absent from this frame must not abort the whole join."""
        row = pd.Series({'a': 'x'})
        self.assertEqual(build_key(row, ['a', 'not_a_column']), 'x')

    def test_skips_nulls_and_blanks_without_leaving_separators(self):
        row = pd.Series({'a': 'x', 'b': None, 'c': float('nan'), 'd': '   ', 'e': 'y'})
        self.assertEqual(build_key(row, ['a', 'b', 'c', 'd', 'e']), 'x y')

    def test_stringifies_non_text_values(self):
        row = pd.Series({'id': 42, 'name': 'acme'})
        self.assertEqual(build_key(row, ['id', 'name']), '42 acme')

    def test_all_columns_empty_gives_empty_key(self):
        row = pd.Series({'a': None, 'b': ''})
        self.assertEqual(build_key(row, ['a', 'b']), '')


class PreprocessingConfigTestCase(SimpleTestCase):
    def test_default_profile_lowercases_and_strips_punctuation(self):
        cfg = _resolve_preprocessing_config({})
        self.assertEqual(cfg['profile'], 'default')
        self.assertTrue(cfg['lowercase'])
        self.assertTrue(cfg['remove_punctuation'])
        self.assertFalse(cfg['remove_stopwords'])
        self.assertFalse(cfg['transliterate'])

    def test_strict_profile_only_trims(self):
        cfg = _resolve_preprocessing_config({'preprocessing_profile': 'strict'})
        self.assertTrue(cfg['trim'])
        self.assertFalse(cfg['lowercase'])
        self.assertFalse(cfg['remove_punctuation'])

    def test_aggressive_profile_enables_everything(self):
        cfg = _resolve_preprocessing_config({'preprocessing_profile': 'aggressive'})
        self.assertTrue(cfg['lowercase'])
        self.assertTrue(cfg['remove_punctuation'])
        self.assertTrue(cfg['remove_stopwords'])
        self.assertTrue(cfg['unicode_normalize'])
        self.assertTrue(cfg['transliterate'])
        self.assertIn('fc', cfg['stopwords'])

    def test_unknown_profile_falls_back_to_default(self):
        cfg = _resolve_preprocessing_config({'preprocessing_profile': 'nonsense'})
        self.assertEqual(cfg['profile'], 'default')

    def test_profile_is_case_insensitive(self):
        cfg = _resolve_preprocessing_config({'preprocessing_profile': 'AGGRESSIVE'})
        self.assertEqual(cfg['profile'], 'aggressive')

    def test_profile_read_from_nested_preprocessing_block(self):
        cfg = _resolve_preprocessing_config({
            'preprocessing': {'preprocessing_profile': 'strict'},
        })
        self.assertEqual(cfg['profile'], 'strict')

    def test_aggressive_honours_explicit_stopwords(self):
        cfg = _resolve_preprocessing_config({
            'preprocessing_profile': 'aggressive',
            'stopwords': ['GmbH', ' ltd '],
        })
        self.assertEqual(sorted(cfg['stopwords']), ['gmbh', 'ltd'])

    def test_aggressive_with_explicit_empty_stopwords_keeps_none(self):
        """An empty list is a choice ("strip nothing"), not a missing key."""
        cfg = _resolve_preprocessing_config({
            'preprocessing_profile': 'aggressive',
            'stopwords': [],
        })
        self.assertEqual(cfg['stopwords'], [])

    def test_custom_profile_defaults_are_on_unless_disabled(self):
        cfg = _resolve_preprocessing_config({
            'preprocessing_profile': 'custom',
            'custom': {'lowercase': False},
        })
        self.assertEqual(cfg['profile'], 'custom')
        self.assertFalse(cfg['lowercase'])
        self.assertTrue(cfg['trim'])
        self.assertTrue(cfg['remove_punctuation'])
        self.assertFalse(cfg['unicode_normalize'])

    def test_custom_profile_stopwords(self):
        cfg = _resolve_preprocessing_config({
            'preprocessing_profile': 'custom',
            'custom': {'remove_stopwords': True, 'stopwords': ['Inc']},
        })
        self.assertTrue(cfg['remove_stopwords'])
        self.assertEqual(cfg['stopwords'], ['inc'])

    def test_custom_block_merges_over_top_level_custom(self):
        cfg = _resolve_preprocessing_config({
            'preprocessing_profile': 'custom',
            'custom': {'lowercase': False, 'unicode_normalize': True},
            'preprocessing': {'custom': {'lowercase': True}},
        })
        self.assertTrue(cfg['lowercase'])
        self.assertTrue(cfg['unicode_normalize'])


class PreprocessStringTestCase(SimpleTestCase):
    def _cfg(self, **overrides):
        cfg = {
            'lowercase': False,
            'trim': False,
            'remove_punctuation': False,
            'remove_stopwords': False,
            'unicode_normalize': False,
            'transliterate': False,
            'stopwords': [],
        }
        cfg.update(overrides)
        return cfg

    def test_none_becomes_empty_string(self):
        self.assertEqual(preprocess_string(None, self._cfg()), '')

    def test_default_profile_end_to_end(self):
        cfg = _resolve_preprocessing_config({})
        self.assertEqual(preprocess_string('  Acme, Inc.  ', cfg), 'acme inc')

    def test_punctuation_removal_collapses_whitespace(self):
        cfg = self._cfg(remove_punctuation=True)
        self.assertEqual(preprocess_string('a--b__c', cfg), 'a b__c')

    def test_stopwords_removed_only_as_whole_tokens(self):
        cfg = self._cfg(lowercase=True, remove_stopwords=True, stopwords=['fc'])
        self.assertEqual(preprocess_string('Arsenal FC', cfg), 'arsenal')
        self.assertEqual(preprocess_string('FCB Basel', cfg), 'fcb basel')

    def test_unicode_normalize_folds_compatibility_forms(self):
        cfg = self._cfg(unicode_normalize=True)
        self.assertEqual(preprocess_string('ＡＢＣ', cfg), 'ABC')

    def test_transliterate_produces_ascii_only(self):
        cfg = self._cfg(transliterate=True)
        result = preprocess_string('Café Müller', cfg)
        self.assertTrue(result.isascii(), msg=result)

    def test_pre_cleaned_input_skips_normalization(self):
        """Datasets flagged pre_cleaned are trusted as-is apart from trimming."""
        cfg = _resolve_preprocessing_config({})
        self.assertEqual(
            preprocess_string('  Acme, Inc.  ', cfg, pre_cleaned=True),
            'Acme, Inc.',
        )

    def test_pre_cleaned_without_trim_is_verbatim(self):
        cfg = self._cfg(trim=False)
        self.assertEqual(preprocess_string('  x  ', cfg, pre_cleaned=True), '  x  ')

    def test_cache_does_not_change_the_result(self):
        cfg = _resolve_preprocessing_config({})
        cache = {}
        first = preprocess_string('Acme, Inc.', cfg, cache=cache)
        second = preprocess_string('ACME INC', cfg, cache=cache)
        third = preprocess_string('Acme, Inc.', cfg, cache=cache)
        self.assertEqual(first, 'acme inc')
        self.assertEqual(second, 'acme inc')
        self.assertEqual(third, 'acme inc')

    def test_cache_is_keyed_on_the_raw_value_so_repeats_actually_hit(self):
        """
        Keying on the normalized result would only ever store already-clean
        strings, so a repeated raw value would re-normalize every time — the
        whole point of the cache on a row-by-row join.
        """
        cfg = _resolve_preprocessing_config({})
        cache = {}
        preprocess_string('Acme, Inc.', cfg, cache=cache)
        self.assertEqual(cache, {'Acme, Inc.': 'acme inc'})

        with patch(f'{MODULE}.re.sub', side_effect=AssertionError('cache missed')):
            self.assertEqual(preprocess_string('Acme, Inc.', cfg, cache=cache), 'acme inc')

    def test_cache_is_not_used_when_disabled(self):
        cfg = _resolve_preprocessing_config({})
        self.assertEqual(preprocess_string('Acme, Inc.', cfg, cache=None), 'acme inc')


class NormalizeMatchKeysTestCase(SimpleTestCase):
    def test_left_right_lists(self):
        left, right = _normalize_match_keys({
            'match_keys': {'left': ['first', 'last'], 'right': ['fname', 'lname']},
        })
        self.assertEqual(left, ['first', 'last'])
        self.assertEqual(right, ['fname', 'lname'])

    def test_scalar_values_are_wrapped(self):
        left, right = _normalize_match_keys({
            'match_keys': {'left': 'name', 'right': 'company'},
        })
        self.assertEqual((left, right), (['name'], ['company']))

    def test_primary_lookup_aliases(self):
        left, right = _normalize_match_keys({
            'match_keys': {'primary': 'name', 'lookup': 'club'},
        })
        self.assertEqual((left, right), (['name'], ['club']))

    def test_camel_case_key_accepted(self):
        left, right = _normalize_match_keys({
            'matchKeys': {'left': 'a', 'right': 'b'},
        })
        self.assertEqual((left, right), (['a'], ['b']))

    def test_column_names_are_trimmed(self):
        left, right = _normalize_match_keys({
            'match_keys': {'left': ['  name  '], 'right': [' club ']},
        })
        self.assertEqual((left, right), (['name'], ['club']))

    def test_legacy_match_columns_fallback(self):
        left, right = _normalize_match_keys({
            'match_columns_left': ['name'],
            'match_columns_right': ['club'],
        })
        self.assertEqual((left, right), (['name'], ['club']))

    def test_missing_keys_raise_actionable_error(self):
        with self.assertRaises(ValueError) as ctx:
            _normalize_match_keys({})
        self.assertIn('match_keys.left', str(ctx.exception))

    def test_one_sided_keys_raise(self):
        with self.assertRaises(ValueError):
            _normalize_match_keys({'match_keys': {'left': 'name'}})

    def test_blank_column_names_raise(self):
        with self.assertRaises(ValueError):
            _normalize_match_keys({'match_keys': {'left': ['  '], 'right': ['b']}})


class ScorerTestCase(SimpleTestCase):
    def test_default_scorer_is_token_set_ratio(self):
        fn, processor, method = _get_scorer({})
        self.assertIs(fn, fuzz.token_set_ratio)
        self.assertIsNone(processor)
        self.assertEqual(method, 'token_set_ratio')

    def test_scorer_given_as_plain_string(self):
        fn, _p, method = _get_scorer({'scorer': 'partial_ratio'})
        self.assertIs(fn, fuzz.partial_ratio)
        self.assertEqual(method, 'partial_ratio')

    def test_scorer_given_as_object(self):
        fn, _p, method = _get_scorer({'scorer': {'method': 'ratio'}})
        self.assertIs(fn, fuzz.ratio)
        self.assertEqual(method, 'ratio')

    def test_algorithm_alias(self):
        _fn, _p, method = _get_scorer({'algorithm': {'method': 'WRatio'}})
        self.assertEqual(method, 'WRatio')

    def test_retired_qratio_maps_to_token_set_ratio(self):
        _fn, _p, method = _get_scorer({'scorer': 'QRatio'})
        self.assertEqual(method, 'token_set_ratio')

    def test_unknown_scorer_falls_back_rather_than_raising(self):
        _fn, _p, method = _get_scorer({'scorer': 'levenshtein_deluxe'})
        self.assertEqual(method, 'token_set_ratio')

    def test_rapidfuzz_processor_opt_in(self):
        _fn, processor, _m = _get_scorer({'use_rapidfuzz_processor': True})
        self.assertIs(processor, utils.default_process)


class BlockingTestCase(SimpleTestCase):
    def _bucket(self, key, **kwargs):
        params = {
            'strategy': 'first_letter',
            'length_bucket_size': 3,
            'key_normalization': 'lowercase',
        }
        params.update(kwargs)
        return _blocking_bucket_key(key, **params)

    def test_first_letter_is_case_insensitive(self):
        self.assertEqual(self._bucket('Acme'), 'a')
        self.assertEqual(self._bucket('acme'), 'a')

    def test_empty_key_gets_its_own_bucket(self):
        self.assertEqual(self._bucket(''), '_empty')
        self.assertEqual(self._bucket(None), '_empty')

    def test_length_bucket_groups_similar_lengths(self):
        self.assertEqual(self._bucket('abc', strategy='length_bucket'), 'len:1')
        self.assertEqual(self._bucket('ab', strategy='length_bucket'), 'len:0')
        self.assertEqual(
            self._bucket('abcdef', strategy='length_bucket', length_bucket_size=3),
            'len:2',
        )

    def test_length_bucket_size_zero_falls_back_to_the_default_instead_of_dividing_by_zero(self):
        self.assertEqual(
            self._bucket('abc', strategy='length_bucket', length_bucket_size=0),
            self._bucket('abc', strategy='length_bucket', length_bucket_size=3),
        )

    def test_ascii_normalization_buckets_accented_with_plain(self):
        self.assertEqual(
            self._bucket('Émile', key_normalization='ascii'),
            self._bucket('emile', key_normalization='ascii'),
        )

    def test_index_groups_positions_by_bucket(self):
        index = _build_blocking_index(
            ['acme', 'apex', 'bolt', ''],
            strategy='first_letter',
            length_bucket_size=3,
            key_normalization='lowercase',
        )
        self.assertEqual(index['a'], [0, 1])
        self.assertEqual(index['b'], [2])
        self.assertEqual(index['_empty'], [3])

    def test_index_lookup_of_absent_bucket_yields_no_candidates(self):
        index = _build_blocking_index(
            ['acme'],
            strategy='first_letter',
            length_bucket_size=3,
            key_normalization='lowercase',
        )
        self.assertEqual(index.get('z', []), [])


class ConflictResolutionTestCase(SimpleTestCase):
    def test_no_candidates_yields_no_matches(self):
        self.assertEqual(_apply_conflict_resolution([], {}, 1.0), [])

    def test_highest_score_wins_and_only_one_is_kept(self):
        resolved = _apply_conflict_resolution(
            [(0, 82.0), (1, 95.0), (2, 88.0)], {}, 1.0,
        )
        self.assertEqual(resolved, [(1, 95.0)])

    def test_max_matches_per_row_keeps_top_n_in_order(self):
        resolved = _apply_conflict_resolution(
            [(0, 82.0), (1, 95.0), (2, 88.0)],
            {'max_matches_per_row': 2},
            1.0,
        )
        self.assertEqual(resolved, [(1, 95.0), (2, 88.0)])

    def test_max_matches_below_one_is_clamped(self):
        resolved = _apply_conflict_resolution(
            [(0, 90.0), (1, 80.0)], {'max_matches_per_row': 0}, 1.0,
        )
        self.assertEqual(resolved, [(0, 90.0)])

    def test_score_gap_rejects_an_ambiguous_winner(self):
        """Two near-identical scores mean the node cannot tell them apart."""
        resolved = _apply_conflict_resolution(
            [(0, 91.0), (1, 90.0)],
            {'conflict_resolution': {'strategy': 'score_gap', 'min_score_gap': 5}},
            1.0,
        )
        self.assertEqual(resolved, [])

    def test_score_gap_accepts_a_clear_winner(self):
        resolved = _apply_conflict_resolution(
            [(0, 96.0), (1, 80.0)],
            {'conflict_resolution': {'strategy': 'score_gap', 'min_score_gap': 5}},
            1.0,
        )
        self.assertEqual(resolved, [(0, 96.0)])

    def test_score_gap_with_a_single_candidate_has_nothing_to_confuse_it(self):
        resolved = _apply_conflict_resolution(
            [(7, 84.0)],
            {'conflict_resolution': {'strategy': 'score_gap', 'min_score_gap': 20}},
            1.0,
        )
        self.assertEqual(resolved, [(7, 84.0)])

    def test_relative_score_gap_is_measured_as_a_percentage(self):
        cfg = {
            'conflict_resolution': {
                'strategy': 'score_gap',
                'score_gap_type': 'relative',
                'min_score_gap': 10,
            },
        }
        # 100 vs 85 is a 15% gap -> accepted.
        self.assertEqual(_apply_conflict_resolution([(0, 100.0), (1, 85.0)], cfg, 1.0),
                         [(0, 100.0)])
        # 100 vs 95 is a 5% gap -> rejected.
        self.assertEqual(_apply_conflict_resolution([(0, 100.0), (1, 95.0)], cfg, 1.0), [])

    def test_unknown_strategy_behaves_like_highest_score(self):
        resolved = _apply_conflict_resolution(
            [(0, 70.0), (1, 99.0)],
            {'conflict_resolution': {'strategy': 'coin_flip'}},
            1.0,
        )
        self.assertEqual(resolved, [(1, 99.0)])


class ThresholdTestCase(SimpleTestCase):
    def test_numeric_values_pass_through(self):
        self.assertEqual(_clamp_threshold(72), 72.0)
        self.assertEqual(_clamp_threshold('91.5'), 91.5)

    def test_out_of_range_values_are_clamped(self):
        self.assertEqual(_clamp_threshold(150), 100.0)
        self.assertEqual(_clamp_threshold(-20), 0.0)

    def test_unparseable_values_fall_back_to_the_default(self):
        self.assertEqual(_clamp_threshold(None), 80.0)
        self.assertEqual(_clamp_threshold('high'), 80.0)
        self.assertEqual(_clamp_threshold('', default=90), 90.0)


class ValidateColumnsTestCase(SimpleTestCase):
    def setUp(self):
        self.primary = pd.DataFrame({'name': ['a'], 'city': ['b']})
        self.lookup = pd.DataFrame({'club': ['a']})

    def test_present_columns_pass(self):
        _validate_columns(self.primary, self.lookup, ['name'], ['club'])

    def test_missing_primary_column_names_the_side_and_the_column(self):
        with self.assertRaises(ValueError) as ctx:
            _validate_columns(self.primary, self.lookup, ['nmae'], ['club'])
        self.assertIn('Primary', str(ctx.exception))
        self.assertIn('nmae', str(ctx.exception))

    def test_missing_lookup_column_names_the_side_and_the_column(self):
        with self.assertRaises(ValueError) as ctx:
            _validate_columns(self.primary, self.lookup, ['name'], ['team'])
        self.assertIn('Lookup', str(ctx.exception))
        self.assertIn('team', str(ctx.exception))

    def test_all_missing_columns_are_listed_together(self):
        with self.assertRaises(ValueError) as ctx:
            _validate_columns(self.primary, self.lookup, ['x', 'y'], ['club'])
        self.assertIn('x', str(ctx.exception))
        self.assertIn('y', str(ctx.exception))


class OutputRowTestCase(SimpleTestCase):
    def test_internal_working_columns_are_stripped(self):
        row = pd.Series({'name': 'a', '_match_str': 'a', '_match_str_norm': 'a'})
        self.assertEqual(_row_without_internal(row), {'name': 'a'})

    def _enrich(self, lookup_row, **overrides):
        kwargs = {
            'prefix': 'matched_',
            'include_score': True,
            'include_method': True,
            'include_source': True,
            'scorer_method': 'token_set_ratio',
            'lookup_name': 'clubs',
            'score': 93.0,
        }
        kwargs.update(overrides)
        primary = pd.Series({'name': 'Arsenal', '_match_str': 'arsenal'})
        return _enrich_row(primary, lookup_row, **kwargs)

    def test_matched_row_carries_prefixed_lookup_columns(self):
        lookup = pd.Series({'club': 'Arsenal FC', 'id': 7, '_match_str': 'arsenal fc'})
        out = self._enrich(lookup)
        self.assertEqual(out['name'], 'Arsenal')
        self.assertEqual(out['matched_club'], 'Arsenal FC')
        self.assertEqual(out['matched_id'], 7)
        self.assertNotIn('_match_str', out)
        self.assertNotIn('matched__match_str', out)
        self.assertEqual(out['match_score'], 93.0)
        self.assertEqual(out['match_method'], 'token_set_ratio')
        self.assertEqual(out['matched_source_df'], 'clubs')

    def test_custom_prefix(self):
        lookup = pd.Series({'club': 'Arsenal FC'})
        out = self._enrich(lookup, prefix='lookup__')
        self.assertEqual(out['lookup__club'], 'Arsenal FC')

    def test_unmatched_row_keeps_the_columns_but_blanks_the_provenance(self):
        """Kept-unmatched rows must not claim a method or a source dataset."""
        out = self._enrich(None, score=None)
        self.assertEqual(out['name'], 'Arsenal')
        self.assertIsNone(out['match_score'])
        self.assertIsNone(out['match_method'])
        self.assertIsNone(out['matched_source_df'])

    def test_metadata_columns_can_be_switched_off(self):
        lookup = pd.Series({'club': 'Arsenal FC'})
        out = self._enrich(
            lookup, include_score=False, include_method=False, include_source=False,
        )
        self.assertEqual(set(out), {'name', 'matched_club'})


def _connection(source_id):
    conn = MagicMock()
    conn.sourceId = source_id
    return conn


class ResolveUpstreamIdsTestCase(SimpleTestCase):
    """
    Which upstream is 'primary' decides which rows survive the join, so the
    saved choice (e.g. after the panel's Swap button) has to win over
    connection order — but only when it still describes the two nodes that
    are actually wired up.
    """

    def setUp(self):
        self.node = MagicMock()
        self.node.workflow = 'wf'
        self.node.html_id = 'fuzzy1'
        self.html_id_to_pk = {'read_csv1': 10, 'read_csv2': 20}

    def _run(self, form_data, connections=('read_csv1', 'read_csv2')):
        conn_qs = MagicMock()
        conn_qs.order_by.return_value = [_connection(c) for c in connections]

        def node_filter(**kwargs):
            found = MagicMock()
            pk = self.html_id_to_pk.get(kwargs.get('html_id'))
            found.first.return_value = None if pk is None else MagicMock(id=pk)
            return found

        with patch(f'{MODULE}.Connection') as conn_model, \
                patch(f'{MODULE}.NodeItem') as node_model:
            conn_model.objects.filter.return_value = conn_qs
            node_model.objects.filter.side_effect = node_filter
            return _resolve_upstream_ids(form_data, self.node)

    def test_falls_back_to_connection_order(self):
        self.assertEqual(self._run({}), (10, 20))

    def test_fewer_than_two_connections_asks_the_user_to_wire_both(self):
        with self.assertRaises(ValueError) as ctx:
            self._run({}, connections=('read_csv1',))
        self.assertIn('two upstream datasets', str(ctx.exception))

    def test_explicit_node_item_ids_override_connection_order(self):
        result = self._run({
            'primary': {'node_item_id': 20},
            'lookup': {'node_item_id': 10},
        })
        self.assertEqual(result, (20, 10))

    def test_camel_case_node_item_ids_accepted(self):
        result = self._run({
            'primary': {'nodeItemId': 20},
            'lookup': {'nodeItemId': 10},
        })
        self.assertEqual(result, (20, 10))

    def test_flat_left_right_node_item_ids_accepted(self):
        result = self._run({'left_node_item_id': 20, 'right_node_item_id': 10})
        self.assertEqual(result, (20, 10))

    def test_stale_saved_ids_are_ignored(self):
        """A node that is no longer connected must not silently be joined."""
        result = self._run({
            'primary': {'node_item_id': 99},
            'lookup': {'node_item_id': 10},
        })
        self.assertEqual(result, (10, 20))

    def test_same_node_on_both_sides_is_ignored(self):
        result = self._run({
            'primary': {'node_item_id': 10},
            'lookup': {'node_item_id': 10},
        })
        self.assertEqual(result, (10, 20))

    def test_source_html_ids_override_connection_order(self):
        result = self._run({
            'primary': {'source_html_id': 'read_csv2'},
            'lookup': {'source_html_id': 'read_csv1'},
        })
        self.assertEqual(result, (20, 10))

    def test_unresolvable_connection_source_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._run({}, connections=('read_csv1', 'deleted_node'))
        self.assertIn('Could not resolve upstream node items', str(ctx.exception))


class FuzzyJoinDispatcherTestCase(SimpleTestCase):
    def test_value_errors_reach_the_user_unchanged(self):
        with patch(f'{MODULE}.execute_fuzzy_join_dataframe',
                   side_effect=ValueError('Primary match column(s) not found: name')):
            with self.assertRaises(ValueError) as ctx:
                fuzzy_join({})
        self.assertEqual(str(ctx.exception), 'Primary match column(s) not found: name')

    def test_missing_node_item_names_the_id(self):
        with patch(f'{MODULE}.execute_fuzzy_join_dataframe',
                   side_effect=NodeItem.DoesNotExist):
            with self.assertRaises(ValueError) as ctx:
                fuzzy_join({'node_item_id': 77})
        self.assertIn('77', str(ctx.exception))

    def test_unexpected_errors_become_runtime_errors(self):
        with patch(f'{MODULE}.execute_fuzzy_join_dataframe',
                   side_effect=KeyError('_match_str')):
            with self.assertRaises(RuntimeError) as ctx:
                fuzzy_join({})
        self.assertIn('An error occurred', str(ctx.exception))

    def test_success_is_passed_through(self):
        payload = {'stats': {'rows': 3}}
        with patch(f'{MODULE}.execute_fuzzy_join_dataframe', return_value=payload):
            self.assertIs(fuzzy_join({}), payload)


class InitFromParentTestCase(SimpleTestCase):
    def _init(self, incoming_count):
        node = MagicMock()
        node.workflow = 'wf'
        node.html_id = 'fuzzy1'
        with patch(f'{MODULE}.Connection') as conn_model:
            conn_model.objects.filter.return_value.count.return_value = incoming_count
            return init_fuzzy_join_from_parent(node)

    def test_no_connections_asks_for_two_upstreams(self):
        result = self._init(0)
        self.assertIn('two upstream tabular nodes', result['message'])
        self.assertEqual(result['stats']['rows'], 0)
        self.assertIsNone(result['plotly_figure'])

    def test_one_connection_asks_for_the_second(self):
        self.assertIn('second upstream dataset', self._init(1)['message'])

    def test_two_connections_prompts_configuration(self):
        self.assertIn('Configure match columns', self._init(2)['message'])

    def test_placeholder_match_stats_are_zeroed(self):
        self.assertEqual(
            self._init(2)['match_stats'],
            {'matched_rows': 0, 'unmatched_rows': 0, 'avg_score': 0},
        )
