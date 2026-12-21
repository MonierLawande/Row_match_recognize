"""
Comprehensive test suite for pandas-based MATCH_RECOGNIZE implementation.

Based on TestRowPatternMatching.java from Trino, this file contains test cases
that validate compliance with the SQL:2016 standard and compatibility with Trino's behavior.
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

# Add the src directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import the match_recognize implementation
from src.executor.match_recognize import match_recognize

class TestRowPatternMatching:
    """
    Test suite for the match_recognize implementation, mirroring Trino's TestRowPatternMatching.java.
    """

    def setup_method(self):
        """Setup for each test method."""
        # Common test data used across multiple tests
        self.simple_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5, 6, 7, 8],
            'value': [90, 80, 70, 80, 90, 50, 40, 60]
        })
        
        self.basic_data = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'value': [90, 80, 70, 70]
        })
        
        self.skip_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5, 6],
            'value': [90, 80, 70, 80, 70, 80]
        })

    @pytest.mark.parametrize("pattern, lengths", [
        ("A | A B", [1, 1]),
        ("A B | A", [2, 2]),
        ("(A | A B) B", [2, 2]),
        ("(A B | A) B", [3, 2]),
        ("A B*?", [1, 1]),
        ("A B??", [1, 1]),
        ("A B{0,2}?", [1, 1]),
        ("A B*? B", [2, 2]),
        ("A B*", [3, 2]),
    ])
    def test_preferred_match_must_satisfy_whole_pattern(self, pattern, lengths):
        df = pd.DataFrame({"id": range(1, 6), "category": list("ABBAB")})
        result = match_recognize(f"""
            SELECT * FROM data MATCH_RECOGNIZE (
                ORDER BY id
                MEASURES FIRST(id) AS start_id, COUNT(*) AS n
                ONE ROW PER MATCH
                PATTERN ({pattern})
                DEFINE A AS category = 'A', B AS category = 'B'
            )
        """, df)
        assert result.to_dict("records") == [
            {"start_id": 1, "n": lengths[0]}, {"start_id": 4, "n": lengths[1]}
        ]

    @pytest.mark.parametrize("pattern, labels", [
        ("(B | A)+", "BBBB"),
        ("(B | A) (A | B)", "BABA"),
        ("A | A B", "AAAA"),
        ("A B*?", "AAAA"),
    ])
    def test_choice_order_when_labels_overlap(self, pattern, labels):
        df = pd.DataFrame({"id": [1, 2, 3, 4]})
        result = match_recognize(f"""
            SELECT * FROM data MATCH_RECOGNIZE (
                ORDER BY id
                MEASURES CLASSIFIER() AS label
                ALL ROWS PER MATCH
                PATTERN ({pattern})
                DEFINE A AS id > 0, B AS id > 0
            )
        """, df)
        assert result["label"].tolist() == list(labels)

    def test_overlapping_labels_with_missing_suffix(self):
        # A and B accept the same rows. Neither choice can make C succeed.
        df = pd.DataFrame({"id": range(1, 41)})
        result = match_recognize("""
            SELECT * FROM data MATCH_RECOGNIZE (
                ORDER BY id
                MEASURES COUNT(*) AS n
                ONE ROW PER MATCH
                PATTERN ((B | A)+ C)
                DEFINE A AS id > 0, B AS id > 0, C AS id < 0
            )
        """, df)
        assert result.empty

    def test_simple_query(self):
        """Test a simple match_recognize query with various features."""
        df = self.simple_data
        
        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match,
                RUNNING LAST(value) AS val,
                CLASSIFIER() AS label
            ALL ROWS PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN (A B+ C+)
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value > PREV(C.value)
        ) AS m
        """
        
        result = match_recognize(query, df)
        
        # Validate result structure
        assert result is not None
        assert not result.empty
        assert 'id' in result.columns
        assert 'match' in result.columns
        assert 'val' in result.columns
        assert 'label' in result.columns
        
        # Validate match results - should match Trino's expected output
        expected_rows = [
            (1, 1, 90, 'A'),
            (2, 1, 80, 'B'),
            (3, 1, 70, 'B'),
            (4, 1, 80, 'C'),
            (5, 1, 90, 'C'),
            (6, 2, 50, 'A'),
            (7, 2, 40, 'B'),
            (8, 2, 60, 'C')
        ]
        
        # Check row count
        assert len(result) == len(expected_rows)
        
        # Check each row's values
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label

    def test_row_pattern(self):
        """Test various row pattern syntax features."""
        df = self.basic_data
        
        # Test empty pattern
        query_template = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match,
                RUNNING LAST(value) AS val,
                CLASSIFIER() AS label
            ALL ROWS PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            {pattern_define}
        ) AS m
        """
        
        # Empty pattern test
        query = query_template.format(
            pattern_define="""
            PATTERN (() | A)
            DEFINE A AS true
            """
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        assert len(result) == 4  # Should match all rows with empty pattern
        
        # Check for null values in classifier
        for i in range(len(result)):
            assert result.iloc[i]['label'] is None
            
        # Test anchor pattern: partition start (^)
        query = query_template.format(
            pattern_define="""
            PATTERN (^A)
            DEFINE A AS true
            """
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        assert len(result) == 1  # Should match only the first row
        assert result.iloc[0]['id'] == 1
        assert result.iloc[0]['label'] == 'A'
        
        # Test anchor pattern: partition end ($)
        query = query_template.format(
            pattern_define="""
            PATTERN (A$)
            DEFINE A AS true
            """
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        assert len(result) == 1  # Should match only the last row
        assert result.iloc[0]['id'] == 4
        assert result.iloc[0]['label'] == 'A'
        
        # Test pattern concatenation
        query = query_template.format(
            pattern_define="""
            PATTERN (A B C)
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value = PREV(C.value)
            """
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        assert len(result) == 3  # Should match a sequence of 3 rows
        
        expected_rows = [
            (2, 1, 80, 'A'),
            (3, 1, 70, 'B'),
            (4, 1, 70, 'C')
        ]
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test pattern alternation
        query = query_template.format(
            pattern_define="""
            PATTERN (B | C | A)
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value <= PREV(C.value)
            """
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        assert len(result) == 4  # Should match all rows
        
        expected_rows = [
            (1, 1, 90, 'A'),
            (2, 2, 80, 'B'),
            (3, 3, 70, 'B'),
            (4, 4, 70, 'C')
        ]
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test pattern permutation
        query = query_template.format(
            pattern_define="""
            PATTERN (PERMUTE(B, C))
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value < PREV(C.value)
            """
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        assert len(result) == 2  # Should match a sequence of 2 rows
        
        expected_rows = [
            (2, 1, 80, 'B'),
            (3, 1, 70, 'C')
        ]
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test grouped pattern
        query = query_template.format(
            pattern_define="""
            PATTERN (((A) (B (C))))
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value = PREV(C.value)
            """
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        assert len(result) == 3  # Should match a sequence of 3 rows
        
        expected_rows = [
            (2, 1, 80, 'A'),
            (3, 1, 70, 'B'),
            (4, 1, 70, 'C')
        ]
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label

    def test_pattern_quantifiers(self):
        """Test pattern quantifiers (*, +, ?, {n,m}, etc.)."""
        df = self.basic_data
        
        query_template = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match,
                RUNNING LAST(value) AS val,
                CLASSIFIER() AS label
            ALL ROWS PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            {pattern}
            DEFINE B AS B.value <= PREV(B.value)
        ) AS m
        """
        
        # Test * quantifier (greedy)
        query = query_template.format(
            pattern="PATTERN (B*)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 1, None, None),  # Empty match
            (2, 2, 80, 'B'),     # Start of non-empty match
            (3, 2, 70, 'B'),
            (4, 2, 70, 'B')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            if value is None:
                assert pd.isna(result.iloc[i]['val']) or result.iloc[i]['val'] is None
            else:
                assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test *? quantifier (reluctant)
        query = query_template.format(
            pattern="PATTERN (B*?)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        # Should match all rows with empty matches
        expected_rows = [
            (1, 1, None, None),
            (2, 2, None, None),
            (3, 3, None, None),
            (4, 4, None, None)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            if value is None:
                assert pd.isna(result.iloc[i]['val']) or result.iloc[i]['val'] is None
            else:
                assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test + quantifier (greedy)
        query = query_template.format(
            pattern="PATTERN (B+)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (2, 1, 80, 'B'),
            (3, 1, 70, 'B'),
            (4, 1, 70, 'B')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test +? quantifier (reluctant)
        query = query_template.format(
            pattern="PATTERN (B+?)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (2, 1, 80, 'B'),
            (3, 2, 70, 'B'),
            (4, 3, 70, 'B')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label

    def test_exclusion_syntax(self):
        """Test exclusion syntax in patterns {- pattern -}."""
        df = self.simple_data
        
        query_template = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match,
                RUNNING LAST(value) AS val,
                CLASSIFIER() AS label
            ALL ROWS PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            {pattern}
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value > PREV(C.value)
        ) AS m
        """
        
        # No exclusion -- outputting all matched rows
        query = query_template.format(
            pattern="PATTERN (A B+ C+)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 1, 90, 'A'),
            (2, 1, 80, 'B'),
            (3, 1, 70, 'B'),
            (4, 1, 80, 'C'),
            (5, 1, 90, 'C'),
            (6, 2, 50, 'A'),
            (7, 2, 40, 'B'),
            (8, 2, 60, 'C')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Exclude rows matched to 'B'
        query = query_template.format(
            pattern="PATTERN (A {- B+ -} C+)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 1, 90, 'A'),
            (4, 1, 80, 'C'),
            (5, 1, 90, 'C'),
            (6, 2, 50, 'A'),
            (8, 2, 60, 'C')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Adjacent exclusions: exclude rows matched to 'A' and 'B'
        query = query_template.format(
            pattern="PATTERN ({- A -} {- B+ -} C+)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (4, 1, 80, 'C'),
            (5, 1, 90, 'C'),
            (8, 2, 60, 'C')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label

    def test_after_match_skip(self):
        """Test AFTER MATCH SKIP modes."""
        df = self.skip_data
        
        query_template = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match,
                RUNNING LAST(value) AS val,
                CLASSIFIER() AS label
            ALL ROWS PER MATCH
            {skip_mode}
            PATTERN (A B+ C+ D?)
            SUBSET U = (C, D)
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value > PREV(C.value),
                D AS false
        ) AS m
        """
        
        # SKIP PAST LAST ROW
        query = query_template.format(
            skip_mode="AFTER MATCH SKIP PAST LAST ROW"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 1, 90, 'A'),
            (2, 1, 80, 'B'),
            (3, 1, 70, 'B'),
            (4, 1, 80, 'C')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # SKIP TO NEXT ROW
        query = query_template.format(
            skip_mode="AFTER MATCH SKIP TO NEXT ROW"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 1, 90, 'A'),
            (2, 1, 80, 'B'),
            (3, 1, 70, 'B'),
            (4, 1, 80, 'C'),
            (2, 2, 80, 'A'),
            (3, 2, 70, 'B'),
            (4, 2, 80, 'C'),
            (4, 3, 80, 'A'),
            (5, 3, 70, 'B'),
            (6, 3, 80, 'C')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # SKIP TO FIRST C
        query = query_template.format(
            skip_mode="AFTER MATCH SKIP TO FIRST C"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 1, 90, 'A'),
            (2, 1, 80, 'B'),
            (3, 1, 70, 'B'),
            (4, 1, 80, 'C'),
            (4, 2, 80, 'A'),
            (5, 2, 70, 'B'),
            (6, 2, 80, 'C')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label

    def test_output_modes(self):
        """Test output modes (ONE ROW PER MATCH, ALL ROWS PER MATCH, etc.)."""
        df = self.basic_data
        
        query_template = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match,
                RUNNING LAST(value) AS val,
                CLASSIFIER() AS label
            {rows_per_match}
            AFTER MATCH SKIP PAST LAST ROW
            {pattern}
            DEFINE B AS B.value < PREV(B.value)
        ) AS m
        """
        
        # Test ONE ROW PER MATCH (default)
        query = query_template.format(
            rows_per_match="ONE ROW PER MATCH",
            pattern="PATTERN (B*)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, None, None),  # Empty match
            (2, 70, 'B'),     # Non-empty match
            (3, None, None)   # Empty match at end
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['match'] == match_num
            if value is None:
                assert pd.isna(result.iloc[i]['val']) or result.iloc[i]['val'] is None
            else:
                assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test ALL ROWS PER MATCH
        query = query_template.format(
            rows_per_match="ALL ROWS PER MATCH",
            pattern="PATTERN (B*)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 1, None, None),  # Empty match
            (2, 2, 80, 'B'),     # Start of non-empty match
            (3, 2, 70, 'B'),
            (4, 3, None, None)   # Empty match at end
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            if value is None:
                assert pd.isna(result.iloc[i]['val']) or result.iloc[i]['val'] is None
            else:
                assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test ALL ROWS PER MATCH OMIT EMPTY MATCHES
        query = query_template.format(
            rows_per_match="ALL ROWS PER MATCH OMIT EMPTY MATCHES",
            pattern="PATTERN (B*)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (2, 2, 80, 'B'),
            (3, 2, 70, 'B')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label
            
        # Test ALL ROWS PER MATCH WITH UNMATCHED ROWS
        query = query_template.format(
            rows_per_match="ALL ROWS PER MATCH WITH UNMATCHED ROWS",
            pattern="PATTERN (B+)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, None, None, None),  # Unmatched row
            (2, 1, 80, 'B'),       # Start of match
            (3, 1, 70, 'B'),
            (4, None, None, None)  # Unmatched row
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, value, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            if match_num is None:
                assert pd.isna(result.iloc[i]['match']) or result.iloc[i]['match'] is None
            else:
                assert result.iloc[i]['match'] == match_num
            if value is None:
                assert pd.isna(result.iloc[i]['val']) or result.iloc[i]['val'] is None
            else:
                assert result.iloc[i]['val'] == value
            assert result.iloc[i]['label'] == label

    def test_classifier_function(self):
        """Test CLASSIFIER() function."""
        df = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'value': [90, 80, 70, 80]
        })
        
        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                CLASSIFIER() AS label,
                NEXT(CLASSIFIER()) AS next_label
            ALL ROWS PER MATCH
            PATTERN (A B+ C+)
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value > PREV(C.value)
        ) AS m
        """
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 'A', 'B'),
            (2, 'B', 'B'),
            (3, 'B', 'C'),
            (4, 'C', None)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, label, next_label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['label'] == label
            if next_label is None:
                assert pd.isna(result.iloc[i]['next_label']) or result.iloc[i]['next_label'] is None
            else:
                assert result.iloc[i]['next_label'] == next_label

    def test_navigation_functions(self):
        """Test navigation functions (PREV, NEXT, FIRST, LAST)."""
        df = pd.DataFrame({
            'id': [1, 2, 3],
            'value': [10, 20, 30]
        })
        
        query_template = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES {measure} AS measure
            ALL ROWS PER MATCH
            PATTERN (A+)
            DEFINE A AS true
        ) AS m
        """
        
        # Test RUNNING LAST(value) - default
        query = query_template.format(
            measure="value"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 10),
            (2, 20),
            (3, 30)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, measure) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['measure'] == measure
            
        # Test FINAL LAST(value)
        query = query_template.format(
            measure="FINAL LAST(value)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 30),
            (2, 30),
            (3, 30)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, measure) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['measure'] == measure
            
        # Test RUNNING FIRST(value)
        query = query_template.format(
            measure="RUNNING FIRST(value)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 10),
            (2, 10),
            (3, 10)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, measure) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['measure'] == measure
            
        # Test with logical offset
        query = query_template.format(
            measure="FINAL LAST(value, 2)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 10),
            (2, 10),
            (3, 10)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, measure) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['measure'] == measure
            
        # Test with physical offset (PREV)
        query = query_template.format(
            measure="PREV(value)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, None),
            (2, 10),
            (3, 20)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, measure) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            if measure is None:
                assert pd.isna(result.iloc[i]['measure']) or result.iloc[i]['measure'] is None
            else:
                assert result.iloc[i]['measure'] == measure
                
        # Test with physical offset (NEXT)
        query = query_template.format(
            measure="NEXT(value)"
        )
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 20),
            (2, 30),
            (3, None)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, measure) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            if measure is None:
                assert pd.isna(result.iloc[i]['measure']) or result.iloc[i]['measure'] is None
            else:
                assert result.iloc[i]['measure'] == measure

    def test_partitioning_and_ordering(self):
        """Test PARTITION BY and ORDER BY."""
        df = pd.DataFrame({
            'id': [1, 2, 3, 4, 5, 1, 2, 3, 2, 1, 3, 3],
            'part': ['p1', 'p1', 'p1', 'p1', 'p1', 'p2', 'p2', 'p2', 'p3', 'p3', 'p3', 'p3'],
            'value': [90, 80, 70, 80, 90, 20, 20, 10, 60, 50, 70, 70]
        })
        
        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            PARTITION BY part
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match,
                PREV(RUNNING LAST(value)) AS val,
                CLASSIFIER() AS label
            ALL ROWS PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN (B+)
            DEFINE B AS B.value < PREV(B.value)
        ) AS m
        """
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        # Expected results: Only matches where B.value < PREV(B.value) is satisfied
        # For p1: ids [1,2,3,4,5] with values [90,80,70,80,90]
        #   - Match 1: id=2 (80<90) and id=3 (70<80) ✓
        #   - id=5 cannot match because 90 >= 80 (PREV value from id=4)
        # For p2: ids [1,2,3] with values [20,20,10]  
        #   - Match 1: id=3 (10<20) ✓
        expected_rows = [
            ('p1', 2, 1, 90, 'B'),
            ('p1', 3, 1, 80, 'B'),
            ('p2', 3, 1, 20, 'B')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (part, id_val, match_num, val, label) in enumerate(expected_rows):
            assert result.iloc[i]['part'] == part
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == val
            assert result.iloc[i]['label'] == label

    def test_partition_by_keeps_null_key_rows(self):
        """NULL partition keys form a partition instead of dropping rows."""
        df = pd.DataFrame({
            'part': ['p1', None, 'p1', None],
            'id': [2, 1, 4, 3],
        })
        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            PARTITION BY part
            ORDER BY id
            MEASURES
                FIRST(A.id) AS first_id,
                LAST(A.id) AS last_id
            ONE ROW PER MATCH
            PATTERN (A+)
            DEFINE A AS true
        ) AS m
        """

        result = match_recognize(query, df)

        assert len(result) == 2
        non_null = result[result['part'].notna()].iloc[0]
        null_key = result[result['part'].isna()].iloc[0]
        assert (non_null['first_id'], non_null['last_id']) == (2, 4)
        assert (null_key['first_id'], null_key['last_id']) == (1, 3)

    def test_order_by_direction_controls_first_and_last(self):
        """ASC and DESC must define the row sequence used by measures."""
        df = pd.DataFrame({'id': [1, 2, 3, 4, 5, 6]})

        for direction, expected in [
            ('ASC', {'first_id': 1, 'last_id': 6}),
            ('DESC', {'first_id': 6, 'last_id': 1}),
            ('desc', {'first_id': 6, 'last_id': 1}),
        ]:
            query = f"""
            SELECT *
            FROM data
            MATCH_RECOGNIZE (
                ORDER BY id {direction}
                MEASURES
                    FIRST(A.id) AS first_id,
                    LAST(A.id) AS last_id
                ONE ROW PER MATCH
                PATTERN (A+)
                DEFINE A AS true
            ) AS m
            """

            result = match_recognize(query, df)
            assert result.to_dict('records') == [expected]

    def test_order_by_desc_is_applied_inside_each_partition(self):
        """Direction metadata must reach every independently sorted partition."""
        df = pd.DataFrame({
            'part': ['p1', 'p2', 'p1', 'p2', 'p1', 'p2'],
            'id': [1, 2, 3, 1, 2, 3],
        })
        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            PARTITION BY part
            ORDER BY id DESC
            MEASURES
                FIRST(A.id) AS first_id,
                LAST(A.id) AS last_id
            ONE ROW PER MATCH
            PATTERN (A+)
            DEFINE A AS true
        ) AS m
        """

        result = match_recognize(query, df)
        assert result.to_dict('records') == [
            {'part': 'p1', 'first_id': 3, 'last_id': 1},
            {'part': 'p2', 'first_id': 3, 'last_id': 1},
        ]

    def test_order_by_supports_mixed_column_directions(self):
        """Every ORDER BY item keeps its own direction."""
        df = pd.DataFrame({
            'row_id': [12, 21, 11, 22, 13, 23],
            'grp': ['A', 'B', 'A', 'B', 'A', 'B'],
            'seq': [2, 1, 1, 2, 3, 3],
        })
        query = """
        SELECT row_id
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY grp ASC, seq DESC
            ALL ROWS PER MATCH
            PATTERN (X+)
            DEFINE X AS true
        ) AS m
        """

        result = match_recognize(query, df)
        assert result['row_id'].tolist() == [13, 12, 11, 23, 22, 21]

    def test_order_by_applies_null_placement_and_preserves_peers(self):
        """Explicit null placement is per key and sorting peers is stable."""
        df = pd.DataFrame({
            'row_id': ['two', 'null-a', 'one', 'null-b', 'three'],
            'id': [2, None, 1, None, 3],
        })

        cases = [
            ('ASC NULLS LAST', ['one', 'two', 'three', 'null-a', 'null-b']),
            ('desc nulls first', ['null-a', 'null-b', 'three', 'two', 'one']),
        ]
        for order_spec, expected in cases:
            query = f"""
            SELECT row_id
            FROM data
            MATCH_RECOGNIZE (
                ORDER BY id {order_spec}
                ALL ROWS PER MATCH
                PATTERN (A+)
                DEFINE A AS true
            ) AS m
            """

            result = match_recognize(query, df)
            assert result['row_id'].tolist() == expected

        mixed_df = pd.DataFrame({
            'row_id': ['value-2', 'null-1', 'value-null', 'null-3', 'value-1'],
            'major': [1, None, 1, None, 1],
            'minor': [2, 1, None, 3, 1],
        })
        mixed_query = """
        SELECT row_id
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY
                major ASC NULLS LAST,
                minor DESC NULLS FIRST
            ALL ROWS PER MATCH
            PATTERN (A+)
            DEFINE A AS true
        ) AS m
        """
        mixed_result = match_recognize(mixed_query, mixed_df)
        assert mixed_result['row_id'].tolist() == [
            'value-null',
            'value-2',
            'value-1',
            'null-3',
            'null-1',
        ]

    def test_subset_functionality(self):
        """Test SUBSET functionality."""
        df = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'value': [90, 80, 70, 80]
        })
        
        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match,
                RUNNING LAST(value) AS val,
                CLASSIFIER(U) AS lower_or_higher,
                CLASSIFIER(W) AS label
            ALL ROWS PER MATCH
            PATTERN ((L | H) A)
            SUBSET
                U = (L, H),
                W = (A, L, H)
            DEFINE
                A AS A.value = 80,
                L AS L.value < 80,
                H AS H.value > 80
        ) AS m
        """
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 1, 90, 'H', 'H'),
            (2, 1, 80, 'H', 'A'),
            (3, 2, 70, 'L', 'L'),
            (4, 2, 80, 'L', 'A')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, val, lower_or_higher, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match'] == match_num
            assert result.iloc[i]['val'] == val
            assert result.iloc[i]['lower_or_higher'] == lower_or_higher
            assert result.iloc[i]['label'] == label

    def test_match_number_function(self):
        """Test MATCH_NUMBER() function."""
        df = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'value': [90, 80, 70, 80]
        })
        
        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                MATCH_NUMBER() AS match_num,
                CLASSIFIER() AS label
            ALL ROWS PER MATCH
            AFTER MATCH SKIP TO NEXT ROW
            PATTERN (A+)
            DEFINE A AS true
        ) AS m
        """
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            # A+ is greedy. SKIP TO NEXT ROW changes only the next
            # candidate start, so each suffix is a separate overlapping
            # match rather than a one-row minimal match.
            (1, 1, 'A'), (2, 1, 'A'), (3, 1, 'A'), (4, 1, 'A'),
            (2, 2, 'A'), (3, 2, 'A'), (4, 2, 'A'),
            (3, 3, 'A'), (4, 3, 'A'),
            (4, 4, 'A')
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, match_num, label) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['match_num'] == match_num
            assert result.iloc[i]['label'] == label

    def test_running_and_final_semantics(self):
        """Test RUNNING and FINAL semantics."""
        df = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'value': [90, 80, 70, 100, 200]
        })
        
        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                CLASSIFIER() AS label,
                FINAL LAST(CLASSIFIER()) AS final_label,
                RUNNING LAST(value) AS running_value,
                FINAL LAST(value) AS final_value,
                RUNNING LAST(A.value) AS A_running_value,
                FINAL LAST(A.value) AS A_final_value,
                RUNNING LAST(B.value) AS B_running_value,
                FINAL LAST(B.value) AS B_final_value,
                RUNNING LAST(C.value) AS C_running_value,
                FINAL LAST(C.value) AS C_final_value
            ALL ROWS PER MATCH
            PATTERN (A B+ C+)
            DEFINE
                B AS B.value < PREV(B.value),
                C AS C.value > PREV(C.value)
        ) AS m
        """
        
        result = match_recognize(query, df)
        assert result is not None
        assert not result.empty
        
        expected_rows = [
            (1, 'A', 'C', 90, 200, 90, 90, None, 70, None, 200),
            (2, 'B', 'C', 80, 200, 90, 90, 80, 70, None, 200),
            (3, 'B', 'C', 70, 200, 90, 90, 70, 70, None, 200),
            (4, 'C', 'C', 100, 200, 90, 90, 70, 70, 100, 200),
            (5, 'C', 'C', 200, 200, 90, 90, 70, 70, 200, 200)
        ]
        
        assert len(result) == len(expected_rows)
        
        for i, (id_val, label, final_label, running_value, final_value, 
                A_running_value, A_final_value, B_running_value, B_final_value, 
                C_running_value, C_final_value) in enumerate(expected_rows):
            assert result.iloc[i]['id'] == id_val
            assert result.iloc[i]['label'] == label
            assert result.iloc[i]['final_label'] == final_label
            assert result.iloc[i]['running_value'] == running_value
            assert result.iloc[i]['final_value'] == final_value
            assert result.iloc[i]['A_running_value'] == A_running_value
            assert result.iloc[i]['A_final_value'] == A_final_value
            
            # Handle None values
            if B_running_value is None:
                assert pd.isna(result.iloc[i]['B_running_value']) or result.iloc[i]['B_running_value'] is None
            else:
                assert result.iloc[i]['B_running_value'] == B_running_value
                
            if B_final_value is None:
                assert pd.isna(result.iloc[i]['B_final_value']) or result.iloc[i]['B_final_value'] is None
            else:
                assert result.iloc[i]['B_final_value'] == B_final_value
                
            if C_running_value is None:
                assert pd.isna(result.iloc[i]['C_running_value']) or result.iloc[i]['C_running_value'] is None
            else:
                assert result.iloc[i]['C_running_value'] == C_running_value
                
            if C_final_value is None:
                assert pd.isna(result.iloc[i]['C_final_value']) or result.iloc[i]['C_final_value'] is None
            else:
                assert result.iloc[i]['C_final_value'] == C_final_value


# ----------------------------------------------------------------------------
# Faithful conversions from src/TestRowPatternMatching.java:
#   testExclusionSyntax (all 10), testAfterMatchSkip (all 8),
#   testUnionVariable (1) -- exact Trino expected values.
# ----------------------------------------------------------------------------

from tests.test_java_reference_parity import run_query, assert_rows

JAVA_EXCLUSION_QUERY = """
SELECT m.id AS row_id, m.match, m.val, m.label
FROM data
MATCH_RECOGNIZE (
    ORDER BY id
    MEASURES match_number() AS match, RUNNING LAST(value) AS val, classifier() AS label
    ALL ROWS PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN ({pattern})
    DEFINE B AS B.value < PREV (B.value),
           C AS C.value > PREV (C.value)
) AS m
"""

_FULL8 = [(1, 1, 90, "A"), (2, 1, 80, "B"), (3, 1, 70, "B"), (4, 1, 80, "C"),
          (5, 1, 90, "C"), (6, 2, 50, "A"), (7, 2, 40, "B"), (8, 2, 60, "C")]

JAVA_EXCLUSION_CASES = [
    ("A B+ C+", _FULL8),
    ("A {- B+ -} C+", [(1, 1, 90, "A"), (4, 1, 80, "C"), (5, 1, 90, "C"),
                       (6, 2, 50, "A"), (8, 2, 60, "C")]),
    ("{- A -} {- B+ -} C+", [(4, 1, 80, "C"), (5, 1, 90, "C"), (8, 2, 60, "C")]),
    ("A {- {- B+ -} C+ -}", [(1, 1, 90, "A"), (6, 2, 50, "A")]),
    ("{- A B+ C+ -}", []),
    ("A B+ {- ()* -} C+", _FULL8),
    ("A {- B -}+ {- C -}+", [(1, 1, 90, "A"), (6, 2, 50, "A")]),
    ("A {- B -}* {- C -}*", [(1, 1, 90, "A"), (6, 2, 50, "A")]),
    ("A {- B -}{1,2} {- C -}{1,2}", [(1, 1, 90, "A"), (6, 2, 50, "A")]),
    ("A {- C -}{2,3} {- B -}{2,3}", [(3, 1, 70, "A")]),
]


class TestExclusionSyntaxJavaReference:
    """All 10 testExclusionSyntax assertions with Trino's exact outputs."""

    @pytest.fixture
    def df8(self):
        return pd.DataFrame({"id": [1, 2, 3, 4, 5, 6, 7, 8],
                             "value": [90, 80, 70, 80, 90, 50, 40, 60]})

    @pytest.mark.parametrize("pattern,expected", JAVA_EXCLUSION_CASES,
                             ids=[(c.values[0] if hasattr(c, 'values') else c[0]) for c in JAVA_EXCLUSION_CASES])
    def test_java_exclusion(self, df8, pattern, expected):
        result = run_query(JAVA_EXCLUSION_QUERY.format(pattern=pattern), df8)
        assert_rows(result, expected, ["row_id", "match", "val", "label"])


JAVA_SKIP_QUERY = """
SELECT m.id, m.match, m.val, m.label
FROM data
MATCH_RECOGNIZE (
    ORDER BY id
    MEASURES match_number() AS match, RUNNING LAST(value) AS val, classifier() AS label
    ALL ROWS PER MATCH
    {skip}
    PATTERN (A B+ C+ D?)
    SUBSET U = (C, D)
    DEFINE B AS B.value < PREV (B.value),
           C AS C.value > PREV (C.value),
           D AS false
) AS m
"""

_SKIP_M1 = [(1, 1, 90, "A"), (2, 1, 80, "B"), (3, 1, 70, "B"), (4, 1, 80, "C")]
_SKIP_TO_B = _SKIP_M1 + [(4, 2, 80, "A"), (5, 2, 70, "B"), (6, 2, 80, "C")]

JAVA_SKIP_CASES = [
    ("AFTER MATCH SKIP PAST LAST ROW", _SKIP_M1),
    ("AFTER MATCH SKIP TO NEXT ROW",
     _SKIP_M1 + [(2, 2, 80, "A"), (3, 2, 70, "B"), (4, 2, 80, "C"),
                 (4, 3, 80, "A"), (5, 3, 70, "B"), (6, 3, 80, "C")]),
    ("AFTER MATCH SKIP TO FIRST C", _SKIP_TO_B),
    ("AFTER MATCH SKIP TO LAST B", _SKIP_TO_B),
    ("AFTER MATCH SKIP TO B", _SKIP_TO_B),
    ("AFTER MATCH SKIP TO U", _SKIP_TO_B),
]


class TestAfterMatchSkipJavaReference:
    """All 8 testAfterMatchSkip assertions (6 outputs + 2 runtime failures)."""

    @pytest.fixture
    def df6(self):
        return pd.DataFrame({"id": [1, 2, 3, 4, 5, 6],
                             "value": [90, 80, 70, 80, 70, 80]})

    @pytest.mark.parametrize("skip,expected", JAVA_SKIP_CASES,
                             ids=[(c.values[0] if hasattr(c, 'values') else c[0]).replace("AFTER MATCH SKIP ", "") for c in JAVA_SKIP_CASES])
    def test_java_skip_mode(self, df6, skip, expected):
        result = run_query(JAVA_SKIP_QUERY.format(skip=skip), df6)
        assert_rows(result, expected, ["id", "match", "val", "label"])

    def test_java_skip_to_first_row_of_match_fails(self, df6):
        """Trino: 'AFTER MATCH SKIP failed: cannot skip to first row of match'."""
        with pytest.raises(Exception):
            match_recognize(JAVA_SKIP_QUERY.format(skip="AFTER MATCH SKIP TO A"), df6)

    def test_java_skip_to_unmatched_label_fails(self, df6):
        """Trino: 'AFTER MATCH SKIP failed: pattern variable is not present in match'."""
        with pytest.raises(Exception):
            match_recognize(JAVA_SKIP_QUERY.format(skip="AFTER MATCH SKIP TO D"), df6)


class TestUnionVariableJavaReference:
    """testUnionVariable: CLASSIFIER(U) over SUBSET variables, exact outputs."""

    def test_java_classifier_of_union_variables(self):
        df = pd.DataFrame({"id": [1, 2, 3, 4], "value": [90, 80, 70, 80]})
        query = """
        SELECT m.id, m.match, m.val, m.lower_or_higher, m.label
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES match_number() AS match,
                     RUNNING LAST(value) AS val,
                     classifier(U) AS lower_or_higher,
                     classifier(W) AS label
            ALL ROWS PER MATCH
            PATTERN ((L | H) A)
            SUBSET U = (L, H), W = (A, L, H)
            DEFINE A AS A.value = 80,
                   L AS L.value < 80,
                   H AS H.value > 80
        ) AS m
        """
        expected = [
            (1, 1, 90, "H", "H"),
            (2, 1, 80, "H", "A"),
            (3, 2, 70, "L", "L"),
            (4, 2, 80, "L", "A"),
        ]
        result = run_query(query, df)
        assert_rows(result, expected, ["id", "match", "val", "lower_or_higher", "label"])


class TestVectorizedPatternCoverage:
    """Verify that predicate vectorization is independent of pattern syntax.

    MATCH_RECOGNIZE cannot safely vectorize every *matching operation*: empty
    matches, exclusions, anchors, PERMUTE, SUBSET, non-default skip modes, and
    context-dependent DEFINE expressions still require the general matcher.
    Row-local DEFINE predicates, however, must be precomputed for every
    supported pattern family so the general matcher can use the same boolean
    decision arrays without changing semantics.
    """

    @pytest.fixture
    def categorized_rows(self):
        return pd.DataFrame({
            "id": range(1, 9),
            "category": ["A", "B", "C", "D", "A", "B", "C", "D"],
            "value": [1, 2, 3, 4, 5, 6, 7, 8],
        })

    @pytest.mark.parametrize(
        "pattern,extra_clause,define_clause,expected_variables",
        [
            (
                "A B C",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
                {"A", "B", "C"},
            ),
            (
                "A{1,2} B+ C*",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
                {"A", "B", "C"},
            ),
            (
                "A B? C",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
                {"A", "B", "C"},
            ),
            (
                "(A | B) C",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
                {"A", "B", "C"},
            ),
            (
                "(A | B)+ (C{1,2} D*)+",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C', D AS D.category = 'D'",
                {"A", "B", "C", "D"},
            ),
            (
                "A {- B -} C",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
                {"A", "B", "C"},
            ),
            (
                "^ A B C D A B C D $",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C', D AS D.category = 'D'",
                {"A", "B", "C", "D"},
            ),
            (
                "PERMUTE(A, B) C",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
                {"A", "B", "C"},
            ),
            (
                "(() | A)",
                "",
                "A AS A.category = 'A'",
                {"A"},
            ),
            (
                "(A | B) C",
                "SUBSET U = (A, B)",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
                {"A", "B", "C"},
            ),
            (
                "A B C",
                "",
                "A AS A.category = 'A', B AS B.value > PREV(B.value), C AS C.category = 'C'",
                {"A", "B", "C"},
            ),
        ],
        ids=[
            "sequence",
            "bounded-and-unbounded-quantifiers",
            "optional",
            "alternation",
            "nested",
            "exclusion",
            "anchors",
            "permute",
            "empty-alternation",
            "subset",
            "physical-navigation",
        ],
    )
    def test_row_local_predicates_are_vectorized_for_every_pattern_family(
        self,
        monkeypatch,
        categorized_rows,
        pattern,
        extra_clause,
        define_clause,
        expected_variables,
    ):
        from src.matcher.matcher import EnhancedMatcher

        observed = []
        original = EnhancedMatcher._vectorize_simple_define_conditions

        def record_condition_matrix(matcher, rows):
            matrix = original(matcher, rows)
            observed.append(set(matrix))
            return matrix

        monkeypatch.setattr(
            EnhancedMatcher,
            "_vectorize_simple_define_conditions",
            record_condition_matrix,
        )

        query = f"""
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES MATCH_NUMBER() AS match_id
            ONE ROW PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN ({pattern})
            {extra_clause}
            DEFINE {define_clause}
        ) AS m
        """
        match_recognize(query, categorized_rows)

        assert observed
        assert any(expected_variables <= variables for variables in observed)

    def test_cross_variable_string_predicate_is_not_misclassified_as_row_local(
        self, monkeypatch, categorized_rows
    ):
        """Qualified references to another variable require match context."""
        from src.matcher.matcher import EnhancedMatcher

        observed = []
        original = EnhancedMatcher._vectorize_simple_define_conditions

        def record_condition_matrix(matcher, rows):
            matrix = original(matcher, rows)
            observed.append(set(matrix))
            return matrix

        monkeypatch.setattr(
            EnhancedMatcher,
            "_vectorize_simple_define_conditions",
            record_condition_matrix,
        )

        query = """
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES MATCH_NUMBER() AS match_id
            PATTERN (A B)
            DEFINE
                A AS A.category = 'A',
                B AS B.category = 'B' AND A.category = 'A'
        ) AS m
        """
        match_recognize(query, categorized_rows)

        assert observed
        assert any("A" in variables for variables in observed)
        assert all("B" not in variables for variables in observed)

    @pytest.mark.parametrize(
        "pattern,extra_clause,define_clause",
        [
            (
                "A B C",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
            ),
            (
                "A{1,2} B+ C*",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
            ),
            (
                "(A | B)+ (C{1,2} D*)+",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C', D AS D.category = 'D'",
            ),
            (
                "A {- B -} C",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
            ),
            (
                "^ A B C D A B C D $",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C', D AS D.category = 'D'",
            ),
            (
                "PERMUTE(A, B) C",
                "",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
            ),
            (
                "(() | A)",
                "",
                "A AS A.category = 'A'",
            ),
            (
                "(A | B) C",
                "SUBSET U = (A, B)",
                "A AS A.category = 'A', B AS B.category = 'B', C AS C.category = 'C'",
            ),
            (
                "A B C",
                "",
                "A AS A.category = 'A', B AS B.value > PREV(B.value), C AS C.category = 'C'",
            ),
        ],
        ids=[
            "sequence",
            "quantified",
            "nested-alternation",
            "exclusion",
            "anchors",
            "permute",
            "empty-alternation",
            "subset",
            "physical-navigation",
        ],
    )
    def test_vectorized_results_equal_the_scalar_reference_path(
        self,
        monkeypatch,
        categorized_rows,
        pattern,
        extra_clause,
        define_clause,
    ):
        """Optimizations must be observationally identical to scalar matching."""
        from src.matcher.matcher import EnhancedMatcher

        query = f"""
        SELECT *
        FROM data
        MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES
                FIRST(id) AS start_id,
                LAST(id) AS end_id,
                MATCH_NUMBER() AS match_id
            ONE ROW PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN ({pattern})
            {extra_clause}
            DEFINE {define_clause}
        ) AS m
        """

        optimized = match_recognize(query, categorized_rows)

        # Disable both predicate precomputation and complete-pattern fast
        # plans.  This executes the context-aware scalar matcher as an
        # independent semantic reference using the same compiled automaton.
        monkeypatch.setattr(
            EnhancedMatcher,
            "_vectorize_simple_define_conditions",
            lambda matcher, rows: {},
        )
        monkeypatch.setattr(
            EnhancedMatcher,
            "_can_use_linear_quantifier_plan",
            lambda matcher, config=None: False,
        )
        monkeypatch.setattr(
            EnhancedMatcher,
            "_can_use_row_local_dfa_fast_path",
            lambda matcher, config=None: False,
        )

        scalar = match_recognize(query, categorized_rows)
        pd.testing.assert_frame_equal(optimized, scalar)
