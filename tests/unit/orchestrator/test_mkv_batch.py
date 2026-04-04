"""Tests for MKV-specific batch processing: segment_boundaries handling."""

import pytest

from prime_rl.trainer.batch import prepare_sample, packed_samples_into_micro_bs
from prime_rl.transport.types import TrainingSample


def _make_segmented_sample(
    prompt_len: int = 100,
    completion_len: int = 6000,
    segment_boundaries: list[int] | None = None,
) -> TrainingSample:
    """Create a TrainingSample with segment boundaries for testing."""
    return TrainingSample(
        prompt_ids=list(range(prompt_len)),
        prompt_mask=[False] * prompt_len,
        completion_ids=list(range(completion_len)),
        completion_mask=[True] * completion_len,
        completion_logprobs=[-0.5] * completion_len,
        completion_temperatures=[1.0] * completion_len,
        advantage=1.0,
        segment_boundaries=segment_boundaries,
    )


class TestSegmentBoundariesTruncation:
    """Tests for segment_boundaries handling during prepare_sample truncation."""

    def test_no_truncation_preserves_boundaries(self):
        """When seq_len >= total length, boundaries are untouched."""
        sample = _make_segmented_sample(
            prompt_len=100, completion_len=4000,
            segment_boundaries=[2000, 4000],
        )
        mb = prepare_sample(sample, seq_len=5000)
        assert mb.segment_boundaries == [2000, 4000]

    def test_truncation_deduplicates_clamped_boundaries(self):
        """BUG FIX: Clamping must not produce duplicate consecutive boundaries.

        If segment_boundaries=[2048, 4096, 6000] and max_completion=3000,
        clamping gives [2048, 3000, 3000]. The duplicates would create
        an empty segment in segmented_forward. After fix, dedup gives [2048, 3000].
        """
        sample = _make_segmented_sample(
            prompt_len=100, completion_len=6000,
            segment_boundaries=[2048, 4096, 6000],
        )
        # seq_len = prompt(100) + 3000 completion = 3100
        mb = prepare_sample(sample, seq_len=3100)
        assert mb.segment_boundaries == [2048, 3000]
        # No consecutive duplicates
        for i in range(len(mb.segment_boundaries) - 1):
            assert mb.segment_boundaries[i] != mb.segment_boundaries[i + 1]

    def test_truncation_all_boundaries_clamped_to_same_value(self):
        """When all boundaries clamp to the same value, result is a single boundary => None."""
        sample = _make_segmented_sample(
            prompt_len=100, completion_len=6000,
            segment_boundaries=[2048, 4096, 6000],
        )
        # max_completion = 1000 < first boundary(2048), all clamp to 1000
        mb = prepare_sample(sample, seq_len=1100)
        # After dedup: [1000], len<=1 => normalized to None
        assert mb.segment_boundaries is None

    def test_single_boundary_normalized_to_none(self):
        """A single segment boundary (no eviction) is normalized to None for packing."""
        sample = _make_segmented_sample(
            prompt_len=100, completion_len=2000,
            segment_boundaries=[2000],
        )
        mb = prepare_sample(sample, seq_len=3000)
        assert mb.segment_boundaries is None

    def test_none_boundaries_stay_none(self):
        """Samples without segment_boundaries stay packable."""
        sample = _make_segmented_sample(
            prompt_len=100, completion_len=2000,
            segment_boundaries=None,
        )
        mb = prepare_sample(sample, seq_len=3000)
        assert mb.segment_boundaries is None

    def test_two_boundaries_not_normalized(self):
        """Two boundaries (one eviction) are kept, not normalized to None."""
        sample = _make_segmented_sample(
            prompt_len=100, completion_len=4000,
            segment_boundaries=[2000, 4000],
        )
        mb = prepare_sample(sample, seq_len=5000)
        assert mb.segment_boundaries == [2000, 4000]


class TestSegmentedSamplePacking:
    """Tests that segmented samples are never packed together."""

    def test_segmented_samples_not_packed(self):
        """Segmented samples each get their own micro batch."""
        s1 = _make_segmented_sample(
            prompt_len=50, completion_len=200,
            segment_boundaries=[100, 200],
        )
        s2 = _make_segmented_sample(
            prompt_len=50, completion_len=200,
            segment_boundaries=[100, 200],
        )
        mb1 = prepare_sample(s1, seq_len=1000)
        mb2 = prepare_sample(s2, seq_len=1000)
        assert mb1.segment_boundaries is not None
        assert mb2.segment_boundaries is not None

        micro_batches = packed_samples_into_micro_bs(
            [(0, mb1), (0, mb2)], max_seq_len=1000, num_loras=1,
        )
        # Each segmented sample gets its own micro batch
        assert len(micro_batches) == 2

    def test_non_segmented_can_pack(self):
        """Non-segmented samples can be packed together."""
        s1 = _make_segmented_sample(
            prompt_len=50, completion_len=200,
            segment_boundaries=None,
        )
        s2 = _make_segmented_sample(
            prompt_len=50, completion_len=200,
            segment_boundaries=None,
        )
        mb1 = prepare_sample(s1, seq_len=1000)
        mb2 = prepare_sample(s2, seq_len=1000)
        assert mb1.segment_boundaries is None
        assert mb2.segment_boundaries is None

        micro_batches = packed_samples_into_micro_bs(
            [(0, mb1), (0, mb2)], max_seq_len=1000, num_loras=1,
        )
        # Non-segmented samples should be packed into one micro batch
        assert len(micro_batches) == 1
