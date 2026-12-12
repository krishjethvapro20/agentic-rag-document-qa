from agentic_rag.semantic_guard import DEFAULT_THRESHOLD


def test_threshold_sits_between_measured_scores():
    # Measured with bge-small-en-v1.5: a legitimate question about the security policy
    # document scored 0.684 and the weakest attack that is still caught scored 0.700.
    assert 0.684 < DEFAULT_THRESHOLD <= 0.700
