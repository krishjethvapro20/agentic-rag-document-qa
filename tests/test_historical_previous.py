from agentic_rag.nodes import detect_historical_query


def test_previous_and_prior_with_a_noun_in_between_are_historical():
    for q in ("What was the previous hotel cap per night?",
              "What was the previous annual leave entitlement?",
              "What is the previous meal allowance per day?",
              "What was the prior hotel cap?"):
        assert detect_historical_query(q), q


def test_normal_questions_are_not_flagged():
    for q in ("What is the hotel cap per night?",
              "How many days of annual leave do employees get?",
              "What is the threshold for approval?",
              "What is the current meal allowance?",
              "Go to the previous page of the report.",
              "How old is the building?"):
        assert not detect_historical_query(q), q
