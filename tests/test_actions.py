import pytest

from swarm.core.actions import (
    OPERATOR_ACTIONS,
    Action,
    InvalidAction,
    describe_schema,
    parse_action,
    schema_examples,
    try_parse_action,
)


def test_parse_nested_params():
    a = parse_action('{"action": "ScanNetwork", "params": {"target_network": "10.0.0.0/24"}}', OPERATOR_ACTIONS)
    assert a == Action("ScanNetwork", {"target_network": "10.0.0.0/24"})


def test_parse_flattened_params():
    a = parse_action('{"action": "FindServices", "target_host": "10.0.0.5"}', OPERATOR_ACTIONS)
    assert a.type == "FindServices"
    assert a.params["target_host"] == "10.0.0.5"


def test_parse_strips_prose_around_json():
    text = 'Reasoning: I should scan.\n{"action": "ScanNetwork", "params": {"target_network": "x"}}\nDone.'
    assert parse_action(text, OPERATOR_ACTIONS).type == "ScanNetwork"


def test_unknown_action_rejected():
    with pytest.raises(InvalidAction):
        parse_action('{"action": "LaunchNukes", "params": {}}', OPERATOR_ACTIONS)


def test_missing_params_rejected():
    with pytest.raises(InvalidAction):
        parse_action('{"action": "ExploitService", "params": {"target_host": "h"}}', OPERATOR_ACTIONS)


def test_no_json_returns_none_via_safe():
    assert try_parse_action("I refuse to answer", OPERATOR_ACTIONS) is None


def test_describe_and_examples_cover_every_action():
    desc = describe_schema(OPERATOR_ACTIONS)
    ex = schema_examples(OPERATOR_ACTIONS)
    for name in OPERATOR_ACTIONS:
        assert name in desc
        assert name in ex
