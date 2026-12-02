from roboicl.icl_pour_tools import (
    icl_parse_pour_call,
    icl_pour_function_name,
    icl_pour_schemas,
)
from roboicl.policy.icl_pour_dialogue import ICLPourDialogueMixin
from roboicl.policy.dialogue_policy import DialogueConfig, Model


def test_icl_pour_tools_expose_task_local_names():
    names = {tool["name"] for tool in icl_pour_schemas("R")}
    assert names == {
        "icl_pour_measure_table",
        "icl_pour_measure_rim",
        "icl_pour_plan_route",
        "icl_pour_execute_route",
    }
    assert icl_pour_function_name("measure-table") == "icl_pour_measure_table"
    assert icl_parse_pour_call("icl_pour_measure_table", {"refresh": 0}, "R") == (
        "measure-table",
        {"refresh": 0},
    )


def test_icl_pour_dialogue_mixin_is_importable():
    assert ICLPourDialogueMixin.__name__ == "ICLPourDialogueMixin"


def test_dialogue_exposes_route_tools_only_when_enabled():
    regular = object.__new__(Model)
    regular.dialogue_config = DialogueConfig()
    assert [tool["name"] for tool in regular._tools()] == ["act"]

    route = object.__new__(Model)
    route.dialogue_config = DialogueConfig(icl_pour_variant="R")
    assert {tool["name"] for tool in route._tools()} == {
        "act",
        "icl_pour_measure_table",
        "icl_pour_measure_rim",
        "icl_pour_plan_route",
        "icl_pour_execute_route",
    }
