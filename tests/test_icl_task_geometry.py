from roboicl.policy.icl_task_geometry import (
    ICL_TASK_FEATURES,
    icl_estimate_task_geometry,
    icl_task_geometry_schema,
)
from roboicl.policy.dialogue_policy import DialogueConfig, Model


def _camera(x):
    return {
        "intrinsic_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
        "camera_to_environment": [
            [1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]
        ],
        "shape": [480, 640, 3],
    }


def _project(point, camera_x):
    depth = 1 - point[2]
    return [
        .5 + (point[0] - camera_x) * 500 / (640 * depth),
        .5 - point[1] * 500 / (480 * depth),
    ]


def test_icl_task_geometry_exports_roboicl_names():
    assert "hang_mugs" in ICL_TASK_FEATURES
    assert callable(icl_estimate_task_geometry)
    schema = icl_task_geometry_schema("hang_mugs")
    assert schema["type"] == ["object", "null"]


def test_hang_mug_geometry_preserves_measured_offset_and_aperture():
    points = {
        "handle_center": (.03, 0, 0),
        "handle_left": (.01, 0, 0),
        "handle_right": (.05, 0, 0),
        "peg_tip": (0, 0, 0),
        "peg_base": (0, 0, .1),
    }
    proposal = {
        "second_camera": "cam_left_wrist",
        "landmarks": {
            name: {
                "head": _project(point, -.15),
                "wrist": _project(point, .15),
            }
            for name, point in points.items()
        },
    }
    result = icl_estimate_task_geometry(
        "hang_mugs",
        proposal,
        {"cam_head": _camera(-.15), "cam_left_wrist": _camera(.15)},
    )
    assert result["status"] == "measured"
    assert round(result["moving_minus_target_m"][0], 2) == .03
    assert round(result["handle_aperture_width_m"], 2) == .04
    assert "peg_axis_unit" in result


def test_hang_geometry_tool_is_task_scoped():
    regular = object.__new__(Model)
    regular.dialogue_config = DialogueConfig()
    assert [tool["name"] for tool in regular._tools()] == ["act"]

    hang = object.__new__(Model)
    hang.dialogue_config = DialogueConfig(icl_task_geometry_kind="hang_mugs")
    hang.measure_pending = False
    tool = hang._tools()[0]
    assert tool["parameters"]["properties"]["mode"]["enum"] == ["move", "measure"]
    assert "icl_task_geometry" in tool["parameters"]["required"]
