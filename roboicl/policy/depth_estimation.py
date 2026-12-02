"""Model-declared optical-axis depth; validation never measures its accuracy."""
import math

DEPTH_INSTRUCTIONS = (
    'Explicit depth estimation is enabled for LIVE decisions only. Every act must '
    'include observation_id copied from the latest LIVE observation and a nonempty '
    'depth_estimates list beside actions and execution_note. Each entry has exactly '
    'object (descriptive visual label), camera (name in current view_specs), '
    'pixel_uv ([column,row] in that current camera tile, measured from its top-left), '
    'and depth_m (your positive optical-axis Z estimate in metres, NOT Euclidean range). '
    'Subtract layout_offset_uv when reading a triptych. Cover the current interaction '
    'object; during placement include the destination too. Both arm commands remain '
    'mandatory; coverage follows the actual interaction, not one object per arm. '
    'Estimate from the latest RGB, supplied calibration and current proprioception. '
    'These are estimates, not measured depth or privileged coordinates. Do not infer '
    'LIVE depth from TRAIN or old images, request real depth/backprojection/ground-truth '
    'error tools, or treat syntax validation as accuracy or coverage validation. '
    'If current evidence is insufficient, do not invent precision or issue unsupported '
    'motion: reply with plain JSON {"type":"depth_unavailable",'
    '"observation_id":"copy-current-id","reason":"brief explanation"}, without '
    'an act call. This ends policy inference without opening grippers or issuing a '
    'new robot action. Existing safety handling still applies. '
    'The declaration describes this one current synchronized bimanual decision, not '
    'future frames in the predicted chunk. Keep execution_note brief. '
    'Historical TRAIN acts predate this LIVE declaration format and intentionally '
    'contain no observation_id or depth_estimates; do not fabricate annotations for them.'
)


def extend_depth_schema(schema):
    schema['properties'].update({
        'observation_id': {'type': 'string', 'minLength': 1},
        'depth_estimates': {'type': 'array', 'minItems': 1, 'maxItems': 32,
            'items': {'type': 'object', 'additionalProperties': False,
                'properties': {'object': {'type': 'string', 'minLength': 1, 'maxLength': 200},
                    'camera': {'type': 'string'},
                    'pixel_uv': {'type': 'array', 'minItems': 2, 'maxItems': 2,
                                 'items': {'type': 'number'}},
                    'depth_m': {'type': 'number', 'exclusiveMinimum': 0}},
                'required': ['object', 'camera', 'pixel_uv', 'depth_m']}}})
    schema['required'] += ['observation_id', 'depth_estimates']


def validate_depth(args, observation_id, views):
    if set(args) != {'actions', 'execution_note', 'observation_id', 'depth_estimates'}:
        raise ValueError('Depth act requires exactly the declared top-level fields')
    if args['observation_id'] != observation_id:
        raise ValueError('stale_observation_id')
    estimates = args['depth_estimates']
    if not isinstance(estimates, list) or not 1 <= len(estimates) <= 32:
        raise ValueError('depth_estimates requires 1..32 entries')
    for item in estimates:
        if not isinstance(item, dict) or set(item) != {'object', 'camera', 'pixel_uv', 'depth_m'}:
            raise ValueError('Invalid depth estimate fields')
        if not isinstance(item['object'], str) or not item['object'].strip() or len(item['object']) > 200:
            raise ValueError('Descriptive object label required')
        if not isinstance(item['camera'], str) or item['camera'] not in views:
            raise ValueError('Depth camera is not in current view_specs')
        uv, depth = item['pixel_uv'], item['depth_m']
        if (not isinstance(uv, list) or len(uv) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in uv)
                or type(depth) not in (int, float) or not math.isfinite(depth) or depth <= 0):
            raise ValueError('Finite pixels and positive optical-axis depth required')
        width, height = views[item['camera']]['size_wh']
        if not 0 <= uv[0] < width or not 0 <= uv[1] < height:
            raise ValueError('Depth pixel outside current camera tile')
    return estimates
