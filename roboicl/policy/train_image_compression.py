"""Opt-in TRAIN-only causal boundary image packing.

The action at a sampled TRAIN start must never see its own future result.  This
module therefore packs only *after-action* boundaries: the previous chunk's
result is shown above the next chunk's start, with the omitted interval called
out in a separator.  The original machine-readable TRAJECTORY_GAP message and
all observation text remain in the dialogue.
"""
from copy import deepcopy
import json
from .boundary_image_compression import (
    BOUNDARY_LOWER_Y_OFFSET,
    BOUNDARY_SEPARATOR_HEIGHT,
    BOUNDARY_SIZE_WH,
    BOUNDARY_TRIPTYCH_SIZE_WH,
    compose_boundary,
    validate_boundary_prompt_image,
)
from .observation_images import validate_prompt_image


# Compatibility names retained for callers and tests that imported the
# TRAIN-only implementation before LIVE packing shared the pixel contract.
TRAIN_BOUNDARY_SEPARATOR_HEIGHT = BOUNDARY_SEPARATOR_HEIGHT
TRAIN_BOUNDARY_TRIPTYCH_SIZE_WH = BOUNDARY_TRIPTYCH_SIZE_WH
TRAIN_BOUNDARY_LOWER_Y_OFFSET = BOUNDARY_LOWER_Y_OFFSET
TRAIN_BOUNDARY_SIZE_WH = BOUNDARY_SIZE_WH
TRAIN_COMPRESSION_GUIDANCE = (
    'TRAIN-only causal boundary packing is enabled. Unpaired TRAIN views and all LIVE views '
    'remain native 1920x480 triptychs. A labelled 1920x1056 TRAIN boundary image contains '
    'PREVIOUS RESULT above, a 96-pixel TRAJECTORY_GAP separator, and NEXT START (or FINAL '
    'OBSERVATION) below. The two panels are not adjacent trajectory frames unless their '
    'printed steps are equal; the machine-readable TRAJECTORY_GAP text remains authoritative. '
    'The lower NEXT START panel is the visual condition for the following TRAIN action, never '
    'future evidence for the preceding action. Camera calibration and projected pixels remain '
    'local to each 640x480 camera tile; subtract the collage offsets before applying a camera K. '
    'For a tile-local pixel uv_tile=[u,v], collage-global coordinates are: upper PREVIOUS RESULT '
    'left wrist uv_collage=uv_tile+[0,0], head uv_collage=uv_tile+[640,0], right wrist '
    'uv_collage=uv_tile+[1280,0]; lower NEXT START or FINAL OBSERVATION left wrist '
    'uv_collage=uv_tile+[0,576], head uv_collage=uv_tile+[640,576], right wrist '
    'uv_collage=uv_tile+[1280,576]. Thus the upper camera regions are '
    '[0,0,640,480), [640,0,1280,480), [1280,0,1920,480), the separator is '
    'y=[480,576), and the lower camera regions are [0,576,640,1056), '
    '[640,576,1280,1056), [1280,576,1920,1056), all as xyxy-exclusive bounds.'
)


def validate_train_prompt_image(url, profile='native_jpeg', detail='original',
                                image_layout='triptych'):
    """Preserve the original TRAIN-only native/collage validator contract."""
    try:
        validate_prompt_image(url, profile, detail, image_layout)
        return
    except ValueError as native_error:
        if (profile, detail, image_layout) != ('native_jpeg', 'original', 'triptych'):
            raise native_error
    validate_boundary_prompt_image(url, profile, detail, image_layout)


def _train_observation(message):
    content = message.get('content') if isinstance(message, dict) else None
    if not isinstance(message, dict) or message.get('role') != 'user' or not isinstance(content, list):
        return None
    observation = None
    for part in content:
        if part.get('type') != 'input_text':
            continue
        try:
            value = json.loads(part.get('text', ''))
        except (TypeError, json.JSONDecodeError):
            continue
        if (isinstance(value, dict) and value.get('source') == 'TRAIN'
                and type(value.get('observation_step')) is int):
            if observation is not None:
                raise ValueError('TRAIN message contains multiple observation records')
            observation = value
    if observation is None:
        return None
    image_positions = [index for index, part in enumerate(content)
                       if part.get('type') == 'input_image']
    if len(image_positions) != 1:
        raise ValueError('Compressed TRAIN observations require exactly one triptych image')
    position = image_positions[0]
    return {
        'step': observation['observation_step'],
        'end_of_example': observation.get('end_of_example') is True,
        'image_position': position,
        'image': content[position],
    }


def _trajectory_gap(message):
    content = message.get('content') if isinstance(message, dict) else None
    if (not isinstance(message, dict) or message.get('role') != 'user'
            or not isinstance(content, list) or len(content) != 1):
        return None
    part = content[0]
    text = part.get('text') if part.get('type') == 'input_text' else None
    prefix, suffix = '<TRAJECTORY_GAP>', '</TRAJECTORY_GAP>'
    if not isinstance(text, str) or not text.startswith(prefix) or not text.endswith(suffix):
        return None
    try:
        value = json.loads(text[len(prefix):-len(suffix)])
    except json.JSONDecodeError as error:
        raise ValueError('Invalid TRAIN TRAJECTORY_GAP payload') from error
    return value


def compress_train_messages(messages):
    """Pack result/gap/next-start RGB while preserving the dialogue semantics.

    Function calls, outputs, observation JSON, gap JSON, and message ordering
    are untouched. Only redundant image parts are replaced. A shared adjacent
    endpoint is de-duplicated; a nonempty gap receives one labelled two-panel
    image in place of its two separate triptychs.
    """
    if not isinstance(messages, list):
        raise ValueError('TRAIN messages must be a list')
    packed = deepcopy(messages)
    operations = []
    for output_index, item in enumerate(packed):
        if not isinstance(item, dict) or item.get('type') != 'function_call_output':
            continue
        result_index = output_index + 1
        if result_index >= len(packed):
            raise ValueError('TRAIN function output is missing its result observation')
        result = _train_observation(packed[result_index])
        if result is None:
            raise ValueError('Compressed TRAIN requires a result observation after every action')
        cursor = result_index + 1
        gap = _trajectory_gap(packed[cursor]) if cursor < len(packed) else None
        gap_index = cursor if gap is not None else None
        if gap is not None:
            cursor += 1
        following = _train_observation(packed[cursor]) if cursor < len(packed) else None
        if following is None:
            continue
        if gap is None:
            if following['step'] != result['step']:
                raise ValueError('Distinct TRAIN observations require an explicit TRAJECTORY_GAP')
            if following['image'].get('image_url') != result['image'].get('image_url'):
                raise ValueError('Shared TRAIN boundary step has inconsistent images')
            operations.append(('deduplicate', result_index, cursor, None, result, following))
            continue
        interval = gap.get('omitted_action_interval')
        if (gap.get('source') != 'TRAIN' or interval != [result['step'], following['step']]
                or gap.get('interval_convention') != '[start,end)'):
            raise ValueError('TRAIN boundary image does not match its TRAJECTORY_GAP')
        operations.append(('pair', result_index, cursor, gap_index, result, following))

    for kind, result_index, following_index, gap_index, result, following in operations:
        if kind == 'pair':
            detail = result['image'].get('detail')
            if detail != following['image'].get('detail'):
                raise ValueError('TRAIN boundary panels require the same image detail')
            paired_url = compose_boundary(
                result['image'].get('image_url'), following['image'].get('image_url'),
                result['step'], following['step'], 'TRAIN', following['end_of_example'],
            )
            packed[gap_index]['content'].append({
                'type': 'input_image', 'detail': detail, 'image_url': paired_url,
            })
            del packed[result_index]['content'][result['image_position']]
        del packed[following_index]['content'][following['image_position']]
    return packed
