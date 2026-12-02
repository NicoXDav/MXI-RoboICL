"""Opt-in packing for closed gaps between two fixed LIVE anchor chunks."""
from copy import deepcopy
import json

from .boundary_image_compression import compose_boundary


def _live_observation(message, expected_step):
    content = message.get('content') if isinstance(message, dict) else None
    if (not isinstance(message, dict) or message.get('role') != 'user'
            or not isinstance(content, list) or not content):
        raise ValueError('Compressed LIVE boundary requires observation user messages')
    observations = []
    for part in content:
        if part.get('type') != 'input_text':
            continue
        try:
            value = json.loads(part.get('text', ''))
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and type(value.get('observation_step')) is int:
            observations.append(value)
    if len(observations) != 1 or observations[0]['observation_step'] != expected_step:
        raise ValueError('LIVE boundary observation metadata does not match its rendered step')
    image_positions = [index for index, part in enumerate(content)
                       if part.get('type') == 'input_image']
    if len(image_positions) != 1:
        raise ValueError('Compressed LIVE observations require exactly one triptych image')
    if (content[-1].get('type') != 'input_text'
            or content[-1].get('text') != f'<OBSERVATION_END step="{expected_step}"/>'):
        raise ValueError('Compressed LIVE observations require a text footer after RGB')
    position = image_positions[0]
    return {'image_position': position, 'image': content[position]}


def _live_gap(message, previous_step, next_step):
    content = message.get('content') if isinstance(message, dict) else None
    if (not isinstance(message, dict) or message.get('role') != 'user'
            or not isinstance(content, list) or len(content) != 1):
        raise ValueError('Compressed LIVE boundary requires one machine-readable gap')
    part = content[0]
    text = part.get('text') if part.get('type') == 'input_text' else None
    prefix, suffix = '<TRAJECTORY_GAP>', '</TRAJECTORY_GAP>'
    if not isinstance(text, str) or not text.startswith(prefix) or not text.endswith(suffix):
        raise ValueError('Compressed LIVE boundary requires a TRAJECTORY_GAP')
    try:
        value = json.loads(text[len(prefix):-len(suffix)])
    except json.JSONDecodeError as error:
        raise ValueError('Invalid LIVE TRAJECTORY_GAP payload') from error
    if (value.get('source') != 'LIVE'
            or value.get('omitted_action_interval') != [previous_step, next_step]
            or value.get('interval_convention') != '[start,end)'):
        raise ValueError('LIVE boundary image does not match its TRAJECTORY_GAP')


def compress_live_boundaries(messages, boundaries):
    """Pack explicitly identified fixed-to-fixed LIVE gap boundaries.

    ``boundaries`` entries are ``(previous_observation_index, gap_index,
    next_observation_index, previous_step, next_step)``.  The renderer, rather
    than this pixel utility, determines that both surrounding chunks are fixed.
    Message entries and all pre-existing text/tool items remain in place.
    """
    if not isinstance(messages, list) or not isinstance(boundaries, list):
        raise ValueError('LIVE messages and boundary operations must be lists')
    packed = deepcopy(messages)
    operations = []
    seen = set()
    for boundary in boundaries:
        if (not isinstance(boundary, tuple) or len(boundary) != 5
                or any(type(index) is not int for index in boundary)):
            raise ValueError('Invalid LIVE boundary operation')
        previous_index, gap_index, following_index, previous_step, next_step = boundary
        if (not 0 <= previous_index < gap_index < following_index < len(packed)
                or not 0 <= previous_step < next_step
                or boundary in seen):
            raise ValueError('Invalid or duplicate LIVE boundary operation')
        seen.add(boundary)
        previous = _live_observation(packed[previous_index], previous_step)
        following = _live_observation(packed[following_index], next_step)
        _live_gap(packed[gap_index], previous_step, next_step)
        detail = previous['image'].get('detail')
        if detail != following['image'].get('detail'):
            raise ValueError('LIVE boundary panels require the same image detail')
        paired_url = compose_boundary(
            previous['image'].get('image_url'), following['image'].get('image_url'),
            previous_step, next_step, 'LIVE',
        )
        operations.append((
            previous_index, gap_index, following_index, previous_step, next_step,
            previous, following,
            {'type': 'input_image', 'detail': detail, 'image_url': paired_url},
        ))

    for (previous_index, gap_index, following_index, previous_step, next_step,
         previous, following, paired_image) in operations:
        del packed[previous_index]['content'][previous['image_position']]
        del packed[following_index]['content'][following['image_position']]
        packed[gap_index]['content'].extend([
            paired_image,
            {'type': 'input_text', 'text': (
                f'<BOUNDARY_IMAGE_END source="LIVE" previous_step="{previous_step}" '
                f'next_step="{next_step}"/>'
            )},
        ])
    return packed
