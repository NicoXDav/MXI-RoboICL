"""Per-episode optional visual inputs and model output protocols.

The legacy action tensor converter and simulator dispatch remain the owners of
motion. This module only renders copied RGB, validates declarations, and returns
read-only localization feedback.
"""
from copy import deepcopy
import hashlib
import json

import numpy as np

from .camera_geometry import head_projection, nominal_grasp_center, prepare_views
from .depth_estimation import DEPTH_INSTRUCTIONS, validate_depth
from .head_camera_prompt import image_size
from .localization_request import LOCALIZATION_INSTRUCTIONS, text_request, triangulate
from .observation_images import TRIPTYCH_CAMERA_ORDER, prompt_image

HEAD_INSTRUCTIONS = (
    'Head RGB may show L (magenta) and R (yellow) crosses, projected nominal grasp '
    'centres 0.150 m along each link6 +X. They are not object targets, measured '
    'contact, verified visibility, or evidence of grasp success. Missing or out-of-view '
    'marks do not prevent normal RGB/ICL control. Wrist RGB is not marked by this feature. '
    'TRAIN projections, where available, use their own checked historical calibration/state.'
)
VIEW_INSTRUCTIONS = (
    'Current LIVE view_specs bind RGB camera tiles to observation_id, robot_state and '
    'observation_step. Pixels are continuous [u,v]=[column,row] from a camera tile top-left; '
    'subtract layout_offset_uv from combined-image coordinates. K is already scaled to '
    'the displayed full camera tile. T=camera_to_environment uses USD camera axes '
    '(+X right,+Y up,-Z forward) and maps to the environment-origin EE frame in metres. '
    'Optical Z is -USD Z. Historical packed images are not current camera tiles. '
    'Calibration is sampled at observation capture; it does not certify renderer/RGB '
    'time synchronization. Use unavailable calibration as unavailable, never substitute TRAIN.'
)


def enabled(config):
    return any(getattr(config, name, False) for name in (
        'include_head_gripper_projection', 'include_conditional_triangulation', 'require_depth_estimates'))


def instructions(config):
    if not enabled(config):
        return ''
    parts = [VIEW_INSTRUCTIONS]
    if config.include_head_gripper_projection:
        parts.append(HEAD_INSTRUCTIONS)
    if config.include_conditional_triangulation:
        parts.append(LOCALIZATION_INSTRUCTIONS)
    if config.require_depth_estimates:
        parts.append(DEPTH_INSTRUCTIONS)
    return '\n\n'.join(parts)


class VisualFeedback:
    def __init__(self, model):
        self.model = model
        self.cache = {}
        self.attempted = set()
        self.geometry_counts = {'head_projection_calls': 0, 'triangulation_attempts': 0,
                                'triangulation_ok': 0}

    def observation_id(self, step):
        entry = self.model.archive[step]
        value = {'episode': self.model.episode_id, 'step': step, 'state': entry['state'],
                 'images': entry['images'], 'calibration': entry.get('camera_calibration_context')}
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:32]

    def render(self, step, images=None):
        if step in self.cache:
            return self.cache[step]
        model, c = self.model, self.model.dialogue_config
        entry = model.archive[step]
        if images is None:
            images = {name: prompt_image(entry['images'][name], c.image_profile) for name in c.feedback_cameras}
        try:
            context = entry.get('camera_calibration_context')
            if not isinstance(context, dict) or context.get('source') != 'TEST_RUNTIME':
                raise ValueError('Current LIVE geometry requires TEST_RUNTIME calibration')
            views = prepare_views(context, entry['state'], images,
                step=step, image_profile=c.image_profile, image_layout=c.image_layout)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            views = {name: {'size_wh': list(image_size(url)), 'calibration_status': 'unavailable',
                'layout_offset_uv': ([TRIPTYCH_CAMERA_ORDER.index(name)*640, 0]
                    if c.image_layout == 'triptych' else [0, 0])} for name, url in images.items()}
            model._log('camera_geometry.jsonl', {'step': step, 'status': 'unavailable', 'error': str(exc)[:300]})
        blocks = []
        if c.include_head_gripper_projection:
            self.geometry_counts['head_projection_calls'] += 1
            try:
                block, images = head_projection(images, views, entry['state'], 'TEST_RUNTIME', step)
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                block = {'status': 'unavailable', 'observation_step': step, 'error': str(exc)[:300]}
            blocks.append({'type': 'input_text', 'text': json.dumps({'head_gripper_projection': block})})
            model._log('head_projection.jsonl', block)
        result = {'images': images, 'views': views, 'blocks': blocks,
                  'observation_id': self.observation_id(step)}
        self.cache[step] = result
        return result

    def allow_message(self, step):
        c = self.model.dialogue_config
        return c.require_depth_estimates or (c.include_conditional_triangulation and step not in self.attempted)

    def receive_message(self, outputs, request_step):
        model, c = self.model, self.model.dialogue_config
        if c.require_depth_estimates:
            value = text_request(outputs)
            if (not isinstance(value, dict) or set(value) != {'type', 'observation_id', 'reason'}
                    or value['type'] != 'depth_unavailable'
                    or value['observation_id'] != self.observation_id(model.step)
                    or not isinstance(value['reason'], str) or not value['reason'].strip()
                    or len(value['reason']) > 400):
                raise ValueError('Invalid depth_unavailable declaration')
            model._log('depth_estimates.jsonl', {**value, 'executed_steps': 0, 'action_dispatched': False})
            raise RuntimeError('depth_unavailable: model declined unsupported motion')
        if not c.include_conditional_triangulation or model.step in self.attempted:
            raise ValueError('Localization already attempted or disabled')
        self.attempted.add(model.step)
        self.geometry_counts['triangulation_attempts'] += 1
        result = {'status': 'unavailable', 'observation_id': self.observation_id(model.step),
                  'executed_steps': 0, 'semantic_identity_verified': False}
        try:
            value = text_request(outputs)
            if (not isinstance(value, dict) or request_step != model.step
                    or value.get('observation_id') != self.observation_id(model.step)):
                raise ValueError('stale_observation_id')
            result = triangulate(value, self.render(model.step)['views'])
            result['point_minus_nominal_grasp_center_m'] = {
                arm: (np.asarray(result['point_environment_m']) - nominal_grasp_center(
                    model.archive[model.step]['state'], arm)).tolist() for arm in ('left', 'right')}
            self.geometry_counts['triangulation_ok'] += 1
        except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
            result['error'] = str(exc)[:300]
        result['next'] = 'Call original act now using the SAME latest observation; no localization retry.'
        model._log('localization_requests.jsonl', {'step': model.step, 'result': result,
                                                 'cumulative_counts': dict(self.geometry_counts)})
        model.messages.extend(deepcopy(outputs))
        model.messages.append({'role': 'user', 'content': [{'type': 'input_text',
            'text': json.dumps({'localization_result': result}, allow_nan=False)}]})

    def validate_act(self, args):
        if self.model.dialogue_config.require_depth_estimates:
            return validate_depth(args, self.observation_id(self.model.step), self.render(self.model.step)['views'])
        if set(args) != {'actions', 'execution_note'}:
            raise ValueError('Original act accepts only actions and execution_note')
        return None


def train_head_content(images, state, step, report, source_sha, image_profile, image_layout):
    """TRAIN uses only its own checked fixed Head calibration, never LIVE matrices."""
    try:
        if (not report or report.get('passed') is not True or report.get('source_sha256') != source_sha):
            raise ValueError('No matching checked TRAIN calibration')
        context = {'source': 'TRAIN', 'observation_step': step, 'robot_state': state,
                   'cameras': {'cam_head': report['head_reference']}}
        head_images = {'cam_head': images['cam_head']}
        views = prepare_views(context, state, head_images, step=step,
                              image_profile=image_profile, image_layout=image_layout)
        block, marked_head = head_projection(head_images, views, state, 'TRAIN', step)
        marked = {**images, **marked_head}
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        marked = images
        block = {'source': 'TRAIN', 'observation_step': step, 'status': 'unavailable',
                 'error': str(exc)[:300]}
    return [{'type': 'input_text', 'text': json.dumps({'head_gripper_projection': block})}], marked
