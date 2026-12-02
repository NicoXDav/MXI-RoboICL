"""Frozen four-function interface for the pour R implementation.

This module registers/validates commands; only the native EpisodeAPI adapter
executes them. No model/API requests, scene truth, or actuator fallback here.
"""
import math
from pathlib import Path
from functools import lru_cache

# Kept as an internal constructor argument name for the established bridge.
# This is a task-local module directory, not a vendor-code dependency.
ICL_POUR_NUMERICS_ROOT = Path(__file__).parent / 'pour_route' / 'numerics'


def icl_validate_pour_scope(task, variant):
    if task != 'pour_balls_into_vase' or variant != 'R':
        raise ValueError('Route tools require pour_balls_into_vase and variant R')


@lru_cache(None)
def icl_pour_modules(variant):
    icl_validate_pour_scope('pour_balls_into_vase', variant)
    from roboicl.pour_route import tools
    return [(tools, Path(tools.__file__).parent)]


def icl_pour_commands(variant):
    return {spec['name']: (module, spec) for module, _ in icl_pour_modules(variant)
            for spec in module.ICL_POUR_TOOL['commands']}


def icl_pour_function_name(command):
    return 'icl_pour_' + command.replace('-', '_')


def icl_pour_schemas(variant, motion_only=False):
    tools = []
    for command, (_, spec) in icl_pour_commands(variant).items():
        if motion_only and not spec['budget']:
            continue
        props = {}
        for arg in spec.get('args', []):
            kind = {'float': 'number', 'int': 'integer', 'str': 'string'}.get(arg.get('type'), 'string')
            optional = 'default' in arg
            prop = {'type': [kind, 'null'] if optional else kind}
            if 'choices' in arg:
                prop['enum'] = list(arg['choices']) + ([None] if optional else [])
            detail = arg.get('help', '')
            if optional:
                detail += ' Null selects upstream default: ' + repr(arg['default'])
            prop['description'] = detail or 'See task tool interface; world metres and degrees, native-view pixels.'
            props[arg['name']] = prop
        tools.append({'type': 'function', 'name': icl_pour_function_name(command), 'strict': True,
                      'description': spec.get('help', command) + ('; executes native motion.' if spec['budget'] else '; read-only, no action steps.'),
                      'parameters': {'type': 'object', 'properties': props,
                                     'required': list(props), 'additionalProperties': False}})
    return tools


def icl_parse_pour_call(name, values, variant):
    match = [(command, spec) for command, (_, spec) in icl_pour_commands(variant).items()
             if icl_pour_function_name(command) == name]
    if len(match) != 1 or not isinstance(values, dict):
        raise ValueError('Unknown or unavailable task-local pour command')
    command, spec = match[0]
    arg_specs = {arg['name']: arg for arg in spec.get('args', [])}
    if set(values) - set(arg_specs):
        raise ValueError('Unknown command arguments')
    result = {}
    for key, arg in arg_specs.items():
        value = values.get(key)
        if value is None:
            if 'default' not in arg:
                raise ValueError('Missing required argument: ' + key)
            value = arg['default']
        kind = arg.get('type', 'str')
        if kind in ('float', 'int'):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Expected finite numeric argument: ' + key)
            if kind == 'int' and type(value) is not int:
                raise ValueError('Expected integer argument: ' + key)
        elif not isinstance(value, str):
            raise ValueError('Expected string argument: ' + key)
        if 'choices' in arg and value not in arg['choices']:
            raise ValueError('Invalid choice: ' + key)
        result[key] = value
    return command, result


def icl_pour_manual(variant):
    icl_validate_pour_scope('pour_balls_into_vase', variant)
    return (Path(__file__).parent/'pour_route/interface.md').read_text()
