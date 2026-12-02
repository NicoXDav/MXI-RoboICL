"""Allow native route execution while preserving the provider request budget."""

def action_rpc_timeout(config, baseline):
    if getattr(config, 'icl_pour_variant', '') == 'R':
        return 230.0
    return float(baseline)
