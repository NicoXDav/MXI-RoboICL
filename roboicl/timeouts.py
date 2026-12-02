"""Official RoboDojo action-inference timeout budgets."""


MAX_ACTION_RPC_TIMEOUT_S = 120.0


def provider_request_timeout_s() -> float:
    """Leave time for RPC serialization, recovery holds, and error delivery."""
    return MAX_ACTION_RPC_TIMEOUT_S - 15.0
