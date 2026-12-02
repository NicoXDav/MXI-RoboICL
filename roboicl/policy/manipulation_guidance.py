"""Opt-in task-independent grasp, carry, place and recovery guidance."""

MANIPULATION_GUIDANCE = (
    'Apply the following guidance when the task requires grasping, carrying or placing an object. '
    "Preserve the task's intended interaction: pushing, sliding, pressing and articulated "
    'manipulation do not automatically require a grasp or lift.\n\nBefore grasping, identify the '
    'intended object and choose visible opposing contact regions that offer stable support. '
    "Consider the object's shape, likely balance and the motion needed after pickup. A visible "
    'tip, corner or localized feature is not automatically the correct grasp center. Leave '
    'clearance for both fingers and the wrist during the approach.\n\nAfter closing, use a small '
    'lift in a clear direction when feasible, then check in the next LIVE observation whether the '
    'intended object moved with the gripper and remained supported. Do not begin a long carry '
    'based only on a close command, projected alignment or successful robot motion. If retention '
    'is uncertain, avoid motions that depend on a secure grasp.\n\nPlan clearance for the fingers, '
    'wrist and the full held object, including parts extending beyond or below the pads. When '
    'leaving a container or passing an obstacle, first obtain sufficient clearance before lateral '
    'travel. Near contact, use smaller motion increments and preserve a stable grasp and '
    'established support from the other arm.\n\nBefore release, align the object with its intended '
    'support or opening and lower it as needed for the required placement. After release, '
    'withdraw along a clear path, usually upward before moving sideways, and inspect whether the '
    'object stayed in the intended position. Release or withdrawal commands alone do not '
    'establish successful placement.\n\nIf fresh images show a missed grasp, slipping, tipping or '
    'blocked motion, replan from the actual state. Where safe, retreat out of obstructed contact '
    'before changing the approach position or orientation. Do not repeat an unchanged approach '
    'after repeated evidence of failure. Protect objects already placed and avoid unnecessary '
    'changes to a stable support strategy.\n\nReassess these conditions whenever the existing '
    'action loop returns a new LIVE observation. Keep all configured action limits, prediction '
    'lengths, controller guards and response protocols unchanged. '
)
