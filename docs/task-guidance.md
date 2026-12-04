# Task-specific guidance

Fifteen core tasks have an optional additional instruction; the other 19 core
tasks and all eight Open tasks have no task note. Notes are disabled by default.
Pass `--task-note` to include the selected task's note once in the opening user
message, after the task instruction and before the official documentation.

Task tools are enabled separately; see [task tools](task-tools.md).

## Tasks with dedicated notes

| Task | Main guidance |
|---|---|
| [Classify Objects](../configs/tasks/classify_objects.json) | Clear basket rims and verify the whole object is contained before release |
| [Fasten Screws](../configs/tasks/fasten_screws.json) | Keep nut and bolt coaxial, feed while turning, preserve stable final seating |
| [Fill Egg Holder](../configs/tasks/fill_egg_holder.json) | Seat each egg at the bottom of its recess rather than across the rim |
| [Hang Mugs](../configs/tasks/hang_mugs.json) | Hang by the handle, obtain a clear auxiliary wrist view as needed, verify independent support, and return both arms |
| [Insert Key](../configs/tasks/insert_key.json) | Preserve handover and verify the seated key's depth, alignment, and final orientation |
| [Make Kong](../configs/tasks/make_kong.json) | Wait for the opponent, act on the required tiles, preserve the instructed sequence and final pose |
| [Make Toast](../configs/tasks/make_toast.json) | Keep slices secure and upright, seat one in each slot, restore slipped slices, and verify stability before pressing the lever |
| [Organize Table](../configs/tasks/organize_table.json) | Complete the four-item arrangement, verify all placements together, then return the arms |
| [Pack Objects into Box](../configs/tasks/pack_objects_into_box.json) | Grasp solid material, lift above the rim, orient while high, and lower vertically into free interior space |
| [Play Stacking Toy](../configs/tasks/play_stacking_toy.json) | Align and fully seat each piece on its matching peg |
| [Pour Balls into Vase](../configs/tasks/pour_balls_into_vase.json) | Keep the cup mouth over the fixed vase, inspect ball transfer with a clear view, restore upright, and return both arms |
| [Pour Liquid into Cup](../configs/tasks/pour_liquid_into_cup.json) | Transfer nearly all liquid with minimal spill, verify flow has ceased, and finish with the bottle stably upright |
| [Push T](../configs/tasks/push_T.json) | Identify corresponding T features, use a reachable contact to slide or turn without lifting, and return both arms |
| [Store Laptop and Headphones](../configs/tasks/store_laptop_and_headphones.json) | Verify headphone retention and hanging support, close and regrasp the laptop, and verify upright slot placement |
| [Sweep Blocks](../configs/tasks/sweep_blocks.json) | Preserve the requested handover, collect all blocks, and verify the final tool arrangement |

The linked JSON files contain the complete operative text. The table summarizes
behavior; it is not an additional prompt source.

## Other task-specific configuration

Optional task notes are separate from per-task action-chunk horizons and motion
bounds. Five tasks (`build_tower`, `classify_objects`, `deposit_coin`,
`fasten_screws`, and `insert_key`) slightly relax the shared per-step
translation or rotation bound in their task JSON so `validate_train_actions`
accommodates the peak step norm present in the official RoboDojo expert
demonstrations. Every task also uses a fixed prediction/execution horizon in
`configs/adaptive_horizons.json`.

`organize_table` and `sweep_blocks` retain explicit demonstration-instruction
aliases for their supported scene variants. `hang_mugs` and
`pour_balls_into_vase` additionally support opt-in task-local tools; see
[task tools](task-tools.md) for their CLI flags and environment variables.
