# Task-specific guidance

The 42 task configurations contain **20 concise task-specific notes**. The remaining 22
tasks use the shared policy instructions and official task documentation without
an additional `TASK NOTE` paragraph. A task note appears once in the opening user
message, after the runtime task instruction and before the official documentation.

Tool-enabled tasks retain their tool schemas and usage instructions separately
from these notes. See [task tools](task-tools.md).

## Tasks with dedicated notes

| Task | Main guidance |
|---|---|
| [Arrange Largest Number](../configs/tasks/arrange_largest_number.json) | Read digits and orientation, place in descending order, compensate held-object offsets, verify supported placement |
| [Classify Objects](../configs/tasks/classify_objects.json) | Clear basket rims and verify the whole object is contained before release |
| [Fasten Screws](../configs/tasks/fasten_screws.json) | Keep nut and bolt coaxial, feed while turning, preserve stable final seating |
| [Fill Egg Holder](../configs/tasks/fill_egg_holder.json) | Seat each egg at the bottom of its recess rather than across the rim |
| [Hang Mugs](../configs/tasks/hang_mugs.json) | Hang by the handle, obtain a clear auxiliary wrist view as needed, verify independent support, and return both arms; landmark measurement enabled |
| [Imitate Sorting Sequence](../configs/tasks/imitate_sorting_sequence.json) | Release from safe low clearance and verify containment after withdrawal |
| [Insert Key](../configs/tasks/insert_key.json) | Preserve handover and verify the seated key's depth, alignment, and final orientation |
| [Make Kong](../configs/tasks/make_kong.json) | Wait for the opponent, act on the required tiles, preserve the instructed sequence and final pose |
| [Make Toast](../configs/tasks/make_toast.json) | Keep slices secure and upright, seat one in each slot, restore slipped slices, and verify stability before pressing the lever |
| [Organize Table](../configs/tasks/organize_table.json) | Complete the four-item arrangement, verify all placements together, then return the arms |
| [Pack Objects into Box](../configs/tasks/pack_objects_into_box.json) | Grasp solid material, lift above the rim, orient while high, and lower vertically into free interior space |
| [Play Stacking Toy](../configs/tasks/play_stacking_toy.json) | Align and fully seat each piece on its matching peg |
| [Plug in Charger](../configs/tasks/plug_in_charger.json) | Verify the grasp, align pins with socket openings, unload failed contact, and verify stable seating |
| [Pour Balls into Vase](../configs/tasks/pour_balls_into_vase.json) | Keep the cup mouth over the fixed vase, inspect ball transfer with a clear view, restore upright, and return both arms; route tools enabled |
| [Pour by Language](../configs/tasks/pour_by_language.json) | Follow the instructed bottle/bowl order, verify transfer, restore upright, and check completion before advancing |
| [Pour Liquid into Cup](../configs/tasks/pour_liquid_into_cup.json) | Transfer nearly all liquid with minimal spill, verify flow has ceased, and finish with the bottle stably upright |
| [Push T](../configs/tasks/push_T.json) | Identify corresponding T features, use a reachable contact to slide or turn without lifting, and return both arms |
| [Sort Nesting Dolls by Size](../configs/tasks/sort_nesting_dolls_by_size.json) | Carry upright with clearance, avoid disturbing neighbors, and verify supported placement |
| [Store Laptop and Headphones](../configs/tasks/store_laptop_and_headphones.json) | Verify headphone retention and hanging support, close and regrasp the laptop, and verify upright slot placement |
| [Sweep Blocks](../configs/tasks/sweep_blocks.json) | Preserve the requested handover, collect all blocks, and verify the final tool arrangement |

The linked JSON files contain the complete operative text. The table summarizes
behavior; it is not an additional prompt source.

## Other task-specific configuration

Dedicated notes are separate from numeric action limits. Five tasks override a
shared motion limit: Build Tower, Classify Objects, Deposit Coin, Fasten Screws,
and Insert Key. Every task also has a fixed prediction/execution horizon in
`configs/adaptive_horizons.json`.

Organize Table and Sweep Blocks retain explicit demonstration-instruction aliases
for their supported variants. Hang Mugs and Pour Balls into Vase additionally
select their task-local tool contracts. See [task tools](task-tools.md) for their
interfaces and activation settings.
