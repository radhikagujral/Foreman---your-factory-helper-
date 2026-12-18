# SOP-01: Tool wear inspection and tool change

> Foreman demo plant. Fictional procedure written for a portfolio project; not for use on real equipment. Always follow the machine manufacturer's manual and your site's safety rules.

## Scope
Applies to all CNC milling machines in the plant: VM-200 (M-01 to M-04), VM-350 (M-05 to M-08) and HM-500 (M-09 to M-12).

## Purpose
Prevent tool wear failure (TWF): a cutting tool worn past its limit breaks or produces out-of-tolerance parts.

## Warning signs
- Tool wear above 200 minutes of cutting time
- Rising torque at the same speed and feed
- Poor surface finish, burrs or chatter marks on parts
- Squealing or unusual cutting noise
- Foreman alert with likely failure type "tool wear failure"

## Plant limits
- Inspect the tool at 180 minutes of tool wear.
- Replace the tool at or before 200 minutes, even if it looks fine.
- Never run a tool past 240 minutes. Tools in this range fail at random.

## Immediate actions
1. Finish or pause the current cycle at a safe point and retract the tool from the workpiece.
2. Stop the spindle and press Feed Hold.
3. Apply lockout/tagout (SOP-05) before touching the tool or tool holder.

## Inspection
1. Remove the tool from the spindle using the tool release.
2. Inspect the cutting edges under good light or a loupe: look for flank wear, chipping, built-up edge and cracks.
3. Check the tool holder (TH-12) taper and pull stud for damage, dirt or fretting.
4. Clean the spindle taper with a lint-free cloth. Never use compressed air into the spindle.

## Tool change
1. Fit a new or reground tool of the same specification.
2. Fit it to a clean holder and tighten to the holder's specified torque.
3. Load the holder, then re-measure the tool length offset with the tool setter.
4. Reset the tool wear counter to 0 in the control.
5. Remove lockout/tagout (SOP-05) and run the first part at reduced feed (50%) while watching the spindle load.

## Parts commonly needed
- End mill tool holder (TH-12), compatible with VM-200, VM-350 and HM-500
- Replacement cutting tool of the programmed specification

## Safety
- Cutting edges are sharp: wear cut-resistant gloves when handling tools.
- Never change a tool with the spindle energised or the doors interlock bypassed.

## Escalate when
- The spindle taper is damaged or the tool keeps loosening in the holder.
- Spindle load stays high with a new tool: follow SOP-04 (Overstrain).
- The same machine needs tool changes much earlier than 180 minutes more than twice in a week.

## Record
Log the tool change in the work order: tool wear at removal, tool condition, new tool ID and who did the work.
