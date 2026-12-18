# SOP-02: Heat dissipation failure: spindle and coolant overheating response

> Foreman demo plant. Fictional procedure written for a portfolio project; not for use on real equipment. Always follow the machine manufacturer's manual and your site's safety rules.

## Scope
Applies to all CNC milling machines: VM-200, VM-350 and HM-500.

## Purpose
Prevent heat dissipation failure (HDF): the machine cannot get rid of process heat, so the spindle, motor or workpiece overheats.

## Warning signs
- Process temperature less than 8.6 K above air temperature while the spindle runs below 1,380 rpm
- Spindle or motor housing hot to the touch, or a temperature alarm on the control
- Low coolant flow, foaming coolant or a blocked coolant filter
- Cooling fan noisy, slow or stopped
- Foreman alert with likely failure type "heat dissipation failure"

## Why it happens
Heat leaves the cutting zone through coolant, airflow and the machine structure. At low spindle speed with a small temperature difference, there is little driving force to move heat away, so it builds up.

## Immediate actions
1. Reduce the load: pause the cycle at a safe point and retract the tool.
2. Keep the coolant pump running for 5 minutes with the spindle stopped, if it is working normally, to cool the cutting zone.
3. Stop the machine and apply lockout/tagout (SOP-05) before any inspection.

## Inspection
1. Check the coolant level and concentration in the tank. Top up if low (see SOP-06).
2. Inspect the coolant filter (CF-90) for blockage. Replace it if flow is restricted.
3. Check coolant nozzles are clear and aimed at the cutting zone.
4. Inspect the cooling fan (FN-40) on the spindle motor: blades clean, turns freely, no damaged wiring.
5. Clean dust and chips from motor and electrical cabinet vents.
6. Review the program: long cuts at low rpm with heavy engagement produce more heat.

## Corrective actions
- Replace a blocked coolant filter (CF-90) or failed cooling fan (FN-40).
- Raise spindle speed where the process allows, or reduce depth of cut.
- Restart with reduced feed and watch the process temperature for 15 minutes.

## Parts commonly needed
- Coolant filter (CF-90)
- Cooling fan (FN-40)

## Safety
- Let hot components cool before touching them; spindle housings can cause burns.
- Coolant can irritate skin: wear nitrile gloves and eye protection.

## Escalate when
- The temperature alarm returns within one shift after the fixes above.
- There is any smell of burning insulation or smoke from the motor: stop, isolate and call the electrical maintenance engineer.
- Spindle bearing noise accompanies the overheating (possible bearing failure: SB-7205 or SB-7310).

## Record
Log temperatures before and after, parts replaced and program changes in the work order.
