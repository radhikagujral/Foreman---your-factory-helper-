# SOP-03: Power failure: spindle motor and drive faults

> Foreman demo plant. Fictional procedure written for a portfolio project; not for use on real equipment. Always follow the machine manufacturer's manual and your site's safety rules.

## Scope
Applies to all CNC milling machines: VM-200, VM-350 and HM-500.

## Purpose
Prevent power failure (PWF): the spindle runs outside its safe power range, so the drive trips or the motor is damaged.

## Warning signs
- Spindle power (torque x rotational speed) below 3,500 W or above 9,000 W during cutting
- Spindle drive alarms, overload trips or the spindle stalling
- Spindle speed dropping under load
- Burning smell, sparking or unusual hum from the spindle motor
- Foreman alert with likely failure type "power failure"

## Why it happens
Too little power means the spindle cannot keep the cut going, so it stalls or chatters. Too much power overloads the motor and drive. Both stress the motor, drive and brushes.

## Immediate actions
1. Press Feed Hold and stop the spindle.
2. Note any alarm code shown on the control before resetting anything.
3. Apply lockout/tagout (SOP-05) before opening any electrical cabinet or inspecting the motor.

## Inspection (qualified electrical personnel only for electrical checks)
1. Look up the alarm code in the machine manual's alarm list.
2. Check the program's spindle speed and feed for the operation: are they within the tool and material recommendations?
3. Inspect the spindle motor for overheating, damaged cables and loose connectors.
4. On HM-500 machines, inspect the spindle motor brushes (MB-3K) for wear: replace if worn to the wear mark.
5. Check the drive cabinet filters and fans are clean and working.

## Corrective actions
- Correct the cutting parameters so spindle power stays between 3,500 W and 9,000 W.
- Replace worn motor brushes (HM-500: MB-3K).
- Reset the drive only after the cause is found, then run the spindle with no load for 5 minutes before cutting.

## Parts commonly needed
- Spindle motor brushes (MB-3K), HM-500 only

## Safety
- Electrical cabinets contain dangerous voltages even after the spindle stops. Only qualified electrical staff may open them, after lockout/tagout and verifying zero energy.
- Never bypass or repeatedly reset a drive overload without finding the cause.

## Escalate when
- The same drive alarm repeats after reset.
- Any sign of electrical damage: burnt smell, scorched cables, smoke.
- The motor runs but will not reach commanded speed.

## Record
Log the alarm code, cutting parameters at the time, parts replaced and test results in the work order.
