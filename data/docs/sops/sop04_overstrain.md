# SOP-04: Overstrain (torque overload) response

> Foreman demo plant. Fictional procedure written for a portfolio project; not for use on real equipment. Always follow the machine manufacturer's manual and your site's safety rules.

## Scope
Applies to all CNC milling machines: VM-200, VM-350 and HM-500.

## Purpose
Prevent overstrain failure (OSF): a worn tool combined with high torque overloads the tool, holder and spindle.

## Warning signs
- Tool wear x torque above the plant limit for the product quality being cut:
  - L-quality products: 11,000 min·Nm
  - M-quality products: 12,000 min·Nm
  - H-quality products: 13,000 min·Nm
- Torque above its normal range together with high tool wear
- Spindle load alarm, chatter, vibration or unusual noise
- Foreman alert with likely failure type "overstrain failure"

## Immediate actions
1. Stop the cycle and retract the tool.
2. Stop the spindle.
3. Apply lockout/tagout (SOP-05) before any inspection.

## Inspection
1. Check the tool for wear, chipping or breakage (see SOP-01).
2. Check the tool holder (TH-12) for damage and correct clamping.
3. Check the workpiece is clamped firmly; a moving part increases cutting load.
4. Review the program: depth of cut, feed rate and spindle speed against the tool supplier's recommendations.
5. Turn the spindle slowly by hand (with lockout applied) and listen for rough or noisy bearings.

## Corrective actions
- Replace the worn tool (SOP-01) and reset the tool wear counter.
- Reduce depth of cut or feed rate so torque stays within the normal range.
- Re-clamp the workpiece.
- Restart at 50% feed and confirm spindle load returns to normal.

## Parts commonly needed
- End mill tool holder (TH-12)
- Spindle bearing: SB-7205 for VM-200 and VM-350; SB-7310 for HM-500 (check stock before planning the job)

## Safety
- Never inspect the spindle or tool while the machine is energised.
- Broken tool fragments are sharp: remove them with pliers, not fingers.

## Escalate when
- Spindle bearing noise persists after the tool change: bearing replacement needed (maintenance engineer).
- Overstrain alerts repeat on the same program: process engineering must review the program.

## Record
Log tool wear, torque reading, the product quality being cut, parts replaced and program changes in the work order.
