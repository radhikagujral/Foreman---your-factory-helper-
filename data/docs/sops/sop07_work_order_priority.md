# SOP-07: Work order priority rules

> Foreman demo plant. Fictional procedure written for a portfolio project.

## Scope
Applies to every maintenance work order raised for the plant's CNC milling machines, whether by a technician or drafted by the Foreman copilot. Every drafted work order must be approved by the shift supervisor before work starts.

## Priority levels

| Priority | When to use | Response time |
| --- | --- | --- |
| Critical | Safety risk to people; smoke, fire or electrical damage; machine crashed; or a failure alert on a machine running a job that cannot stop safely | Stop the machine now; start within 1 hour |
| High | Failure-risk alert on a running machine (risk at or above the alert threshold) with unusual readings; repeated alarms; a required part is out of stock | Start within the same shift |
| Medium | Readings trending towards limits without an alert; a planned tool or filter change is due; minor leaks | Within 2 working days |
| Low | Cleaning, housekeeping, documentation, improvements | Next planned maintenance window |

## Rules
1. If people could be hurt, the priority is always **Critical**, whatever the machine data says.
2. An active failure-risk alert is at least **High**.
3. Raise the priority by one level if the machine is the only one able to run an urgent order.
4. If a needed part is out of stock (for example spindle bearing SB-7310 for HM-500), mark the work order **High** and notify purchasing the same day.
5. Every work order must list: machine ID, likely cause, evidence, steps, safety precautions (including lockout/tagout, SOP-05), parts needed and priority.

## Approval
- The shift supervisor approves or rejects each drafted work order.
- A rejected work order must have a reason recorded, so the process can be improved.
- Only approved work orders are released to the maintenance team.
