# Five questions and answers for discussion

## 1. Is a serviceable engine automatically available for another customer?

No. In this app, allocation also requires verified ownership, configuration eligibility,
appropriate customer support terms and an available time window. Third-party pooling
requires explicit allowed consent, a matching owner, a permitted customer and valid dates.
Missing or unverified permission blocks a proposal. Owner use is distinguished from onward pooling.

Discussion: Which additional restrictions should an actual engine-support agreement capture?

## 2. Why distinguish a specific engine from any eligible replacement?

A specific-engine obligation permits only the named ESN. An eligible-replacement obligation
allows a substitute that passes the entered technical and commercial checks. A gap in a
specific-engine obligation cannot be solved by silently assigning a different engine.

Discussion: How would you represent exceptions or an explicitly approved substitution?

## 3. How is the latest lease-return date calculated?

Latest return = earliest forecast removal minus the preparation buffer. The buffer combines
return inspection, transport and installation preparation. In the demo, 1 April 2027 minus
30 days gives 2 March 2027. An 11 April scheduled return is 40 days late for that deadline.
Changing the schedule is an assumption, not proof of renegotiation or physical readiness.

Discussion: How should logistics uncertainty and unplanned removals affect the buffer?

## 4. How does the app avoid promising one engine to two customers?

It checks overlapping active leases, confirmed reservations and proposed allocations.
Reservation occupancy covers preparation before the early removal through the late removal,
shop turnaround and recovery. Specific-engine obligations are protected even when a lease
return is already late. Confirmation persists locally; cancellation and save release capacity.
The deterministic first-fit planner is conservative and does not guarantee an optimal allocation.

Discussion: When would an optimization model be preferable to these transparent rules?

## 5. What does AI decide, and what do the tests establish?

Python rules calculate baseline forecasts and support eligibility. Statistical models learn
from synthetic history; the optional Claude copilot explains baseline computed results and
does not yet query the support register. It does not approve legal terms or certify an engine.
The 148 passing tests and 200 mock checks provide software/harness evidence, not measured
live AI quality, operational accuracy, real savings or performance on independent airline data.

Discussion: What independent records and acceptance criteria would you require before a pilot?
