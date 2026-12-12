# Use the demo in two minutes

1. **Launch:** create the environment, install requirements, then `python -m streamlit run app.py`.
   Dependencies are pinned and tested on Windows x64 / Python 3.14.5 (see
   [Windows setup](SETUP-windows.md)). To see the same numbers as the video, first set
   `$env:SVF_PLAN_DATE="2026-11-15"`; otherwise the plan starts from today's date and the
   removal dates and 12-/36-month totals will differ.
2. **Set assumptions:** planning date, utilisation, EGT floor and LLP build goal.
3. **Fleet plan:** identify the next removal and its driver; read the 12-/36-month totals.
4. **Calendar:** inspect visit clusters and the spare-engine shortfall chart.
5. **Engine detail:** inspect EGT margin, limiting parts and synthetic health channels.
6. **What-if:** add a spare or change turnaround/utilisation; compare the recalculated plan.
7. **Export:** download the plan CSV and scenario assumptions.
8. **Optional copilot:** add an Anthropic key and ask “Which engines are due in 12 months?”

The public demo starts in synthetic mode and needs no key. The video does not make live
AI calls or claim measured model accuracy for synthetic health fixtures.

[Watch the narrated walkthrough](demo.mp4).
