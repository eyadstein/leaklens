---
name: Missed leakage (a leak it did not report)
about: A supported check should have flagged something, and did not
labels: bug
---

<!-- A kind of leakage LeakLens has no rule for yet belongs in the detector-idea
template instead. Use this one when an existing check should have fired. -->

**The leak**
<!-- What leaks, and why the metric it inflates is misleading. -->

**Which check should have caught it**
<!-- `leaklens schema` lists the finding kinds; name the closest one, or say none fits. -->

**Exact command and the full output**
<!-- Including the trust score and the finding count, so the gap is visible. -->

**Minimal reproduction**
<!-- A few synthetic rows or a short snippet. Never paste data you cannot share. -->

**Why the rule should fire**
<!-- What makes this a confirmed leak rather than a judgement call. -->

**Version and environment**
<!-- `leaklens --version`, `leaklens doctor`, OS, Python version. -->
