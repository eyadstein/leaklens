---
name: False positive (a finding that is wrong)
about: LeakLens reported a leak that is not there
labels: bug
---

**The finding**
<!-- Paste the exact line, e.g. [HIGH] target_leakage :: chargeback_flag :: alone predicts target (roc_auc=1.000) -->

**Why it is wrong**
<!-- What the code or the data actually does at that point. -->

**Exact command**
<!-- The full leaklens command, flags included. -->

**Dataset shape**
<!-- Rows, columns, dtypes, target and group names. Names only, never values. -->

**Minimal reproduction**
<!-- A few synthetic rows or a short snippet that still triggers the finding. Never paste data you cannot share. -->

**Version and environment**
<!-- Output of `leaklens --version` and `leaklens doctor`, plus OS and Python version. -->
