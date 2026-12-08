---
name: Bug report
about: A crash, a wrong exit code, or a technically incorrect result
labels: bug
---

<!-- A finding you believe is wrong has its own template: "False positive".
     A leak that should have been caught has "Missed leakage". -->

**What happened**
<!-- One or two sentences: the behaviour that is wrong. -->

**Exact command**
<!-- The full leaklens command, flags included. -->

**Input shape**
<!-- Rows, columns, dtypes, target and group names. Names only, never values. -->

**Expected**

**Output**
<!-- Paste what it printed, with any sensitive values removed. -->

**Minimal code or CSV to reproduce**
<!-- A few synthetic rows are usually enough. Never paste data you cannot share. -->

**Does it happen every run?**
<!-- A changing result points at sampling or an unseeded split. -->

**Version and environment**
<!-- `leaklens --version`, `leaklens doctor`, OS, Python version and any extras, e.g. `pip install "leaklens-ml[app]"`. Run `leaklens doctor` first: it names a missing core dependency. -->
