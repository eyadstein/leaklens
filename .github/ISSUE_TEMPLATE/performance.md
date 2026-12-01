---
name: Performance problem (slow or memory-heavy)
about: A scan takes too long, uses too much memory, or is refused by a limit
labels: performance
---

**What is slow or heavy**
<!-- Wall time, peak memory if you know it, or the exact limit message. -->

**Exact command**
<!-- Flags included, especially --stream, --chunk-rows and the --max-* budgets. -->

**Input shape**
<!-- Rows, columns, file size in MB, format (CSV, JSONL, Parquet) and number of files. -->

**Machine**
<!-- OS, CPU, RAM. Say if it is a container or CI runner. -->

**Where it spends the time**
<!-- If you measured it: the command, the phase (read, detect, report) and the timing. -->

**Version and environment**
<!-- `leaklens --version`, `leaklens doctor`, OS, Python version. -->
