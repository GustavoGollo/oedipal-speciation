# Oedipal speciation

Code and data for the manuscript *"Oedipal speciation: parental imprinting as a conditional accelerator of sympatric speciation"*.

## What this repository contains

An agent-based model of sympatric speciation in which part of the desire system is imprinted on parental phenotypes. Three scenarios:

- **Option 0 — Mendelian control:** all 16 loci inherited in classical Mendelian fashion.
- **Option 1 — Maternal imprint:** 8 Mendelian loci + 8 desire loci copied from the mother's phenotype.
- **Option 2 — Sex-specific imprint:** 8 Mendelian loci; males inherit desire from the mother, females from the father.

Each scenario is paired with a **neutral control** (random mate choice; uniform score table).

## Key results

- Option 0: ~11.9 ± 1.4 species; porous boundaries; no variance reduction vs. neutral (p = 0.448); ~47% hybrids.
- Option 1: ~14.9 ± 1.4 compact micro-species; variance reduced (p = 2.80 × 10⁻⁷); ~21% hybrids.
- Option 2: ~15.1 ± 1.6 species; hyper-fragmentation; variance reduced (p = 5.00 × 10⁻⁴); ~21% hybrids.

## Repository layout
