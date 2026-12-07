# PairwiseCorrectness

## Overview

Research implementation for:

**What Drives Pairwise Program Correctness Ranking?
A Multilingual Empirical Study of Evaluation Leakage,
Representations, Specifications, and Graph Structure.**

The study investigates evaluation leakage, representation
learning, specification correspondence and graph structure
in multilingual program correctness ranking.

## Confirmatory evaluation

- Six programming languages
- 7,905 held-out program pairs
- 400 connected components
- 30 locked neural checkpoints
- 37 prediction sets
- 253,395 frozen predictions
- Five primary statistical contrasts
- 10,000 shared component bootstrap resamples

## Statistical reproduction

Python 3.9.25 was used for the verified statistical replay.

Install the statistical dependencies:

    python -m pip install -r environment/requirements-statistics.txt

With the complete frozen research archive available:

    bash reproduction/reproduce_statistics.sh ARCHIVE_DIR OUTPUT_DIR

The statistical replay requires the archived predictions,
labels, protocol and original analysis implementation.

The complete archive is not bundled in this source directory.

## Results

Aggregate performance tables and statistical contrasts
are provided in results/.

The statistical replay reproduced all four performance tables,
five primary contrasts and 50,000 bootstrap contrast values
exactly in the original environment.

Independent-machine reproduction has not yet been verified.

## Availability

This is a release candidate pending final artifact integration,
portability checks and redistribution approval.

No permanent archive identifier is currently assigned.

See THIRD_PARTY.md for upstream resources and licensing notes.


## Scope of released materials

The repository provides research implementations,
experimental configurations, aggregate numerical results
and statistical reproduction tools.

Manuscript production files and manuscript-specific
visualization assets are not part of this distribution.

Exact statistical reproduction from frozen predictions
has been verified in the original computing environment.
End-to-end retraining and independent-machine reproduction
have not yet been verified.
