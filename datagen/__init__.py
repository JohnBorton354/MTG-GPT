"""Offline training-data generators, run occasionally to produce labeled JSONL datasets under
data/generated/ - not live runtime/API code (contrast with mtg_rag/, which is). Each script
imports from mtg_rag directly and is runnable as `python -m datagen.<name>`. See PLAN.md's
Part B and each script's own module docstring for what it generates and why.
"""
