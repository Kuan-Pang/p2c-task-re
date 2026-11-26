"""The experiment oracle: a second harness over the p2c atlas, for evaluation and RL (docs/exp_oracle.md).

The agent describes an experiment it would run and gets back the closest experiments that were really done,
with their outcomes and a report of how close each one is. It reads the same index as the atlas harness
(`p2c_task_re.atlas`) through the same leakage View, and changes nothing of it.

    config.py     OracleProfile: one YAML file under configs/exp_oracle/
    split.py      the profile's leakage View; SplitView, for a fixed split date (`split_before`)
    matcher.py    the matcher: a proposal -> graded, ranked matches (pure functions over a View)
    tools.py      OracleToolbox: query_experiment, open_experiment, submit_answer; the system guide
    episode.py    the loop: model -> tool calls -> observations -> ... -> the answer envelope
    agent.py      OracleAgent, the Harbor agent (`p2c-exp-oracle`)
    errors.py     OracleHarnessError, OracleTimeLimit
    companions.py blocklists of companion preprints for the M1 tasks
    dataset.py    the M1 dataset variant whose task.toml carries the answer schema
    native_tasks.py  atlas-native training and evaluation tasks
"""
