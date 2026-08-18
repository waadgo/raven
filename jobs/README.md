# Slurm jobs

`train.slurm` and `infer.slurm` resolve the bundle path at runtime and are the
portable templates. Add the account/module/environment directives required by
the destination cluster.

`legacy/` contains only the historical submit scripts associated with selected
runs. Those files are preserved as evidence and retain obsolete absolute paths;
do not use them as portable launchers.
