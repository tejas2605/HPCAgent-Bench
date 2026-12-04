# Triangle-count baseline

Prepare `.venv` once using the [student-cluster guide](../docs/student_cluster_triton.md).
Run from the repository root:

```bash
# Enter a GPU node
srun --gpus 5060ti:1 --pty -A dphpc -t 30 bash --login

# Check correctness on M (terminal output only)
bash tejas_graph_workloads/scripts/check_triangle_count.sh

# Validate and profile on L
bash tejas_graph_workloads/scripts/profile_triangle_count.sh
```

Both scripts set up the environment automatically. Pass a preset as the first
argument to override the default, for example `profile_triangle_count.sh M`.

Profiling saves only the full Nsight report, `details.txt`, and `metadata.txt` in
`tejas_graph_workloads/results/triangle_count/profile_L_baseline/` (or the selected
preset). Rerunning the same preset overwrites these files.
