# schedule

A fully vibe coded, extremely minimalistic GPU scheduler for a single machine. It can queue experiments and run them when GPUs free up.

Run `schedule` from any project. Each job runs in the directory where you submitted
it, with its original arguments. All projects share one local queue.

```bash
schedule python3 train.py name=baseline
schedule -g 2 python3 train.py
schedule --gpus 0 python3 train.py
schedule --gpus 1,3,4 -g 2 python3 train.py
```

## Choose GPUs

The installer copies [config.example.toml](config.example.toml) to
`~/.config/schedule/config.toml` on first install. Edit that file to list
the GPU IDs from `nvidia-smi` in the order you prefer.

```toml
gpus = [1, 2, 3, 4]
```

Each job gets one free GPU by default. Use `gpus = "all"` to include every
GPU. Changes apply to new submissions immediately. Queued jobs keep their
original GPU list.

Use `export SCHEDULE_GPUS=1,3` to override the file for your shell, or
`--gpus 1,3` to override both for a single job. Use `-g 2` to reserve two
GPUs together. Put scheduler options before the executable.

The worker checks every three seconds and starts jobs in submission order.
A GPU is free when it has no compute process and no scheduler reservation.
If the first job needs two GPUs, the queue waits until both are available.
Jobs on different GPUs can run concurrently.

The worker sets `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
Inside a job, CUDA numbers the selected GPUs starting at 0. The command runs
once, so multi-GPU training still needs support from the program. The scheduler
saves `PATH`, `PYTHONPATH`, `VIRTUAL_ENV` and `LD_LIBRARY_PATH` at submission.
Other variables come from the user service.

## Check the queue

- `schedule` or `schedule status` opens the live queue. Use ↑/↓ to select a
  job, **d** to delete a queued job, and **q** to quit.
- `schedule list` prints a snapshot including the five most recent results.
- `schedule rm 12` removes queued job 12. Running jobs are protected.
- Use the displayed `screen -r exp-…` command to attach to a running job.
  Press **Ctrl+A**, then **D** to detach. Screen closes when the job exits.

The database and Screen logs live in `~/.local/state/schedule/`. For example,
`less ~/.local/state/schedule/12.log` shows job 12's output. Arguments and logs
remain on disk, so avoid passing secrets on the command line.

## User service

Run `./install.sh` as your own user to install or update the links in
`~/.local/bin` and `~/.config/systemd/user` and restart the worker. Keep the
source directory in place. The service uses the system Python 3.11+, GNU Screen,
systemd and `nvidia-smi`. It needs no Python packages.

`./install.sh --linger` also enables systemd lingering for your account.
This keeps all your user services available after logout and at boot.

```bash
systemctl --user status schedule
systemctl --user restart schedule
journalctl --user -u schedule -f
```

Restarting the worker leaves running Screens alone. Queued jobs survive a
reboot. Interrupted runs are marked `lost` and require a new submission.
