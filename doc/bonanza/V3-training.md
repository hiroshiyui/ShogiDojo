# v3 Training: Control Commands

**This run is finished.** The full v3 run (`configs/bonanza/v3.yaml`, 4 epochs) started on 2026-12-23 at 01:31 and ended on 2026-12-27 at 22:19, including several pauses. It reached 56.43% accuracy on held-out games. See "v3 results" in [Bonanza_Reference.md](Bonanza_Reference.md).

The commands below are kept as a guide for future runs. Change `v3` to the new run's name.

Run every command from the repository root.

## Check progress

Follow the log (a new line about every 6 minutes; Ctrl-C stops only the viewing, not the training):

```bash
tail -f checkpoints/bonanza_v3/train.log
```

Show only the results on held-out games, one line after each epoch (v2 had 51.08% after epoch 1 and 54.33% after epoch 4):

```bash
grep -a "validation  loss" checkpoints/bonanza_v3/train.log
```

Check that training is running. This prints the process, or only a header line if it has stopped:

```bash
ps -o pid,etime,cmd -p "$(cat checkpoints/bonanza_v3/train.pid)"
```

## Pause

A checkpoint is saved about once an hour, and pausing loses the work since the last one.
To lose the least, pause shortly after a new "checkpoint saved" line:

```bash
grep -a "checkpoint saved" checkpoints/bonanza_v3/train.log | tail -1
```

First run the "is it running" check above and make sure it shows `train_bonanza.py`.
After a reboot, the saved process number could belong to another program. Then:

```bash
kill "$(cat checkpoints/bonanza_v3/train.pid)"
```

## Continue

Make sure training is **not** already running (see above). Two runs would write to the same files.

`CKPT` is the newest checkpoint, saved either during an epoch (`step`) or at its end (`epoch`).

```bash
source virtualenv/bin/activate
CKPT=$(ls -t $(find checkpoints/bonanza_v3 -name 'bonanza_step_*.pt' -o -name 'bonanza_epoch_*.pt') | head -1)
echo "Resuming from: $CKPT"

nohup python train_bonanza.py --config configs/bonanza/v3.yaml \
    --packed data/packed/wdoor_all_v2 --val-fraction 0.02 \
    --resume "$CKPT" \
    >> checkpoints/bonanza_v3/train.log 2>&1 &
echo $! > checkpoints/bonanza_v3/train.pid
```

Then check the log for a line starting with `Resumed from`. Keep `--packed` and `--val-fraction` exactly as above, because the saved position is only valid for the same data.

If loading fails because the newest checkpoint is damaged (for example, after a power cut while saving), set `CKPT` to the one before it.

More background: "Resuming Training" in `doc/bonanza/Bonanza_Reference.md`.
