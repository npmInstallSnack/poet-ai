"""Demo mode (OVID_UI_DEMO=1): prints a realistic training log in a few seconds, so you can see the Train tab move
without waiting for a real run. It writes nothing and trains nothing."""
import math
import random
import sys
import time

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
stage = sys.argv[2] if len(sys.argv) > 2 else "pretrain"
rng = random.Random(1)
print(f"=== stage: {stage}   preset: demo   device: cpu   precision: fp32")
print("    params 12.30 M | block 512 | batch 32x1 | %d steps | 16k tokens/step | lr 0.001" % steps)
t0 = time.time()
for s in range(50, steps + 1, 50):
    time.sleep(0.5)
    loss = 2.2 + 5.5 * math.exp(-s / (steps / 4)) + rng.uniform(-0.05, 0.05)
    print(f"step {s:6d}/{steps} | loss {loss:.3f} | lr {1e-3 * (1 - s / steps):.2e} | 0.40s/step | 40.0k tok/s | {(time.time() - t0) / 60:.1f} min")
    if s % 100 == 0:
        print(f"  >> val mix {loss + 0.15:.3f}   [demo:{loss:.2f}]")
print(f"  final val mix {loss + 0.1:.3f}  (best {loss + 0.1:.3f})")
print("saved (demo, nothing written)")
