import numpy as np
import matplotlib.pyplot as plt

sps = 16
# 1 pulse at height 1, followed by 5 silent pulses (0)
symbols = np.array([1, 0, 0, 0, 0, 0])
clean_wave = np.repeat(symbols, sps)

# Exact same sluggish copper wire
tau = 0.8 * sps
t = np.arange(0, 6 * sps)
h = np.exp(-t / tau)
h = h / np.sum(h)

# Send the single pulse through the wire
out_wave = np.convolve(clean_wave, h)[:len(clean_wave)]

# Print height at the end of each pulse (slices 15, 31, 47, 63, 79, 95)
for pulse in range(6):
    end_slice = (pulse + 1) * sps - 1
    print(f"Pulse {pulse + 1}: {out_wave[end_slice] * 100:.1f}%")

# Plot clean pulse vs. ghost tail
plt.figure(figsize=(9, 4))
plt.plot(clean_wave, linestyle="--", color="gray", label="Sent (1 pulse, then silence)")
plt.plot(out_wave, color="blue", linewidth=2, label="Arrived after wire (ghost tail)")
for i in range(1, 6):
    plt.axvline(i * sps, color="lightgray", linestyle=":")
plt.xlabel("Time (sample slices)")
plt.ylabel("Height (1.0 = 100%)")
plt.title("Single Pulse Through the Copper Wire")
plt.legend()
plt.savefig("single_pulse.png")
plt.show()