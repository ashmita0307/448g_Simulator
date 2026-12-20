import numpy as np
import matplotlib.pyplot as plt

# Generate 5,000 random PAM4 symbols (10,000 bits)
num_symbols = 5000
sps = 16  # 16 time slices per symbol

np.random.seed(42)
indices = np.random.randint(0, 4, size=num_symbols)
levels = np.array([-3, -1, 1, 3])
gray_bits = ["00", "01", "11", "10"]

symbols = levels[indices]
clean_wave = np.repeat(symbols, sps)

# Pass through the RC copper wire + thermal static
tau = 0.4 * sps 
t = np.arange(0, 6 * sps)
h = np.exp(-t / tau)
h = h / np.sum(h)

smeared_wave = np.convolve(clean_wave, h)[:len(clean_wave)]
noise_level = 0.22
noise = np.random.normal(0, noise_level, size=len(smeared_wave))
received_wave = smeared_wave + noise

# Sample once per symbol & slice against fences (-2, 0, +2)
thresholds = [-2, 0, 2]

# Best timing: slice 15 (the very end of every 16-slice pulse)
end_samples = received_wave[sps - 1 :: sps]
guessed_indices = np.digitize(end_samples, thresholds)

# Bad timing comparison: slice 7 (the middle of every pulse)
mid_samples = received_wave[sps // 2 - 1 :: sps]
mid_guessed_indices = np.digitize(mid_samples, thresholds)

# Count symbol errors (SER) and bit errors (BER)
sent_bits = "".join(gray_bits[i] for i in indices)

rx_bits = "".join(gray_bits[i] for i in guessed_indices)
wrong_symbols = np.sum(guessed_indices != indices)
wrong_bits = sum(a != b for a, b in zip(sent_bits, rx_bits))

ser = wrong_symbols / num_symbols
ber = wrong_bits / (2 * num_symbols)

mid_rx_bits = "".join(gray_bits[i] for i in mid_guessed_indices)
mid_wrong_bits = sum(a != b for a, b in zip(sent_bits, mid_rx_bits))
mid_ber = mid_wrong_bits / (2 * num_symbols)

print(f"End of pulse (slice 15) -> SER: {wrong_symbols}/{num_symbols} = {ser:.5f} ({ser:.2%})")
print(f"End of pulse (slice 15) -> BER: {wrong_bits}/{2 * num_symbols} = {ber:.5f} ({ber:.2%})")
print(f"Middle       (slice 7)  -> BER: {mid_wrong_bits}/{2 * num_symbols} = {mid_ber:.5f} ({mid_ber:.2%})")

# Build the Eye Diagram by stacking 300 two-symbol windows on top of each other
window = 2 * sps + 1  # 33 slices: starts at end of 1 pulse, shows 2 full jumps
x_axis = np.arange(window)

plt.figure(figsize=(10, 6))
for k in range(1, 301):
    # Starts at slice 15 of symbol (2*k), skips symbol 0 startup
    start = k * (2 * sps) + (sps - 1)
    piece = received_wave[start : start + window]
    plt.plot(x_axis, piece, color="blue", alpha=0.12, linewidth=0.7)

# Draw the 3 slicer fences (-2, 0, +2)
for i, fence in enumerate(thresholds):
    label = "Slicer fences (-2, 0, +2)" if i == 0 else None
    plt.axhline(fence, color="black", linestyle="--", linewidth=1, alpha=0.6, label=label)

# Mark the middle sample (bad) vs. end sample (best) right on the eye
plt.axvline(8, color="orange", linestyle=":", linewidth=2, label="Middle (slice 7) - still climbing")
plt.axvline(16, color="red", linestyle="--", linewidth=2, label="End (slice 15) - widest eye")

plt.xticks([0, 8, 16, 24, 32])
plt.yticks([-3, -2, -1, 0, 1, 2, 3])
plt.xlim(0, 32)
plt.ylim(-4.2, 4.2)
plt.xlabel("Time inside stacked window (sample slices)")
plt.ylabel("Voltage Level")
plt.title(f"PAM4 Eye Diagram (tau={tau / sps:.1f} sym, noise={noise_level}) | BER = {ber:.2%}")
plt.legend(loc="upper right", fontsize=9)
plt.grid(True, alpha=0.3)

plt.savefig("ber.png")
print("eye_ber.png")
plt.show()