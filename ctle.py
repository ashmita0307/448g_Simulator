import numpy as np
import matplotlib.pyplot as plt

# Generate 5,000 Gray-coded PAM4 symbols
num_symbols = 5000
sps = 16 

np.random.seed(42)
indices = np.random.randint(0, 4, size=num_symbols)
levels = np.array([-3, -1, 1, 3])
gray_bits = ["00", "01", "11", "10"]

symbols = levels[indices]
clean_wave = np.repeat(symbols, sps)

# Brutal Copper Wire (tau = 0.8 sym -> closed eye) + Thermal Noise
tau_wire = 0.8 * sps
t = np.arange(0, 6 * sps)
h_wire = np.exp(-t / tau_wire)
h_wire = h_wire / np.sum(h_wire)

smeared_wave = np.convolve(clean_wave, h_wire)[:len(clean_wave)]
noise_level = 0.22
noise = np.random.normal(0, noise_level, size=len(smeared_wave))
received_wave = smeared_wave + noise

# Analog CTLE Equalizer: H_ctle(s) = (1 + s*tau_z) / (1 + s*tau_p)^2
tau_z = 0.8 * sps        # Boost point: matches the wire's 0.8 droop
tau_p = 0.22 * sps       # Roll-off point: stops boosting ultra-fast static
k = tau_z / tau_p        # Ratio (~3.64): bigger k = stronger treble boost

# Exact time-domain impulse response via inverse Laplace transform
t_c = np.arange(0, 6 * sps) + 0.5
u = t_c / tau_p
h_ctle = (k - (k - 1) * u) * np.exp(-u)
h_ctle = h_ctle / np.sum(h_ctle)  # Keep flat DC voltages at exact 1.0 (0 dB)

# Pass signal (and noise alone, to measure noise amplification) through CTLE
equalized_wave = np.convolve(received_wave, h_ctle)[:len(received_wave)]
noise_after_ctle = np.convolve(noise, h_ctle)[:len(noise)]

# Peak gain calculation for the Bode plot title
peak_linear = (k ** 2) / (2 * np.sqrt(k ** 2 - 1)) if k > np.sqrt(2) else 1.0
peak_db = 20 * np.log10(peak_linear)

# Slice at slice 15 and measure BER + Noise RMS
thresholds = [-2, 0, 2]
sent_bits = "".join(gray_bits[i] for i in indices)

def measure_ber(wave):
    samples = wave[sps - 1 :: sps]
    guessed = np.digitize(samples, thresholds)
    rx_bits = "".join(gray_bits[i] for i in guessed)
    wrong_bits = sum(a != b for a, b in zip(sent_bits, rx_bits))
    return wrong_bits / (2 * num_symbols), wrong_bits

ber_raw, err_raw = measure_ber(received_wave)
ber_eq, err_eq = measure_ber(equalized_wave)

print(f"Before CTLE -> BER: {err_raw}/{2 * num_symbols} = {ber_raw:.5f} ({ber_raw:.2%}) | Noise RMS: {np.std(noise):.3f} V")
print(f"After  CTLE -> BER: {err_eq}/{2 * num_symbols} = {ber_eq:.5f} ({ber_eq:.2%}) | Noise RMS: {np.std(noise_after_ctle):.3f} V | Peak: +{peak_db:.1f} dB")

# Export first 300 PAM4 symbols as a 1 Msymbol/s PWL file for LTspice
Ts = 1e-6    # 1 microsecond per symbol -> 1 Msymbol/s
tr = 20e-9   # 20 ns rise/fall transition
n_pwl = 300  # 300 symbols (300 us simulation time)

with open("pam4_1Msym.txt", "w") as f:
    for i in range(n_pwl):
        v = float(symbols[i])
        t_start = i * Ts
        t_end = (i + 1) * Ts - tr
        f.write(f"{t_start:.9e}\t{v:.1f}\n")
        f.write(f"{t_end:.9e}\t{v:.1f}\n")
    f.write(f"{n_pwl * Ts:.9e}\t{float(symbols[n_pwl - 1]):.1f}\n")
print("Exported 300-symbol PAM4 PWL file to pam4_1Msym.txt")

# Plot 3 panels: Closed Eye | Reopened Eye | Bode Plot
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
window = 2 * sps + 1
x_axis = np.arange(window)

def plot_eye(ax, wave, title, color):
    for m in range(1, 301):
        start = m * (2 * sps) + (sps - 1)
        ax.plot(x_axis, wave[start : start + window], color=color, alpha=0.12, linewidth=0.7)
    for fence in thresholds:
        ax.axhline(fence, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axvline(16, color="red", linestyle="--", linewidth=1.6)
    ax.set_xlim(0, 32)
    ax.set_ylim(-4.5, 4.5)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlabel("Time (slices)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

plot_eye(axes[0], received_wave, f"Before CTLE (tau=0.8)\nBER = {ber_raw:.2%}", "tab:red")
axes[0].set_ylabel("Voltage Level")

plot_eye(axes[1], equalized_wave, f"After CTLE (peak=+{peak_db:.1f} dB)\nBER = {ber_eq:.2%}", "tab:blue")

# Bode Magnitude Plot using FFT
n_fft = 1024
freqs = np.fft.rfftfreq(n_fft, d=1 / sps)  # Frequency in cycles per symbol (Nyquist = 0.5)
H_wire_db = 20 * np.log10(np.abs(np.fft.rfft(h_wire, n_fft)) + 1e-12)
H_ctle_db = 20 * np.log10(np.abs(np.fft.rfft(h_ctle, n_fft)) + 1e-12)
H_total_db = H_wire_db + H_ctle_db

axes[2].plot(freqs, H_wire_db, label="Copper Wire (droops)", color="tab:red", linewidth=2)
axes[2].plot(freqs, H_ctle_db, label="CTLE Equalizer (peaks!)", color="tab:green", linewidth=2)
axes[2].plot(freqs, H_total_db, label="Wire + CTLE (flatter!)", color="tab:blue", linewidth=2, linestyle="--")
axes[2].axvline(0.5, color="gray", linestyle=":", label="Nyquist Freq (0.5 / sym)")
axes[2].axhline(0, color="black", linewidth=0.8, alpha=0.5)
axes[2].set_xlim(0, 1.5)
axes[2].set_ylim(-20, 15)
axes[2].set_xlabel("Frequency (cycles per symbol)")
axes[2].set_ylabel("Gain (dB)")
axes[2].set_title("Bode Plot: Wire vs. CTLE")
axes[2].legend(fontsize=8)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ctle.png", dpi=150)
print("Saved graph to ctle.png")
plt.show()