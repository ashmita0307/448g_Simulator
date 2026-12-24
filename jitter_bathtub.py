import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Rs = 1e6                # 1 Msymbol/s (2 Mbps PAM4), 1 UI = 1 us
SPS = 32                # Samples per symbol (resolution = 1/32 = 0.03125 UI)
Fs = Rs * SPS           # 32 MHz simulation sample rate
N_SYM = 30000           # 30,000 PAM4 symbols = 60,000 bits

# Jitter & Noise Settings
RJ_RMS_UI = 0.020       # Random Jitter RMS (0.02 UI = 20 ns at 1 Msym/s)
DJ_PP_UI  = 0.120       # Deterministic Periodic Jitter peak-to-peak (0.12 UI)
F_PJ      = 25e3        # Periodic jitter frequency (25 kHz power-supply hum)
NOISE_RMS = 0.05        # Small thermal noise (V) on [-3, -1, +1, +3] V levels

def generate_prbs15(num_bits): # Generates PRBS 15 
    """Generates a deterministic pseudo-random bit stream (x^15 + x^14 + 1)."""
    state = 0x7FFF  # 15 ones (never start at all zeros)
    bits = np.empty(num_bits, dtype=np.int8)
    for i in range(num_bits):
        bits[i] = state & 1
        new_bit = ((state >> 14) ^ (state >> 13)) & 1
        state = ((state << 1) | new_bit) & 0x7FFF
    return bits

def bits_to_pam4(bits):
    """Gray-coded PAM4: 00->-3, 01->-1, 11->+1, 10->+3."""
    b0 = bits[0::2]
    b1 = bits[1::2]
    lut = np.array([-3.0, -1.0, 3.0, 1.0])  # indexed by (2*b0 + b1)
    return lut[2 * b0 + b1]

def pam4_to_bits(samples):
    """Slices analog voltages at thresholds (-2, 0, +2) back to Gray bits."""
    out = np.empty(2 * len(samples), dtype=np.int8)
    # Level 0 (<-2): 00 | Level 1 (-2..0): 01 | Level 2 (0..2): 11 | Level 3 (>2): 10
    lvl = np.digitize(samples, [-2.0, 0.0, 2.0])  # returns 0, 1, 2, or 3
    b0_map = np.array([0, 0, 1, 1], dtype=np.int8)
    b1_map = np.array([0, 1, 1, 0], dtype=np.int8)
    out[0::2] = b0_map[lvl]
    out[1::2] = b1_map[lvl]
    return out

tx_bits = generate_prbs15(2 * N_SYM)
tx_syms = bits_to_pam4(tx_bits)
tx_wave = np.repeat(tx_syms, SPS)

# RC Channel
b_ch, a_ch = signal.bilinear([1.0], [800e-9, 1.0], fs=Fs)
rx_wire = signal.lfilter(b_ch, a_ch, tx_wave)

# CTLE: Zero at 199 kHz (cancels channel), Pole at 796 kHz (+12 dB boost)
b_ctle, a_ctle = signal.bilinear([800e-9, 1.0], [200e-9, 1.0], fs=Fs)
rx_clean = signal.lfilter(b_ctle, a_ctle, rx_wire)

# Align the filter delay (~0.20 UI) so eye crossings sit neatly at 0.0 UI & 1.0 UI
delay_samples = int(round(0.20 * SPS))
rx_clean = np.roll(rx_clean, -delay_samples)

# Inject random and deterministic jitter
rng = np.random.default_rng(42)
sym_idx = np.arange(N_SYM)

rj_ui = rng.normal(0.0, RJ_RMS_UI, N_SYM)                            # Unbounded Gaussian
dj_ui = (DJ_PP_UI / 2.0) * np.sin(2 * np.pi * F_PJ * sym_idx / Rs)   # Bounded Sinusoidal
total_jitter_sym = rj_ui + dj_ui

# Smoothly warp the time axis of the waveform by the timing jitter
sample_ui = np.arange(len(rx_clean)) / SPS
jitter_per_sample = np.interp(sample_ui, sym_idx, total_jitter_sym)
rx_jittered = np.interp(sample_ui + jitter_per_sample, sample_ui, rx_clean)

# Add tiny thermal noise so both signals reflect realistic receiver physics
rx_jittered += rng.normal(0.0, NOISE_RMS, len(rx_jittered))

# Bathtub curve
GUARD = 20  # Skip startup/edge symbols
valid_bits = tx_bits[2 * GUARD : 2 * (N_SYM - GUARD)]
phases_ui = np.arange(SPS) / SPS

def measure_bathtub(waveform):
    bers = np.zeros(SPS)
    for p in range(SPS):
        sampled = waveform[GUARD * SPS + p : (N_SYM - GUARD) * SPS + p : SPS]
        rx_bits = pam4_to_bits(sampled)
        bers[p] = np.mean(rx_bits != valid_bits)
    return bers

ber_clean = measure_bathtub(rx_clean)
ber_jit   = measure_bathtub(rx_jittered)

tj_1e12 = DJ_PP_UI + 14.07 * RJ_RMS_UI
open_clean = np.sum(ber_clean < 1e-3) / SPS
open_jit   = np.sum(ber_jit < 1e-3) / SPS

print("=== Stage 5.1 & 5.2 Results ===")
print(f"Injected RJ (RMS)          : {RJ_RMS_UI:.3f} UI")
print(f"Injected DJ (Peak-to-Peak) : {DJ_PP_UI:.3f} UI")
print(f"Formula TJ @ BER=1e-12     : {tj_1e12:.3f} UI  (DJ + 14.07*RJ)")
print(f"Clean Eye Width (BER<1e-3) : {open_clean:.3f} UI")
print(f"Jitter Eye Width (BER<1e-3): {open_jit:.3f} UI")
print(f"Center-Eye BER (0.5 UI)    : {ber_jit[SPS // 2]:.2e}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
t_eye = np.arange(2 * SPS) / SPS

def plot_eye(ax, wave, title, color):
    for i in range(GUARD, GUARD + 400):  # Overlay 400 traces (2 UI wide)
        seg = wave[i * SPS : (i + 2) * SPS]
        ax.plot(t_eye, seg, color=color, alpha=0.14, linewidth=0.7)
    for th in [-2, 0, 2]:
        ax.axhline(th, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("Time (UI)")
    ax.set_ylabel("Voltage (V)")
    ax.set_xlim(0, 2.0)
    ax.set_ylim(-3.8, 3.8)
    ax.grid(True, alpha=0.25)

plot_eye(axes[0], rx_clean, "1. Clean Equalized PAM4 Eye\n(0 Jitter)", "#1f77b4")
plot_eye(axes[1], rx_jittered, f"2. Jittered PAM4 Eye\n(RJ={RJ_RMS_UI} UI, DJ={DJ_PP_UI} UI)", "#d62728")

# Bathtub plot (clip 0 BER to the simulation floor so log scale renders cleanly)
sim_floor = 1.0 / len(valid_bits)
axes[2].semilogy(phases_ui, np.maximum(ber_clean, sim_floor), "o-", color="#1f77b4", label="Clean (No Jitter)", markersize=3)
axes[2].semilogy(phases_ui, np.maximum(ber_jit, sim_floor), "s-", color="#d62728", label="With RJ + DJ", markersize=3)
axes[2].axhline(1e-3, color="green", linestyle="--", linewidth=1, label="Target BER = 1e-3")
axes[2].axhline(sim_floor, color="black", linestyle=":", linewidth=1, label=f"Sim floor ({sim_floor:.1e})")
axes[2].set_title("3. Horizontal Bathtub Curve")
axes[2].set_xlabel("Sampling Phase (UI)")
axes[2].set_ylabel("Bit Error Rate (BER)")
axes[2].set_xlim(0, 1.0)
axes[2].set_ylim(sim_floor * 0.5, 1.0)
axes[2].legend(fontsize=8, loc="upper center")
axes[2].grid(True, which="both", alpha=0.25)

plt.tight_layout()
plt.savefig("jitter_bathtub.png", dpi=180)
print("Saved plot to jitter_bathtub.png")
plt.show()