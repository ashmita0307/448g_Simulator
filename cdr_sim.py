import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

Rs = 1e6                # 1 Msymbol/s (2 Mbps PAM4), 1 UI = 1 us
SPS = 32                # Samples per symbol
Fs = Rs * SPS           # 32 MHz simulation sample rate
N_SYM = 20000           # 20,000 symbols = 40,000 bits

RJ_RMS_UI = 0.020       # Random Jitter RMS (0.02 UI)
DJ_PP_UI  = 0.120       # Periodic Jitter peak-to-peak (0.12 UI)
F_PJ      = 25e3        # 25 kHz power-supply hum
NOISE_RMS = 0.05        # Thermal voltage noise (V)

# CDR impairments
INIT_PHASE_UI = 0.15    # Receiver wakes up way off-center (ideal = 0.50 UI)
TRUE_PPM      = 200.0   # TX crystal runs +200 ppm faster than nominal RX crystal

# PI Loop Filter Gains
KP = 0.002              # Proportional gain: quick phase pull-in
KI = 1.0e-6             # Integral gain: learns & tracks the +200 ppm drift

def generate_prbs15(num_bits):
    state = 0x7FFF
    bits = np.empty(num_bits, dtype=np.int8)
    for i in range(num_bits):
        bits[i] = state & 1
        new_bit = ((state >> 14) ^ (state >> 13)) & 1
        state = ((state << 1) | new_bit) & 0x7FFF
    return bits

def bits_to_pam4(bits):
    lut = np.array([-3.0, -1.0, 3.0, 1.0])  # Gray: 00->-3, 01->-1, 11->+1, 10->+3
    return lut[2 * bits[0::2] + bits[1::2]]

def slice_level(v):
    """Snaps a single analog voltage to nearest PAM4 symbol (-3, -1, +1, +3)."""
    if v < -2.0:
        return -3.0
    elif v < 0.0:
        return -1.0
    elif v < 2.0:
        return 1.0
    else:
        return 3.0

def level_to_bits(lvl):
    if lvl == -3.0:
        return (0, 0)
    elif lvl == -1.0:
        return (0, 1)
    elif lvl == 1.0:
        return (1, 1)
    else:
        return (1, 0)

def sample_at(wave, ui_pos):
    """Fast linear interpolation at any fractional time (in UI)."""
    idx_f = ui_pos * SPS
    i0 = int(idx_f)
    frac = idx_f - i0
    return wave[i0] * (1.0 - frac) + wave[i0 + 1] * frac

tx_bits = generate_prbs15(2 * N_SYM)
tx_syms = bits_to_pam4(tx_bits)
tx_wave = np.repeat(tx_syms, SPS)

# RC Channel + +12 dB CTLE
b_ch, a_ch = signal.bilinear([1.0], [800e-9, 1.0], fs=Fs)
b_ctle, a_ctle = signal.bilinear([800e-9, 1.0], [200e-9, 1.0], fs=Fs)
rx_clean = signal.lfilter(b_ctle, a_ctle, signal.lfilter(b_ch, a_ch, tx_wave))

# Align so exact 50% transition crossing sits at 0.00 UI & eye center at 0.50 UI
rx_clean = np.roll(rx_clean, -int(round(0.125 * SPS)))

# Inject RJ + DJ + thermal noise
rng = np.random.default_rng(42)
sym_idx = np.arange(N_SYM)
total_jit = rng.normal(0.0, RJ_RMS_UI, N_SYM) + (DJ_PP_UI / 2.0) * np.sin(2 * np.pi * F_PJ * sym_idx / Rs)

sample_ui = np.arange(len(rx_clean)) / SPS
rx_wave = np.interp(sample_ui + np.interp(sample_ui, sym_idx, total_jit), sample_ui, rx_clean)
rx_wave += rng.normal(0.0, NOISE_RMS, len(rx_wave))

# Bang Bang PI CDR
START = 50
END = N_SYM - 50
N_RUN = END - START
true_drift = TRUE_PPM * 1e-6  # TX advances slightly faster than unadjusted RX clock

# CDR state
t_cdr = START + INIT_PHASE_UI
freq_int = 0.0
d_prev_hat = slice_level(sample_at(rx_wave, t_cdr - 1.0))

# Baseline: Fixed RX clock (NO CDR) with exact same bad start & crystal drift
t_nocdr = START + INIT_PHASE_UI

# Recording arrays for plotting & telemetry
phase_hist = np.zeros(N_RUN)
ppm_hist = np.zeros(N_RUN)
cum_err_cdr = np.zeros(N_RUN, dtype=np.int64)
cum_err_nocdr = np.zeros(N_RUN, dtype=np.int64)
err_cdr_total = 0
err_nocdr_total = 0

LOCK_START_IDX = 2000  # Measure post-lock BER after initial settling
err_after_lock = 0

for i in range(N_RUN):
    k = START + i
    true_b0, true_b1 = tx_bits[2 * k], tx_bits[2 * k + 1]

    # CDR Samples (Data + Edge)
    d_val = sample_at(rx_wave, t_cdr)
    e_val = sample_at(rx_wave, t_cdr - 0.50)
    d_hat = slice_level(d_val)

    # Check bit errors for CDR
    rb0, rb1 = level_to_bits(d_hat)
    bit_errs = int(rb0 != true_b0) + int(rb1 != true_b1)
    err_cdr_total += bit_errs
    if i >= LOCK_START_IDX:
        err_after_lock += bit_errs
    cum_err_cdr[i] = err_cdr_total

    # PAM4 Bang Bang Phase Detector
    if d_hat != d_prev_hat:
        midpoint = 0.5 * (d_prev_hat + d_hat)
        pd_err = np.sign(d_hat - d_prev_hat) * np.sign(midpoint - e_val)
    else:
        pd_err = 0.0  # No transition (flat run) -> hold steady

    d_prev_hat = d_hat

    # PI Loop Filter
    freq_int += KI * pd_err
    phase_hist[i] = t_cdr - k
    ppm_hist[i] = freq_int * 1e6

    # Advance clock (without CDR, step = 1 - true_drift falls behind every symbol)
    t_cdr += (1.0 - true_drift) + KP * pd_err + freq_int

    # No CDR Baseline
    d_no_hat = slice_level(sample_at(rx_wave, t_nocdr))
    nb0, nb1 = level_to_bits(d_no_hat)
    err_nocdr_total += int(nb0 != true_b0) + int(nb1 != true_b1)
    cum_err_nocdr[i] = err_nocdr_total
    t_nocdr += (1.0 - true_drift)

locked_phases = phase_hist[LOCK_START_IDX:]
locked_ppm = ppm_hist[N_RUN // 2:]
ber_nocdr = err_nocdr_total / (2 * N_RUN)
ber_cdr_lock = err_after_lock / (2 * (N_RUN - LOCK_START_IDX))

print("=== Stage 5.3 CDR Telemetry Report ===")
print(f"Initial Phase Offset     : {INIT_PHASE_UI:.2f} UI (ideal = 0.50 UI)")
print(f"Injected Crystal Offset  : +{TRUE_PPM:.1f} ppm")
print(f"Tracked Frequency (avg)  : {np.mean(locked_ppm):+.1f} ppm")
print(f"Locked Sampling Phase    : {np.mean(locked_phases):.4f} UI (RMS jitter: {np.std(locked_phases):.4f} UI)")
print(f"Total Errors (NO CDR)    : {err_nocdr_total} / {2 * N_RUN} bits  (BER = {ber_nocdr:.2e})")
print(f"Total Errors (WITH CDR)  : {err_cdr_total} / {2 * N_RUN} bits  (mostly during lock-in)")
print(f"Post-Lock BER (after {LOCK_START_IDX}): {err_after_lock} / {2 * (N_RUN - LOCK_START_IDX)} bits  (BER = {ber_cdr_lock:.2e})")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
x = np.arange(N_RUN)

# Phase lock curve
axes[0].axhspan(0.25, 0.75, color="green", alpha=0.10, label="Safe Eye Zone (BER < 1e-3)")
axes[0].axhline(0.50, color="gray", linestyle="--", linewidth=1, label="Ideal Center (0.50 UI)")
axes[0].plot(x, phase_hist, color="#1f77b4", linewidth=1.2, label="CDR Sampling Phase")
axes[0].set_title("1. CDR Phase Lock\n(Recovers from 0.15 -> 0.50 UI)")
axes[0].set_xlabel("Symbol Index")
axes[0].set_ylabel("Sampling Phase (UI)")
axes[0].set_ylim(0.05, 0.80)
axes[0].legend(fontsize=8, loc="lower right")
axes[0].grid(True, alpha=0.25)

# Frequency offset tracking (ppm)
axes[1].axhline(TRUE_PPM, color="#d62728", linestyle="--", linewidth=1.2, label=f"True TX Offset (+{TRUE_PPM:.0f} ppm)")
axes[1].plot(x, ppm_hist, color="#2ca02c", linewidth=1.3, label="CDR Integral Branch (ppm)")
axes[1].set_title("2. Frequency Drift Tracking\n(Learns Crystal Mismatch)")
axes[1].set_xlabel("Symbol Index")
axes[1].set_ylabel("Tracked Offset (ppm)")
axes[1].legend(fontsize=8, loc="lower right")
axes[1].grid(True, alpha=0.25)

# Cumulative bit errors (CDR vs No CDR)
axes[2].plot(x, cum_err_nocdr, color="#d62728", linewidth=1.5, label="Fixed Clock (No CDR)")
axes[2].plot(x, cum_err_cdr, color="#1f77b4", linewidth=1.8, label="With Bang-Bang PI CDR")
axes[2].set_title("3. Cumulative Bit Errors\n(CDR Flatlines Once Locked)")
axes[2].set_xlabel("Symbol Index")
axes[2].set_ylabel("Total Bit Errors")
axes[2].legend(fontsize=8, loc="upper left")
axes[2].grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig("cdr_sim.png", dpi=180)
print("Saved plot to cdr_sim.png")
plt.show()